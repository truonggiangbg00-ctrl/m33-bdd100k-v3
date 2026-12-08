"""Production SegFormer fine-tuning loop (4-group no_decay AdamW, bfloat16, OHEM+Dice, Raw vs EMA, 2-phase HD)."""

import gc
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from m33.core.config import resolve_path, write_json
from m33.core.labels import CLASSES
from m33.core.seed import seed_everything, seed_worker
from m33.data.augmentations import (
    SegmentationTrainDataset,
    build_train_class_index,
    compute_class_weights,
    compute_rfs_weights,
)
from m33.data.dataset import open_image, read_mask, split_fingerprint
from m33.data.tags import ConditionMetricTracker
from m33.evaluation.metrics import SegmentationMetrics
from m33.models.loader import (
    align_pixel_values,
    load_model,
    resolve_amp_dtype,
    save_model,
    select_device,
    set_model_grad_checkpointing,
)
from m33.models.tta import predict_mask
from m33.training.ema import ModelEMA
from m33.training.losses import CompositeSegmentationLoss


def _log(msg, log_file=None):
    print(msg, flush=True)
    if log_file is not None:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def _is_no_decay(name, param):
    low = name.lower()
    if param.ndim <= 1:
        return True
    return any(
        tok in low
        for tok in (
            "bias",
            "layernorm",
            "layer_norm",
            "norm.weight",
            "bn.weight",
            "gn.weight",
            "layer_scale",
            "cls_token",
            "mask_token",
            "position_embeddings",
        )
    )


def apply_backbone_freeze(model, freeze_dinov2_blocks=0):
    """Optionally freeze DINOv2 embeddings and earliest N transformer blocks to prevent overfitting & cut VRAM."""
    n = int(freeze_dinov2_blocks or 0)
    if n <= 0:
        return 0
    bb = getattr(model, "backbone", None)
    enc = getattr(bb, "encoder", None)
    layers = getattr(enc, "layer", None)
    if bb is None or layers is None:
        return 0
    frozen = 0
    emb = getattr(bb, "embeddings", None)
    if emb is not None:
        for p in emb.parameters():
            p.requires_grad_(False)
            frozen += p.numel()
    for blk in list(layers)[:n]:
        for p in blk.parameters():
            p.requires_grad_(False)
            frozen += p.numel()
    return frozen


def build_optimizer(model, lr, head_mult, weight_decay):
    """Build 4-group AdamW separating backbone/decode_head AND decay/no_decay (bias & LayerNorm get wd=0)."""
    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = ("decode_head" in name) or ("auxiliary_head" in name)
        no_wd = _is_no_decay(name, param)
        if is_head and no_wd:
            hd_no_decay.append(param)
        elif is_head:
            hd_decay.append(param)
        elif no_wd:
            bb_no_decay.append(param)
        else:
            bb_decay.append(param)

    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": float(lr), "weight_decay": float(weight_decay), "group_name": "backbone_decay"})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": float(lr), "weight_decay": 0.0, "group_name": "backbone_no_decay"})
    if hd_decay:
        groups.append({"params": hd_decay, "lr": float(lr) * float(head_mult), "weight_decay": float(weight_decay), "group_name": "head_decay"})
    if hd_no_decay:
        groups.append({"params": hd_no_decay, "lr": float(lr) * float(head_mult), "weight_decay": 0.0, "group_name": "head_no_decay"})
    return torch.optim.AdamW(groups)


@torch.inference_mode()
def evaluate_dev_miou(model, dev_rows, input_size, device, amp_dtype=None):
    model.eval()
    metrics = SegmentationMetrics()
    for row in dev_rows:
        img = open_image(resolve_path(row["image"]))
        msk = read_mask(resolve_path(row["mask"]), img.size)
        pred = predict_mask(model, img, input_size, device, mode="single", amp_dtype=amp_dtype)
        metrics.update(msk, pred)
    s = metrics.summarize()
    return float(s["miou"] or 0.0), float(s["miou_18_no_train"] or 0.0)


@torch.inference_mode()
def evaluate_model_full(
    model,
    eval_rows,
    input_size,
    device,
    tags_map,
    *,
    canonical_eval_ids=None,
    tta_mode="single",
    compute_boundary=True,
    boundary_tolerance_px=4,
    amp_dtype=None,
    progress_desc=None,
    log_file=None,
):
    """Evaluate model across full eval_rows (+ optional Canonical 798 subset) with BF1, FW-IoU, and latency."""
    tracker_full = ConditionMetricTracker(
        tags_map, compute_boundary=compute_boundary, boundary_tolerance_px=boundary_tolerance_px
    )
    tracker_canon = (
        ConditionMetricTracker(tags_map, compute_boundary=False)
        if canonical_eval_ids is not None
        else None
    )

    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    n_tot = len(eval_rows)
    report_every = max(1, n_tot // 5)

    for idx, row in enumerate(eval_rows, start=1):
        img = open_image(resolve_path(row["image"]))
        msk = read_mask(resolve_path(row["mask"]), img.size)
        pred = predict_mask(model, img, input_size, device, mode=tta_mode, amp_dtype=amp_dtype)
        tracker_full.update(row["id"], msk, pred)
        if tracker_canon is not None and row["id"] in canonical_eval_ids:
            tracker_canon.update(row["id"], msk, pred)
        if progress_desc and (idx % report_every == 0 or idx == n_tot):
            el = max(1e-6, time.perf_counter() - t0)
            _log(
                f"  [{progress_desc}] {idx:4d}/{n_tot} ({100.0 * idx / n_tot:5.1f}%) | "
                f"{idx / el:.2f} img/s | elapsed {el:.1f}s",
                log_file=log_file,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gb = round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 2)
    else:
        peak_vram_gb = 0.0

    elapsed = max(1e-6, time.perf_counter() - t0)
    full_sum = tracker_full.summarize()
    full_sum["efficiency"] = {
        "tta_mode": tta_mode,
        "input_size": list(input_size),
        "total_seconds": round(elapsed, 2),
        "ms_per_image": round(1000.0 * elapsed / max(1, n_tot), 2),
        "fps": round(n_tot / elapsed, 2),
        "peak_vram_gb": peak_vram_gb,
    }
    full_sum["confusion_matrix"] = tracker_full.overall.confusion.tolist()

    if tracker_canon is not None:
        canon_sum = tracker_canon.summarize()
        full_sum["canonical_798_subset"] = {
            "all": canon_sum["all"],
            "timeofday": canon_sum["timeofday"],
            "surface": canon_sum["surface"],
            "weather": canon_sum["weather"],
        }
    return full_sum


def train_segformer_phase(
    cfg,
    train_rows,
    dev_rows,
    eval_rows,
    out_dir,
    *,
    init_checkpoint=None,
    label_desc="",
    log_file=None,
):
    """Fine-tune SegFormer for one phase with 4-group no_decay AdamW, bfloat16/fp16, OHEM+Dice, and Raw vs EMA selection."""
    seed = int(cfg["data"].get("seed", 33))
    seed_everything(seed)

    mcfg = cfg["model"]
    tcfg = cfg["training"]
    aug_cfg = tcfg.get("augmentations") or {}
    device = select_device(mcfg.get("device", "auto"))
    input_size = (int(mcfg["input_size"][0]), int(mcfg["input_size"][1]))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(tcfg.get("amp_dtype", "bfloat16"), device) if use_amp else None
    use_scaler = use_amp and amp_dtype == torch.float16

    out_dir = Path(out_dir)
    best_dir = out_dir / "best"
    out_dir.mkdir(parents=True, exist_ok=True)

    cw_power = float(tcfg.get("class_weight_power", 0.0))
    cw_bounds = tuple(tcfg.get("class_weight_bounds", (0.65, 2.20)))
    rfs_thresh = float(tcfg.get("repeat_factor_threshold", 0.0))
    rfs_max = float(tcfg.get("repeat_factor_max", 2.0))
    need_cp = float(aug_cfg.get("copy_paste_prob", 0.0)) > 0.0

    class_index = build_train_class_index(train_rows) if (cw_power > 0 or rfs_thresh > 0 or need_cp) else None
    class_weights = compute_class_weights(class_index, power=cw_power, bounds=cw_bounds) if class_index else None
    sample_weights, cat_factor = compute_rfs_weights(class_index, threshold=rfs_thresh, max_repeat=rfs_max) if class_index else (None, None)

    load_src = str(init_checkpoint) if init_checkpoint is not None else mcfg["source"]
    load_rev = None if init_checkpoint is not None else mcfg.get("revision")
    model = load_model(load_src, device, revision=load_rev)

    freeze_blocks = int(tcfg.get("freeze_dinov2_blocks", 0))
    frozen_params = apply_backbone_freeze(model, freeze_blocks)

    ema_decay = float(tcfg.get("ema_decay", 0.98))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    if bool(tcfg.get("gradient_checkpointing", False)):
        set_model_grad_checkpointing(model, enabled=True)

    dataset = SegmentationTrainDataset(train_rows, input_size, aug_cfg=aug_cfg, class_index=class_index if need_cp else None)
    batch_size = min(int(tcfg["batch_size"]), max(1, len(dataset)))
    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
    num_workers = int(tcfg.get("num_workers", 2)) if len(dataset) >= 16 else 0

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader_kw = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "drop_last": (len(dataset) > batch_size and batch_size > 1),
    }
    if sample_weights is not None:
        loader_kw["sampler"] = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(dataset), replacement=True, generator=gen
        )
    else:
        loader_kw["shuffle"] = True
        loader_kw["generator"] = gen
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2
        loader_kw["worker_init_fn"] = seed_worker
    loader = DataLoader(dataset, **loader_kw)

    epochs = int(tcfg["epochs"])
    patience = int(tcfg.get("patience", 6))
    lr = float(tcfg["learning_rate"])
    head_mult = float(tcfg.get("decode_head_lr_mult", 3.5))
    wd = float(tcfg.get("weight_decay", 0.01))
    warmup_ratio = float(tcfg.get("warmup_ratio", 0.08))
    max_grad_norm = float(tcfg.get("max_grad_norm", 1.0))

    optimizer = build_optimizer(model, lr, head_mult, wd)
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ce_w = class_weights.to(device) if class_weights is not None else None
    loss_fn = CompositeSegmentationLoss(
        class_weights=ce_w,
        label_smoothing=float(tcfg.get("label_smoothing", 0.02)),
        ohem_weight=float(tcfg.get("ohem_weight", 0.40)),
        ohem_keep_ratio=float(tcfg.get("ohem_keep_ratio", 0.25)),
        dice_weight=float(tcfg.get("dice_weight", 0.30)),
        boundary_ignore_px=int(tcfg.get("boundary_ignore_px", 0)),
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = []
    best_miou = -1.0
    best_epoch = 0
    best_source = "raw"
    stale_epochs = 0
    t_start = time.time()

    _log(
        f"\n{'=' * 78}\n"
        f"[TRAIN] {label_desc}\n"
        f"  Device={device} | AMP={amp_dtype} | Init={load_src}\n"
        f"  Split: train={len(train_rows)}, dev={len(dev_rows)}, eval={len(eval_rows)}\n"
        f"  Size={input_size[0]}x{input_size[1]} | Epochs={epochs} (patience={patience}) | "
        f"Batch={batch_size}x{grad_accum} | LR={lr:.2e} (head x{head_mult}) | 4-group AdamW (no_decay)\n"
        f"  Loss: CE(LS={tcfg.get('label_smoothing', 0.02)}) + {tcfg.get('ohem_weight', 0.40)}*OHEM({tcfg.get('ohem_keep_ratio', 0.25)}) "
        f"+ {tcfg.get('dice_weight', 0.30)}*SoftDice | BdryIgnore={tcfg.get('boundary_ignore_px', 0)}px | EMA={ema_decay}\n"
        f"{'=' * 78}",
        log_file=log_file,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, batch_count = 0.0, 0
        n_batches = len(loader)
        hb_every = max(1, n_batches // 4) if n_batches >= 12 else 0

        for step_idx, (pixels, targets) in enumerate(loader, start=1):
            pixels = align_pixel_values(model, pixels.to(device, non_blocking=True))
            targets = targets.to(device, non_blocking=True)

            if use_amp and amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(pixel_values=pixels).logits
                    up_logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
                    loss = loss_fn(up_logits, targets)
            else:
                logits = model(pixel_values=pixels).logits
                up_logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
                loss = loss_fn(up_logits, targets)

            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_scaled = loss / grad_accum
            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            loss_sum += float(loss.item())
            batch_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                if ema is not None:
                    ema.update(model)

            if hb_every and (step_idx % hb_every == 0) and step_idx < n_batches:
                hb_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 2) if device.type == "cuda" else 0.0
                _log(
                    f"    · Ep {epoch:02d}/{epochs:02d} [{step_idx:3d}/{n_batches:3d} ({100.0 * step_idx / n_batches:4.0f}%)] "
                    f"loss={loss_sum / max(1, batch_count):.4f} | {hb_vram:.1f}GB | {time.time() - ep_t0:.0f}s",
                    log_file=log_file,
                )

        # Dual Raw vs EMA dev evaluation
        raw_miou, raw_miou18 = evaluate_dev_miou(model, dev_rows, input_size, device, amp_dtype=amp_dtype)
        if ema is not None:
            ema_miou, ema_miou18 = evaluate_dev_miou(ema.shadow, dev_rows, input_size, device, amp_dtype=amp_dtype)
        else:
            ema_miou, ema_miou18 = -1.0, -1.0

        if ema is not None and ema_miou >= raw_miou:
            cur_miou, cur_miou18, winner_net, winner_tag = ema_miou, ema_miou18, ema.shadow, "EMA"
        else:
            cur_miou, cur_miou18, winner_net, winner_tag = raw_miou, raw_miou18, model, "RAW"

        avg_loss = loss_sum / max(1, batch_count)
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_sec = time.time() - ep_t0
        vram_gb = round(float(torch.cuda.max_memory_allocated(device) / (1024**3)), 2) if device.type == "cuda" else 0.0
        improved = cur_miou > best_miou + 1e-5

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "raw_dev_miou": round(raw_miou, 6),
            "ema_dev_miou": round(ema_miou, 6) if ema is not None else None,
            "dev_miou": round(cur_miou, 6),
            "dev_miou_18": round(cur_miou18, 6),
            "winner": winner_tag,
            "lr": cur_lr,
            "vram_gb": vram_gb,
            "seconds": round(ep_sec, 2),
            "is_best": improved,
        })

        tag_best = f" ★ BEST ({winner_tag})" if improved else ""
        ema_str = f"ema={100 * ema_miou:.2f}%" if ema is not None else "ema=off"
        _log(
            f"  Ep {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
            f"dev raw={100 * raw_miou:.2f}% {ema_str} (18cls={100 * cur_miou18:.2f}%) | "
            f"lr={cur_lr:.2e} | {vram_gb:.1f}GB | {ep_sec:.1f}s{tag_best}",
            log_file=log_file,
        )

        # Persist history every epoch so monitoring / resume always has latest state
        write_json(out_dir / "history.json", history)

        if improved:
            best_miou = cur_miou
            best_epoch = epoch
            best_source = winner_tag.lower()
            stale_epochs = 0
            save_model(winner_net, best_dir)
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                _log(f"  Early stopping tại epoch {epoch} (không tăng dev mIoU trong {patience} epoch).", log_file=log_file)
                break

    total_sec = time.time() - t_start
    meta = {
        "label": label_desc,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "init_checkpoint": str(load_src),
        "best_epoch": best_epoch,
        "best_source": best_source,
        "best_dev_miou": best_miou,
        "total_seconds": round(total_sec, 2),
        "model": mcfg,
        "training": tcfg,
        "splits": {
            "train_count": len(train_rows),
            "dev_count": len(dev_rows),
            "eval_count": len(eval_rows),
            "train_fingerprint": split_fingerprint(train_rows),
            "eval_fingerprint": split_fingerprint(eval_rows),
        },
        "best_checkpoint": best_dir.as_posix(),
    }
    write_json(out_dir / "training.json", meta)

    # Free GPU memory cleanly between branches/phases
    del model, ema, optimizer, scheduler, loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_dir, meta


# Generic multi-architecture alias (SegFormer, DINOv2-UPerNet, ConvNeXt-UPerNet)
train_model_phase = train_segformer_phase
