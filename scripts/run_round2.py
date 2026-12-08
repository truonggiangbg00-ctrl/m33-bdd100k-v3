"""Giai đoạn 6–7 (Vòng 2) · Huấn luyện DINOv2-Large UPerNet + ConvNeXt-Large UPerNet & Tri-Arch 658M Native-HD Ensemble.

Tiếp nối nhánh thắng từ Vòng 1 (mặc định: pilot_1245 của segformer-b5-v3), thống nhất trên đúng cùng
tập chia 0% rò rỉ (train/dev) và tập khóa Full 998 Val (+ Canonical 798 Subset):
  - Thành viên 1/3 (Vòng 1): SegFormer-B5 Native-HD (84.6M · 704x1280)
  - Thành viên 2/3 (Vòng 2): DINOv2-Large UPerNet Native-HD (338.7M · 700x1260 · freeze 12 blocks)
  - Thành viên 3/3 (Vòng 2): ConvNeXt-Large UPerNet HD (234.0M · 640x1152)
  - Hợp nhất (657.3M)     : Tối ưu trọng số (w1, w2, w3) tuyệt đối trên tập dev (0% chạm Val) -> Eval Single & Adaptive MS-TTA.
"""

import argparse
import gc
import itertools
import os
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("torch", "transformers", "safetensors", "PIL", "matplotlib"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from m33.core.config import load_config, read_json, resolve_path, safe_run_dir, write_json
from m33.data.dataset import index_10k_images, index_10k_official_masks, open_image, read_mask
from m33.data.importer import import_student_masks, match_student_rows
from m33.data.splits import build_4branch_splits, build_or_load_locked_val_split
from m33.data.tags import load_condition_tags
from m33.evaluation.metrics import SegmentationMetrics
from m33.evaluation.reporting import export_4branch_report, export_visual_examples, fmt_delta, fmt_pct
from m33.models.loader import (
    align_pixel_values,
    image_to_tensor,
    load_model,
    resolve_amp_dtype,
    select_device,
    set_model_grad_checkpointing,
)
from m33.training.ema import ModelEMA
from m33.training.losses import CompositeSegmentationLoss
from m33.training.trainer import (
    apply_backbone_freeze,
    build_optimizer,
    evaluate_model_full,
    train_model_phase,
)


def parse_args():
    p = argparse.ArgumentParser(description="Vòng 2: DINOv2-Large + ConvNeXt-Large + 658M Tri-Arch Native-HD Ensemble.")
    p.add_argument("--study", default="round2-tri-arch-658m", help="Tên đợt thực nghiệm Vòng 2.")
    p.add_argument("--round1-study", default="segformer-b5-v3", help="Tên đợt thực nghiệm Vòng 1 đã hoàn tất.")
    p.add_argument("--branch", choices=("pilot_1245", "pilot_869", "control_869"), default="pilot_1245")
    p.add_argument("--dinov2-config", type=Path, default=Path("configs/round2_dinov2_large_700x1260.json"))
    p.add_argument("--convnext-config", type=Path, default=Path("configs/round2_convnext_large_640x1152.json"))
    p.add_argument("--val-mode", choices=("full998", "canonical798"), default="full998")
    p.add_argument("--eval-tta", action="store_true", help="Chấm thêm Adaptive MS-TTA cho từng mô hình & Ensemble.")
    p.add_argument("--smoke-only", action="store_true", help="Chỉ tải cache safetensors & đo VRAM/tốc độ RTX 3060.")
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--log-file", type=Path, default=Path("logs/train_live.log"))
    p.add_argument("--no-resume", action="store_true", help="Huấn luyện lại kể cả khi checkpoint đã tồn tại.")
    return p.parse_args()


def _log(msg, log_file):
    print(msg, flush=True)
    p = resolve_path(log_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _is_valid_ckpt(best_dir):
    return (best_dir / "config.json").is_file() and (best_dir / "model.safetensors").is_file()


def _run_round2_smoke(cfg_dino, cfg_conv, device, amp_dtype):
    """Cache DINOv2-Large & ConvNeXt-Large safetensors and measure exact worst-case training VRAM & speed."""
    specs = [
        ("DINOv2-Large UPerNet", cfg_dino),
        ("ConvNeXt-Large UPerNet", cfg_conv),
    ]
    for title, cfg in specs:
        src = cfg["model"]["source"]
        h, w = int(cfg["model"]["input_size"][0]), int(cfg["model"]["input_size"][1])
        bs = int(cfg["training"]["batch_size"])
        lr = float(cfg["training"]["learning_rate"])
        hm = float(cfg["training"]["decode_head_lr_mult"])
        freeze_n = int(cfg["training"].get("freeze_dinov2_blocks", 0))

        print(f"\n[SMOKE TEST · VÒNG 2] Nạp {title} ({src})...", flush=True)
        model = load_model(src, device)
        tot_m = sum(p.numel() for p in model.parameters()) / 1e6
        frozen_n = apply_backbone_freeze(model, freeze_n)
        train_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"  - Tổng tham số: {tot_m:.2f}M | Trainable: {train_m:.2f}M (frozen={frozen_n / 1e6:.2f}M)", flush=True)

        ema = ModelEMA(model, decay=0.985)
        opt = build_optimizer(model, lr=lr, head_mult=hm, weight_decay=0.01)
        loss_fn = CompositeSegmentationLoss(ohem_weight=0.40, ohem_keep_ratio=0.25, dice_weight=0.28).to(device)

        for grad_ckpt in (False, True):
            try:
                set_model_grad_checkpointing(model, enabled=grad_ckpt)
                model.train()
                opt.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                # Warmup 1 step + measure 2nd step so cuDNN autotune doesn't skew timing
                for step_i in range(2):
                    if step_i == 1 and device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    x = align_pixel_values(model, torch.randn(bs, 3, h, w, device=device))
                    y = torch.randint(0, 19, (bs, h, w), device=device)
                    if device.type == "cuda" and amp_dtype is not None:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits = model(pixel_values=x).logits
                            up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                            loss = loss_fn(up, y)
                    else:
                        logits = model(pixel_values=x).logits
                        up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                        loss = loss_fn(up, y)
                    loss.backward()
                    opt.step()
                    ema.update(model)
                    opt.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ms = (time.perf_counter() - t0) * 1000.0
                    vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    loss_val = float(loss.item())
                    finite = bool(torch.isfinite(loss))
                    del x, y, logits, up, loss
                print(
                    f"  - Size {h}x{w} (BS={bs}, grad_ckpt={str(grad_ckpt):5s}) | "
                    f"loss={loss_val:.4f} | finite={finite} | Peak VRAM={vram:.2f} GB | "
                    f"{ms:.0f} ms/batch ({ms / bs:.0f} ms/img)",
                    flush=True,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except RuntimeError as exc:
                print(f"  - Size {h}x{w} (BS={bs}, grad_ckpt={grad_ckpt}) | OOM/ERR: {exc}", flush=True)
                opt.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        del model, ema, opt, loss_fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.inference_mode()
def infer_dev_probs(ckpt_dir: Path, input_size, dev_rows, device, amp_dtype=None, out_hw=(360, 640)):
    """Compute Flip-TTA class probabilities on held-out dev split strictly for zero-leakage weight search."""
    model = load_model(str(ckpt_dir), device).eval()
    probs_list = []
    for row in dev_rows:
        img = open_image(resolve_path(row["image"]))
        x = align_pixel_values(model, image_to_tensor(img, input_size).unsqueeze(0).to(device))
        xf = torch.flip(x, dims=[3])
        if device.type == "cuda" and amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                l1 = model(pixel_values=x).logits.float()
                l2 = torch.flip(model(pixel_values=xf).logits.float(), dims=[3])
        else:
            l1 = model(pixel_values=x).logits.float()
            l2 = torch.flip(model(pixel_values=xf).logits.float(), dims=[3])
        p = 0.5 * (
            F.softmax(F.interpolate(l1, size=out_hw, mode="bilinear", align_corners=False), dim=1)
            + F.softmax(F.interpolate(l2, size=out_hw, mode="bilinear", align_corners=False), dim=1)
        )
        probs_list.append(p[0].half().cpu().numpy())
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs_list


def eval_ensemble_weights_on_dev(member_probs, dev_targets, weights):
    """Evaluate weighted probability fusion strictly on held-out dev masks."""
    metric = SegmentationMetrics()
    for i, tgt in enumerate(dev_targets):
        acc = None
        for m_idx, w in enumerate(weights):
            if w <= 0.0:
                continue
            p = member_probs[m_idx][i].astype(np.float32)
            acc = (w * p) if acc is None else (acc + w * p)
        pred_small = acc.argmax(axis=0).astype(np.uint8)
        if pred_small.shape != tgt.shape:
            pred = cv2.resize(pred_small, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            pred = pred_small
        metric.update(tgt, pred)
    return float(metric.summarize()["miou"] or 0.0)


def optimize_ensemble_weights_on_dev(member_probs, dev_targets, step=0.05, min_w=0.10):
    """Simplex grid search over member weights strictly on dev split (zero Val leakage)."""
    k = len(member_probs)
    n_ticks = int(round(1.0 / step))
    min_tick = int(round(min_w / step))

    best_w = [1.0 / k] * k
    best_score = eval_ensemble_weights_on_dev(member_probs, dev_targets, best_w)

    # Also test pure single members and equal-weight baseline
    candidates = [tuple(best_w)]
    for ticks in itertools.product(range(min_tick, n_ticks - min_tick * (k - 1) + 1), repeat=k):
        if sum(ticks) == n_ticks:
            candidates.append(tuple(round(t * step, 4) for t in ticks))

    seen = set()
    for w in candidates:
        if w in seen:
            continue
        seen.add(w)
        sc = eval_ensemble_weights_on_dev(member_probs, dev_targets, w)
        if sc > best_score + 1e-5:
            best_score = sc
            best_w = list(w)
    return best_w, best_score


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg_dino = load_config(args.dinov2_config)
    cfg_conv = load_config(args.convnext_config)
    device = select_device(cfg_dino["model"].get("device", "auto"))
    amp_dtype = resolve_amp_dtype(cfg_dino["training"].get("amp_dtype", "bfloat16"), device)

    if args.smoke_only:
        _run_round2_smoke(cfg_dino, cfg_conv, device, amp_dtype)
        return 0

    study_dir = safe_run_dir("reports/studies", args.study)
    ckpt_root = safe_run_dir("checkpoints/studies", args.study)
    study_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_file = resolve_path(args.log_file)

    r1_study_dir = safe_run_dir("reports/studies", args.round1_study)
    r1_ckpt_dir = safe_run_dir("checkpoints/studies", args.round1_study) / args.branch / "phase2_704x1280" / "best"
    if not _is_valid_ckpt(r1_ckpt_dir):
        raise FileNotFoundError(f"Không tìm thấy checkpoint Vòng 1 tại: {r1_ckpt_dir}")

    _log(
        f"\n{'#' * 78}\n"
        f"# M33 v3 · BẮT ĐẦU VÒNG 2 '{args.study}' ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
        f"# Nhánh thắng Vòng 1: {args.branch} (từ {args.round1_study}) | Val: {args.val_mode}\n"
        f"# Kiến trúc: SegFormer-B5 (84.6M) + DINOv2-Large (338.7M) + ConvNeXt-Large (234.0M) = 657.3M\n"
        f"# Live log: {log_file}\n"
        f"{'#' * 78}",
        log_file,
    )

    tags_map = load_condition_tags(cfg_dino["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg_dino, tags_map=tags_map)

    # Reuse imported student masks from Round 1 if present
    imported_dir = r1_study_dir / "imported_student_masks"
    if not (imported_dir.is_dir() and len(list(imported_dir.glob("*.png"))) >= 1000):
        imported_dir = study_dir / "imported_student_masks"
        import_student_masks(resolve_path(cfg_dino["data"]["student_masks_source"]), imported_dir, overwrite=True)
    imported = sorted(imported_dir.glob("*.png"))

    ex_src = resolve_path(cfg_dino["data"]["student_extra_images"])
    img_lookup = index_10k_images(cfg_dino["data"]["bdd10k_root"], extra_dirs=[ex_src] if ex_src.is_dir() else None)
    off_masks = index_10k_official_masks(cfg_dino["data"]["bdd10k_root"])
    student_rows, missing, empty = match_student_rows(imported, img_lookup, tags_map=tags_map)
    if missing or empty:
        raise ValueError(f"Lỗi dữ liệu đầu vào Vòng 2: thiếu ảnh={len(missing)}, mask rỗng={len(empty)}.")

    splits = build_4branch_splits(cfg_dino, locked, student_rows, off_masks, val_mode=args.val_mode)
    tr_rows = splits[args.branch]["train"]
    dv_rows = splits[args.branch]["dev"]
    eval_rows = splits["eval_rows"]
    canon_ids = splits["canonical_eval_ids"]
    eval_fp = splits["eval_fingerprint"]
    _log(
        f"[SPLITS · 0% LEAKAGE VERIFIED · NHÁNH '{args.branch}']\n"
        f"  - Train={len(tr_rows)} | Dev={len(dv_rows)} | Eval={len(eval_rows)} (SHA-256: {eval_fp[:16]}...)",
        log_file,
    )

    branch_results = {}
    histories = {}
    member_specs = []

    # Load Baseline + Round 1 SegFormer-B5 results
    base_res = read_json(r1_study_dir / "baseline.json")
    branch_results["Baseline (SegFormer-B5 0-shot)"] = base_res

    r1_single_p = r1_study_dir / f"{args.branch}_eval.json"
    r1_tta_p = r1_study_dir / f"{args.branch}_eval_adaptive_tta.json"
    r1_label = f"SegFormer-B5 HD ({args.branch})"
    if r1_single_p.is_file():
        branch_results[r1_label] = read_json(r1_single_p)
    if args.eval_tta and r1_tta_p.is_file():
        branch_results[f"{r1_label} + Adaptive MS-TTA"] = read_json(r1_tta_p)

    r1_hist_p = r1_ckpt_dir.parent / "history.json"
    if r1_hist_p.is_file():
        histories["SegFormer-B5 P2 HD"] = read_json(r1_hist_p)
    member_specs.append({
        "key": "segformer_b5",
        "arch": "SegFormer-B5 Native-HD (84.6M)",
        "path": r1_ckpt_dir,
        "input_size": [704, 1280],
    })

    eval_meta = {
        "val_mode": args.val_mode,
        "eval_count": len(eval_rows),
        "eval_fingerprint": eval_fp,
        "arch_label": "Tri-Arch Native-HD Ensemble (657.3M: SegFormer-B5 + DINOv2-L + ConvNeXt-L)",
        "model_source": f"round2/{args.study}/{args.branch}",
    }

    # Train & Evaluate Member 2 (DINOv2-Large UPerNet) and Member 3 (ConvNeXt-Large UPerNet)
    r2_targets = [
        ("dinov2_large", "DINOv2-Large UPerNet (338.7M)", cfg_dino),
        ("convnext_large", "ConvNeXt-Large UPerNet (234.0M)", cfg_conv),
    ]
    for m_key, m_disp, m_cfg in r2_targets:
        m_dir = ckpt_root / m_key
        m_best = m_dir / "best"
        m_sz = tuple(m_cfg["model"]["input_size"])
        if not args.no_resume and _is_valid_ckpt(m_best) and (m_dir / "training.json").is_file():
            _log(f"[{m_disp}] Bỏ qua huấn luyện (đã có checkpoint hoàn chỉnh: {m_best})", log_file)
        else:
            m_best, _ = train_model_phase(
                m_cfg, tr_rows, dv_rows, eval_rows, m_dir,
                label_desc=f"{m_disp} · {args.branch} ({m_sz[0]}×{m_sz[1]})",
                log_file=log_file,
            )
        if (m_dir / "history.json").is_file():
            histories[m_disp] = read_json(m_dir / "history.json")

        member_specs.append({
            "key": m_key,
            "arch": m_disp,
            "path": m_best,
            "input_size": list(m_sz),
        })

        # Single-Pass Eval
        ev_json = study_dir / f"{m_key}_eval.json"
        if not args.no_resume and ev_json.is_file():
            res_s = read_json(ev_json)
            _log(f"[{m_disp}] Đã nạp kết quả Eval sẵn có: mIoU={fmt_pct(res_s['all']['miou'])}", log_file)
        else:
            model = load_model(m_best, device).eval()
            res_s = evaluate_model_full(
                model, eval_rows, m_sz, device, tags_map,
                canonical_eval_ids=canon_ids, tta_mode="single", compute_boundary=True,
                amp_dtype=amp_dtype, progress_desc=f"Eval {m_disp}", log_file=log_file,
            )
            write_json(ev_json, res_s)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        branch_results[m_disp] = res_s
        a = res_s["all"]
        _log(
            f">>> KẾT QUẢ [{m_disp}] | 998 Val mIoU={fmt_pct(a['miou'])} ({fmt_delta(base_res['all']['miou'], a['miou'])}) | "
            f"18cls={fmt_pct(a.get('miou_18_no_train'))} | FW-IoU={fmt_pct(a.get('fw_iou'))} | "
            f"PixAcc={fmt_pct(a.get('pixel_accuracy'))} | BF1={fmt_pct((res_s.get('boundary') or {}).get('mean_bf1'))}",
            log_file,
        )

        # Adaptive MS-TTA Eval
        if args.eval_tta:
            tta_lbl = f"{m_disp} + Adaptive MS-TTA"
            tta_json = study_dir / f"{m_key}_eval_adaptive_tta.json"
            if not args.no_resume and tta_json.is_file():
                res_t = read_json(tta_json)
            else:
                model = load_model(m_best, device).eval()
                res_t = evaluate_model_full(
                    model, eval_rows, m_sz, device, tags_map,
                    canonical_eval_ids=canon_ids, tta_mode="adaptive_ms", compute_boundary=True,
                    amp_dtype=amp_dtype, progress_desc=f"Adaptive MS-TTA {m_disp}", log_file=log_file,
                )
                write_json(tta_json, res_t)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            branch_results[tta_lbl] = res_t
            ta = res_t["all"]
            _log(
                f">>> KẾT QUẢ [{tta_lbl}] | 998 Val mIoU={fmt_pct(ta['miou'])} ({fmt_delta(base_res['all']['miou'], ta['miou'])}) | "
                f"18cls={fmt_pct(ta.get('miou_18_no_train'))} | FW-IoU={fmt_pct(ta.get('fw_iou'))} | PixAcc={fmt_pct(ta.get('pixel_accuracy'))}",
                log_file,
            )

        export_4branch_report(args.study, study_dir, eval_meta, branch_results, histories, examples=[])

    # Build Dev-Optimized Tri-Architecture Native-HD Ensemble (657.3M)
    _log("\n[ENSEMBLE 657.3M] Đang tối ưu trọng số hợp nhất 3 họ kiến trúc tuyệt đối trên tập dev (0% chạm Val)...", log_file)
    dev_targets = [read_mask(resolve_path(r["mask"])) for r in dv_rows]
    member_probs = [
        infer_dev_probs(m["path"], m["input_size"], dv_rows, device, amp_dtype=amp_dtype)
        for m in member_specs
    ]
    best_w, best_dev_miou = optimize_ensemble_weights_on_dev(member_probs, dev_targets, step=0.05, min_w=0.10)
    del member_probs

    ens_best = ckpt_root / "ensemble_658m" / "best"
    ens_best.mkdir(parents=True, exist_ok=True)
    ens_spec = {
        "kind": "ensemble",
        "base_input_size": [704, 1280],
        "dev_optimized_miou": round(best_dev_miou, 6),
        "members": [
            {
                "key": m["key"],
                "arch": m["arch"],
                "path": m["path"].relative_to(PROJECT).as_posix(),
                "input_size": m["input_size"],
                "weight": round(w, 4),
            }
            for m, w in zip(member_specs, best_w)
        ],
    }
    write_json(ens_best / "ensemble.json", ens_spec)
    write_json(ens_best / "config.json", {"model_type": "ensemble_segmenter", "num_labels": 19})
    _log(
        f"[ENSEMBLE 657.3M] Trọng số tối ưu trên {len(dv_rows)} ảnh dev (mIoU dev={fmt_pct(best_dev_miou)}): "
        + ", ".join(f"{m['key']}={w:.2f}" for m, w in zip(member_specs, best_w)),
        log_file,
    )

    # Evaluate 657.3M Tri-Arch Ensemble (Single + Adaptive MS-TTA)
    ens_lbl = "Tri-Arch 658M Ensemble"
    ens_single_json = study_dir / "ensemble_658m_eval.json"
    ens_model = load_model(ens_best, device).eval()
    if not args.no_resume and ens_single_json.is_file():
        res_ens = read_json(ens_single_json)
    else:
        res_ens = evaluate_model_full(
            ens_model, eval_rows, (704, 1280), device, tags_map,
            canonical_eval_ids=canon_ids, tta_mode="single", compute_boundary=True,
            amp_dtype=amp_dtype, progress_desc="Eval Tri-Arch 658M Ensemble", log_file=log_file,
        )
        write_json(ens_single_json, res_ens)
    branch_results[ens_lbl] = res_ens
    ea = res_ens["all"]
    _log(
        f">>> KẾT QUẢ [{ens_lbl}] | 998 Val mIoU={fmt_pct(ea['miou'])} ({fmt_delta(base_res['all']['miou'], ea['miou'])}) | "
        f"18cls={fmt_pct(ea.get('miou_18_no_train'))} | FW-IoU={fmt_pct(ea.get('fw_iou'))} | "
        f"PixAcc={fmt_pct(ea.get('pixel_accuracy'))} | BF1={fmt_pct((res_ens.get('boundary') or {}).get('mean_bf1'))}",
        log_file,
    )

    if args.eval_tta:
        ens_tta_lbl = f"{ens_lbl} + Adaptive MS-TTA"
        ens_tta_json = study_dir / "ensemble_658m_eval_adaptive_tta.json"
        if not args.no_resume and ens_tta_json.is_file():
            res_ens_tta = read_json(ens_tta_json)
        else:
            res_ens_tta = evaluate_model_full(
                ens_model, eval_rows, (704, 1280), device, tags_map,
                canonical_eval_ids=canon_ids, tta_mode="adaptive_ms", compute_boundary=True,
                amp_dtype=amp_dtype, progress_desc="Adaptive MS-TTA Tri-Arch 658M Ensemble", log_file=log_file,
            )
            write_json(ens_tta_json, res_ens_tta)
        branch_results[ens_tta_lbl] = res_ens_tta
        eta = res_ens_tta["all"]
        _log(
            f">>> KẾT QUẢ [{ens_tta_lbl}] | 998 Val mIoU={fmt_pct(eta['miou'])} ({fmt_delta(base_res['all']['miou'], eta['miou'])}) | "
            f"18cls={fmt_pct(eta.get('miou_18_no_train'))} | FW-IoU={fmt_pct(eta.get('fw_iou'))} | "
            f"PixAcc={fmt_pct(eta.get('pixel_accuracy'))} | BF1={fmt_pct((res_ens_tta.get('boundary') or {}).get('mean_bf1'))}",
            log_file,
        )

    # Export side-by-side visual examples (Baseline vs SegFormer-B5 vs DINOv2-L vs ConvNeXt-L vs Tri-Arch 658M)
    _log("\n[REPORT VÒNG 2] Đang xuất bộ ảnh đối chiếu đa kiến trúc...", log_file)
    vis_models = {
        "Baseline": load_model("nvidia/segformer-b5-finetuned-cityscapes-1024-1024", device).eval(),
        "SegFormer-B5": load_model(member_specs[0]["path"], device).eval(),
        "Tri-Arch 658M": ens_model,
    }
    examples = export_visual_examples(
        study_dir, eval_rows, tags_map, (704, 1280), device,
        vis_models, amp_dtype=amp_dtype, count=args.examples,
    )
    for m in vis_models.values():
        del m
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    md_path = export_4branch_report(args.study, study_dir, eval_meta, branch_results, histories, examples)
    write_json(study_dir / "summary.json", {
        "study": args.study,
        "round1_study": args.round1_study,
        "winning_branch": args.branch,
        "eval_meta": eval_meta,
        "ensemble": ens_spec,
        "scores": {
            k: {
                "miou_19": r["all"]["miou"],
                "miou_18": r["all"].get("miou_18_no_train"),
                "fw_iou": r["all"].get("fw_iou"),
                "pixel_accuracy": r["all"].get("pixel_accuracy"),
                "boundary_f1": (r.get("boundary") or {}).get("mean_bf1"),
                "canonical_798_miou": ((r.get("canonical_798_subset") or {}).get("all") or {}).get("miou"),
            }
            for k, r in branch_results.items() if r is not None
        },
        "report_md": md_path.as_posix(),
    })
    _log(f"\n[HOÀN TẤT VÒNG 2 · 100%] Báo cáo tổng hợp 658M Tri-Arch Ensemble tại: {md_path}", log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
