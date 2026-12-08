"""Giai đoạn 3 · Nạp cache SegFormer-B5 (safetensors) & Chấm Zero-Shot Baseline trên 998 Val + 798 Canonical."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("torch", "transformers", "safetensors", "PIL"))

from m33.core.config import load_config, read_json, resolve_path, write_json
from m33.data.dataset import split_fingerprint
from m33.data.splits import build_or_load_locked_val_split
from m33.data.tags import load_condition_tags
from m33.evaluation.reporting import fmt_pct
from m33.models.loader import load_model, resolve_amp_dtype, select_device
from m33.training.trainer import evaluate_model_full


def parse_args():
    p = argparse.ArgumentParser(description="Chấm Zero-Shot Baseline SegFormer-B5 trên Full 998 Val + Canonical 798.")
    p.add_argument("--config", type=Path, default=Path("configs/segformer_b5_phase2_704x1280.json"))
    p.add_argument("--tta", choices=("single", "flip", "ms", "adaptive_ms"), default="single")
    p.add_argument("--smoke-only", action="store_true", help="Chỉ kiểm tra nạp model & 1 batch forward/backward CUDA bf16.")
    p.add_argument("--force", action="store_true", help="Chạy lại dù đã có cache.")
    p.add_argument("--log-file", type=Path, default=Path("logs/train_live.log"))
    return p.parse_args()


def _run_cuda_smoke(model, device, amp_dtype):
    import time
    import torch
    import torch.nn.functional as F

    from m33.models.loader import set_segformer_grad_checkpointing
    from m33.training.ema import ModelEMA
    from m33.training.losses import CompositeSegmentationLoss
    from m33.training.trainer import build_optimizer

    print("[SMOKE TEST] Kiểm tra worst-case training VRAM & tốc độ (AdamW + EMA + OHEM+Dice + CUDA bf16)...", flush=True)
    ema = ModelEMA(model, decay=0.98)
    opt = build_optimizer(model, lr=4e-5, head_mult=3.5, weight_decay=0.01)
    loss_fn = CompositeSegmentationLoss(ohem_weight=0.40, ohem_keep_ratio=0.25, dice_weight=0.30).to(device)
    cases = [
        ((512, 896), 4, True),
        ((512, 896), 2, False),
        ((704, 1280), 2, True),
        ((704, 1280), 1, False),
    ]
    for (h, w), bs, grad_ckpt in cases:
        try:
            set_segformer_grad_checkpointing(model, enabled=grad_ckpt)
            model.train()
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            x = torch.randn(bs, 3, h, w, device=device)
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
            print(
                f"  - Size {h}x{w} (BS={bs}, grad_ckpt={str(grad_ckpt):5s}) | "
                f"loss={loss.item():.4f} | finite={bool(torch.isfinite(loss))} | "
                f"Peak VRAM={vram:.2f} GB | {ms:.0f} ms/batch ({ms / bs:.0f} ms/img)",
                flush=True,
            )
            del x, y, logits, up, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            print(f"  - Size {h}x{w} (BS={bs}, grad_ckpt={grad_ckpt}) | OOM/ERR: {exc}", flush=True)
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    set_segformer_grad_checkpointing(model, enabled=False)
    del ema, opt, loss_fn
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    device = select_device(cfg["model"].get("device", "auto"))
    amp_dtype = resolve_amp_dtype(cfg["training"].get("amp_dtype", "bfloat16"), device)
    input_size = tuple(cfg["model"]["input_size"])
    src = cfg["model"]["source"]
    rev = cfg["model"].get("revision")

    print(f"[M33 v3 · BASELINE] Nạp mô hình {src} trên {device} ({amp_dtype})...", flush=True)
    model = load_model(src, device, revision=rev)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  - Đã nạp thành công ({n_params_m:.2f}M tham số, safetensors-safe).", flush=True)

    if args.smoke_only:
        _run_cuda_smoke(model, device, amp_dtype)
        return 0

    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)
    eval_rows = locked["all_rows"]
    canon_ids = {r["id"] for r in locked["eval_rows"]}
    eval_fp = split_fingerprint(eval_rows)

    slug = src.split("/")[-1].replace("-", "_")
    out_file = resolve_path(f"reports/baseline/baseline_{slug}_{input_size[0]}x{input_size[1]}_{args.tta}.json")
    if out_file.is_file() and not args.force:
        cached = read_json(out_file)
        if cached.get("eval_fingerprint") == eval_fp:
            a = cached["results"]["all"]
            print(
                f"Đã nạp Baseline cache ({out_file.name}): 998 Val mIoU={fmt_pct(a['miou'])} | "
                f"18cls={fmt_pct(a.get('miou_18_no_train'))} | FW-IoU={fmt_pct(a.get('fw_iou'))}",
                flush=True,
            )
            return 0

    res = evaluate_model_full(
        model,
        eval_rows,
        input_size,
        device,
        tags_map,
        canonical_eval_ids=canon_ids,
        tta_mode=args.tta,
        compute_boundary=True,
        amp_dtype=amp_dtype,
        progress_desc=f"Baseline {input_size[0]}x{input_size[1]} ({args.tta})",
        log_file=args.log_file,
    )
    payload = {
        "kind": "baseline",
        "model": cfg["model"],
        "params_millions": round(n_params_m, 2),
        "val_mode": "full998",
        "eval_count": len(eval_rows),
        "eval_fingerprint": eval_fp,
        "results": res,
    }
    write_json(out_file, payload)

    a = res["all"]
    bf = (res.get("boundary") or {}).get("mean_bf1")
    c798 = ((res.get("canonical_798_subset") or {}).get("all") or {}).get("miou")
    eff = res["efficiency"]
    print("\n=== KẾT QUẢ ZERO-SHOT BASELINE (SEGFORMER-B5) ===", flush=True)
    print(f"  - Full 998 Val mIoU (19 cls) : {fmt_pct(a['miou'])}", flush=True)
    print(f"  - Full 998 Val mIoU (18 cls) : {fmt_pct(a.get('miou_18_no_train'))}", flush=True)
    print(f"  - FW-IoU / Pixel Accuracy    : {fmt_pct(a.get('fw_iou'))} / {fmt_pct(a.get('pixel_accuracy'))}", flush=True)
    print(f"  - Boundary F1 (@4 px)        : {fmt_pct(bf)}", flush=True)
    print(f"  - Canonical 798 Subset mIoU  : {fmt_pct(c798)}", flush=True)
    print(f"  - Tốc độ / Peak VRAM         : {eff['ms_per_image']} ms/ảnh ({eff['fps']} FPS) | {eff['peak_vram_gb']} GB", flush=True)
    print(f"  - Đã lưu tại                 : {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
