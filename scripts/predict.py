"""Giai đoạn 8 · CLI Suy luận Ảnh / Thư mục ảnh / Video (có Temporal EMA & Đối chiếu Baseline)."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("torch", "transformers", "safetensors", "PIL", "cv2"))

import numpy as np

from m33.core.config import write_json
from m33.core.ego_filter import apply_ego_hood_filter
from m33.data.dataset import IMAGE_EXTENSIONS, open_image
from m33.inference.engine import (
    InferenceEngine,
    compose_comparison_panel,
    discover_models,
    mask_class_coverage,
    render_color_mask,
    render_overlay,
)
from m33.inference.video import process_video_file

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args():
    avail = [s.key for s in discover_models(include_unavailable=True)]
    p = argparse.ArgumentParser(description="Suy luận M33 v3 trên ảnh đơn, thư mục ảnh hoặc video MP4.")
    p.add_argument("--input", type=Path, required=True, help="Đường dẫn ảnh, thư mục ảnh hoặc tệp video.")
    p.add_argument("--output", type=Path, default=Path("outputs/predict"), help="Thư mục hoặc tệp đầu ra.")
    p.add_argument("--model", choices=avail, default="tri_arch_658m", help="Mô hình sử dụng (mặc định: tri_arch_658m).")
    p.add_argument("--tta", choices=("single", "flip", "ms", "adaptive_ms"), default="single")
    p.add_argument("--compare-baseline", action="store_true", help="Ghép thêm cột Baseline SegFormer-B5 để so sánh trực quan.")
    p.add_argument("--opacity", type=float, default=0.50)
    p.add_argument("--ego-hood", choices=("off", "auto", "manual"), default="auto", help="Lọc ẩn vùng mũi xe/táp-lô (off | auto | manual).")
    p.add_argument("--ego-bottom-pct", type=float, default=14.0, help="Tỉ lệ %% cắt đáy khi dùng --ego-hood manual (mặc định: 14.0).")
    p.add_argument("--temporal-ema", type=float, default=0.35, help="Hệ số Temporal EMA alpha cho video (0 = tắt).")
    p.add_argument("--layout", choices=("overlay", "side_by_side", "mask_only"), default="overlay")
    p.add_argument("--max-frames", type=int, default=None, help="Giới hạn số khung hình khi xử lý video.")
    p.add_argument("--size", type=int, nargs=2, default=None, metavar=("H", "W"), help="Ép kích thước suy luận (VD: 512 896).")
    p.add_argument("--save-mask", action="store_true", help="Lưu thêm mask trainId (0..18) dạng PNG 1 kênh.")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    inp = Path(args.input).resolve()
    if not inp.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn đầu vào: {inp}")

    engine = InferenceEngine(device=args.device)
    sz_ov = tuple(args.size) if args.size else None

    if inp.is_file() and inp.suffix.lower() in VIDEO_EXTENSIONS:
        out_vid = Path(args.output)
        if out_vid.suffix.lower() != ".mp4":
            out_vid.mkdir(parents=True, exist_ok=True)
            out_vid = out_vid / f"{inp.stem}_{args.model}.mp4"
        print(f"[M33 v3 · VIDEO] {inp.name} -> {out_vid} ({args.model}, EMA α={args.temporal_ema}, Hood={args.ego_hood})", flush=True)
        res = process_video_file(
            engine,
            inp,
            out_vid,
            args.model,
            tta_mode=args.tta,
            temporal_alpha=args.temporal_ema,
            layout=args.layout,
            opacity=args.opacity,
            ego_hood_mode=args.ego_hood,
            ego_bottom_pct=args.ego_bottom_pct,
            max_frames=args.max_frames,
            input_size_override=sz_ov,
        )
        print(f"  Hoàn tất ({res['codec']}): {res['frames_processed']} khung | {res['avg_fps']} FPS | {res['output_video']}", flush=True)
        return 0

    images = [inp] if inp.is_file() else sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ tại: {inp}")

    out_dir = Path(args.output)
    if out_dir.suffix.lower() in IMAGE_EXTENSIONS:
        out_dir = out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for idx, img_p in enumerate(images, start=1):
        img = open_image(img_p)
        rgb_np = np.asarray(img, dtype=np.uint8)
        res = engine.predict_image(img, args.model, tta_mode=args.tta, input_size_override=sz_ov)
        disp_mask, hidden_pct = apply_ego_hood_filter(
            res.mask, rgb_np, mode=args.ego_hood, manual_bottom_pct=args.ego_bottom_pct
        )
        panels = [("Anh goc", img)]
        if args.compare_baseline and args.model != "baseline_segformer_b5":
            base_res = engine.predict_image(img, "baseline_segformer_b5", tta_mode="single", input_size_override=sz_ov)
            base_disp, _ = apply_ego_hood_filter(
                base_res.mask, rgb_np, mode=args.ego_hood, manual_bottom_pct=args.ego_bottom_pct
            )
            panels.append(("Baseline 0-shot", render_overlay(img, base_disp, args.opacity)))
        panels.append((f"{args.model} ({args.tta})", render_overlay(img, disp_mask, args.opacity)))
        panels.append(("Mask 19 lop", render_color_mask(disp_mask)))

        cov = mask_class_coverage(disp_mask) if hidden_pct > 0 else res.coverage
        top3 = ", ".join(f"{r['name']} {r['pct']:.1f}%" for r in cov[:3])
        hood_note = f" | Hood -{hidden_pct:.1f}%" if hidden_pct > 0 else (f" | Hood:{args.ego_hood} (0%)" if args.ego_hood != "off" else "")
        footer = f"{img_p.name} | {res.latency_ms:.0f} ms ({res.fps:.1f} FPS){hood_note} | Top: {top3}"
        out_png = out_dir / f"{img_p.stem}_{args.model}.png"
        compose_comparison_panel(panels, footer_text=footer, tile_width=460).save(out_png)

        if args.save_mask:
            from PIL import Image
            Image.fromarray(disp_mask, mode="L").save(out_dir / f"{img_p.stem}_{args.model}_trainId.png")

        records.append({
            "image": str(img_p),
            "output_panel": str(out_png),
            "model": args.model,
            "tta": args.tta,
            "ego_hood_mode": args.ego_hood,
            "ego_hood_hidden_pct": hidden_pct,
            "latency_ms": res.latency_ms,
            "fps": res.fps,
            "vram_gb": res.vram_gb,
            "top_classes": cov[:5],
        })
        print(f"  [{idx}/{len(images)}] {img_p.name} -> {out_png.name} ({res.latency_ms:.0f} ms{hood_note} · {top3})", flush=True)

    write_json(out_dir / "predict_summary.json", {"count": len(records), "records": records})
    print(f"[XONG] Đã xuất {len(records)} ảnh kết quả tại: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
