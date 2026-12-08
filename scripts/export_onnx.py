"""Giai đoạn 8 · Xuất mô hình SegFormer-B5 HD sang ONNX (opset 17) & kiểm chứng trên onnxruntime."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("torch", "transformers", "safetensors"))

from m33.core.config import write_json
from m33.inference.onnx_export import export_model_to_onnx


def parse_args():
    p = argparse.ArgumentParser(description="Xuất checkpoint M33 v3 sang định dạng ONNX và kiểm chứng onnxruntime.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/studies/segformer-b5-v3/pilot_1245/phase2_704x1280/best"),
        help="Thư mục checkpoint safetensors nguồn.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("exports/segformer_b5_pilot1245_512x896.onnx"),
        help="Đường dẫn tệp .onnx đầu ra.",
    )
    p.add_argument("--size", type=int, nargs=2, default=[512, 896], metavar=("H", "W"))
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--skip-verify", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)
    print(f"[M33 v3 · ONNX EXPORT] Nguồn: {args.checkpoint} -> {args.output} ({args.size[0]}×{args.size[1]}, opset {args.opset})", flush=True)
    info = export_model_to_onnx(
        args.checkpoint,
        args.output,
        input_size=tuple(args.size),
        opset=args.opset,
        verify_ort=(not args.skip_verify),
    )
    meta_p = Path(info["onnx_path"]).with_suffix(".json")
    write_json(meta_p, info)
    print("\n=== KẾT QUẢ XUẤT & KIỂM CHỨNG ONNX ===", flush=True)
    for k, v in info.items():
        print(f"  - {k}: {v}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
