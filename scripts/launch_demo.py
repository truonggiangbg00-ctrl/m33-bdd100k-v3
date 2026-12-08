"""Giai đoạn 8 · Khởi chạy ứng dụng Desktop M33 v3 SegVision Studio."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("customtkinter", "torch", "transformers", "safetensors", "cv2", "PIL"))


def parse_args():
    p = argparse.ArgumentParser(description="Khởi chạy giao diện M33 v3 SegVision Studio.")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--smoke-test", action="store_true", help="Khởi tạo không chặn toàn bộ 4 trang để kiểm thử tự động rồi thoát.")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)
    from m33.ui.app import main as ui_main

    return ui_main(smoke_test=args.smoke_test, device=args.device)


if __name__ == "__main__":
    raise SystemExit(main())
