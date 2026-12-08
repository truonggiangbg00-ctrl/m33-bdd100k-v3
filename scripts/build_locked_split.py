"""Giai đoạn 2 · Tạo và kiểm chứng tập Val khóa (Canonical 798 Eval + Clip-Safe Split) chống rò rỉ 3 lớp."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("numpy", "PIL"))

from m33.core.config import DEFAULT_CONFIG_PATH, load_config
from m33.data.splits import (
    CANONICAL_EVAL_FINGERPRINT,
    build_or_load_clip_safe_val_split,
    build_or_load_locked_val_split,
    verify_zero_leakage,
)
from m33.data.tags import load_condition_tags


def parse_args():
    p = argparse.ArgumentParser(description="Khóa tập Val split và xác minh Zero-Leakage 3 lớp.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--rebuild", action="store_true", help="Tạo lại file split từ đầu.")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    tags_map = load_condition_tags(cfg["data"]["tags_csv"])

    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map, force_rebuild=args.rebuild)
    verify_zero_leakage([], locked["dev_rows"], locked["eval_rows"], check_clips=True, check_dev_eval_clips=False)

    clip_safe = build_or_load_clip_safe_val_split(cfg, tags_map=tags_map, force_rebuild=args.rebuild)
    verify_zero_leakage([], clip_safe["dev_rows"], clip_safe["eval_rows"], check_clips=True, check_dev_eval_clips=True)

    print("=== KẾT QUẢ KHÓA TẬP VAL (GIAI ĐOẠN 2) ===", flush=True)
    print(
        f"1. Canonical Locked Split ({cfg['data']['locked_val_split']}):\n"
        f"   - Tổng hợp lệ : {locked['total_valid']} (dev={locked['dev_count']}, eval={locked['eval_count']})\n"
        f"   - Eval SHA-256: {locked['eval_fingerprint']}\n"
        f"   - Khớp chuẩn v1/v2 ({CANONICAL_EVAL_FINGERPRINT[:12]}...): {locked['matches_canonical_v1_v2_eval']}\n"
        f"   - Clip chung dev ∩ eval: {locked['clip_stats']['shared_clips_dev_eval']} clip "
        f"(dev={locked['clip_stats']['dev_unique_clips']}, eval={locked['clip_stats']['eval_unique_clips']})",
        flush=True,
    )
    print(
        f"2. Clip-Safe Split ({cfg['data']['clip_safe_val_split']}):\n"
        f"   - Tổng hợp lệ : {clip_safe['total_valid']} (dev={clip_safe['dev_count']}, eval={clip_safe['eval_count']})\n"
        f"   - Eval SHA-256: {clip_safe['eval_fingerprint']}\n"
        f"   - Clip chung dev ∩ eval: {clip_safe['clip_stats']['shared_clips_dev_eval']} clip (0% rò rỉ clip!)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
