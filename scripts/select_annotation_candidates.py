"""Giai đoạn 2 · Lọc danh sách ứng viên ảnh 10k/train ưu tiên gán nhãn mới (0% trùng clip với 10k/val)."""

import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("numpy", "PIL"))

from m33.core.config import DEFAULT_CONFIG_PATH, load_config, read_json, resolve_path, write_json
from m33.data.eda import run_full_eda, select_annotation_candidates
from m33.data.tags import load_condition_tags


def parse_args():
    p = argparse.ArgumentParser(description="Chọn tập ứng viên 10k/train ưu tiên gán nhãn mới (0% rò rỉ clip Val).")
    p.add_argument("--count", type=int, default=200, help="Số lượng ảnh ứng viên cần chọn (mặc định: 200).")
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--out-dir", type=Path, help="Thư mục lưu CSV/JSON (mặc định: reports/eda).")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    eda_dir = resolve_path(args.out_dir or cfg.get("eda", {}).get("reports_dir", "reports/eda"))
    index_path = eda_dir / "train_image_index.json"
    if not index_path.is_file():
        tags_map = load_condition_tags(cfg["data"]["tags_csv"])
        run_full_eda(cfg, tags_map, out_dir=eda_dir)

    idx_payload = read_json(index_path)
    result = select_annotation_candidates(idx_payload, count=args.count, seed=args.seed)

    json_out = eda_dir / f"annotation_candidates_{args.count}.json"
    csv_out = eda_dir / f"annotation_candidates_{args.count}.csv"
    write_json(json_out, result)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "clip_id", "selection_reason", "mean_luma", "mean_sat", "ignore_pct"])
        w.writeheader()
        w.writerows(result["candidates"])

    print(f"=== GỢI Ý {result['selected_count']} ẢNH ƯU TIÊN GÁN NHÃN MỚI (10K/TRAIN) ===", flush=True)
    print(f"  - Clip video duy nhất : {result['unique_clips']} | Trùng clip với Val: {result['val_clip_overlap']}", flush=True)
    print(f"  - Phân bổ mục tiêu    : {result['reason_breakdown']}", flush=True)
    print(
        f"  - Số lớp có mặt >=100px: {sum(1 for v in result['class_image_coverage_ge100px'].values() if v > 0)}/19 "
        f"(train={result['class_image_coverage_ge100px']['train']}, rider={result['class_image_coverage_ge100px']['rider']}, "
        f"motorcycle={result['class_image_coverage_ge100px']['motorcycle']}, bicycle={result['class_image_coverage_ge100px']['bicycle']})",
        flush=True,
    )
    print(f"  - Danh sách CSV       : {csv_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
