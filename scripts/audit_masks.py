"""Giai đoạn 1–2 · Kiểm toán QC & đối chiếu đầy đủ Mask học viên vs Mask chính thức BDD100K (6 biểu đồ + ảnh 4 cột)."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("numpy", "PIL", "matplotlib"))

from m33.core.config import DEFAULT_CONFIG_PATH, load_config, read_json, resolve_path
from m33.data.dataset import extract_clip_id, index_10k_images, index_10k_official_masks
from m33.data.importer import import_student_masks, match_student_rows
from m33.data.splits import build_or_load_locked_val_split
from m33.data.student_comparison import analyze_student_vs_bdd100k
from m33.data.tags import load_condition_tags


def parse_args():
    p = argparse.ArgumentParser(description="Kiểm toán & đối chiếu chuyên sâu mask học viên vs BDD100K chính thức.")
    p.add_argument("--student-masks", type=Path, help="CVAT .zip, thư mục CVAT hoặc thư mục PNG (mặc định lấy từ config).")
    p.add_argument("--student-images", type=Path, help="Thư mục ảnh gốc bổ sung (mặc định lấy từ config).")
    p.add_argument("--student-polygons", type=Path, help="Tệp JSON đa giác tùy chọn.")
    p.add_argument("--out-dir", type=Path, default=Path("reports/mask_audit"), help="Thư mục xuất kết quả QC & biểu đồ.")
    p.add_argument("--worst-previews", type=int, default=6)
    p.add_argument("--best-previews", type=int, default=2)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)
    val_ids = {r["id"] for r in locked["all_rows"]}
    val_shas = {r["image_sha256"] for r in locked["all_rows"]}
    val_clips = {extract_clip_id(r["id"]) for r in locked["all_rows"]}

    eda_sum_path = resolve_path(cfg.get("eda", {}).get("reports_dir", "reports/eda")) / "eda_summary.json"
    eda_summary = read_json(eda_sum_path) if eda_sum_path.is_file() else None

    st_src = args.student_masks or cfg["data"].get("student_masks_source")
    ex_src = args.student_images or cfg["data"].get("student_extra_images")
    if not st_src:
        raise ValueError("Cần truyền --student-masks hoặc cấu hình data.student_masks_source trong configs/base.json.")
    st_path = resolve_path(st_src)
    ex_path = resolve_path(ex_src) if ex_src else None

    imported = import_student_masks(st_path, out_dir / "imported_masks", overwrite=True)
    img_lookup = index_10k_images(
        cfg["data"]["bdd10k_root"], extra_dirs=[ex_path] if (ex_path and ex_path.is_dir()) else None
    )
    off_masks = index_10k_official_masks(cfg["data"]["bdd10k_root"])
    rows, missing, empty = match_student_rows(imported, img_lookup, tags_map=tags_map)

    tol = int(cfg.get("eda", {}).get("boundary_tolerance_px", 4))
    payload, md_path = analyze_student_vs_bdd100k(
        rows,
        off_masks,
        dataset_label=st_path.stem,
        eda_summary=eda_summary,
        val_ids=val_ids,
        val_shas=val_shas,
        val_clip_ids=val_clips,
        polygons_json=args.student_polygons,
        boundary_tolerance_px=tol,
        out_dir=out_dir,
        worst_previews=args.worst_previews,
        best_previews=args.best_previews,
    )
    ov = payload["overall_scores"]
    lk = payload["val_leakage_check"]
    print("=== KẾT QUẢ KIỂM TOÁN & ĐỐI CHIẾU MASK HỌC VIÊN ===", flush=True)
    print(f"  - Tổng ảnh hợp lệ     : {payload['student_image_count']:,} (khớp GT={payload['matched_official_count']:,}, thiếu/rỗng={len(missing)}/{len(empty)})", flush=True)
    print(f"  - Rò rỉ Val (3 lớp)   : {len(lk['exact_val_id_overlap'])} ID · {len(lk['exact_val_sha256_overlap'])} SHA-256 · {len(lk['val_clip_id_overlap'])} clip", flush=True)
    print(f"  - Độ phủ pixel        : Toàn bộ HV {ov['all_student_coverage_pct']:.2f}% | Khớp GT: HV {ov['matched_student_coverage_pct']:.2f}% vs GT {ov['matched_official_coverage_pct']:.2f}%", flush=True)
    print(f"  - Lớp xuất hiện       : {ov['annotated_classes_count']}/19 | Thiếu: {ov['missing_classes']}", flush=True)
    print(f"  - mIoU toàn ảnh (19)  : {100 * (ov['miou_all_pixels_19'] or 0):.2f}% | mIoU vùng vẽ: {100 * (ov['miou_labeled_only_19'] or 0):.2f}%", flush=True)
    print(f"  - Boundary F1 (@{tol}px): Mean {100 * (ov['mean_boundary_f1'] or 0):.2f}% | Micro {100 * (ov['micro_boundary_f1'] or 0):.2f}%", flush=True)
    print(f"  - Báo cáo & Biểu đồ   : {md_path} ({len(payload['charts'])} biểu đồ + {len(payload['previews'])} ảnh 4 cột)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
