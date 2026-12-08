"""Giai đoạn 1 · Chạy EDA toàn bộ BDD100K 10K (train/val/test) + Đối chiếu chuyên sâu Mask học viên (v6_1250) vs BDD100K."""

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
from m33.data.eda import run_full_eda
from m33.data.importer import import_student_masks, match_student_rows
from m33.data.splits import build_or_load_locked_val_split
from m33.data.student_comparison import analyze_student_vs_bdd100k
from m33.data.tags import load_condition_tags


def parse_args():
    p = argparse.ArgumentParser(description="Chạy EDA toàn diện BDD100K 10K + đối chiếu mask học viên v6.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--out-dir", type=Path, help="Thư mục xuất báo cáo EDA (mặc định: reports/eda).")
    p.add_argument("--student-masks", type=Path, help="Nguồn mask học viên (mặc định lấy từ config).")
    p.add_argument("--student-images", type=Path, help="Thư mục ảnh bổ sung (vd v6_extra_images).")
    p.add_argument("--skip-10k-scan", action="store_true", help="Dùng lại eda_summary.json có sẵn, chỉ chạy phần đối chiếu học viên.")
    p.add_argument("--skip-student-comparison", action="store_true", help="Chỉ chạy EDA bộ 10K gốc.")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    eda_dir = resolve_path(args.out_dir or cfg.get("eda", {}).get("reports_dir", "reports/eda"))

    eda_json = eda_dir / "eda_summary.json"
    if args.skip_10k_scan and eda_json.is_file():
        summary = read_json(eda_json)
        md_path = eda_dir / "eda_report.md"
        print(f"[M33 v3 · EDA 1/2] Nạp lại EDA 10K có sẵn từ {eda_json}", flush=True)
    else:
        print(f"[M33 v3 · EDA 1/2] Quét toàn bộ BDD100K 10K (tags={len(tags_map)})...", flush=True)
        summary, md_path = run_full_eda(cfg, tags_map, out_dir=eda_dir)

    tr = summary["splits"]["train"]
    va = summary["splits"]["val"]
    te = summary["splits"]["test"]
    cc = summary["cross_split_clip_overlap"]
    print("\n=== KẾT QUẢ EDA TỔNG QUAN (BDD100K 10K) ===", flush=True)
    print(f"  - 10k/train : {tr['image_count']:,} ảnh | {tr['mask_count']:,} mask | {tr['unique_clips']:,} clip | max/min = {tr['imbalance_ratio_max_min']:,.1f}x", flush=True)
    print(f"  - 10k/val   : {va['image_count']:,} ảnh | {va['mask_count']:,} mask | {va['unique_clips']:,} clip | lệch size = {len(va['mask_size_mismatches'])}", flush=True)
    print(f"  - 10k/test  : {te['image_count']:,} ảnh | {te['unique_clips']:,} clip", flush=True)
    print(f"  - Clip trùng train ∩ val : {cc['train_val_shared_clips']} clip ({cc['train_val_affected_train_images']} ảnh train)", flush=True)
    print(f"  - Báo cáo EDA 10K        : {md_path}", flush=True)

    if args.skip_student_comparison:
        return 0

    student_src = args.student_masks or cfg["data"].get("student_masks_source")
    extra_imgs = args.student_images or cfg["data"].get("student_extra_images")
    if student_src and resolve_path(student_src).exists():
        st_path = resolve_path(student_src)
        ex_path = resolve_path(extra_imgs) if extra_imgs else None
        comp_dir = eda_dir / "student_vs_bdd100k"
        print(f"\n[M33 v3 · EDA 2/2] Phân tích & đối chiếu chi tiết Mask học viên ({st_path.name}) vs BDD100K...", flush=True)

        locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)
        val_ids = {r["id"] for r in locked["all_rows"]}
        val_shas = {r["image_sha256"] for r in locked["all_rows"]}
        val_clips = {extract_clip_id(r["id"]) for r in locked["all_rows"]}

        imported = import_student_masks(st_path, comp_dir / "imported_masks", overwrite=True)
        img_lookup = index_10k_images(cfg["data"]["bdd10k_root"], extra_dirs=[ex_path] if ex_path and ex_path.is_dir() else None)
        off_masks = index_10k_official_masks(cfg["data"]["bdd10k_root"])
        st_rows, missing, empty = match_student_rows(imported, img_lookup, tags_map=tags_map)

        tol = int(cfg.get("eda", {}).get("boundary_tolerance_px", 4))
        comp_payload, comp_md = analyze_student_vs_bdd100k(
            st_rows,
            off_masks,
            dataset_label=st_path.stem,
            eda_summary=summary,
            val_ids=val_ids,
            val_shas=val_shas,
            val_clip_ids=val_clips,
            boundary_tolerance_px=tol,
            out_dir=comp_dir,
            worst_previews=6,
            best_previews=2,
        )
        ov = comp_payload["overall_scores"]
        lk = comp_payload["val_leakage_check"]
        print("\n=== KẾT QUẢ ĐỐI CHIẾU MASK HỌC VIÊN vs BDD100K CHÍNH THỨC ===", flush=True)
        print(
            f"  - Tổng ảnh hợp lệ     : {comp_payload['student_image_count']:,} "
            f"(khớp GT={comp_payload['matched_official_count']:,}, ngoài GT={comp_payload['unmatched_official_count']:,}, thiếu={len(missing)}, rỗng={len(empty)})",
            flush=True,
        )
        print(
            f"  - Rò rỉ Val (3 lớp)   : {len(lk['exact_val_id_overlap'])} ID · {len(lk['exact_val_sha256_overlap'])} SHA-256 · {len(lk['val_clip_id_overlap'])} clip",
            flush=True,
        )
        print(
            f"  - Độ phủ pixel        : Toàn bộ HV {ov['all_student_coverage_pct']:.2f}% | Khớp GT: HV {ov['matched_student_coverage_pct']:.2f}% vs GT {ov['matched_official_coverage_pct']:.2f}%",
            flush=True,
        )
        print(
            f"  - Lớp xuất hiện       : {ov['annotated_classes_count']}/19 | Thiếu: {ov['missing_classes']}",
            flush=True,
        )
        print(
            f"  - mIoU toàn ảnh (19)  : {100 * (ov['miou_all_pixels_19'] or 0):.2f}% | "
            f"mIoU vùng vẽ: {100 * (ov['miou_labeled_only_19'] or 0):.2f}% | "
            f"Boundary F1 (@{tol}px): {100 * (ov['mean_boundary_f1'] or 0):.2f}%",
            flush=True,
        )
        print(f"  - Báo cáo đối chiếu   : {comp_md}", flush=True)
        print(f"  - Biểu đồ đã xuất     : {len(comp_payload['charts'])} biểu đồ + {len(comp_payload['previews'])} ảnh đối chiếu 4 cột", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
