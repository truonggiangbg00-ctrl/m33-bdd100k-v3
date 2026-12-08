"""Giai đoạn 6–7 · Chạy trọn bộ 4 nhánh đối chứng SegFormer-B5 (2 pha 512x896 -> 704x1280 bf16) có resume & live log.

4 nhánh thống nhất trên đúng cùng Baseline SegFormer-B5 & tập khóa Full 998 Val (+ Canonical 798 Subset):
  0. Baseline         : Zero-Shot SegFormer-B5 Cityscapes-1024 (0 ảnh BDD100K)
  1. Control-869      : Fine-tune trên 869 ảnh 10k/train bằng Mask chính thức BDD100K
  2. Pilot-869        : Fine-tune trên ĐÚNG CÙNG 869 ảnh bằng Mask học viên v6
  3. Pilot-Full-1245  : Fine-tune trên trọn bộ 1.245 ảnh v6 (869 + 211 test + 15 extra + 150 aug_cp)
"""

import argparse
import gc
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.core.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("torch", "transformers", "safetensors", "PIL", "matplotlib"))

import torch

from m33.core.config import load_config, read_json, resolve_path, safe_run_dir, write_json
from m33.data.dataset import index_10k_images, index_10k_official_masks
from m33.data.importer import import_student_masks, match_student_rows
from m33.data.splits import build_4branch_splits, build_or_load_locked_val_split
from m33.data.tags import load_condition_tags
from m33.evaluation.reporting import export_4branch_report, export_visual_examples, fmt_delta, fmt_pct
from m33.models.loader import load_model, resolve_amp_dtype, select_device
from m33.training.trainer import evaluate_model_full, train_segformer_phase

BRANCH_DISPLAY = {
    "control_869": "Control-869 (BDD100K GT)",
    "pilot_869": "Pilot-869 (Mask HV v6)",
    "pilot_1245": "Pilot-1245 (Full v6)",
}


def parse_args():
    p = argparse.ArgumentParser(description="Huấn luyện & đối chứng 4 nhánh SegFormer-B5 (2 pha Native-HD).")
    p.add_argument("--study", default="segformer-b5-v3", help="Tên đợt thí nghiệm.")
    p.add_argument("--phase1-config", type=Path, default=Path("configs/segformer_b5_phase1_512x896.json"))
    p.add_argument("--phase2-config", type=Path, default=Path("configs/segformer_b5_phase2_704x1280.json"))
    p.add_argument("--branches", default="control_869,pilot_869,pilot_1245", help="Các nhánh cần chạy (phân tách dấu phẩy).")
    p.add_argument("--skip-phase2", action="store_true", help="Chỉ chạy Pha 1 (512x896).")
    p.add_argument("--eval-tta", action="store_true", help="Chấm thêm Adaptive MS-TTA cho mỗi nhánh sau khi hoàn tất.")
    p.add_argument("--val-mode", choices=("full998", "canonical798"), default="full998")
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--log-file", type=Path, default=Path("logs/train_live.log"))
    p.add_argument("--no-resume", action="store_true", help="Chạy lại từ đầu kể cả khi checkpoint nhánh đã có.")
    return p.parse_args()


def _log(msg, log_file):
    print(msg, flush=True)
    p = resolve_path(log_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _load_or_eval_baseline(cfg_eval, eval_rows, canon_ids, eval_fp, tags_map, device, amp_dtype, log_file):
    src = cfg_eval["model"]["source"]
    rev = cfg_eval["model"].get("revision")
    sz = tuple(cfg_eval["model"]["input_size"])
    slug = src.split("/")[-1].replace("-", "_")
    cache_p = resolve_path(f"reports/baseline/baseline_{slug}_{sz[0]}x{sz[1]}_single.json")
    if cache_p.is_file():
        cached = read_json(cache_p)
        if cached.get("eval_fingerprint") == eval_fp:
            _log(
                f"[BASELINE] Đã nạp từ cache {cache_p.name}: 998 Val mIoU={fmt_pct(cached['results']['all']['miou'])}",
                log_file,
            )
            return cached["results"]

    _log(f"[BASELINE] Chấm Zero-Shot {src} @ {sz[0]}x{sz[1]} trên {len(eval_rows)} ảnh Val...", log_file)
    model = load_model(src, device, revision=rev).eval()
    res = evaluate_model_full(
        model, eval_rows, sz, device, tags_map,
        canonical_eval_ids=canon_ids, tta_mode="single", compute_boundary=True,
        amp_dtype=amp_dtype, progress_desc=f"Baseline {sz[0]}x{sz[1]}", log_file=log_file,
    )
    write_json(cache_p, {
        "kind": "baseline", "model": cfg_eval["model"], "val_mode": "full998",
        "eval_count": len(eval_rows), "eval_fingerprint": eval_fp, "results": res,
    })
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def _is_valid_ckpt(best_dir):
    return (best_dir / "config.json").is_file() and (best_dir / "model.safetensors").is_file()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg_p1 = load_config(args.phase1_config)
    cfg_p2 = load_config(args.phase2_config)
    final_cfg = cfg_p1 if args.skip_phase2 else cfg_p2

    study_dir = safe_run_dir("reports/studies", args.study)
    ckpt_root = safe_run_dir("checkpoints/studies", args.study)
    study_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    log_file = resolve_path(args.log_file)
    _log(
        f"\n{'#' * 78}\n"
        f"# M33 v3 · BẮT ĐẦU THỰC NGHIỆM '{args.study}' ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n"
        f"# Model: {final_cfg['model']['arch_label']} | Branches: {args.branches} | Val: {args.val_mode}\n"
        f"# Live log: {log_file}\n"
        f"{'#' * 78}",
        log_file,
    )

    device = select_device(final_cfg["model"].get("device", "auto"))
    amp_dtype = resolve_amp_dtype(final_cfg["training"].get("amp_dtype", "bfloat16"), device)
    tags_map = load_condition_tags(cfg_p1["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg_p1, tags_map=tags_map)

    # Import student v6 masks once (reuse if already imported)
    imported_dir = study_dir / "imported_student_masks"
    st_src = resolve_path(cfg_p1["data"]["student_masks_source"])
    ex_src = resolve_path(cfg_p1["data"]["student_extra_images"])
    if imported_dir.is_dir() and len(list(imported_dir.glob("*.png"))) >= 1000 and not args.no_resume:
        imported = sorted(imported_dir.glob("*.png"))
        _log(f"[DATA] Dùng lại {len(imported):,} mask đã import tại {imported_dir}", log_file)
    else:
        _log(f"[DATA] Đang import mask học viên từ {st_src}...", log_file)
        imported = import_student_masks(st_src, imported_dir, overwrite=True)

    img_lookup = index_10k_images(cfg_p1["data"]["bdd10k_root"], extra_dirs=[ex_src] if ex_src.is_dir() else None)
    off_masks = index_10k_official_masks(cfg_p1["data"]["bdd10k_root"])
    student_rows, missing, empty = match_student_rows(imported, img_lookup, tags_map=tags_map)
    if missing or empty:
        raise ValueError(f"Lỗi dữ liệu đầu vào: thiếu ảnh={len(missing)}, mask rỗng={len(empty)}.")

    splits = build_4branch_splits(cfg_p1, locked, student_rows, off_masks, val_mode=args.val_mode)
    eval_rows = splits["eval_rows"]
    canon_ids = splits["canonical_eval_ids"]
    eval_fp = splits["eval_fingerprint"]
    _log(
        f"[SPLITS · 0% LEAKAGE VERIFIED]\n"
        f"  - Eval ({args.val_mode}) : {len(eval_rows)} ảnh (SHA-256: {eval_fp[:16]}...)\n"
        f"  - control_869   : train={len(splits['control_869']['train'])}, dev={len(splits['control_869']['dev'])}\n"
        f"  - pilot_869     : train={len(splits['pilot_869']['train'])}, dev={len(splits['pilot_869']['dev'])}\n"
        f"  - pilot_1245    : train={len(splits['pilot_1245']['train'])}, dev={len(splits['pilot_1245']['dev'])}",
        log_file,
    )

    branch_results = {}
    histories = {}
    best_ckpts = {}

    # 0. Baseline
    base_res = _load_or_eval_baseline(final_cfg, eval_rows, canon_ids, eval_fp, tags_map, device, amp_dtype, log_file)
    branch_results["Baseline"] = base_res
    write_json(study_dir / "baseline.json", base_res)

    requested_branches = [b.strip() for b in args.branches.split(",") if b.strip()]
    eval_meta = {
        "val_mode": args.val_mode,
        "eval_count": len(eval_rows),
        "eval_fingerprint": eval_fp,
        "arch_label": final_cfg["model"]["arch_label"],
        "model_source": final_cfg["model"]["source"],
    }

    for b_key in requested_branches:
        if b_key not in ("control_869", "pilot_869", "pilot_1245"):
            raise ValueError(f"Nhánh không hợp lệ: {b_key}")
        disp = BRANCH_DISPLAY[b_key]
        tr_rows = splits[b_key]["train"]
        dv_rows = splits[b_key]["dev"]

        # Phase 1: 512x896
        p1_dir = ckpt_root / b_key / "phase1_512x896"
        p1_best = p1_dir / "best"
        if not args.no_resume and _is_valid_ckpt(p1_best) and (p1_dir / "training.json").is_file():
            _log(f"[{disp}] Bỏ qua Pha 1 (đã có checkpoint hoàn chỉnh: {p1_best})", log_file)
        else:
            p1_best, _ = train_segformer_phase(
                cfg_p1, tr_rows, dv_rows, eval_rows, p1_dir,
                label_desc=f"{disp} · Pha 1 (512×896)", log_file=log_file,
            )
        if (p1_dir / "history.json").is_file():
            histories[f"{disp} (P1)"] = read_json(p1_dir / "history.json")

        # Phase 2: Native-HD 704x1280 resumed from Phase 1 best
        final_best = p1_best
        final_size = tuple(cfg_p1["model"]["input_size"])
        if not args.skip_phase2:
            p2_dir = ckpt_root / b_key / "phase2_704x1280"
            p2_best = p2_dir / "best"
            if not args.no_resume and _is_valid_ckpt(p2_best) and (p2_dir / "training.json").is_file():
                _log(f"[{disp}] Bỏ qua Pha 2 (đã có checkpoint hoàn chỉnh: {p2_best})", log_file)
            else:
                p2_best, _ = train_segformer_phase(
                    cfg_p2, tr_rows, dv_rows, eval_rows, p2_dir,
                    init_checkpoint=p1_best,
                    label_desc=f"{disp} · Pha 2 Native-HD (704×1280)", log_file=log_file,
                )
            if (p2_dir / "history.json").is_file():
                histories[f"{disp} (P2 HD)"] = read_json(p2_dir / "history.json")
            final_best = p2_best
            final_size = tuple(cfg_p2["model"]["input_size"])

        best_ckpts[disp] = final_best

        # Evaluate Single-Pass on locked Val
        eval_json = study_dir / f"{b_key}_eval.json"
        if not args.no_resume and eval_json.is_file():
            res_single = read_json(eval_json)
            _log(f"[{disp}] Đã nạp kết quả Eval sẵn có: mIoU={fmt_pct(res_single['all']['miou'])}", log_file)
        else:
            model = load_model(final_best, device).eval()
            res_single = evaluate_model_full(
                model, eval_rows, final_size, device, tags_map,
                canonical_eval_ids=canon_ids, tta_mode="single", compute_boundary=True,
                amp_dtype=amp_dtype, progress_desc=f"Eval {disp}", log_file=log_file,
            )
            write_json(eval_json, res_single)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        branch_results[disp] = res_single
        a = res_single["all"]
        _log(
            f">>> KẾT QUẢ [{disp}] | 998 Val mIoU={fmt_pct(a['miou'])} ({fmt_delta(base_res['all']['miou'], a['miou'])}) | "
            f"18cls={fmt_pct(a.get('miou_18_no_train'))} | FW-IoU={fmt_pct(a.get('fw_iou'))} | "
            f"PixAcc={fmt_pct(a.get('pixel_accuracy'))} | BF1={fmt_pct((res_single.get('boundary') or {}).get('mean_bf1'))}",
            log_file,
        )

        # Optional Adaptive MS-TTA
        if args.eval_tta:
            tta_key = f"{disp} + Adaptive MS-TTA"
            tta_json = study_dir / f"{b_key}_eval_adaptive_tta.json"
            if not args.no_resume and tta_json.is_file():
                res_tta = read_json(tta_json)
            else:
                model = load_model(final_best, device).eval()
                res_tta = evaluate_model_full(
                    model, eval_rows, final_size, device, tags_map,
                    canonical_eval_ids=canon_ids, tta_mode="adaptive_ms", compute_boundary=True,
                    amp_dtype=amp_dtype, progress_desc=f"Adaptive MS-TTA {disp}", log_file=log_file,
                )
                write_json(tta_json, res_tta)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            branch_results[tta_key] = res_tta
            ta = res_tta["all"]
            _log(
                f">>> KẾT QUẢ [{tta_key}] | 998 Val mIoU={fmt_pct(ta['miou'])} ({fmt_delta(base_res['all']['miou'], ta['miou'])}) | "
                f"18cls={fmt_pct(ta.get('miou_18_no_train'))} | FW-IoU={fmt_pct(ta.get('fw_iou'))} | PixAcc={fmt_pct(ta.get('pixel_accuracy'))}",
                log_file,
            )

        # Incremental report update after every finished branch
        export_4branch_report(args.study, study_dir, eval_meta, branch_results, histories, examples=[])

    # Export final side-by-side visual examples (loading models one at a time or all if VRAM allows; load Base + final bests)
    _log("\n[REPORT] Đang xuất bộ ảnh đối chiếu trực quan cuối cùng...", log_file)
    vis_models = {"Baseline": load_model(final_cfg["model"]["source"], device, final_cfg["model"].get("revision")).eval()}
    for disp, ckpt_p in best_ckpts.items():
        vis_models[disp] = load_model(ckpt_p, device).eval()
    examples = export_visual_examples(
        study_dir, eval_rows, tags_map, tuple(final_cfg["model"]["input_size"]), device,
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
        "eval_meta": eval_meta,
        "checkpoints": {k: str(v) for k, v in best_ckpts.items()},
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
    _log(f"\n[HOÀN TẤT 100%] Báo cáo đầy đủ tại: {md_path}", log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
