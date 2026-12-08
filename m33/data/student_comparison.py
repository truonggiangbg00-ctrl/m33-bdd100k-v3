"""Deep parallel EDA comparison between Student Masks (e.g. v6 1,245 masks) and Official BDD100K Masks."""

import csv
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from m33.core.config import resolve_path, write_json
from m33.core.labels import CLASS_GROUPS, CLASS_TO_ID, CLASSES, CLASSES_VI, IGNORE, PALETTE
from m33.data.dataset import extract_clip_id, open_image, read_mask
from m33.evaluation.metrics import BoundaryF1Metrics, SegmentationMetrics, compute_boundary_f1_pair


def _image_luma_sat(img):
    thumb = img.resize((160, 90), Image.Resampling.BILINEAR)
    rgb = np.asarray(thumb, dtype=np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = np.divide(cmax - cmin, cmax, out=np.zeros_like(cmax), where=(cmax > 1.0))
    return round(float(luma.mean()), 2), round(float(sat.mean()), 4)


def _classify_source(row):
    img_id = row["id"].lower()
    path_s = row["image"].replace("\\", "/").lower()
    if img_id.startswith("aug_"):
        return "extra_aug_cp"
    if "/10k/train/" in path_s:
        return "bdd10k_train"
    if "/10k/test/" in path_s:
        return "bdd10k_test"
    if "/10k/val/" in path_s:
        return "bdd10k_val"
    return "extra_real"


def _source_label_vi(key):
    return {
        "bdd10k_train": "10K Train\n(có GT)",
        "bdd10k_test": "10K Test\n(ảnh thật)",
        "extra_aug_cp": "Extra aug_cp\n(Copy-Paste)",
        "extra_real": "Extra ảnh thật\n(ngoài 10K)",
        "bdd10k_val": "10K Val\n(CẢNH BÁO)",
    }.get(key, key)


def _render_overlay(image, mask, opacity=0.50):
    rgb = np.asarray(image, dtype=np.uint8).copy()
    vis = mask != IGNORE
    if vis.any():
        rgb[vis] = ((1.0 - opacity) * rgb[vis] + opacity * PALETTE[mask[vis]]).astype(np.uint8)
    return Image.fromarray(rgb)


def _render_error_map(image, st_mask, off_mask):
    """4-state visual diff map: Green=Match, Red=Wrong Class, Amber=Student Omitted (255), Cyan=Labeled on GT=255."""
    rgb = np.asarray(image, dtype=np.float32) * 0.35
    num_cls = len(CLASSES)
    st_valid = (st_mask != IGNORE) & (st_mask < num_cls)
    off_valid = (off_mask != IGNORE) & (off_mask < num_cls)

    match = st_valid & off_valid & (st_mask == off_mask)
    wrong = st_valid & off_valid & (st_mask != off_mask)
    omitted = (~st_valid) & off_valid
    extra = st_valid & (~off_valid)

    out = rgb.copy()
    out[match] = 0.45 * out[match] + 0.55 * np.array([34.0, 197.0, 94.0])
    out[wrong] = 0.20 * out[wrong] + 0.80 * np.array([239.0, 68.0, 68.0])
    out[omitted] = 0.25 * out[omitted] + 0.75 * np.array([245.0, 158.0, 11.0])
    out[extra] = 0.35 * out[extra] + 0.65 * np.array([56.0, 189.0, 248.0])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _load_polygon_stats(polygons_json_path):
    if polygons_json_path is None:
        return None
    p = Path(polygons_json_path)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

    per_img_polys = []
    poly_by_class = Counter()
    vertex_counts = []
    items = raw if isinstance(raw, list) else (raw.get("images") or raw.get("items") or list(raw.values()))
    for entry in items:
        if not isinstance(entry, dict):
            continue
        polys = entry.get("polygons") or entry.get("objects") or entry.get("shapes") or []
        if not isinstance(polys, list):
            continue
        per_img_polys.append(len(polys))
        for poly in polys:
            if not isinstance(poly, dict):
                continue
            lbl = (poly.get("label") or poly.get("class") or poly.get("category") or "").strip().lower()
            if lbl:
                poly_by_class[lbl] += 1
            pts = poly.get("points") or poly.get("polygon") or []
            if isinstance(pts, list) and len(pts) > 0:
                vertex_counts.append(len(pts))
    if not per_img_polys:
        return None
    arr_p = np.array(per_img_polys, dtype=np.float32)
    arr_v = np.array(vertex_counts, dtype=np.float32) if vertex_counts else np.array([], dtype=np.float32)
    return {
        "source_file": p.name,
        "image_count": len(per_img_polys),
        "total_polygons": int(arr_p.sum()),
        "mean_polygons_per_image": round(float(arr_p.mean()), 2),
        "median_polygons_per_image": round(float(np.median(arr_p)), 2),
        "min_polygons_per_image": int(arr_p.min()),
        "max_polygons_per_image": int(arr_p.max()),
        "mean_vertices_per_polygon": round(float(arr_v.mean()), 2) if arr_v.size else None,
        "median_vertices_per_polygon": round(float(np.median(arr_v)), 2) if arr_v.size else None,
        "polygons_by_class": dict(poly_by_class.most_common()),
    }


def _process_one_student_row(args):
    """Thread-safe worker computing per-image coverage, class counts, CM, and Boundary F1."""
    row, off_entry, tol_px = args
    num_cls = len(CLASSES)
    img_id = row["id"].lower()
    src_cat = _classify_source(row)
    clip_id = img_id.split("_")[-1] if img_id.startswith("aug_") else extract_clip_id(img_id)

    img = open_image(row["image"])
    luma, sat = _image_luma_sat(img)
    st_mask = read_mask(row["mask"], img.size)
    valid_st = (st_mask != IGNORE) & (st_mask < num_cls)
    cov_st = float(100.0 * valid_st.sum() / max(1, st_mask.size))
    cnt_st = np.bincount(st_mask.ravel(), minlength=256)[:num_cls].astype(np.int64)
    b_key = "dark_lt65" if luma < 65.0 else ("twilight_65_95" if luma < 95.0 else "day_ge95")

    res = {
        "id": img_id,
        "clip_id": clip_id,
        "source_category": src_cat,
        "image_sha256": row.get("image_sha256", ""),
        "mean_luma": luma,
        "mean_sat": sat,
        "lighting_bucket": b_key,
        "pixel_size": int(st_mask.size),
        "student_valid_px": int(valid_st.sum()),
        "student_coverage_pct": round(cov_st, 2),
        "cnt_st": cnt_st,
        "matched": False,
    }

    if off_entry is None:
        return res

    off_path, split_src = off_entry
    off_mask = read_mask(off_path, img.size)
    valid_off = (off_mask != IGNORE) & (off_mask < num_cls)
    cov_off = float(100.0 * valid_off.sum() / max(1, off_mask.size))
    cnt_off = np.bincount(off_mask.ravel(), minlength=256)[:num_cls].astype(np.int64)

    bv = valid_st & valid_off
    bi = (~valid_st) & (~valid_off)
    om = (~valid_st) & valid_off
    ex = valid_st & (~valid_off)

    omitted_cls = np.bincount(off_mask[om], minlength=256)[:num_cls].astype(np.int64) if om.any() else np.zeros(num_cls, dtype=np.int64)
    tp_all = np.zeros(num_cls, dtype=np.int64)
    fp_all = np.zeros(num_cls, dtype=np.int64)
    agree_pct = None
    if bv.any():
        off_v = off_mask[bv]
        st_v = st_mask[bv]
        eq = off_v == st_v
        agree_pct = float(100.0 * eq.mean())
        if eq.any():
            tp_all = np.bincount(off_v[eq], minlength=num_cls).astype(np.int64)
        if (~eq).any():
            fp_all = np.bincount(st_v[~eq], minlength=num_cls).astype(np.int64)

    off_res = np.where(valid_st, off_mask, IGNORE)
    st_safe = np.where(valid_st, st_mask, 0)
    m_img = SegmentationMetrics()
    m_img.update(off_res, st_safe)
    img_miou = m_img.summarize()["miou"]

    gm, gt_b, pm, pt_b = compute_boundary_f1_pair(off_res, st_safe, tolerance_px=tol_px, valid_mask=valid_st)
    # Per-image mean BF1
    bf_vals = []
    for c_i in range(num_cls):
        if gt_b[c_i] > 0:
            rec = gm[c_i] / gt_b[c_i]
            prec = (pm[c_i] / pt_b[c_i]) if pt_b[c_i] > 0 else 0.0
            bf_vals.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    img_bf1 = float(np.mean(bf_vals)) if bf_vals else None

    res.update({
        "matched": True,
        "official_split": split_src,
        "official_coverage_pct": round(cov_off, 2),
        "cnt_off": cnt_off,
        "tp_all": tp_all,
        "fp_all": fp_all,
        "cm": m_img.confusion,
        "bf_counts": (gm, gt_b, pm, pt_b),
        "both_valid_px": int(bv.sum()),
        "both_ignore_px": int(bi.sum()),
        "omitted_px": int(om.sum()),
        "extra_px": int(ex.sum()),
        "omitted_cls": omitted_cls,
        "agree_pct": round(agree_pct, 2) if agree_pct is not None else None,
        "image_miou_labeled": round(100.0 * img_miou, 2) if img_miou is not None else None,
        "image_bf1": round(100.0 * img_bf1, 2) if img_bf1 is not None else None,
    })
    return res


def analyze_student_vs_bdd100k(
    student_rows,
    official_masks_map,
    *,
    dataset_label="student_curated_v6_1250",
    eda_summary=None,
    val_ids=None,
    val_shas=None,
    val_clip_ids=None,
    polygons_json=None,
    boundary_tolerance_px=4,
    out_dir="reports/eda/student_vs_bdd100k",
    worst_previews=6,
    best_previews=2,
    workers=None,
):
    """Run exhaustive parallel EDA & comparison of Student Masks vs Official BDD100K Masks."""
    out_dir = resolve_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    num_cls = len(CLASSES)

    tasks = [(row, official_masks_map.get(row["id"].lower()), int(boundary_tolerance_px)) for row in student_rows]
    n_workers = workers or min(8, max(2, (os.cpu_count() or 4)))
    if len(tasks) >= 12:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_process_one_student_row, tasks))
    else:
        results = [_process_one_student_row(t) for t in tasks]

    # Aggregates across ALL student rows
    all_student_px = np.zeros(num_cls, dtype=np.int64)
    all_student_img_pres = np.zeros(num_cls, dtype=np.int64)
    all_total_px = 0
    all_valid_px = 0
    source_stats = {}
    source_cls_img_pres = {}

    # Aggregates across MATCHED subset (apples-to-apples against Official BDD100K GT)
    matched_student_px = np.zeros(num_cls, dtype=np.int64)
    matched_official_px = np.zeros(num_cls, dtype=np.int64)
    matched_student_img_pres = np.zeros(num_cls, dtype=np.int64)
    matched_official_img_pres = np.zeros(num_cls, dtype=np.int64)
    gt_all = np.zeros(num_cls, dtype=np.int64)
    tp_all = np.zeros(num_cls, dtype=np.int64)
    fp_all = np.zeros(num_cls, dtype=np.int64)
    omitted_gt_class_px = np.zeros(num_cls, dtype=np.int64)
    both_valid_px = both_ignore_px = student_ignore_gt_valid_px = student_valid_gt_ignore_px = matched_total_px = 0

    metric_labeled = SegmentationMetrics()
    boundary_labeled = BoundaryF1Metrics(tolerance_px=boundary_tolerance_px)

    light_buckets = {
        "dark_lt65": {"label": "Tối / Đêm (luma < 65)", "all_count": 0, "all_covs": [], "metrics": SegmentationMetrics(), "bf1": BoundaryF1Metrics(boundary_tolerance_px), "covs": [], "agrees": []},
        "twilight_65_95": {"label": "Hoàng hôn / Âm u (65–95)", "all_count": 0, "all_covs": [], "metrics": SegmentationMetrics(), "bf1": BoundaryF1Metrics(boundary_tolerance_px), "covs": [], "agrees": []},
        "day_ge95": {"label": "Ban ngày sáng (>= 95)", "all_count": 0, "all_covs": [], "metrics": SegmentationMetrics(), "bf1": BoundaryF1Metrics(boundary_tolerance_px), "covs": [], "agrees": []},
    }

    val_id_set = {x.lower() for x in (val_ids or ())}
    val_sha_set = set(val_shas or ())
    val_clip_set = {x.lower() for x in (val_clip_ids or ())}
    leaked_val_ids, leaked_val_shas, leaked_val_clips = [], [], []
    per_image = []
    matched_count = 0

    for r in results:
        img_id = r["id"]
        clip_id = r["clip_id"]
        src = r["source_category"]
        if img_id in val_id_set:
            leaked_val_ids.append(img_id)
        if r["image_sha256"] and r["image_sha256"] in val_sha_set:
            leaked_val_shas.append(img_id)
        if clip_id in val_clip_set:
            leaked_val_clips.append(img_id)

        all_total_px += r["pixel_size"]
        all_valid_px += r["student_valid_px"]
        all_student_px += r["cnt_st"]
        all_student_img_pres += (r["cnt_st"] > 0).astype(np.int64)

        st_b = source_stats.setdefault(src, {"count": 0, "covs": [], "lumas": []})
        st_b["count"] += 1
        st_b["covs"].append(r["student_coverage_pct"])
        st_b["lumas"].append(r["mean_luma"])
        if src not in source_cls_img_pres:
            source_cls_img_pres[src] = np.zeros(num_cls, dtype=np.int64)
        source_cls_img_pres[src] += (r["cnt_st"] >= 100).astype(np.int64)

        lb = light_buckets[r["lighting_bucket"]]
        lb["all_count"] += 1
        lb["all_covs"].append(r["student_coverage_pct"])

        if r["matched"]:
            matched_count += 1
            matched_total_px += r["pixel_size"]
            matched_student_px += r["cnt_st"]
            matched_official_px += r["cnt_off"]
            matched_student_img_pres += (r["cnt_st"] > 0).astype(np.int64)
            matched_official_img_pres += (r["cnt_off"] > 0).astype(np.int64)
            gt_all += r["cnt_off"]
            tp_all += r["tp_all"]
            fp_all += r["fp_all"]
            both_valid_px += r["both_valid_px"]
            both_ignore_px += r["both_ignore_px"]
            student_ignore_gt_valid_px += r["omitted_px"]
            student_valid_gt_ignore_px += r["extra_px"]
            omitted_gt_class_px += r["omitted_cls"]

            metric_labeled.confusion += r["cm"]
            metric_labeled.image_count += 1
            gm, gt_b, pm, pt_b = r["bf_counts"]
            boundary_labeled.gt_match += gm
            boundary_labeled.gt_total += gt_b
            boundary_labeled.pr_match += pm
            boundary_labeled.pr_total += pt_b
            boundary_labeled.image_count += 1

            lb["metrics"].confusion += r["cm"]
            lb["metrics"].image_count += 1
            lb["bf1"].gt_match += gm
            lb["bf1"].gt_total += gt_b
            lb["bf1"].pr_match += pm
            lb["bf1"].pr_total += pt_b
            lb["bf1"].image_count += 1
            lb["covs"].append(r["student_coverage_pct"])
            if r["agree_pct"] is not None:
                lb["agrees"].append(r["agree_pct"])

        per_image.append({
            "id": img_id,
            "clip_id": clip_id,
            "source_category": src,
            "matched_official": r["matched"],
            "official_split": r.get("official_split"),
            "mean_luma": r["mean_luma"],
            "mean_sat": r["mean_sat"],
            "lighting_bucket": r["lighting_bucket"],
            "student_coverage_pct": r["student_coverage_pct"],
            "official_coverage_pct": r.get("official_coverage_pct"),
            "agree_pct": r.get("agree_pct"),
            "image_miou_labeled": r.get("image_miou_labeled"),
            "image_bf1": r.get("image_bf1"),
        })

    # Summarize source composition
    source_summary = {}
    for src, sdata in sorted(source_stats.items(), key=lambda kv: -kv[1]["count"]):
        source_summary[src] = {
            "label": _source_label_vi(src),
            "count": sdata["count"],
            "share_pct": round(100.0 * sdata["count"] / max(1, len(results)), 2),
            "mean_coverage_pct": round(float(np.mean(sdata["covs"])), 2),
            "mean_luma": round(float(np.mean(sdata["lumas"])), 2),
            "class_images_ge100px": {CLASSES[i]: int(source_cls_img_pres[src][i]) for i in range(num_cls)},
        }

    summary_labeled = metric_labeled.summarize() if matched_count else None
    summary_bf1 = boundary_labeled.summarize() if matched_count else None
    cm = metric_labeled.confusion

    per_class_table = []
    all_ious = []
    all_st_tot = max(1, int(all_student_px.sum()))
    m_st_tot = max(1, int(matched_student_px.sum()))
    m_of_tot = max(1, int(matched_official_px.sum()))
    tier_of = {c: grp for grp, lst in CLASS_GROUPS.items() for c in lst}

    for idx, cname in enumerate(CLASSES):
        gt_px = int(gt_all[idx])
        denom = int(gt_all[idx] + fp_all[idx])
        iou_all = float(tp_all[idx] / denom) if (gt_px > 0 and denom > 0) else None
        if iou_all is not None:
            all_ious.append(iou_all)

        lab_c = summary_labeled["classes"][cname] if summary_labeled else {}
        bf1_c = summary_bf1["classes"][cname] if summary_bf1 else {}
        m_st_px = int(matched_student_px[idx])
        m_of_px = int(matched_official_px[idx])
        # Apples-to-apples Area Bias on the exact matched subset!
        area_bias_pct = round(100.0 * (m_st_px - m_of_px) / m_of_px, 2) if m_of_px > 0 else None
        val_px_pct = eda_summary["splits"]["val"]["classes"][cname]["pixel_pct"] if eda_summary else None

        per_class_table.append({
            "id": idx,
            "class": cname,
            "class_vi": CLASSES_VI[cname],
            "tier": tier_of[cname],
            "all_student_pixels": int(all_student_px[idx]),
            "all_student_pixel_pct": round(100.0 * all_student_px[idx] / all_st_tot, 4),
            "all_student_images": int(all_student_img_pres[idx]),
            "matched_student_pixels": m_st_px,
            "matched_official_pixels": m_of_px,
            "matched_student_pixel_pct": round(100.0 * m_st_px / m_st_tot, 4) if matched_count else None,
            "matched_official_pixel_pct": round(100.0 * m_of_px / m_of_tot, 4) if matched_count else None,
            "val10k_pixel_pct": val_px_pct,
            "area_bias_pct": area_bias_pct,
            "matched_student_images": int(matched_student_img_pres[idx]),
            "matched_official_images": int(matched_official_img_pres[idx]),
            "iou_all_pixels": iou_all,
            "iou_labeled_only": lab_c.get("iou"),
            "precision_labeled": lab_c.get("precision"),
            "recall_labeled": lab_c.get("recall"),
            "f1_labeled": lab_c.get("f1"),
            "boundary_f1": bf1_c.get("bf1"),
            "omitted_gt_pixels": int(omitted_gt_class_px[idx]),
            "omitted_rate_pct": round(100.0 * omitted_gt_class_px[idx] / max(1, m_of_px), 2) if m_of_px > 0 else 0.0,
        })

    top_confusions = []
    for gt_c in range(num_cls):
        rsum = int(cm[gt_c].sum())
        if rsum < 100:
            continue
        for pr_c in range(num_cls):
            if pr_c == gt_c:
                continue
            px = int(cm[gt_c, pr_c])
            ratio = px / rsum
            if ratio >= 0.05 and px >= 500:
                top_confusions.append({
                    "official_class": CLASSES[gt_c],
                    "student_class": CLASSES[pr_c],
                    "pixels": px,
                    "rate_pct": round(100.0 * ratio, 2),
                })
    top_confusions.sort(key=lambda x: -x["pixels"])

    lighting_summary = {}
    for b_key, b_data in light_buckets.items():
        ms = b_data["metrics"].summarize()
        bs = b_data["bf1"].summarize()
        lighting_summary[b_key] = {
            "label": b_data["label"],
            "all_image_count": b_data["all_count"],
            "all_mean_coverage_pct": round(float(np.mean(b_data["all_covs"])), 2) if b_data["all_covs"] else None,
            "matched_image_count": ms["image_count"],
            "mean_coverage_pct": round(float(np.mean(b_data["covs"])), 2) if b_data["covs"] else None,
            "mean_agree_pct": round(float(np.mean(b_data["agrees"])), 2) if b_data["agrees"] else None,
            "miou_labeled": ms["miou"],
            "mean_bf1": bs["mean_bf1"],
        }

    ignore_breakdown = {
        "matched_total_pixels": matched_total_px,
        "both_valid_pct": round(100.0 * both_valid_px / max(1, matched_total_px), 2),
        "both_ignore_pct": round(100.0 * both_ignore_px / max(1, matched_total_px), 2),
        "student_omitted_on_gt_valid_pct": round(100.0 * student_ignore_gt_valid_px / max(1, matched_total_px), 2),
        "student_labeled_on_gt_ignore_pct": round(100.0 * student_valid_gt_ignore_px / max(1, matched_total_px), 2),
        "student_matched_ignore_pct": round(100.0 * (both_ignore_px + student_ignore_gt_valid_px) / max(1, matched_total_px), 2),
        "official_matched_ignore_pct": round(100.0 * (both_ignore_px + student_valid_gt_ignore_px) / max(1, matched_total_px), 2),
        "omitted_gt_class_breakdown": [
            {
                "class": CLASSES[i],
                "pixels": int(omitted_gt_class_px[i]),
                "share_of_omitted_pct": round(100.0 * omitted_gt_class_px[i] / max(1, student_ignore_gt_valid_px), 2),
            }
            for i in np.argsort(-omitted_gt_class_px)
            if omitted_gt_class_px[i] > 0
        ],
    }

    poly_stats = _load_polygon_stats(polygons_json)
    charts = _generate_comparison_charts(
        out_dir, dataset_label, len(results), matched_count, source_summary,
        per_class_table, cm, per_image, lighting_summary, ignore_breakdown, boundary_tolerance_px,
    )
    preview_paths = _export_visual_diff_panels(
        student_rows, official_masks_map, per_image, out_dir / "previews", worst_count=worst_previews, best_count=best_previews
    )

    csv_path = out_dir / "student_vs_bdd100k_per_class.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_table[0].keys()))
        w.writeheader()
        w.writerows(per_class_table)

    miou_all = float(np.mean(all_ious)) if all_ious else None
    all_cov_pct = round(100.0 * all_valid_px / max(1, all_total_px), 2)
    unique_non_aug_clips = len({r["clip_id"] for r in results if r["source_category"] != "extra_aug_cp"})

    payload = {
        "dataset_label": dataset_label,
        "student_image_count": len(results),
        "matched_official_count": matched_count,
        "unmatched_official_count": len(results) - matched_count,
        "unique_non_aug_clips": unique_non_aug_clips,
        "source_composition": source_summary,
        "val_leakage_check": {
            "exact_val_id_overlap": sorted(leaked_val_ids),
            "exact_val_sha256_overlap": sorted(leaked_val_shas),
            "val_clip_id_overlap": sorted(leaked_val_clips),
        },
        "overall_scores": {
            "all_student_coverage_pct": all_cov_pct,
            "matched_student_coverage_pct": round(100.0 - ignore_breakdown["student_matched_ignore_pct"], 2),
            "matched_official_coverage_pct": round(100.0 - ignore_breakdown["official_matched_ignore_pct"], 2),
            "miou_all_pixels_19": miou_all,
            "miou_labeled_only_19": summary_labeled["miou"] if summary_labeled else None,
            "pixel_accuracy_labeled": summary_labeled["pixel_accuracy"] if summary_labeled else None,
            "macc_labeled": summary_labeled["macc"] if summary_labeled else None,
            "group_miou_labeled": summary_labeled["group_miou"] if summary_labeled else None,
            "boundary_tolerance_px": boundary_tolerance_px,
            "mean_boundary_f1": summary_bf1["mean_bf1"] if summary_bf1 else None,
            "micro_boundary_f1": summary_bf1["micro_bf1"] if summary_bf1 else None,
            "annotated_classes_count": sum(1 for r in per_class_table if r["all_student_pixels"] > 0),
            "missing_classes": [r["class"] for r in per_class_table if r["all_student_pixels"] == 0],
        },
        "ignore_255_analysis": ignore_breakdown,
        "lighting_quality_analysis": lighting_summary,
        "polygon_stats": poly_stats,
        "top_confusions": top_confusions[:15],
        "per_class": per_class_table,
        "per_image": per_image,
        "charts": charts,
        "previews": preview_paths,
    }
    write_json(out_dir / "student_vs_bdd100k_summary.json", payload)
    md_path = _write_comparison_report_md(out_dir, payload)
    return payload, md_path


def _generate_comparison_charts(
    out_dir, dataset_label, total_n, matched_n, source_summary, per_class, cm, per_image, lighting_summary, ignore_bd, tol_px
):
    out_dir = Path(out_dir)
    saved = {}

    # Chart 0: Source Composition & Rare-Class Boost from Extra/Test/Copy-Paste
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=145)
    src_keys = list(source_summary.keys())
    src_labels = [f"{source_summary[k]['label']}\n(phủ {source_summary[k]['mean_coverage_pct']:.1f}%)" for k in src_keys]
    src_counts = [source_summary[k]["count"] for k in src_keys]
    src_cols = ["#2563eb", "#0d9488", "#f97316", "#8b5cf6", "#dc2626"]
    bars = ax1.bar(src_labels, src_counts, color=src_cols[: len(src_keys)], alpha=0.9)
    ax1.set_ylabel("Số lượng ảnh")
    ax1.set_title(f"Cấu trúc nguồn dữ liệu của {dataset_label} (Tổng = {total_n:,} ảnh)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(0, max(src_counts) * 1.18 if src_counts else 10)
    for b, v in zip(bars, src_counts):
        pct = 100.0 * v / max(1, total_n)
        ax1.text(b.get_x() + b.get_width() / 2, v + max(src_counts) * 0.02, f"{v:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)

    focus_classes = ["train", "motorcycle", "rider", "bicycle", "traffic light", "traffic sign", "wall", "fence", "bus", "truck"]
    y_fc = np.arange(len(focus_classes))
    left_acc = np.zeros(len(focus_classes), dtype=np.float64)
    for idx_s, sk in enumerate(src_keys):
        vals = np.array([source_summary[sk]["class_images_ge100px"].get(c, 0) for c in focus_classes], dtype=np.float64)
        ax2.barh(y_fc, vals, left=left_acc, color=src_cols[idx_s % len(src_cols)], alpha=0.9, label=source_summary[sk]["label"].replace("\n", " "))
        left_acc += vals
    ax2.set_yticks(y_fc)
    ax2.set_yticklabels(focus_classes, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Số ảnh chứa lớp (>= 100 pixel)")
    ax2.set_title("Đóng góp của từng nguồn vào các lớp Hiếm (Tail) & Khó")
    ax2.grid(axis="x", alpha=0.3)
    ax2.set_xlim(0, max(left_acc.max() * 1.16, 10))
    for yi, tot_v in zip(y_fc, left_acc):
        ax2.text(tot_v + max(left_acc.max() * 0.015, 0.3), yi, f"{int(tot_v)}", va="center", fontsize=8.5)
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    p0 = out_dir / "student_source_composition.png"
    fig.savefig(p0)
    plt.close(fig)
    saved["source_composition"] = p0.as_posix()

    # Chart 1: Distribution (All Student vs Matched Student vs Matched Official vs Val 10K) + Apples-to-Apples Area Bias
    order = sorted(range(len(per_class)), key=lambda i: -(per_class[i]["matched_official_pixel_pct"] or per_class[i]["all_student_pixel_pct"]))
    names = [per_class[i]["class"] for i in order]
    st_all_pct = [max(1e-4, per_class[i]["all_student_pixel_pct"]) for i in order]
    of_m_pct = [max(1e-4, per_class[i]["matched_official_pixel_pct"] or 1e-4) for i in order]
    va_pct = [max(1e-4, per_class[i]["val10k_pixel_pct"] or 1e-4) for i in order]
    bias = [per_class[i]["area_bias_pct"] if per_class[i]["area_bias_pct"] is not None else 0.0 for i in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.6), dpi=145)
    y = np.arange(len(names))
    h = 0.27
    ax1.barh(y - h, st_all_pct, height=h, color="#0d9488", label=f"Toàn bộ Mask HV ({total_n:,} ảnh)")
    ax1.barh(y, of_m_pct, height=h, color="#2563eb", label=f"BDD100K Chính thức ({matched_n:,} ảnh khớp)")
    if any(per_class[i]["val10k_pixel_pct"] is not None for i in order):
        ax1.barh(y + h, va_pct, height=h, color="#94a3b8", label="Toàn tập 10K Val (1.000 ảnh)")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Tỷ lệ pixel có nhãn (%, thang log)")
    ax1.set_title("So sánh phân phối 19 lớp: Học viên vs Chính thức vs 10K Val")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    bar_colors = ["#dc2626" if abs(b) >= 35 else ("#f59e0b" if abs(b) >= 15 else "#10b981") for b in bias]
    ax2.barh(y, bias, color=bar_colors, alpha=0.9)
    ax2.axvline(0, color="#0f172a", linewidth=1.0)
    ax2.axvline(-15, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax2.axvline(15, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel(f"Độ lệch diện tích trên đúng cùng {matched_n:,} ảnh khớp (%)")
    ax2.set_title("Độ lệch gán thừa (+) / gán thiếu (−) của Học viên theo từng lớp")
    ax2.grid(axis="x", alpha=0.3)
    bmin, bmax = min(bias) if bias else -20, max(bias) if bias else 20
    span = max(30.0, bmax - bmin)
    for yi, b in zip(y, bias):
        xpos = b + span * 0.015 if b >= 0 else b - span * 0.015
        ha = "left" if b >= 0 else "right"
        ax2.text(xpos, yi, f"{b:+.1f}%", va="center", ha=ha, fontsize=8)
    ax2.set_xlim(min(-25.0, bmin - span * 0.22), max(25.0, bmax + span * 0.22))
    fig.tight_layout()
    p1 = out_dir / "student_vs_official_distribution.png"
    fig.savefig(p1)
    plt.close(fig)
    saved["distribution"] = p1.as_posix()

    # Chart 2: Per-Class IoU (Labeled vs All) vs Boundary F1 + Precision-Recall Quadrant
    q_order = sorted(range(len(per_class)), key=lambda i: -(per_class[i]["iou_labeled_only"] or 0.0))
    q_names = [per_class[i]["class"] for i in q_order]
    iou_all = [100.0 * (per_class[i]["iou_all_pixels"] or 0.0) for i in q_order]
    iou_lab = [100.0 * (per_class[i]["iou_labeled_only"] or 0.0) for i in q_order]
    bf1_vals = [100.0 * (per_class[i]["boundary_f1"] or 0.0) for i in q_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.6), dpi=145)
    y = np.arange(len(q_names))
    h = 0.27
    ax1.barh(y - h, iou_lab, height=h, color="#2563eb", label="IoU vùng học viên đã vẽ (%)")
    ax1.barh(y, iou_all, height=h, color="#0ea5e9", label="IoU toàn ảnh (tính cả 255 bỏ sót) (%)")
    ax1.barh(y + h, bf1_vals, height=h, color="#f97316", label=f"Boundary F1 (@{tol_px}px — độ sắc đường biên) (%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(q_names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 108)
    ax1.set_xlabel("Điểm số (%)")
    ax1.set_title(f"Độ khớp vùng lõi (IoU) vs Độ sắc biên (Boundary F1) · {matched_n:,} ảnh khớp")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    tier_c = {"head": "#2563eb", "medium": "#0d9488", "tail": "#dc2626"}
    pts = []
    for r in per_class:
        prec, rec = r["precision_labeled"], r["recall_labeled"]
        if prec is None or rec is None:
            continue
        pts.append((100.0 * rec, 100.0 * prec, r["class"], tier_c[r["tier"]]))
    pts.sort(key=lambda t: (t[1], t[0]))
    placed = []
    for rx_v, px_v, cname, col in pts:
        ax2.scatter(rx_v, px_v, s=85, color=col, alpha=0.88, edgecolors="#0f172a", linewidths=0.6)
        dx, dy = 5, 3
        for prx, ppx in placed:
            if abs(rx_v - prx) < 6.0 and abs(px_v - ppx) < 4.5:
                dy -= 11
                dx = -4 if dx > 0 else 6
        placed.append((rx_v, px_v))
        ax2.annotate(cname, (rx_v, px_v), textcoords="offset points", xytext=(dx, dy), fontsize=8)
    ax2.plot([0, 100], [0, 100], linestyle="--", color="#94a3b8", linewidth=1.0)
    ax2.axvline(70, color="#cbd5e1", linestyle=":", linewidth=1.0)
    ax2.axhline(70, color="#cbd5e1", linestyle=":", linewidth=1.0)
    ax2.text(98, 12, "Vẽ rộng quá\n(Recall cao, Precision thấp)", ha="right", fontsize=8, color="#b45309")
    ax2.text(5, 93, "Vẽ thiếu / bỏ sót\n(Precision cao, Recall thấp)", ha="left", fontsize=8, color="#0369a1")
    ax2.set_xlim(0, 103)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("Recall vùng đã vẽ (%) — Mức độ bao phủ GT chính thức")
    ax2.set_ylabel("Precision vùng đã vẽ (%) — Độ chính xác khi học viên gán")
    ax2.set_title("Phân tích Precision vs Recall 19 lớp (Xanh: Head · Lục: Med · Đỏ: Tail)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    p2 = out_dir / "student_quality_per_class.png"
    fig.savefig(p2)
    plt.close(fig)
    saved["quality_per_class"] = p2.as_posix()

    # Chart 3: Normalized 19x19 Confusion Matrix Heatmap
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(100.0 * cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=(row_sums > 0))
    fig, ax = plt.subplots(figsize=(12.5, 10.5), dpi=145)
    im = ax.imshow(cm_pct, cmap="YlGnBu", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(CLASSES, fontsize=8.5)
    ax.set_xlabel("Nhãn học viên gán (Student Mask)", fontsize=10)
    ax.set_ylabel("Nhãn chuẩn BDD100K 10K (Official GT)", fontsize=10)
    ax.set_title(f"Ma trận nhầm lẫn chuẩn hóa 19×19 (%) · {dataset_label} ({matched_n:,} ảnh khớp GT)")
    for r_i in range(len(CLASSES)):
        for c_i in range(len(CLASSES)):
            val = cm_pct[r_i, c_i]
            if val >= 2.0:
                txt_c = "white" if val >= 55.0 else "#0f172a"
                ax.text(c_i, r_i, f"{val:.0f}", ha="center", va="center", fontsize=7.5, color=txt_c)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ pixel trên lớp GT (%)")
    fig.tight_layout()
    p3 = out_dir / "student_confusion_matrix.png"
    fig.savefig(p3)
    plt.close(fig)
    saved["confusion_matrix"] = p3.as_posix()

    # Chart 4: Per-Image Coverage vs Agreement Scatter + Lighting Quality Breakdown
    matched = [r for r in per_image if r["matched_official"] and r["agree_pct"] is not None]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=145)
    if matched:
        covs = [r["student_coverage_pct"] for r in matched]
        agrs = [r["agree_pct"] for r in matched]
        lums = [r["mean_luma"] for r in matched]
        sz = 26 if len(matched) > 250 else 55
        sc = ax1.scatter(covs, agrs, c=lums, cmap="plasma", s=sz, alpha=0.78, edgecolors="#0f172a", linewidths=0.35)
        cbar = fig.colorbar(sc, ax=ax1)
        cbar.set_label("Độ sáng trung bình ảnh (Luma 0–255)")
        ax1.axvline(float(np.median(covs)), color="#64748b", linestyle="--", linewidth=1.0, label=f"Trung vị phủ ({np.median(covs):.1f}%)")
        ax1.axhline(float(np.median(agrs)), color="#0d9488", linestyle="--", linewidth=1.0, label=f"Trung vị khớp ({np.median(agrs):.1f}%)")
        outliers = sorted(matched, key=lambda r: (r["agree_pct"], r["student_coverage_pct"]))[:6]
        for o in outliers:
            ax1.annotate(o["id"][:8], (o["student_coverage_pct"], o["agree_pct"]), textcoords="offset points", xytext=(5, -7), fontsize=7.5, color="#dc2626")
        ax1.set_xlabel("Độ phủ pixel đã gán của học viên (%)")
        ax1.set_ylabel("Độ khớp pixel với mask chính thức (%)")
        ax1.set_title(f"Phân tán từng ảnh ({len(matched):,} ảnh khớp GT · màu theo Độ sáng)")
        ax1.grid(alpha=0.3)
        ax1.legend(loc="lower left", fontsize=8)

    b_keys = ["dark_lt65", "twilight_65_95", "day_ge95"]
    b_labels = [
        f"{lighting_summary[k]['label']}\n(khớp={lighting_summary[k]['matched_image_count']} / tổng={lighting_summary[k]['all_image_count']})"
        for k in b_keys
    ]
    x = np.arange(len(b_keys))
    w = 0.25
    b_cov = [lighting_summary[k]["mean_coverage_pct"] or 0.0 for k in b_keys]
    b_miou = [100.0 * (lighting_summary[k]["miou_labeled"] or 0.0) for k in b_keys]
    b_bf1 = [100.0 * (lighting_summary[k]["mean_bf1"] or 0.0) for k in b_keys]
    ax2.bar(x - w, b_cov, width=w, color="#64748b", label="Độ phủ TB (%)")
    ax2.bar(x, b_miou, width=w, color="#2563eb", label="mIoU vùng vẽ (%)")
    ax2.bar(x + w, b_bf1, width=w, color="#f97316", label=f"Boundary F1 @{tol_px}px (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(b_labels, fontsize=8.3)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Điểm / Tỷ lệ (%)")
    ax2.set_title("Chất lượng gán nhãn học viên theo điều kiện ánh sáng")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)
    for xi, c_v, m_v, f_v in zip(x, b_cov, b_miou, b_bf1):
        ax2.text(xi - w, c_v + 1.5, f"{c_v:.1f}", ha="center", fontsize=8)
        ax2.text(xi, m_v + 1.5, f"{m_v:.1f}", ha="center", fontsize=8)
        ax2.text(xi + w, f_v + 1.5, f"{f_v:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    p4 = out_dir / "student_per_image_and_lighting.png"
    fig.savefig(p4)
    plt.close(fig)
    saved["per_image_and_lighting"] = p4.as_posix()

    # Chart 5: IGNORE (255) Overlap Anatomy + Omitted Classes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), dpi=145)
    cats = [
        "Cùng có nhãn\n(Học viên & GT)",
        "Cùng IGNORE 255\n(Nắp capo / void)",
        "Học viên bỏ 255\ntrên GT có nhãn",
        "Học viên vẽ trên\nvùng GT=255",
    ]
    vals = [
        ignore_bd["both_valid_pct"],
        ignore_bd["both_ignore_pct"],
        ignore_bd["student_omitted_on_gt_valid_pct"],
        ignore_bd["student_labeled_on_gt_ignore_pct"],
    ]
    cols = ["#10b981", "#64748b", "#f59e0b", "#38bdf8"]
    bars = ax1.bar(cats, vals, color=cols, alpha=0.9)
    ax1.set_ylabel("Tỷ lệ trên tổng pixel (%)")
    ax1.set_title(f"Giải phẫu vùng gán nhãn vs IGNORE (255) · {matched_n:,} ảnh khớp")
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f}%", ha="center", fontsize=9)
    ax1.set_ylim(0, max(vals) + 14)

    om_list = ignore_bd["omitted_gt_class_breakdown"][:10]
    if om_list:
        om_names = [x["class"] for x in om_list]
        om_shares = [x["share_of_omitted_pct"] for x in om_list]
        y2 = np.arange(len(om_names))
        ax2.barh(y2, om_shares, color="#f59e0b", alpha=0.9)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(om_names, fontsize=9)
        ax2.invert_yaxis()
        ax2.set_xlabel("Tỷ trọng trong tổng pixel bị học viên để 255 (%)")
        ax2.set_title("Top 10 lớp BDD100K bị bỏ sót vào vùng IGNORE (255)")
        ax2.grid(axis="x", alpha=0.3)
        ax2.set_xlim(0, max(om_shares) * 1.18)
        for yi, sv in zip(y2, om_shares):
            ax2.text(sv + 0.5, yi, f"{sv:.1f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    p5 = out_dir / "student_ignore_anatomy.png"
    fig.savefig(p5)
    plt.close(fig)
    saved["ignore_anatomy"] = p5.as_posix()

    return saved


def _export_visual_diff_panels(student_rows, official_masks_map, per_image, preview_dir, worst_count=6, best_count=2):
    matched = [r for r in per_image if r["matched_official"] and r["agree_pct"] is not None]
    if not matched or (worst_count <= 0 and best_count <= 0):
        return []
    preview_dir = Path(preview_dir)
    if preview_dir.exists():
        shutil.rmtree(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    row_by_id = {r["id"].lower(): r for r in student_rows}

    ranked = sorted(matched, key=lambda x: (x["agree_pct"], x["student_coverage_pct"]))
    chosen = [("worst", item) for item in ranked[:worst_count]]
    if best_count > 0:
        best_items = [x for x in reversed(ranked[-best_count:]) if x["id"] not in {c[1]["id"] for c in chosen}]
        chosen.extend(("best", item) for item in best_items)

    out_paths = []
    for tag, item in chosen:
        row = row_by_id[item["id"]]
        img = open_image(row["image"])
        st_mask = read_mask(row["mask"], img.size)
        off_mask = read_mask(official_masks_map[item["id"]][0], img.size)

        panels = [
            ("1. Anh goc (RGB)", img),
            (f"2. Mask hoc vien (phu {item['student_coverage_pct']:.1f}%)", _render_overlay(img, st_mask)),
            (f"3. BDD100K chinh thuc (phu {item['official_coverage_pct']:.1f}%)", _render_overlay(img, off_mask)),
            (f"4. Sai lech (Khop {item['agree_pct']:.1f}% | BF1 {item['image_bf1'] or 0:.1f}%)", _render_error_map(img, st_mask, off_mask)),
        ]
        w_tile = 360
        h_tile = max(1, round(img.height * w_tile / img.width))
        canvas = Image.new("RGB", (w_tile * len(panels), h_tile + 48), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        for i_p, (title, pimg) in enumerate(panels):
            draw.text((i_p * w_tile + 8, 8), title, fill=(248, 250, 252))
            canvas.paste(pimg.resize((w_tile, h_tile), Image.Resampling.LANCZOS), (i_p * w_tile, 28))
        footer = (
            f"ID: {item['id']} | Luma: {item['mean_luma']:.1f} | "
            f"Xanh=Khop · Do=Nham lop · Vang=Bo sot 255 · XanhDuong=Ve tren GT=255"
        )
        draw.text((10, h_tile + 31), footer, fill=(148, 163, 184))
        out_p = preview_dir / f"{tag}_{item['id']}.png"
        canvas.save(out_p)
        out_paths.append(out_p.as_posix())
    return out_paths


def _write_comparison_report_md(out_dir, payload):
    ov = payload["overall_scores"]
    ig = payload["ignore_255_analysis"]
    lk = payload["val_leakage_check"]
    tol = ov["boundary_tolerance_px"]

    lines = [
        f"# M33 v3 · EDA Chuyên Sâu: Mask Học Viên (`{payload['dataset_label']}`) vs BDD100K Chính Thức",
        "",
        "## 1. Tổng quan bộ dữ liệu & Kiểm tra chống rò rỉ 3 lớp",
        "",
        "| Chỉ số kiểm toán | Giá trị | Nhận xét kỹ thuật |",
        "|---|---:|---|",
        f"| Tổng ảnh mask học viên | **{payload['student_image_count']:,}** ảnh (`{payload['unique_non_aug_clips']:,}` clip gốc) | Khớp GT chính thức `10k/train`: **{payload['matched_official_count']:,}** · Ngoài GT: **{payload['unmatched_official_count']:,}** |",
        f"| Rò rỉ sang `10k/val` (3 lớp) | **`{len(lk['exact_val_id_overlap'])}` ID · `{len(lk['exact_val_sha256_overlap'])}` SHA-256 · `{len(lk['val_clip_id_overlap'])}` clip** | Xác minh `train ∩ val = 0` trên toàn bộ `{payload['student_image_count']:,}` ảnh |",
        f"| Độ phủ pixel (`!= 255`) | Toàn bộ: **{ov['all_student_coverage_pct']:.2f}%** · Trên {payload['matched_official_count']:,} ảnh khớp: **HV {ov['matched_student_coverage_pct']:.2f}% vs GT {ov['matched_official_coverage_pct']:.2f}%** | Bỏ sót `255` trên GT: `{ig['student_omitted_on_gt_valid_pct']:.2f}%` · Vẽ trên GT=`255`: `{ig['student_labeled_on_gt_ignore_pct']:.2f}%` |",
        f"| Độ bao phủ lớp | **{ov['annotated_classes_count']}/19** lớp | Thiếu hoàn toàn: `{', '.join(ov['missing_classes']) or 'Không có (đủ 19/19 lớp!)'}` |",
        f"| **mIoU toàn ảnh (19 lớp · trên {payload['matched_official_count']:,} ảnh khớp)** | **{100 * (ov['miou_all_pixels_19'] or 0):.2f}%** | Tính cả pixel học viên bỏ sót (`255`) là miss |",
        f"| **mIoU vùng học viên đã vẽ (19 lớp)** | **{100 * (ov['miou_labeled_only_19'] or 0):.2f}%** | Pixel Acc: **{100 * (ov['pixel_accuracy_labeled'] or 0):.2f}%** · mAcc: **{100 * (ov['macc_labeled'] or 0):.2f}%** |",
        f"| mIoU theo 3 tầng (Head / Medium / Tail) | **Head {100 * (ov['group_miou_labeled']['head'] or 0):.1f}% · Med {100 * (ov['group_miou_labeled']['medium'] or 0):.1f}% · Tail {100 * (ov['group_miou_labeled']['tail'] or 0):.1f}%** | So sánh trực tiếp độ sạch giữa lớp nền lớn và vật thể hiếm |",
        f"| **Boundary F1 (@{tol} px — độ sắc biên)** | **Mean {100 * (ov['mean_boundary_f1'] or 0):.2f}% · Micro {100 * (ov['micro_boundary_f1'] or 0):.2f}%** | Đo trực tiếp độ khớp đường biên so với mask chính thức |",
        "",
        "### Cấu trúc nguồn dữ liệu trong bộ học viên",
        "",
        "| Nguồn ảnh | Số ảnh | Tỷ trọng (%) | Độ phủ TB (%) | Độ sáng TB (Luma) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _k, s in payload["source_composition"].items():
        lbl_flat = s["label"].replace("\n", " ")
        lines.append(
            f"| {lbl_flat} | **{s['count']:,}** | {s['share_pct']:.1f}% | {s['mean_coverage_pct']:.2f}% | {s['mean_luma']:.1f} |"
        )

    lines += [
        "",
        "![Cấu trúc nguồn dữ liệu và đóng góp lớp hiếm](student_source_composition.png)",
        "",
        f"## 2. So sánh chi tiết 19 lớp (Toàn bộ {payload['student_image_count']:,} ảnh & Đối chiếu trực tiếp {payload['matched_official_count']:,} ảnh khớp GT)",
        "",
        "| Lớp | Tầng | Tổng ảnh HV | Pixel HV toàn bộ (%) | Lệch DT trên ảnh khớp (%) | IoU toàn ảnh | IoU vùng vẽ | Prec | Rec | BF1 @4px | Bỏ sót 255 (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["per_class"]:
        def _p(v):
            return "—" if v is None else f"{100 * v:.1f}%"
        bias_s = "—" if r["area_bias_pct"] is None else f"{r['area_bias_pct']:+.1f}%"
        lines.append(
            f"| `{r['class']}` | {r['tier']} | {r['all_student_images']:,} | {r['all_student_pixel_pct']:.3f}% | "
            f"{bias_s} | {_p(r['iou_all_pixels'])} | **{_p(r['iou_labeled_only'])}** | "
            f"{_p(r['precision_labeled'])} | {_p(r['recall_labeled'])} | {_p(r['boundary_f1'])} | {r['omitted_rate_pct']:.1f}% |"
        )

    lines += [
        "",
        "![So sánh phân phối 19 lớp và độ lệch diện tích](student_vs_official_distribution.png)",
        "",
        "![So sánh IoU vùng lõi vs Boundary F1 và Precision-Recall](student_quality_per_class.png)",
        "",
        "## 3. Ma trận nhầm lẫn 19×19 & Top cặp nhầm lẫn hệ thống",
        "",
        "| Nhãn chuẩn BDD100K | Học viên gán nhầm thành | Số pixel nhầm | Tỷ lệ trên lớp chuẩn |",
        "|---|---|---:|---:|",
    ]
    for c in payload["top_confusions"][:12]:
        lines.append(f"| `{c['official_class']}` | `{c['student_class']}` | {c['pixels']:,} | **{c['rate_pct']:.1f}%** |")

    lines += [
        "",
        "![Ma trận nhầm lẫn 19x19](student_confusion_matrix.png)",
        "",
        "## 4. Chất lượng theo điều kiện ánh sáng & Giải phẫu vùng `IGNORE (255)`",
        "",
        "| Nhóm độ sáng ảnh | Tổng ảnh HV | Ảnh khớp GT | Độ phủ TB (%) | Độ khớp TB (%) | mIoU vùng vẽ | Boundary F1 @4px |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("dark_lt65", "twilight_65_95", "day_ge95"):
        ls = payload["lighting_quality_analysis"][k]
        m_s = "—" if ls["miou_labeled"] is None else f"{100 * ls['miou_labeled']:.2f}%"
        b_s = "—" if ls["mean_bf1"] is None else f"{100 * ls['mean_bf1']:.2f}%"
        cov_s = "—" if ls["mean_coverage_pct"] is None else f"{ls['mean_coverage_pct']:.1f}%"
        agr_s = "—" if ls["mean_agree_pct"] is None else f"{ls['mean_agree_pct']:.1f}%"
        lines.append(
            f"| {ls['label']} | {ls['all_image_count']:,} | {ls['matched_image_count']:,} | {cov_s} | {agr_s} | **{m_s}** | {b_s} |"
        )

    lines += [
        "",
        f"- **Giải phẫu vùng `255` (trên {payload['matched_official_count']:,} ảnh khớp GT)**: "
        f"Cùng có nhãn = **{ig['both_valid_pct']}%** · Cùng `255` = **{ig['both_ignore_pct']}%** · "
        f"Học viên bỏ `255` trên GT có nhãn = **{ig['student_omitted_on_gt_valid_pct']}%** · "
        f"Học viên vẽ trên vùng GT=`255` = **{ig['student_labeled_on_gt_ignore_pct']}%**.",
        "",
        "![Phân tán từng ảnh và chất lượng theo độ sáng](student_per_image_and_lighting.png)",
        "",
        "![Giải phẫu vùng IGNORE 255](student_ignore_anatomy.png)",
        "",
        "## 5. Top 10 ảnh có độ khớp thấp nhất (Cần rà soát lỗi nhãn học viên hoặc nhãn gốc)",
        "",
        "| ID ảnh | Độ sáng (Luma) | Phủ HV (%) | Phủ GT (%) | Độ khớp (%) | mIoU ảnh (%) | BF1 ảnh (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    worst10 = sorted(
        [r for r in payload["per_image"] if r["matched_official"] and r["agree_pct"] is not None],
        key=lambda r: (r["agree_pct"], r["student_coverage_pct"]),
    )[:10]
    for r in worst10:
        lines.append(
            f"| `{r['id']}` | {r['mean_luma']:.1f} | {r['student_coverage_pct']:.1f}% | "
            f"{r['official_coverage_pct']:.1f}% | **{r['agree_pct']:.1f}%** | "
            f"{r['image_miou_labeled']:.1f}% | {r['image_bf1']:.1f}% |"
        )

    if payload["previews"]:
        lines += ["", "## 6. Ảnh đối chiếu trực quan 4 cột (Gốc | Học viên | Chính thức | Bản đồ Sai lệch)", ""]
        for p in payload["previews"]:
            rel = Path(p).relative_to(out_dir).as_posix()
            lines.append(f"- [{Path(p).name}]({rel})")

    md_path = out_dir / "student_vs_bdd100k_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
