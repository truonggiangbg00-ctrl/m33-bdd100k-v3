"""Full BDD100K 10K Exploratory Data Analysis (EDA), chart generation, and targeted annotation candidate selection."""

import csv
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from m33.core.config import resolve_path, write_json
from m33.core.labels import CLASS_GROUPS, CLASS_TO_ID, CLASSES, CLASSES_VI, IGNORE
from m33.data.dataset import IMAGE_EXTENSIONS, extract_clip_id, normalize_image_id
from m33.data.tags import SURFACE_ORDER, TIMEOFDAY_ORDER, WEATHER_ORDER

try:
    import cv2
except ImportError:
    cv2 = None


def _scan_one_sample(args):
    """Fast thread-safe scan of one image (+ optional official mask)."""
    img_id, img_path, mask_path, expected_wh = args
    num_cls = len(CLASSES)
    rec = {
        "id": img_id,
        "clip_id": extract_clip_id(img_id),
        "img_ok": True,
        "size_wh": None,
        "size_anomaly": False,
        "exif_orientation": 1,
        "mean_luma": None,
        "mean_sat": None,
        "has_mask": mask_path is not None,
        "mask_ok": True,
        "mask_size_mismatch": False,
        "invalid_label_ids": [],
        "ignore_pct": None,
        "class_pixels": None,
    }

    try:
        with Image.open(img_path) as im:
            rec["size_wh"] = [int(im.size[0]), int(im.size[1])]
            rec["size_anomaly"] = tuple(im.size) != tuple(expected_wh)
            exif = im.getexif()
            if exif and 274 in exif:
                rec["exif_orientation"] = int(exif[274])
            # Fast downsampled RGB for lighting/saturation profile
            thumb = im.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR)
            rgb = np.asarray(thumb, dtype=np.float32)
            luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            cmax = rgb.max(axis=2)
            cmin = rgb.min(axis=2)
            sat = np.divide(cmax - cmin, cmax, out=np.zeros_like(cmax), where=(cmax > 1.0))
            rec["mean_luma"] = round(float(luma.mean()), 2)
            rec["mean_sat"] = round(float(sat.mean()), 4)
    except Exception:
        rec["img_ok"] = False

    if mask_path is not None:
        try:
            if cv2 is not None:
                arr = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if arr is None or arr.ndim != 2:
                    raise ValueError("Invalid mask array")
                m_wh = (int(arr.shape[1]), int(arr.shape[0]))
            else:
                with Image.open(mask_path) as mk:
                    m_wh = mk.size
                    arr = np.asarray(mk, dtype=np.uint8)
            if rec["size_wh"] is not None and tuple(rec["size_wh"]) != m_wh:
                rec["mask_size_mismatch"] = True
            counts = np.bincount(arr.ravel(), minlength=256)
            bad_ids = [int(i) for i in range(num_cls, 255) if counts[i] > 0]
            rec["invalid_label_ids"] = bad_ids
            rec["ignore_pct"] = round(float(100.0 * counts[IGNORE] / max(1, arr.size)), 2)
            rec["class_pixels"] = counts[:num_cls].astype(np.int64)
        except Exception:
            rec["mask_ok"] = False

    return rec


def _scan_split(bdd_root, split_name, expected_wh=(1280, 720), has_masks=True, workers=None):
    img_dir = bdd_root / "images" / "10k" / split_name
    msk_dir = bdd_root / "labels" / "sem_seg" / "masks" / split_name if has_masks else None

    imgs = {
        p.stem.lower(): p
        for p in sorted(img_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    } if img_dir.is_dir() else {}

    msks = {
        normalize_image_id(p.name): p
        for p in sorted(msk_dir.glob("*.png"))
    } if (msk_dir is not None and msk_dir.is_dir()) else {}

    unmatched_imgs = sorted(set(imgs) - set(msks)) if has_masks else []
    unmatched_msks = sorted(set(msks) - set(imgs)) if has_masks else []

    tasks = [(img_id, imgs[img_id], msks.get(img_id) if has_masks else None, expected_wh) for img_id in sorted(imgs)]
    n_workers = workers or min(8, max(2, (os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        records = list(pool.map(_scan_one_sample, tasks))

    num_cls = len(CLASSES)
    total_cls_px = np.zeros(num_cls, dtype=np.int64)
    img_presence = np.zeros(num_cls, dtype=np.int64)
    ignore_pcts = []
    lumas, sats = [], []
    size_anomalies, exif_anomalies, mask_mismatch, bad_mask_ids, corrupted = [], [], [], [], []
    clip_counts = Counter()

    for r in records:
        clip_counts[r["clip_id"]] += 1
        if not r["img_ok"] or (r["has_mask"] and not r["mask_ok"]):
            corrupted.append(r["id"])
        if r["size_anomaly"]:
            size_anomalies.append({"id": r["id"], "size_wh": r["size_wh"]})
        if r["exif_orientation"] != 1:
            exif_anomalies.append({"id": r["id"], "orientation": r["exif_orientation"]})
        if r["mask_size_mismatch"]:
            mask_mismatch.append(r["id"])
        if r["invalid_label_ids"]:
            bad_mask_ids.append({"id": r["id"], "invalid_ids": r["invalid_label_ids"]})
        if r["mean_luma"] is not None:
            lumas.append(r["mean_luma"])
            sats.append(r["mean_sat"])
        if r["class_pixels"] is not None:
            total_cls_px += r["class_pixels"]
            img_presence += (r["class_pixels"] > 0).astype(np.int64)
            ignore_pcts.append(r["ignore_pct"])

    total_labeled_px = int(total_cls_px.sum())
    n_masked = len(ignore_pcts)
    per_class = {}
    for idx, name in enumerate(CLASSES):
        px = int(total_cls_px[idx])
        pres = int(img_presence[idx])
        per_class[name] = {
            "id": idx,
            "name_vi": CLASSES_VI[name],
            "pixels": px,
            "pixel_pct": round(float(100.0 * px / max(1, total_labeled_px)), 4) if has_masks else None,
            "image_count": pres if has_masks else None,
            "image_pct": round(float(100.0 * pres / max(1, n_masked)), 2) if has_masks else None,
        }

    present_px = [int(x) for x in total_cls_px if x > 0]
    imbalance_ratio = round(float(max(present_px) / max(1, min(present_px))), 1) if present_px else None

    group_px_pct = {}
    if has_masks and total_labeled_px > 0:
        for grp, cnames in CLASS_GROUPS.items():
            g_px = sum(int(total_cls_px[CLASS_TO_ID[c]]) for c in cnames)
            group_px_pct[grp] = round(float(100.0 * g_px / total_labeled_px), 2)

    luma_arr = np.array(lumas, dtype=np.float32) if lumas else np.array([], dtype=np.float32)
    sat_arr = np.array(sats, dtype=np.float32) if sats else np.array([], dtype=np.float32)
    ign_arr = np.array(ignore_pcts, dtype=np.float32) if ignore_pcts else np.array([], dtype=np.float32)

    summary = {
        "split": split_name,
        "image_count": len(imgs),
        "mask_count": len(msks) if has_masks else 0,
        "unmatched_images": unmatched_imgs,
        "unmatched_masks": unmatched_msks,
        "corrupted_files": corrupted,
        "size_anomalies": size_anomalies,
        "exif_orientation_anomalies": exif_anomalies,
        "mask_size_mismatches": mask_mismatch,
        "invalid_label_id_masks": bad_mask_ids,
        "unique_clips": len(clip_counts),
        "multi_frame_clips": sum(1 for c in clip_counts.values() if c > 1),
        "max_frames_per_clip": max(clip_counts.values()) if clip_counts else 0,
        "lighting_profile": {
            "mean_luma": round(float(luma_arr.mean()), 2) if luma_arr.size else None,
            "p10_luma": round(float(np.percentile(luma_arr, 10)), 2) if luma_arr.size else None,
            "p50_luma": round(float(np.percentile(luma_arr, 50)), 2) if luma_arr.size else None,
            "p90_luma": round(float(np.percentile(luma_arr, 90)), 2) if luma_arr.size else None,
            "dark_like_lt65_count": int((luma_arr < 65.0).sum()) if luma_arr.size else 0,
            "twilight_65_95_count": int(((luma_arr >= 65.0) & (luma_arr < 95.0)).sum()) if luma_arr.size else 0,
            "daylight_ge95_count": int((luma_arr >= 95.0).sum()) if luma_arr.size else 0,
            "low_sat_bright_count": int(((luma_arr >= 120.0) & (sat_arr < 0.14)).sum()) if luma_arr.size else 0,
        },
        "ignore_profile": {
            "mean_ignore_pct": round(float(ign_arr.mean()), 2) if ign_arr.size else None,
            "median_ignore_pct": round(float(np.median(ign_arr)), 2) if ign_arr.size else None,
            "p95_ignore_pct": round(float(np.percentile(ign_arr, 95)), 2) if ign_arr.size else None,
            "images_gt30pct_ignore": int((ign_arr > 30.0).sum()) if ign_arr.size else 0,
        } if has_masks else None,
        "total_labeled_pixels": total_labeled_px if has_masks else None,
        "imbalance_ratio_max_min": imbalance_ratio,
        "group_pixel_pct": group_px_pct,
        "classes": per_class,
    }
    return summary, records, clip_counts


def _save_eda_charts(out_dir, train_sum, val_sum, val_tag_counts, train_recs, val_recs, test_recs):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution chart (pixel % log scale + image presence %)
    cls_names = list(CLASSES)
    order = sorted(range(len(cls_names)), key=lambda i: -(train_sum["classes"][cls_names[i]]["pixel_pct"] or 0.0))
    ordered_names = [cls_names[i] for i in order]
    tr_px = [max(1e-4, train_sum["classes"][c]["pixel_pct"] or 0.0) for c in ordered_names]
    va_px = [max(1e-4, val_sum["classes"][c]["pixel_pct"] or 0.0) for c in ordered_names]
    tr_img = [train_sum["classes"][c]["image_pct"] or 0.0 for c in ordered_names]
    va_img = [val_sum["classes"][c]["image_pct"] or 0.0 for c in ordered_names]

    tier_color = {}
    for c in CLASS_GROUPS["head"]:
        tier_color[c] = "#2563eb"
    for c in CLASS_GROUPS["medium"]:
        tier_color[c] = "#0d9488"
    for c in CLASS_GROUPS["tail"]:
        tier_color[c] = "#dc2626"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), dpi=140)
    y = np.arange(len(ordered_names))
    h = 0.38
    ax1.barh(y - h / 2, tr_px, height=h, color=[tier_color[c] for c in ordered_names], alpha=0.90, label="10K Train (7.000)")
    ax1.barh(y + h / 2, va_px, height=h, color="#94a3b8", alpha=0.85, label="10K Val (1.000)")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(ordered_names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Tỷ lệ pixel trên tổng pixel có nhãn (%, thang log)")
    ax1.set_title("Phân phối Pixel 19 lớp (Xanh: Head · Lục: Medium · Đỏ: Tail)")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.barh(y - h / 2, tr_img, height=h, color=[tier_color[c] for c in ordered_names], alpha=0.90, label="10K Train (7.000)")
    ax2.barh(y + h / 2, va_img, height=h, color="#94a3b8", alpha=0.85, label="10K Val (1.000)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(ordered_names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Tỷ lệ ảnh có xuất hiện lớp (%)")
    ax2.set_title("Tần suất xuất hiện theo ảnh (19 lớp BDD100K 10K)")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    p_cls = out_dir / "class_distribution.png"
    fig.savefig(p_cls)
    plt.close(fig)

    # 2. Verified condition tags on 10K Val
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=140)
    specs = [
        ("Ánh sáng (timeofday)", val_tag_counts["timeofday"], ["#f59e0b", "#6366f1", "#1e293b", "#94a3b8"]),
        ("Mặt đường (surface)", val_tag_counts["surface"], ["#10b981", "#0284c7", "#94a3b8"]),
        ("Thời tiết (weather)", val_tag_counts["weather"], ["#3b82f6", "#64748b", "#0ea5e9", "#8b5cf6", "#94a3b8"]),
    ]
    for ax, (title, counts_dict, colors) in zip(axes, specs):
        keys = [k for k, v in counts_dict.items() if v > 0]
        vals = [counts_dict[k] for k in keys]
        bars = ax.bar(keys, vals, color=colors[: len(keys)], alpha=0.9)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("Số ảnh")
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, str(v), ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    p_cond = out_dir / "val_conditions.png"
    fig.savefig(p_cond)
    plt.close(fig)

    # 3. Brightness histogram across train / val / test
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=140)
    bins = np.linspace(0, 255, 42)
    for label, recs, color in [
        ("10K Train (7.000)", train_recs, "#2563eb"),
        ("10K Val (1.000)", val_recs, "#0d9488"),
        ("10K Test (2.000)", test_recs, "#f97316"),
    ]:
        vals = [r["mean_luma"] for r in recs if r["mean_luma"] is not None]
        if vals:
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=2.0, label=label, color=color)
    ax.axvline(65, color="#1e293b", linestyle="--", alpha=0.6, label="Ngưỡng tối / đêm (< 65)")
    ax.axvline(95, color="#64748b", linestyle=":", alpha=0.6, label="Ngưỡng hoàng hôn (< 95)")
    ax.set_xlabel("Độ sáng trung bình ảnh (Luminance 0–255)")
    ax.set_ylabel("Mật độ phân phối")
    ax.set_title("So sánh phân phối độ sáng giữa Train / Val / Test (BDD100K 10K)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p_luma = out_dir / "brightness_profile.png"
    fig.savefig(p_luma)
    plt.close(fig)

    return [p_cls.as_posix(), p_cond.as_posix(), p_luma.as_posix()]


def run_full_eda(cfg, tags_map, out_dir=None):
    """Run comprehensive EDA across all BDD100K 10K splits and write JSON, CSV, PNG charts, and Markdown report."""
    bdd_root = resolve_path(cfg["data"]["bdd10k_root"])
    expected_wh = tuple(cfg.get("eda", {}).get("expected_image_size", (1280, 720)))
    out_dir = resolve_path(out_dir or cfg.get("eda", {}).get("reports_dir", "reports/eda"))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_sum, train_recs, train_clips = _scan_split(bdd_root, "train", expected_wh=expected_wh, has_masks=True)
    val_sum, val_recs, val_clips = _scan_split(bdd_root, "val", expected_wh=expected_wh, has_masks=True)
    test_sum, test_recs, test_clips = _scan_split(bdd_root, "test", expected_wh=expected_wh, has_masks=False)

    # Cross-split clip overlap analysis
    tr_clip_set, va_clip_set, te_clip_set = set(train_clips), set(val_clips), set(test_clips)
    cross_clips = {
        "train_val_shared_clips": len(tr_clip_set & va_clip_set),
        "train_val_sample_clips": sorted(tr_clip_set & va_clip_set)[:15],
        "train_val_affected_train_images": sum(train_clips[c] for c in (tr_clip_set & va_clip_set)),
        "train_test_shared_clips": len(tr_clip_set & te_clip_set),
        "val_test_shared_clips": len(va_clip_set & te_clip_set),
    }

    # Verified Val condition tag breakdown
    excluded = {x.lower() for x in cfg["data"].get("excluded_val_ids", [])}
    val_valid_ids = [r["id"] for r in val_recs if r["id"] not in excluded and not r["mask_size_mismatch"]]
    val_tag_counts = {
        "tagged_count": sum(1 for i in val_valid_ids if i in tags_map),
        "untagged_count": sum(1 for i in val_valid_ids if i not in tags_map),
        "timeofday": {k: 0 for k in TIMEOFDAY_ORDER},
        "surface": {k: 0 for k in SURFACE_ORDER},
        "weather": {k: 0 for k in WEATHER_ORDER},
    }
    for img_id in val_valid_ids:
        t = tags_map.get(img_id, {})
        val_tag_counts["timeofday"][t.get("timeofday", "unknown")] += 1
        val_tag_counts["surface"][t.get("surface", "unknown")] += 1
        val_tag_counts["weather"][t.get("weather", "unknown")] += 1

    charts = _save_eda_charts(out_dir, train_sum, val_sum, val_tag_counts, train_recs, val_recs, test_recs)

    # Save per-class CSV
    csv_path = out_dir / "per_class_stats.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "id", "class", "class_vi", "tier",
            "train_pixels", "train_pixel_pct", "train_images", "train_image_pct",
            "val_pixels", "val_pixel_pct", "val_images", "val_image_pct",
        ])
        tier_of = {c: grp for grp, lst in CLASS_GROUPS.items() for c in lst}
        for idx, cname in enumerate(CLASSES):
            tr_c = train_sum["classes"][cname]
            va_c = val_sum["classes"][cname]
            w.writerow([
                idx, cname, CLASSES_VI[cname], tier_of[cname],
                tr_c["pixels"], tr_c["pixel_pct"], tr_c["image_count"], tr_c["image_pct"],
                va_c["pixels"], va_c["pixel_pct"], va_c["image_count"], va_c["image_pct"],
            ])

    # Save compact train image index for fast targeted annotation candidate selection
    train_index = []
    for r in train_recs:
        if not r["img_ok"] or not r["mask_ok"] or r["mask_size_mismatch"] or r["class_pixels"] is None:
            continue
        train_index.append({
            "id": r["id"],
            "clip_id": r["clip_id"],
            "mean_luma": r["mean_luma"],
            "mean_sat": r["mean_sat"],
            "ignore_pct": r["ignore_pct"],
            "class_pixels": [int(x) for x in r["class_pixels"]],
        })
    write_json(out_dir / "train_image_index.json", {
        "val_clip_ids": sorted(va_clip_set),
        "records": train_index,
    })

    summary = {
        "dataset": "BDD100K 10K (sem_seg)",
        "expected_image_size_wh": list(expected_wh),
        "splits": {
            "train": train_sum,
            "val": val_sum,
            "test": test_sum,
        },
        "cross_split_clip_overlap": cross_clips,
        "val_verified_conditions": val_tag_counts,
        "charts": charts,
    }
    write_json(out_dir / "eda_summary.json", summary)

    # Generate concise Markdown EDA report
    md_lines = [
        "# M33 v3 · Báo Cáo Phân Tích Dữ Liệu Khám Phá (EDA — BDD100K 10K)",
        "",
        "## 1. Kiểm kê toàn vẹn dữ liệu",
        "",
        "| Tập dữ liệu | Ảnh | Mask chính thức | Clip video duy nhất | Ảnh lỗi / hỏng | Lệch kích thước | Lệch EXIF | Lệch ảnh–mask |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_key in ("train", "val", "test"):
        s = summary["splits"][s_key]
        md_lines.append(
            f"| `10k/{s_key}` | {s['image_count']:,} | {s['mask_count']:,} | {s['unique_clips']:,} | "
            f"{len(s['corrupted_files'])} | {len(s['size_anomalies'])} | {len(s['exif_orientation_anomalies'])} | "
            f"{len(s['mask_size_mismatches'])} |"
        )

    md_lines += [
        "",
        "## 2. Phân tích rò rỉ chuỗi video (`clip_id = id.split('-')[0]`)",
        f"- **Số clip chung giữa `10k/train` và `10k/val`**: **{cross_clips['train_val_shared_clips']}** clip "
        f"(ảnh hưởng **{cross_clips['train_val_affected_train_images']}** ảnh trong `10k/train` — cần loại khỏi ứng viên gán nhãn mới để giữ 0% rò rỉ clip!).",
        f"- Số clip chung giữa `10k/train` và `10k/test`: **{cross_clips['train_test_shared_clips']}** clip.",
        f"- Số clip chung giữa `10k/val` và `10k/test`: **{cross_clips['val_test_shared_clips']}** clip.",
        "",
        "## 3. Phân phối 19 lớp & Mức độ mất cân bằng",
        f"- **Tỷ lệ mất cân bằng max/min (`10k/train`)**: **{train_sum['imbalance_ratio_max_min']:,.1f}×** | "
        f"**(`10k/val`)**: **{val_sum['imbalance_ratio_max_min']:,.1f}×**.",
        f"- **Tỷ trọng pixel theo 3 tầng (`10k/train`)**: "
        f"Head = **{train_sum['group_pixel_pct']['head']}%** · "
        f"Medium = **{train_sum['group_pixel_pct']['medium']}%** · "
        f"Tail/Rare = **{train_sum['group_pixel_pct']['tail']}%**.",
        f"- **Tỷ lệ pixel `IGNORE (255)` trung bình**: Train = **{train_sum['ignore_profile']['mean_ignore_pct']}%** "
        f"(trung vị `{train_sum['ignore_profile']['median_ignore_pct']}%`), "
        f"Val = **{val_sum['ignore_profile']['mean_ignore_pct']}%**.",
        "",
        "| ID | Lớp | Tầng | Train Pixel (%) | Train Ảnh (%) | Val Pixel (%) | Val Ảnh (%) |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    tier_of = {c: grp for grp, lst in CLASS_GROUPS.items() for c in lst}
    for idx, cname in enumerate(CLASSES):
        tr_c = train_sum["classes"][cname]
        va_c = val_sum["classes"][cname]
        md_lines.append(
            f"| {idx} | `{cname}` ({CLASSES_VI[cname]}) | {tier_of[cname]} | "
            f"{tr_c['pixel_pct']:.3f}% | {tr_c['image_pct']:.1f}% ({tr_c['image_count']:,}) | "
            f"{va_c['pixel_pct']:.3f}% | {va_c['image_pct']:.1f}% ({va_c['image_count']:,}) |"
        )

    lp_tr = train_sum["lighting_profile"]
    lp_va = val_sum["lighting_profile"]
    md_lines += [
        "",
        "## 4. Phân phối điều kiện ánh sáng & thời tiết",
        f"- **10K Train (ước lượng độ sáng)**: Tối/đêm (`luma < 65`) = **{lp_tr['dark_like_lt65_count']:,}** ảnh · "
        f"Hoàng hôn (`65–95`) = **{lp_tr['twilight_65_95_count']:,}** · "
        f"Sáng ngày (`>= 95`) = **{lp_tr['daylight_ge95_count']:,}** · "
        f"Sáng ít bão hòa / giống tuyết-sương = **{lp_tr['low_sat_bright_count']:,}**.",
        f"- **10K Val (998 ảnh hợp lệ đã kiểm duyệt trực quan)**: "
        f"`day={val_tag_counts['timeofday']['day']}`, `other={val_tag_counts['timeofday']['other']}`, `night={val_tag_counts['timeofday']['night']}` | "
        f"`dry={val_tag_counts['surface']['dry']}`, `wet={val_tag_counts['surface']['wet']}` | "
        f"`clear={val_tag_counts['weather']['clear']}`, `overcast={val_tag_counts['weather']['overcast']}`, "
        f"`rainy={val_tag_counts['weather']['rainy']}`, `snowy={val_tag_counts['weather']['snowy']}`.",
        f"- **10K Val (ước lượng độ sáng)**: trung bình `{lp_va['mean_luma']}`, tối `< 65` = `{lp_va['dark_like_lt65_count']}` ảnh.",
        "",
        "## 5. Biểu đồ EDA",
        "![Phân phối 19 lớp](class_distribution.png)",
        "",
        "![Điều kiện tập Val](val_conditions.png)",
        "",
        "![Phân phối độ sáng](brightness_profile.png)",
    ]
    md_path = out_dir / "eda_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary, md_path


def select_annotation_candidates(train_index_payload, count=200, seed=33, exclude_ids=None):
    """Select diverse, clip-disjoint, high-value 10k/train images for new student annotation (0% Val clip overlap)."""
    rng = random.Random(int(seed))
    val_clips = set(train_index_payload.get("val_clip_ids") or [])
    excl_ids = {x.lower() for x in (exclude_ids or ())}

    # Filter out any image sharing a video clip with 10k/val or already excluded
    eligible = [
        r for r in train_index_payload["records"]
        if r["clip_id"] not in val_clips and r["id"] not in excl_ids and (r.get("ignore_pct") or 0.0) <= 35.0
    ]

    # Pick at most 1 best candidate per video clip for maximum scene diversity
    rng.shuffle(eligible)
    selected = []
    used_clips = set()

    def _pick_from(pool, quota, reason):
        picked = 0
        for r in pool:
            if len(selected) >= count or picked >= quota:
                break
            if r["clip_id"] in used_clips:
                continue
            used_clips.add(r["clip_id"])
            selected.append({**r, "selection_reason": reason})
            picked += 1
        return picked

    # Priority quotas targeting the exact weaknesses found in M33 v1/v2
    c_train = CLASS_TO_ID["train"]
    c_rider = CLASS_TO_ID["rider"]
    c_moto = CLASS_TO_ID["motorcycle"]
    c_bike = CLASS_TO_ID["bicycle"]
    c_wall = CLASS_TO_ID["wall"]
    c_fence = CLASS_TO_ID["fence"]
    c_tlight = CLASS_TO_ID["traffic light"]
    c_tsign = CLASS_TO_ID["traffic sign"]
    c_bus = CLASS_TO_ID["bus"]
    c_truck = CLASS_TO_ID["truck"]

    def _by_px(cid, min_px):
        rows = [r for r in eligible if r["class_pixels"][cid] >= min_px]
        rows.sort(key=lambda r: -r["class_pixels"][cid])
        return rows

    q = max(1, count)
    _pick_from(_by_px(c_train, 1200), max(5, round(q * 0.12)), "rare_train")
    _pick_from(_by_px(c_moto, 600), max(4, round(q * 0.10)), "rare_motorcycle")
    _pick_from(_by_px(c_rider, 500), max(4, round(q * 0.10)), "rare_rider")
    _pick_from(_by_px(c_bike, 600), max(4, round(q * 0.10)), "rare_bicycle")

    dark_pool = sorted([r for r in eligible if (r["mean_luma"] or 255) < 65.0], key=lambda r: r["mean_luma"])
    _pick_from(dark_pool, max(4, round(q * 0.14)), "condition_night_dark")

    snow_pool = [r for r in eligible if (r["mean_luma"] or 0) >= 120.0 and (r["mean_sat"] or 1.0) < 0.14]
    _pick_from(snow_pool, max(3, round(q * 0.10)), "condition_snow_haze_like")

    twilight_pool = [r for r in eligible if 65.0 <= (r["mean_luma"] or 0) < 95.0]
    _pick_from(twilight_pool, max(3, round(q * 0.08)), "condition_twilight")

    _pick_from(_by_px(c_wall, 3000), max(3, round(q * 0.08)), "hard_wall")
    _pick_from(_by_px(c_fence, 3000), max(3, round(q * 0.06)), "hard_fence")
    _pick_from(
        [r for r in eligible if r["class_pixels"][c_tlight] >= 300 and r["class_pixels"][c_tsign] >= 500],
        max(3, round(q * 0.06)),
        "small_signs_lights",
    )
    _pick_from(
        [r for r in eligible if r["class_pixels"][c_bus] >= 2500 or r["class_pixels"][c_truck] >= 2500],
        max(2, round(q * 0.04)),
        "heavy_bus_truck",
    )
    # Fill remaining with diverse scenes
    _pick_from(eligible, count - len(selected), "diverse_general")

    # Summarize class & lighting coverage of selected candidates
    cls_cov = {
        CLASSES[i]: sum(1 for r in selected if r["class_pixels"][i] >= 100)
        for i in range(len(CLASSES))
    }
    reason_counts = Counter(r["selection_reason"] for r in selected)
    return {
        "requested_count": count,
        "selected_count": len(selected),
        "unique_clips": len(used_clips),
        "val_clip_overlap": 0,
        "reason_breakdown": dict(reason_counts),
        "class_image_coverage_ge100px": cls_cov,
        "candidates": [
            {
                "id": r["id"],
                "clip_id": r["clip_id"],
                "selection_reason": r["selection_reason"],
                "mean_luma": r["mean_luma"],
                "mean_sat": r["mean_sat"],
                "ignore_pct": r["ignore_pct"],
            }
            for r in selected
        ],
    }
