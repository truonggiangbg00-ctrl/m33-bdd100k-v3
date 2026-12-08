"""4-Branch Study Reporting: Markdown, 19-class CSV, Training Curves, Confusion Matrix, and 5-Column Visual Examples."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from m33.core.config import resolve_path
from m33.core.labels import CLASSES, CLASSES_VI, IGNORE, PALETTE
from m33.data.dataset import open_image, read_mask
from m33.data.tags import SURFACE_LABELS, TIMEOFDAY_LABELS, WEATHER_LABELS
from m33.models.tta import predict_mask


def fmt_pct(v):
    return "—" if v is None else f"{100.0 * v:.2f}%"


def fmt_delta(before, after):
    if before is None or after is None:
        return "—"
    return f"{100.0 * (after - before):+.2f} đpt"


def _render_overlay(image, mask, opacity=0.50):
    rgb = np.asarray(image, dtype=np.uint8).copy()
    vis = mask != IGNORE
    if vis.any():
        rgb[vis] = ((1.0 - opacity) * rgb[vis] + opacity * PALETTE[mask[vis]]).astype(np.uint8)
    return Image.fromarray(rgb)


def save_training_curves(out_path, histories_by_branch):
    """Plot train loss & dev mIoU curves (Raw vs EMA) across trained branches."""
    valid = {k: h for k, h in histories_by_branch.items() if h}
    if not valid:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=140)
    palette = ["#2563eb", "#0d9488", "#f97316", "#8b5cf6", "#dc2626"]
    for idx, (name, hist) in enumerate(valid.items()):
        c = palette[idx % len(palette)]
        eps = [h["epoch"] for h in hist]
        losses = [h["train_loss"] for h in hist]
        mious = [100.0 * h["dev_miou"] for h in hist]
        ax1.plot(eps, losses, marker="o", markersize=3.5, linewidth=1.8, label=name, color=c)
        ax2.plot(eps, mious, marker="o", markersize=3.5, linewidth=1.8, label=name, color=c)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Đường cong Training Loss")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dev mIoU (%)")
    ax2.set_title("Đường cong hội tụ Dev mIoU (Best Raw/EMA)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_branch_comparison_chart(out_path, branch_results):
    """2-row chart: Top = 19-class IoU across branches; Bottom = Day/Night/Dry/Wet/Weather mIoU."""
    ordered = [(k, r) for k, r in branch_results.items() if r is not None]
    if not ordered:
        return None
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16.5, 11.2), dpi=145, gridspec_kw={"height_ratios": [1.35, 1.0]})
    colors = [
        "#94a3b8", "#3b82f6", "#1d4ed8", "#14b8a6", "#0f766e",
        "#f59e0b", "#d97706", "#ec4899", "#7c3aed",
    ]

    x = np.arange(len(CLASSES))
    n = len(ordered)
    w = min(0.22, 0.84 / max(1, n))
    for i, (label, res) in enumerate(ordered):
        vals = [100.0 * (res["all"]["classes"][c]["iou"] or 0.0) for c in CLASSES]
        offset = (i - (n - 1) / 2.0) * w
        ax1.bar(x + offset, vals, width=w, label=label, color=colors[i % len(colors)], alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASSES, rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("IoU (%)")
    ax1.set_title("So sánh IoU 19 lớp BDD100K trên tập Eval khóa", pad=8)
    ax1.grid(axis="y", alpha=0.3)

    cond_specs = [
        ("Tổng 19 lớp", lambda r: r["all"]["miou"]),
        ("18 lớp (bỏ train)", lambda r: r["all"].get("miou_18_no_train")),
        ("Ban ngày", lambda r: r["timeofday"]["day"]["miou"]),
        ("Hoàng hôn", lambda r: r["timeofday"]["other"]["miou"]),
        ("Ban đêm", lambda r: r["timeofday"]["night"]["miou"]),
        ("Đường khô", lambda r: r["surface"]["dry"]["miou"]),
        ("Đường ướt", lambda r: r["surface"]["wet"]["miou"]),
        ("Trời mưa", lambda r: r["weather"]["rainy"]["miou"]),
        ("Có tuyết", lambda r: r["weather"]["snowy"]["miou"]),
    ]
    x2 = np.arange(len(cond_specs))
    for i, (label, res) in enumerate(ordered):
        vals = [100.0 * (fn(res) or 0.0) for _, fn in cond_specs]
        offset = (i - (n - 1) / 2.0) * w
        ax2.bar(x2 + offset, vals, width=w, label=label, color=colors[i % len(colors)], alpha=0.92)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[0] for s in cond_specs], fontsize=8.8)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("mIoU (%)")
    ax2.set_title("So sánh hiệu năng theo điều kiện Ngày / Đêm / Mưa / Tuyết", pad=8)
    ax2.grid(axis="y", alpha=0.3)

    handles, labels = ax1.get_legend_handles_labels()
    ncols = 3 if n > 4 else n
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=ncols, fontsize=8.5, frameon=True, fancybox=True, framealpha=0.95,
    )
    top_margin = 0.915 if n <= 6 else 0.895
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_margin])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_confusion_matrix_chart(out_path, cm_list, title):
    cm = np.asarray(cm_list, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(100.0 * cm, row_sums, out=np.zeros_like(cm), where=(row_sums > 0))
    fig, ax = plt.subplots(figsize=(12, 10), dpi=140)
    im = ax.imshow(cm_pct, cmap="YlGnBu", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(CLASSES, fontsize=8.5)
    ax.set_xlabel("Dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thật BDD100K Val (Ground Truth)")
    ax.set_title(title)
    for r_i in range(len(CLASSES)):
        for c_i in range(len(CLASSES)):
            val = cm_pct[r_i, c_i]
            if val >= 2.0:
                ax.text(c_i, r_i, f"{val:.0f}", ha="center", va="center", fontsize=7.5, color="white" if val >= 55.0 else "#0f172a")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Tỷ lệ trên lớp GT (%)")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def select_diverse_examples(eval_rows, tags_map, count=8):
    buckets = [
        lambda r, t: t.get("timeofday") == "night" and t.get("weather") == "rainy",
        lambda r, t: t.get("timeofday") == "night",
        lambda r, t: t.get("weather") == "rainy",
        lambda r, t: t.get("weather") == "snowy",
        lambda r, t: t.get("timeofday") == "other",
        lambda r, t: t.get("timeofday") == "day" and t.get("weather") == "clear",
    ]
    chosen, seen = [], set()
    for pred_fn in buckets:
        for r in eval_rows:
            if r["id"] in seen:
                continue
            if pred_fn(r, tags_map.get(r["id"], {})):
                chosen.append(r)
                seen.add(r["id"])
                break
        if len(chosen) >= count:
            break
    for r in eval_rows:
        if len(chosen) >= count:
            break
        if r["id"] not in seen:
            chosen.append(r)
            seen.add(r["id"])
    return chosen[:count]


def export_visual_examples(out_dir, eval_rows, tags_map, input_size, device, models_dict, *, amp_dtype=None, count=8):
    """Export side-by-side comparison panels: RGB | GT | Baseline | Control-869 | Pilot-869 | Pilot-1245."""
    ex_dir = Path(out_dir) / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    selected = select_diverse_examples(eval_rows, tags_map, count=count)
    exported = []
    for row in selected:
        img = open_image(resolve_path(row["image"]))
        gt = read_mask(resolve_path(row["mask"]), img.size)
        tag = tags_map.get(row["id"], {})
        panels = [("Anh goc", img), ("GT BDD100K", _render_overlay(img, gt))]
        for label, model in models_dict.items():
            if model is None:
                continue
            pred = predict_mask(model, img, input_size, device, mode="single", amp_dtype=amp_dtype)
            panels.append((label, _render_overlay(img, pred)))

        w_tile = 340
        h_tile = max(1, round(img.height * w_tile / img.width))
        canvas = Image.new("RGB", (w_tile * len(panels), h_tile + 44), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        for i_p, (title, pimg) in enumerate(panels):
            draw.text((i_p * w_tile + 8, 8), title, fill=(248, 250, 252))
            canvas.paste(pimg.resize((w_tile, h_tile), Image.Resampling.LANCZOS), (i_p * w_tile, 26))
        desc = f"{row['id']} ({tag.get('timeofday', '?')} / {tag.get('weather', '?')} / {tag.get('surface', '?')})"
        draw.text((10, h_tile + 28), desc, fill=(148, 163, 184))
        out_p = ex_dir / f"{row['id']}.png"
        canvas.save(out_p)
        exported.append({"id": row["id"], "desc": desc, "path": out_p.as_posix()})
    return exported


def export_4branch_report(study_name, study_dir, eval_meta, branch_results, histories_by_branch, examples):
    """Export full Markdown report, per-class CSV, training curves, comparison bar chart, and confusion matrix."""
    study_dir = Path(study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)

    # Save charts
    curves_p = save_training_curves(study_dir / "training_curves.png", histories_by_branch)
    comp_p = save_branch_comparison_chart(study_dir / "per_class_comparison.png", branch_results)

    # Confusion matrix for highest-mIoU branch with a confusion matrix
    cm_p = None
    best_cm_key, best_cm_score = None, -1.0
    for k, r in branch_results.items():
        if r and r.get("confusion_matrix"):
            sc = float((r.get("all") or {}).get("miou") or -1.0)
            if sc > best_cm_score:
                best_cm_score, best_cm_key = sc, k
    if best_cm_key is not None:
        cm_p = save_confusion_matrix_chart(
            study_dir / "confusion_matrix_best.png",
            branch_results[best_cm_key]["confusion_matrix"],
            f"Ma trận nhầm lẫn 19×19 · {best_cm_key}",
        )

    # Save per-class CSV
    keys = [k for k, r in branch_results.items() if r is not None]
    csv_path = study_dir / "per_class_4way.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "class_vi", "gt_pixels_val", *[f"{k}_iou" for k in keys]])
        first_res = branch_results[keys[0]]
        for c in CLASSES:
            gt_px = first_res["all"]["classes"][c]["gt_pixels"]
            vals = [branch_results[k]["all"]["classes"][c]["iou"] for k in keys]
            w.writerow([c, CLASSES_VI[c], gt_px, *[("" if v is None else f"{v:.6f}") for v in vals]])

    # Build Markdown report (match Baseline key flexibly)
    base_key = next((k for k in keys if k.lower().startswith("baseline")), None)
    base_res = branch_results.get(base_key) if base_key else None
    base_m = base_res["all"]["miou"] if base_res else None

    lines = [
        f"# M33 v3 · Báo Cáo Thực Nghiệm Đối Chứng (`{study_name}`)",
        "",
        f"- **Tập đánh giá khóa**: `{eval_meta['eval_count']}` ảnh BDD100K 10K Val (`{eval_meta['val_mode']}`, SHA-256 `{eval_meta['eval_fingerprint'][:16]}...`, `0%` rò rỉ ID/SHA-256/Clip).",
        f"- **Kiến trúc chính**: `{eval_meta['arch_label']}` (`{eval_meta['model_source']}`).",
        "",
        "## 1. Bảng tổng hợp 4 nhánh (Full 998 Val + Canonical 798 Subset)",
        "",
        "| Nhánh / Mô hình | mIoU 19 lớp | Δ vs Base | mIoU 18 lớp *(bỏ train)* | FW-IoU | Pixel Acc | BF1 @4px | Canonical 798 mIoU | ms/ảnh |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        r = branch_results[k]
        a = r["all"]
        bf = (r.get("boundary") or {}).get("mean_bf1")
        c798 = ((r.get("canonical_798_subset") or {}).get("all") or {}).get("miou")
        ms = (r.get("efficiency") or {}).get("ms_per_image")
        lines.append(
            f"| **{k}** | **{fmt_pct(a['miou'])}** | {fmt_delta(base_m, a['miou']) if k != base_key else '—'} | "
            f"{fmt_pct(a.get('miou_18_no_train'))} | {fmt_pct(a.get('fw_iou'))} | "
            f"{fmt_pct(a.get('pixel_accuracy'))} | {fmt_pct(bf)} | {fmt_pct(c798)} | "
            f"{'—' if ms is None else f'{ms:.1f}'} |"
        )

    lines += [
        "",
        "## 2. Kết quả phân tầng theo điều kiện Ngày / Đêm / Mưa / Tuyết",
        "",
        "| Trục / Điều kiện | Số ảnh | " + " | ".join(keys) + " |",
        "|---|---:|" + "---:|" * len(keys),
    ]
    for grp_key, labels_map in (("timeofday", TIMEOFDAY_LABELS), ("surface", SURFACE_LABELS), ("weather", WEATHER_LABELS)):
        for sub_k, sub_lbl in labels_map.items():
            cnt = branch_results[keys[0]][grp_key][sub_k]["image_count"]
            if cnt <= 0:
                continue
            row_vals = [fmt_pct(branch_results[k][grp_key][sub_k]["miou"]) for k in keys]
            lines.append(f"| {sub_lbl} | {cnt} | " + " | ".join(row_vals) + " |")

    lines += [
        "",
        "## 3. Bảng IoU chi tiết đủ 19 lớp",
        "",
        "| Lớp BDD100K | " + " | ".join(keys) + " |",
        "|---|" + "---:|" * len(keys),
    ]
    for c in CLASSES:
        row_vals = [fmt_pct(branch_results[k]["all"]["classes"][c]["iou"]) for k in keys]
        lines.append(f"| `{c}` ({CLASSES_VI[c]}) | " + " | ".join(row_vals) + " |")

    if comp_p:
        lines += ["", "![So sánh 19 lớp và điều kiện](per_class_comparison.png)"]
    if curves_p:
        lines += ["", "![Đường cong huấn luyện](training_curves.png)"]
    if cm_p:
        lines += ["", "![Ma trận nhầm lẫn 19x19](confusion_matrix_best.png)"]

    if examples:
        lines += ["", "## 4. Ảnh đối chiếu trực quan", ""]
        for ex in examples:
            lines.append(f"- [{ex['desc']}](examples/{ex['id']}.png)")

    md_path = study_dir / "study_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
