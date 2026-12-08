"""Inspect & Compare Page: BDD100K Val browser + Local Image Inference + Dual-Model Comparison + GT Metrics."""

import random
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import numpy as np
from PIL import Image

from m33.core.config import read_json, resolve_path
from m33.core.ego_filter import apply_ego_hood_filter
from m33.data.dataset import open_image, read_mask
from m33.data.tags import load_condition_tags
from m33.inference.engine import (
    InferenceEngine,
    compose_comparison_panel,
    evaluate_prediction_vs_gt,
    mask_class_coverage,
    render_color_mask,
    render_diff_map,
    render_error_map,
    render_overlay,
)
from m33.ui.theme import COLORS, build_palette_legend, fit_ctk_image, fmt_pct_ui, rgb_to_hex

EGO_MODE_MAP = {
    "Tắt": "off",
    "Tự động": "auto",
    "Cắt đáy": "manual",
}


class InspectPage(ctk.CTkFrame):
    """Interactive image segmentation inspector with dual-model comparison, GT error map, and PNG export."""

    def __init__(self, master, engine: InferenceEngine, status_cb):
        super().__init__(master, fg_color="transparent")
        self.engine = engine
        self.status_cb = status_cb

        self.val_rows = self._load_val_rows()
        self.tags_map = self._load_tags()
        self.filtered_rows = list(self.val_rows)
        self.cur_idx = 0

        self.current_image: Image.Image | None = None
        self._current_rgb: np.ndarray | None = None
        self.current_gt: np.ndarray | None = None
        self.current_label: str = ""
        self.res_primary = None
        self.res_compare = None
        self._last_ego_hidden_pct: float = 0.0
        self._busy = False
        self._img_refs = []

        self.specs = self.engine.available_specs()
        self.key_by_label = {s.display_name: s.key for s in self.specs}
        self.model_labels = list(self.key_by_label.keys())

        self._build_ui()
        if self.filtered_rows:
            self._load_val_index(0, auto_run=False)

    def _load_val_rows(self):
        p = resolve_path("data/splits/bdd10k_val_locked.json")
        if not p.is_file():
            return []
        try:
            data = read_json(p)
            return list(data.get("dev_rows", [])) + list(data.get("eval_rows", []))
        except Exception:
            return []

    def _load_tags(self):
        p = resolve_path("data/metadata/val10k_tags.csv")
        return load_condition_tags(p) if p.is_file() else {}

    def _build_ui(self):
        # Compact 2-row toolbar guaranteed to fit cleanly within 950px width (no button clipping!)
        top = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        top.pack(fill="x", padx=12, pady=(10, 6))

        # Row 1: Primary model + Compare model + TTA + Run & Export buttons (always visible!)
        row1 = ctk.CTkFrame(top, fg_color="transparent")
        row1.pack(fill="x", padx=10, pady=(8, 4))

        ctk.CTkLabel(row1, text="Chính:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        self.primary_var = ctk.StringVar(value=self.model_labels[0] if self.model_labels else "")
        self.primary_cb = ctk.CTkComboBox(row1, values=self.model_labels, variable=self.primary_var, width=250, state="readonly")
        self.primary_cb.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row1, text="Đối chiếu:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        cmp_opts = ["(Không đối chiếu)"] + self.model_labels
        default_cmp = next((lbl for lbl in self.model_labels if "Baseline" in lbl), "(Không đối chiếu)")
        self.compare_var = ctk.StringVar(value=default_cmp)
        self.compare_cb = ctk.CTkComboBox(row1, values=cmp_opts, variable=self.compare_var, width=230, state="readonly")
        self.compare_cb.pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row1, text="TTA:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        self.tta_var = ctk.StringVar(value="single")
        ctk.CTkSegmentedButton(row1, values=["single", "flip", "adaptive_ms"], variable=self.tta_var, width=185).pack(side="left")

        self.run_btn = ctk.CTkButton(
            row1, text="▶ Chạy suy luận", width=124, fg_color=COLORS["emerald"], font=ctk.CTkFont(size=12, weight="bold"), command=self._run_inference
        )
        self.run_btn.pack(side="right", padx=(6, 0))
        ctk.CTkButton(
            row1, text="💾 Lưu PNG", width=92, fg_color=COLORS["accent"], command=self._export_panel
        ).pack(side="right", padx=(4, 0))

        # Row 2: Image source + Val navigation + Auto-run + View mode + Opacity
        row2 = ctk.CTkFrame(top, fg_color="transparent")
        row2.pack(fill="x", padx=10, pady=(4, 4))

        ctk.CTkButton(row2, text="Mở ảnh…", width=80, command=self._open_local_image).pack(side="left", padx=(0, 6))

        self.filter_var = ctk.StringVar(value="Tất cả (998)")
        self.filter_cb = ctk.CTkComboBox(
            row2,
            values=["Tất cả (998)", "Ban đêm (night)", "Trời mưa (rainy)", "Có tuyết (snowy)", "Hoàng hôn (other)", "Ban ngày (day)"],
            variable=self.filter_var,
            width=142,
            state="readonly",
            command=self._apply_val_filter,
        )
        self.filter_cb.pack(side="left", padx=(0, 4))
        ctk.CTkButton(row2, text="◀", width=34, fg_color=COLORS["border"], text_color=COLORS["text"], command=lambda: self._step_val(-1)).pack(side="left", padx=2)
        ctk.CTkButton(row2, text="Ngẫu nhiên", width=82, fg_color=COLORS["border"], text_color=COLORS["text"], command=self._random_val).pack(side="left", padx=2)
        ctk.CTkButton(row2, text="▶", width=34, fg_color=COLORS["border"], text_color=COLORS["text"], command=lambda: self._step_val(1)).pack(side="left", padx=(2, 8))

        self.autorun_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(row2, text="Tự chạy", variable=self.autorun_var, width=72, checkbox_width=16, checkbox_height=16, font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 8))

        self.view_var = ctk.StringVar(value="Overlay")
        ctk.CTkSegmentedButton(
            row2,
            values=["Overlay", "Mask màu", "Lỗi GT", "Khác biệt A→B"],
            variable=self.view_var,
            command=lambda _: self._refresh_canvases(),
        ).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row2, text="Độ phủ:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 4))
        self.opacity_var = ctk.DoubleVar(value=0.50)
        ctk.CTkSlider(row2, from_=0.0, to=1.0, variable=self.opacity_var, width=85, command=lambda _: self._refresh_canvases()).pack(side="left")

        # Row 3: Smart Ego-Vehicle Hood / Dashboard Suppression Filter
        row3 = ctk.CTkFrame(top, fg_color="transparent")
        row3.pack(fill="x", padx=10, pady=(2, 8))

        ctk.CTkLabel(row3, text="Ẩn mũi xe:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        self.ego_mode_var = ctk.StringVar(value="Tự động")
        ctk.CTkSegmentedButton(
            row3,
            values=["Tắt", "Tự động", "Cắt đáy"],
            variable=self.ego_mode_var,
            width=210,
            command=self._on_ego_mode_change,
        ).pack(side="left", padx=(0, 10))

        ctk.CTkLabel(row3, text="Đáy:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 4))
        self.ego_pct_var = ctk.DoubleVar(value=14.0)
        self.ego_pct_lbl = ctk.CTkLabel(row3, text="14%", width=34, font=ctk.CTkFont(size=11, weight="bold"))
        self.ego_pct_lbl.pack(side="left")
        ctk.CTkSlider(
            row3, from_=4.0, to=28.0, number_of_steps=24, variable=self.ego_pct_var, width=100, command=self._on_ego_pct_change
        ).pack(side="left", padx=(2, 12))

        self.ego_info_lbl = ctk.CTkLabel(
            row3,
            text="Tự động nhận diện & ẩn vùng mũi xe/táp-lô (không làm thay đổi chỉ số mIoU GT)",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["muted"],
            anchor="w",
        )
        self.ego_info_lbl.pack(side="left", fill="x", expand=True)

        # Main visual split (Left: Scrollable 2x2 Image Grid, Right: Metrics & Class Coverage)
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        body.grid_columnconfigure(0, weight=4)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        self.visual_card = ctk.CTkFrame(body, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        self.visual_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.visual_title = ctk.CTkLabel(
            self.visual_card, text="Chọn ảnh Val hoặc mở ảnh ngoài rồi nhấn ▶ Chạy suy luận",
            font=ctk.CTkFont(size=12, weight="bold"), text_color=COLORS["text"],
        )
        self.visual_title.pack(anchor="w", padx=12, pady=(8, 4))

        self.grid_holder = ctk.CTkScrollableFrame(self.visual_card, fg_color="transparent")
        self.grid_holder.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # Right metrics sidebar
        info_card = ctk.CTkFrame(body, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"], width=275)
        info_card.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(info_card, text="Chỉ số & Phân bố lớp", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 4))
        self.metrics_lbl = ctk.CTkLabel(
            info_card, text="Nhấn ▶ Chạy suy luận để xem chỉ số chi tiết & so sánh 2 mô hình.", justify="left", anchor="nw",
            font=ctk.CTkFont(size=12), text_color=COLORS["muted"], wraplength=245,
        )
        self.metrics_lbl.pack(fill="x", padx=12, pady=(0, 8))

        self.cov_scroll = ctk.CTkScrollableFrame(info_card, fg_color="transparent")
        self.cov_scroll.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Compact bottom 19-class legend
        build_palette_legend(self).pack(fill="x", padx=12, pady=(0, 8))

    def _reset_metrics(self):
        for w in self.cov_scroll.winfo_children():
            w.destroy()
        self.metrics_lbl.configure(
            text="Đã nạp ảnh mới.\nNhấn ▶ Chạy suy luận để phân vùng & đối chiếu.",
            text_color=COLORS["muted"],
        )

    def _apply_val_filter(self, choice: str):
        if "night" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("timeofday") == "night"]
        elif "rainy" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("weather") == "rainy"]
        elif "snowy" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("weather") == "snowy"]
        elif "other" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("timeofday") == "other"]
        elif "day" in choice:
            self.filtered_rows = [r for r in self.val_rows if self.tags_map.get(r["id"], {}).get("timeofday") == "day"]
        else:
            self.filtered_rows = list(self.val_rows)
        if self.filtered_rows:
            self._load_val_index(0, auto_run=bool(self.autorun_var.get()))

    def _step_val(self, delta: int):
        if not self.filtered_rows:
            return
        self._load_val_index((self.cur_idx + delta) % len(self.filtered_rows), auto_run=bool(self.autorun_var.get()))

    def _random_val(self):
        if not self.filtered_rows:
            return
        self._load_val_index(random.randrange(len(self.filtered_rows)), auto_run=bool(self.autorun_var.get()))

    def _load_val_index(self, idx: int, auto_run: bool = False):
        self.cur_idx = idx
        row = self.filtered_rows[idx]
        img = open_image(resolve_path(row["image"]))
        gt = read_mask(resolve_path(row["mask"]), img.size)
        tag = self.tags_map.get(row["id"], {})
        self.current_image = img
        self._current_rgb = np.asarray(img, dtype=np.uint8)
        self.current_gt = gt
        self.current_label = (
            f"BDD100K Val [{idx + 1}/{len(self.filtered_rows)}]: {row['id']} "
            f"({tag.get('timeofday', '?')} / {tag.get('weather', '?')} / {tag.get('surface', '?')})"
        )
        self.res_primary = None
        self.res_compare = None
        self._reset_metrics()
        self._refresh_canvases()
        if auto_run:
            self._run_inference()

    def _open_local_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh giao thông để phân vùng",
            filetypes=[("Ảnh", "*.jpg;*.jpeg;*.png;*.bmp;*.webp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        self.current_image = open_image(Path(path))
        self._current_rgb = np.asarray(self.current_image, dtype=np.uint8)
        self.current_gt = None
        self.current_label = f"Ảnh ngoài: {Path(path).name} ({self.current_image.width}×{self.current_image.height})"
        self.res_primary = None
        self.res_compare = None
        self._reset_metrics()
        self._refresh_canvases()
        if bool(self.autorun_var.get()):
            self._run_inference()

    def _run_inference(self):
        if self._busy or self.current_image is None:
            return
        p_key = self.key_by_label.get(self.primary_var.get())
        c_lbl = self.compare_var.get()
        c_key = self.key_by_label.get(c_lbl) if c_lbl in self.key_by_label else None
        tta = self.tta_var.get()
        if not p_key:
            return

        self._busy = True
        self.run_btn.configure(state="disabled", text="Đang suy luận…")
        cmp_note = f" + đối chiếu {c_key}" if (c_key and c_key != p_key) else ""
        self.status_cb(f"Đang nạp & suy luận {p_key}{cmp_note} ({tta})…")
        img_copy = self.current_image.copy()

        def _worker():
            try:
                rp = self.engine.predict_image(img_copy, p_key, tta_mode=tta)
                rc = self.engine.predict_image(img_copy, c_key, tta_mode=tta) if (c_key and c_key != p_key) else None
                self.after(0, lambda p=rp, c=rc: self._on_done(p, c, None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_done(None, None, e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_done(self, rp, rc, err):
        self._busy = False
        self.run_btn.configure(state="normal", text="▶ Chạy suy luận")
        if err:
            self.status_cb(f"Lỗi suy luận: {err}")
            messagebox.showerror("Lỗi suy luận", err)
            return
        self.res_primary = rp
        self.res_compare = rc
        self.status_cb(
            f"Xong {rp.model_key} ({rp.tta_mode}) · {rp.latency_ms:.0f} ms ({rp.fps:.1f} FPS) · VRAM {rp.vram_gb:.2f} GB"
        )
        self._refresh_canvases()
        self._refresh_metrics()

    def _on_ego_mode_change(self, _val=None):
        self._refresh_canvases()
        self._refresh_metrics()

    def _on_ego_pct_change(self, val):
        self.ego_pct_lbl.configure(text=f"{int(round(float(val)))}%")
        if self.ego_mode_var.get() != "Cắt đáy":
            self.ego_mode_var.set("Cắt đáy")
        self._refresh_canvases()
        self._refresh_metrics()

    def _apply_ego(self, mask: np.ndarray) -> tuple[np.ndarray, float]:
        if self._current_rgb is None:
            return mask, 0.0
        mode_key = EGO_MODE_MAP.get(self.ego_mode_var.get(), "auto")
        return apply_ego_hood_filter(
            mask,
            self._current_rgb,
            mode=mode_key,
            manual_bottom_pct=float(self.ego_pct_var.get()),
        )

    def _build_panels(self) -> list[tuple[str, Image.Image]]:
        if self.current_image is None:
            return []
        op = float(self.opacity_var.get())
        mode = self.view_var.get()
        ego_label = self.ego_mode_var.get()

        disp_p, hid_p = self._apply_ego(self.res_primary.mask) if self.res_primary is not None else (None, 0.0)
        disp_c, _ = self._apply_ego(self.res_compare.mask) if self.res_compare is not None else (None, 0.0)
        self._last_ego_hidden_pct = hid_p
        if self.res_primary is None:
            self.ego_info_lbl.configure(
                text="Tự động nhận diện & ẩn vùng mũi xe/táp-lô (không làm thay đổi chỉ số mIoU GT)",
                text_color=COLORS["muted"],
            )
        elif ego_label == "Tắt":
            self.ego_info_lbl.configure(text="Bộ lọc mũi xe đang Tắt (hiển thị toàn bộ dự đoán 19 lớp)", text_color=COLORS["muted"])
        elif hid_p > 0.0:
            self.ego_info_lbl.configure(
                text=f"✓ Đã ẩn {hid_p:.1f}% vùng mũi xe ({ego_label}) · mIoU GT vẫn tính trên mask gốc",
                text_color=COLORS["emerald"],
            )
        else:
            self.ego_info_lbl.configure(
                text="✓ Không phát hiện mũi xe trong khung hình này (0,0% ẩn · giữ nguyên 100% mặt đường)",
                text_color=COLORS["muted"],
            )

        # In "Khác biệt A→B" mode with both models available, show a crisp 2x2 grid (no 5-panel overflow!)
        if mode == "Khác biệt A→B" and self.res_primary is not None and self.res_compare is not None:
            return [
                ("Ảnh gốc", self.current_image),
                (f"Đối chiếu (A): {self.res_compare.model_key}", render_overlay(self.current_image, disp_c, op)),
                (f"Chính (B): {self.res_primary.model_key}", render_overlay(self.current_image, disp_p, op)),
                ("Vùng thay đổi (A → B)", render_diff_map(self.current_image, disp_c, disp_p)),
            ]

        panels = [("Ảnh gốc", self.current_image)]
        if self.current_gt is not None:
            gt_img = render_color_mask(self.current_gt) if mode == "Mask màu" else render_overlay(self.current_image, self.current_gt, op)
            panels.append(("Nhãn thật BDD100K (GT)", gt_img))

        def _render_res(raw_mask, filtered_mask, title_prefix):
            if mode == "Mask màu":
                return (title_prefix, render_color_mask(filtered_mask))
            if mode == "Lỗi GT" and self.current_gt is not None:
                return (f"Lỗi GT (Đỏ=Sai, Xanh=Đúng) · {title_prefix}", render_error_map(self.current_image, self.current_gt, raw_mask))
            return (title_prefix, render_overlay(self.current_image, filtered_mask, op))

        if self.res_compare is not None:
            panels.append(_render_res(self.res_compare.mask, disp_c, f"Đối chiếu: {self.res_compare.model_key}"))
        if self.res_primary is not None:
            panels.append(_render_res(self.res_primary.mask, disp_p, f"Chính: {self.res_primary.model_key}"))
        return panels

    def _refresh_canvases(self):
        for w in self.grid_holder.winfo_children():
            w.destroy()
        self._img_refs.clear()

        mode = self.view_var.get()
        hint = ""
        if self.res_primary is None:
            hint = "  —  [Nhấn ▶ Chạy suy luận ở góc trên phải]"
        elif mode == "Khác biệt A→B" and self.res_compare is None:
            hint = "  —  [Chọn thêm mô hình Đối chiếu rồi nhấn ▶ Chạy suy luận để xem Khác biệt A→B]"
        elif mode == "Lỗi GT" and self.current_gt is None:
            hint = "  —  [Ảnh ngoài không có GT BDD100K — đang hiển thị Overlay]"
        self.visual_title.configure(text=(self.current_label or "Chưa chọn ảnh") + hint)

        panels = self._build_panels()
        if not panels:
            return
        cols = 2 if len(panels) > 1 else 1
        rows = (len(panels) + cols - 1) // cols
        max_w = 435 if cols == 2 else 820
        max_h = 245 if rows >= 2 else 390
        for c in range(cols):
            self.grid_holder.grid_columnconfigure(c, weight=1)
        for idx, (title, pil_img) in enumerate(panels):
            r, c = divmod(idx, cols)
            cell = ctk.CTkFrame(self.grid_holder, fg_color=COLORS["bg"], corner_radius=8)
            cell.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
            ctk.CTkLabel(cell, text=title, font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=8, pady=(4, 2))
            ctk_img = fit_ctk_image(pil_img, max_w, max_h)
            self._img_refs.append(ctk_img)
            ctk.CTkLabel(cell, text="", image=ctk_img).pack(padx=6, pady=(0, 6))

    def _refresh_metrics(self):
        for w in self.cov_scroll.winfo_children():
            w.destroy()
        if self.res_primary is None:
            return
        rp = self.res_primary
        disp_p, hid_p = self._apply_ego(rp.mask)
        ego_label = self.ego_mode_var.get()
        ego_line = f"• Ẩn mũi xe ({ego_label}): {hid_p:.1f}% khung hình" if ego_label != "Tắt" else "• Ẩn mũi xe: Tắt"
        lines = [
            f"Chính: {rp.model_key}",
            f"TTA: {rp.tta_mode} | Size: {rp.input_size[0]}×{rp.input_size[1]}",
            f"Tốc độ: {rp.latency_ms:.0f} ms ({rp.fps:.2f} FPS) | VRAM: {rp.vram_gb:.2f} GB",
            ego_line,
        ]
        if self.current_gt is not None:
            ev_p = evaluate_prediction_vs_gt(self.current_gt, rp.mask)
            lines.append("")
            lines.append(f"• mIoU ảnh (Chính): {fmt_pct_ui(ev_p['miou'])}")
            lines.append(f"• Pixel Acc / BF1: {fmt_pct_ui(ev_p['pixel_accuracy'])} / {fmt_pct_ui(ev_p['boundary_f1'])}")
            if self.res_compare is not None:
                ev_c = evaluate_prediction_vs_gt(self.current_gt, self.res_compare.mask)
                diff_pp = 100.0 * ((ev_p["miou"] or 0.0) - (ev_c["miou"] or 0.0))
                lines.append(f"• Đối chiếu ({self.res_compare.model_key}): {fmt_pct_ui(ev_c['miou'])} (Δ {diff_pp:+.2f} đpt)")
        elif self.res_compare is not None:
            disp_c, _ = self._apply_ego(self.res_compare.mask)
            chg_pct = 100.0 * float((disp_p != disp_c).mean())
            lines.append("")
            lines.append(f"• Khác biệt vs {self.res_compare.model_key}: {chg_pct:.2f}% pixel")

        self.metrics_lbl.configure(text="\n".join(lines), text_color=COLORS["text"])

        cov = mask_class_coverage(disp_p) if hid_p > 0.0 else rp.coverage
        for item in cov[:12]:
            row = ctk.CTkFrame(self.cov_scroll, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text="  ", width=12, height=12, corner_radius=3, fg_color=rgb_to_hex(item["color"])).pack(side="left", padx=(0, 6))
            ctk.CTkLabel(row, text=f"{item['name']} ({item['name_vi']})", font=ctk.CTkFont(size=11), anchor="w").pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(row, text=f"{item['pct']:5.1f}%", font=ctk.CTkFont(size=11, weight="bold")).pack(side="right")

    def _export_panel(self):
        panels = self._build_panels()
        if not panels:
            return
        out = filedialog.asksaveasfilename(
            title="Lưu ảnh đối chiếu PNG",
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile="m33_v3_comparison.png",
        )
        if not out:
            return
        strip = compose_comparison_panel(panels, footer_text=self.current_label, tile_width=460)
        strip.save(out)
        self.status_cb(f"Đã lưu ảnh đối chiếu tại: {out}")
