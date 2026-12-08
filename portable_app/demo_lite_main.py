"""M33 v3 SegVision Studio — Standalone Portable ONNX Desktop App (Zero PyTorch / Zero Python required)."""

import argparse
import json
import os
import platform
import random
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

# Ensure repo root is importable when running unfrozen during development
if not getattr(sys, "frozen", False):
    _REPO = Path(__file__).resolve().parents[1]
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

from m33.core.ego_filter import EgoHoodTemporalTracker, apply_ego_hood_filter
from m33.core.labels import CLASSES, CLASSES_VI, PALETTE
from portable_app.onnx_runtime_core import (
    OnnxInferenceEngine,
    OnnxTemporalEMASmoother,
    compose_comparison_panel,
    compose_video_frame_np,
    evaluate_vs_gt,
    mask_class_coverage,
    open_mp4_writer,
    open_rgb_image,
    read_gt_mask,
    render_color_mask,
    render_diff_map,
    render_error_map,
    render_overlay,
)

COLORS = {
    "bg": ("#f8fafc", "#0f172a"),
    "sidebar": ("#ffffff", "#111827"),
    "card": ("#ffffff", "#1e293b"),
    "border": ("#e2e8f0", "#334155"),
    "text": ("#0f172a", "#f8fafc"),
    "muted": ("#64748b", "#94a3b8"),
    "accent": ("#2563eb", "#3b82f6"),
    "emerald": ("#059669", "#10b981"),
    "danger": ("#dc2626", "#ef4444"),
}

LAYOUT_MAP = {"Overlay": "overlay", "Song song": "side_by_side", "Mask màu": "mask_only"}
EGO_MODE_MAP = {"Tắt": "off", "Tự động": "auto", "Cắt đáy": "manual"}


def resolve_bundle_dir() -> Path:
    """Resolve bundled data directory seamlessly in both PyInstaller frozen .exe and dev runs."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for cand in (exe_dir / "bundle_data", Path(getattr(sys, "_MEIPASS", exe_dir)) / "bundle_data"):
            if cand.is_dir():
                return cand
        return exe_dir / "bundle_data"
    repo_stage = Path(__file__).resolve().parents[1] / "build_staging" / "bundle_data"
    return repo_stage


def rgb_to_hex(rgb) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def fit_ctk_image(pil_img: Image.Image, max_w: int, max_h: int) -> ctk.CTkImage:
    iw, ih = max(1, pil_img.width), max(1, pil_img.height)
    scale = min(max_w / iw, max_h / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = pil_img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)
    return ctk.CTkImage(light_image=resized, dark_image=resized, size=(nw, nh))


def fmt_pct(v) -> str:
    return "—" if v is None else f"{100.0 * float(v):.2f}%"


def build_palette_legend(parent) -> ctk.CTkFrame:
    box = ctk.CTkFrame(parent, fg_color=COLORS["card"], corner_radius=10, border_width=1, border_color=COLORS["border"])
    grid = ctk.CTkFrame(box, fg_color="transparent")
    grid.pack(fill="x", padx=10, pady=6)
    for idx, name in enumerate(CLASSES):
        r, c = divmod(idx, 5)
        cell = ctk.CTkFrame(grid, fg_color="transparent")
        cell.grid(row=r, column=c, sticky="w", padx=(0, 12), pady=1)
        ctk.CTkLabel(cell, text="  ", width=13, height=13, corner_radius=3, fg_color=rgb_to_hex(PALETTE[idx])).pack(side="left", padx=(0, 5))
        ctk.CTkLabel(cell, text=f"{idx:02d} {name} ({CLASSES_VI[name]})", font=ctk.CTkFont(size=11), text_color=COLORS["text"]).pack(side="left")
    return box


# ---------------------------------------------------------------------------
# TAB 1: INSPECT & COMPARE (ONNX)
# ---------------------------------------------------------------------------
class PortableInspectPage(ctk.CTkFrame):
    def __init__(self, master, engine: OnnxInferenceEngine, bundle_dir: Path, status_cb):
        super().__init__(master, fg_color="transparent")
        self.engine = engine
        self.bundle_dir = bundle_dir
        self.status_cb = status_cb

        self.val_rows = self._load_demo_val()
        self.filtered_rows = list(self.val_rows)
        self.cur_idx = 0

        self.current_image: Image.Image | None = None
        self._current_rgb: np.ndarray | None = None
        self.current_gt: np.ndarray | None = None
        self.current_label = ""
        self.res_primary = None
        self.res_compare = None
        self._busy = False
        self._img_refs = []

        self.specs = self.engine.available_specs()
        self.key_by_label = {s.display_name: s.key for s in self.specs}
        self.model_labels = list(self.key_by_label.keys())

        self._build_ui()
        if self.filtered_rows:
            self._load_val_index(0, auto_run=False)

    def _load_demo_val(self):
        mf = self.bundle_dir / "val_samples" / "demo_val_manifest.json"
        if not mf.is_file():
            return []
        try:
            return json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _build_ui(self):
        top = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        top.pack(fill="x", padx=12, pady=(10, 6))

        row1 = ctk.CTkFrame(top, fg_color="transparent")
        row1.pack(fill="x", padx=10, pady=(8, 4))

        ctk.CTkLabel(row1, text="Chính:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        self.primary_var = ctk.StringVar(value=self.model_labels[0] if self.model_labels else "")
        ctk.CTkComboBox(row1, values=self.model_labels, variable=self.primary_var, width=285, state="readonly").pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row1, text="Đối chiếu:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        cmp_opts = ["(Không đối chiếu)"] + self.model_labels
        def_cmp = next((l for l in self.model_labels if "Baseline" in l), "(Không đối chiếu)")
        self.compare_var = ctk.StringVar(value=def_cmp)
        ctk.CTkComboBox(row1, values=cmp_opts, variable=self.compare_var, width=260, state="readonly").pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row1, text="TTA:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        self.tta_var = ctk.StringVar(value="single")
        ctk.CTkSegmentedButton(row1, values=["single", "flip"], variable=self.tta_var, width=110).pack(side="left")

        self.run_btn = ctk.CTkButton(
            row1, text="▶ Chạy suy luận", width=126, fg_color=COLORS["emerald"], font=ctk.CTkFont(size=12, weight="bold"), command=self._run_inference
        )
        self.run_btn.pack(side="right", padx=(6, 0))
        ctk.CTkButton(row1, text="💾 Lưu PNG", width=92, fg_color=COLORS["accent"], command=self._export_panel).pack(side="right", padx=(4, 0))

        row2 = ctk.CTkFrame(top, fg_color="transparent")
        row2.pack(fill="x", padx=10, pady=(4, 4))

        ctk.CTkButton(row2, text="Mở ảnh…", width=80, command=self._open_local_image).pack(side="left", padx=(0, 6))
        self.filter_var = ctk.StringVar(value=f"Tất cả ({len(self.val_rows)} mẫu)")
        ctk.CTkComboBox(
            row2,
            values=[f"Tất cả ({len(self.val_rows)} mẫu)", "Ban đêm (night)", "Trời mưa (rainy)", "Có tuyết (snowy)", "Hoàng hôn (other)", "Ban ngày (day)"],
            variable=self.filter_var,
            width=150,
            state="readonly",
            command=self._apply_val_filter,
        ).pack(side="left", padx=(0, 4))
        ctk.CTkButton(row2, text="◀", width=34, fg_color=COLORS["border"], text_color=COLORS["text"], command=lambda: self._step_val(-1)).pack(side="left", padx=2)
        ctk.CTkButton(row2, text="Ngẫu nhiên", width=82, fg_color=COLORS["border"], text_color=COLORS["text"], command=self._random_val).pack(side="left", padx=2)
        ctk.CTkButton(row2, text="▶", width=34, fg_color=COLORS["border"], text_color=COLORS["text"], command=lambda: self._step_val(1)).pack(side="left", padx=(2, 8))

        self.autorun_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(row2, text="Tự chạy", variable=self.autorun_var, width=72, checkbox_width=16, checkbox_height=16, font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 8))

        self.view_var = ctk.StringVar(value="Overlay")
        ctk.CTkSegmentedButton(
            row2, values=["Overlay", "Mask màu", "Lỗi GT", "Khác biệt A→B"], variable=self.view_var, command=lambda _: self._refresh_canvases()
        ).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(row2, text="Độ phủ:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 4))
        self.opacity_var = ctk.DoubleVar(value=0.50)
        ctk.CTkSlider(row2, from_=0.0, to=1.0, variable=self.opacity_var, width=85, command=lambda _: self._refresh_canvases()).pack(side="left")

        row3 = ctk.CTkFrame(top, fg_color="transparent")
        row3.pack(fill="x", padx=10, pady=(2, 8))
        ctk.CTkLabel(row3, text="Ẩn mũi xe:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        self.ego_mode_var = ctk.StringVar(value="Tự động")
        ctk.CTkSegmentedButton(
            row3, values=["Tắt", "Tự động", "Cắt đáy"], variable=self.ego_mode_var, width=210, command=self._on_ego_mode_change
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

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        body.grid_columnconfigure(0, weight=4)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        self.visual_card = ctk.CTkFrame(body, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        self.visual_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.visual_title = ctk.CTkLabel(self.visual_card, text="Nhấn ▶ Chạy suy luận để đối chiếu SegFormer-B5 vs Baseline", font=ctk.CTkFont(size=12, weight="bold"))
        self.visual_title.pack(anchor="w", padx=12, pady=(8, 4))

        self.grid_holder = ctk.CTkScrollableFrame(self.visual_card, fg_color="transparent")
        self.grid_holder.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        info_card = ctk.CTkFrame(body, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"], width=275)
        info_card.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(info_card, text="Chỉ số & Phân bố lớp", font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 4))
        self.metrics_lbl = ctk.CTkLabel(
            info_card, text="Nhấn ▶ Chạy suy luận để xem chỉ số & so sánh 2 mô hình.", justify="left", anchor="nw",
            font=ctk.CTkFont(size=12), text_color=COLORS["muted"], wraplength=245,
        )
        self.metrics_lbl.pack(fill="x", padx=12, pady=(0, 8))
        self.cov_scroll = ctk.CTkScrollableFrame(info_card, fg_color="transparent")
        self.cov_scroll.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        build_palette_legend(self).pack(fill="x", padx=12, pady=(0, 8))

    def _reset_metrics(self):
        for w in self.cov_scroll.winfo_children():
            w.destroy()
        self.metrics_lbl.configure(text="Đã nạp ảnh mới.\nNhấn ▶ Chạy suy luận để phân vùng & đối chiếu.", text_color=COLORS["muted"])

    def _apply_val_filter(self, choice: str):
        if "night" in choice:
            self.filtered_rows = [r for r in self.val_rows if r.get("timeofday") == "night"]
        elif "rainy" in choice:
            self.filtered_rows = [r for r in self.val_rows if r.get("weather") == "rainy"]
        elif "snowy" in choice:
            self.filtered_rows = [r for r in self.val_rows if r.get("weather") == "snowy"]
        elif "other" in choice:
            self.filtered_rows = [r for r in self.val_rows if r.get("timeofday") == "other"]
        elif "day" in choice:
            self.filtered_rows = [r for r in self.val_rows if r.get("timeofday") == "day"]
        else:
            self.filtered_rows = list(self.val_rows)
        if self.filtered_rows:
            self._load_val_index(0, auto_run=bool(self.autorun_var.get()))

    def _step_val(self, delta: int):
        if self.filtered_rows:
            self._load_val_index((self.cur_idx + delta) % len(self.filtered_rows), auto_run=bool(self.autorun_var.get()))

    def _random_val(self):
        if self.filtered_rows:
            self._load_val_index(random.randrange(len(self.filtered_rows)), auto_run=bool(self.autorun_var.get()))

    def _load_val_index(self, idx: int, auto_run: bool = False):
        self.cur_idx = idx
        row = self.filtered_rows[idx]
        vdir = self.bundle_dir / "val_samples"
        img = open_rgb_image(vdir / row["image"])
        gt = read_gt_mask(vdir / row["mask"], img.size)
        self.current_image = img
        self._current_rgb = np.asarray(img, dtype=np.uint8)
        self.current_gt = gt
        self.current_label = f"BDD100K Val [{idx + 1}/{len(self.filtered_rows)}]: {row['id']} ({row['timeofday']} / {row['weather']} / {row['surface']})"
        self.res_primary = None
        self.res_compare = None
        self._reset_metrics()
        self._refresh_canvases()
        if auto_run:
            self._run_inference()

    def _open_local_image(self):
        p = filedialog.askopenfilename(title="Chọn ảnh giao thông", filetypes=[("Ảnh", "*.jpg;*.jpeg;*.png;*.bmp;*.webp"), ("Tất cả", "*.*")])
        if not p:
            return
        self.current_image = open_rgb_image(Path(p))
        self._current_rgb = np.asarray(self.current_image, dtype=np.uint8)
        self.current_gt = None
        self.current_label = f"Ảnh ngoài: {Path(p).name} ({self.current_image.width}×{self.current_image.height})"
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
        self.status_cb(f"Đang suy luận ONNX ({p_key}" + (f" vs {c_key}" if c_key and c_key != p_key else "") + f", {tta})…")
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
            self.status_cb(f"Lỗi ONNX: {err}")
            messagebox.showerror("Lỗi suy luận ONNX", err)
            return
        self.res_primary = rp
        self.res_compare = rc
        self.status_cb(f"Xong {rp.model_key} ({rp.provider}) · {rp.latency_ms:.0f} ms ({rp.fps:.2f} FPS)")
        self._refresh_canvases()
        self._refresh_metrics()

    def _on_ego_mode_change(self, _v=None):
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
        return apply_ego_hood_filter(mask, self._current_rgb, mode=mode_key, manual_bottom_pct=float(self.ego_pct_var.get()))

    def _build_panels(self):
        if self.current_image is None:
            return []
        op = float(self.opacity_var.get())
        mode = self.view_var.get()
        ego_lbl = self.ego_mode_var.get()
        disp_p, hid_p = self._apply_ego(self.res_primary.mask) if self.res_primary is not None else (None, 0.0)
        disp_c, _ = self._apply_ego(self.res_compare.mask) if self.res_compare is not None else (None, 0.0)

        if self.res_primary is None:
            self.ego_info_lbl.configure(text="Tự động nhận diện & ẩn vùng mũi xe/táp-lô (không làm thay đổi chỉ số mIoU GT)", text_color=COLORS["muted"])
        elif ego_lbl == "Tắt":
            self.ego_info_lbl.configure(text="Bộ lọc mũi xe đang Tắt (hiển thị toàn bộ dự đoán 19 lớp)", text_color=COLORS["muted"])
        elif hid_p > 0.0:
            self.ego_info_lbl.configure(text=f"✓ Đã ẩn {hid_p:.1f}% vùng mũi xe ({ego_lbl}) · mIoU GT vẫn tính trên mask gốc", text_color=COLORS["emerald"])
        else:
            self.ego_info_lbl.configure(text="✓ Không phát hiện mũi xe trong khung hình này (0,0% ẩn · giữ nguyên 100% mặt đường)", text_color=COLORS["muted"])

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

        def _rr(raw_mask, filt_mask, title):
            if mode == "Mask màu":
                return (title, render_color_mask(filt_mask))
            if mode == "Lỗi GT" and self.current_gt is not None:
                return (f"Lỗi GT (Đỏ=Sai, Xanh=Đúng) · {title}", render_error_map(self.current_image, self.current_gt, raw_mask))
            return (title, render_overlay(self.current_image, filt_mask, op))

        if self.res_compare is not None:
            panels.append(_rr(self.res_compare.mask, disp_c, f"Đối chiếu: {self.res_compare.model_key}"))
        if self.res_primary is not None:
            panels.append(_rr(self.res_primary.mask, disp_p, f"Chính: {self.res_primary.model_key}"))
        return panels

    def _refresh_canvases(self):
        for w in self.grid_holder.winfo_children():
            w.destroy()
        self._img_refs.clear()
        hint = "  —  [Nhấn ▶ Chạy suy luận ở góc trên phải]" if self.res_primary is None else ""
        self.visual_title.configure(text=(self.current_label or "Chưa chọn ảnh") + hint)
        panels = self._build_panels()
        if not panels:
            return
        cols = 2 if len(panels) > 1 else 1
        rows = (len(panels) + cols - 1) // cols
        max_w, max_h = (435 if cols == 2 else 820), (245 if rows >= 2 else 390)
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
        ego_lbl = self.ego_mode_var.get()
        ego_line = f"• Ẩn mũi xe ({ego_lbl}): {hid_p:.1f}% khung hình" if ego_lbl != "Tắt" else "• Ẩn mũi xe: Tắt"
        lines = [
            f"Chính: {rp.model_key}",
            f"Runtime: {rp.provider} ({rp.tta_mode})",
            f"Tốc độ: {rp.latency_ms:.0f} ms ({rp.fps:.2f} FPS)",
            ego_line,
        ]
        if self.current_gt is not None:
            ev_p = evaluate_vs_gt(self.current_gt, rp.mask)
            lines += ["", f"• mIoU ảnh (Chính): {fmt_pct(ev_p['miou'])}", f"• PixAcc / BF1: {fmt_pct(ev_p['pixel_accuracy'])} / {fmt_pct(ev_p['boundary_f1'])}"]
            if self.res_compare is not None:
                ev_c = evaluate_vs_gt(self.current_gt, self.res_compare.mask)
                diff = 100.0 * ((ev_p["miou"] or 0.0) - (ev_c["miou"] or 0.0))
                lines.append(f"• Đối chiếu: {fmt_pct(ev_c['miou'])} (Δ {diff:+.2f} đpt)")
        elif self.res_compare is not None:
            disp_c, _ = self._apply_ego(self.res_compare.mask)
            lines.append(f"• Khác biệt A→B: {100.0 * float((disp_p != disp_c).mean()):.2f}% pixel")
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
        out = filedialog.asksaveasfilename(title="Lưu ảnh PNG", defaultextension=".png", filetypes=[("PNG", "*.png")], initialfile="m33_v3_demo.png")
        if out:
            compose_comparison_panel(panels, footer_text=self.current_label, tile_width=460).save(out)
            self.status_cb(f"Đã lưu ảnh đối chiếu: {out}")


# ---------------------------------------------------------------------------
# TAB 2: VIDEO & WEBCAM EMA (ONNX)
# ---------------------------------------------------------------------------
class PortableVideoPage(ctk.CTkFrame):
    def __init__(self, master, engine: OnnxInferenceEngine, bundle_dir: Path, status_cb):
        super().__init__(master, fg_color="transparent")
        self.engine = engine
        self.bundle_dir = bundle_dir
        self.status_cb = status_cb

        self.specs = self.engine.available_specs()
        self.key_by_label = {s.display_name: s.key for s in self.specs}
        self.model_labels = list(self.key_by_label.keys())

        sample_p = self.bundle_dir / "sample_bdd100k_drive.mp4"
        self.video_path: Path | None = sample_p if sample_p.is_file() else None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._preview_ref = None
        self._preview_pending = False

        self._live_ema = True
        self._live_alpha = 0.35
        self._live_opacity = 0.48
        self._live_layout = "overlay"
        self._live_ego_mode = "auto"
        self._live_ego_pct = 14.0

        self._build_ui()
        if self.video_path is not None:
            self._show_first_frame(self.video_path)

    def _build_ui(self):
        ctrl = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        ctrl.pack(fill="x", padx=12, pady=(10, 6))

        r1 = ctk.CTkFrame(ctrl, fg_color="transparent")
        r1.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(r1, text="Mô hình:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        self.model_var = ctk.StringVar(value=self.model_labels[0] if self.model_labels else "")
        ctk.CTkComboBox(r1, values=self.model_labels, variable=self.model_var, width=320, state="readonly").pack(side="left", padx=(0, 12))

        ctk.CTkLabel(r1, text="Bố cục:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 4))
        self.layout_var = ctk.StringVar(value="Overlay")
        ctk.CTkSegmentedButton(r1, values=["Overlay", "Song song", "Mask màu"], variable=self.layout_var, command=self._on_layout_change).pack(side="left")

        r2 = ctk.CTkFrame(ctrl, fg_color="transparent")
        r2.pack(fill="x", padx=10, pady=(4, 4))
        self.ema_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(r2, text="EMA", width=72, variable=self.ema_var, font=ctk.CTkFont(size=12, weight="bold"), command=self._on_ema_toggle).pack(side="left", padx=(0, 4))
        self.alpha_var = ctk.DoubleVar(value=0.35)
        self.alpha_lbl = ctk.CTkLabel(r2, text="α=0.35", width=48, font=ctk.CTkFont(size=11))
        self.alpha_lbl.pack(side="left")
        ctk.CTkSlider(r2, from_=0.0, to=0.65, variable=self.alpha_var, width=82, command=self._on_alpha_change).pack(side="left", padx=(2, 8))

        ctk.CTkLabel(r2, text="Độ phủ:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 2))
        self.opacity_var = ctk.DoubleVar(value=0.48)
        ctk.CTkSlider(r2, from_=0.0, to=1.0, variable=self.opacity_var, width=72, command=self._on_opacity_change).pack(side="left", padx=(0, 10))

        self.pick_btn = ctk.CTkButton(r2, text="Chọn MP4…", width=92, command=self._pick_video)
        self.pick_btn.pack(side="left", padx=3)
        self.sample_btn = ctk.CTkButton(r2, text="🎞 Video mẫu Val", width=116, fg_color=COLORS["border"], text_color=COLORS["text"], command=self._run_sample)
        self.sample_btn.pack(side="left", padx=3)
        self.play_btn = ctk.CTkButton(r2, text="▶ Phát Live", width=95, fg_color=COLORS["emerald"], command=self._start_live)
        self.play_btn.pack(side="left", padx=3)
        self.export_btn = ctk.CTkButton(r2, text="💾 Xuất MP4", width=96, fg_color=COLORS["accent"], command=self._start_export)
        self.export_btn.pack(side="left", padx=3)
        self.webcam_btn = ctk.CTkButton(r2, text="📷 Webcam", width=90, fg_color="#0284c7", command=self._start_webcam)
        self.webcam_btn.pack(side="left", padx=3)
        self.stop_btn = ctk.CTkButton(r2, text="■ Dừng", width=70, fg_color=COLORS["danger"], state="disabled", command=self.stop_active)
        self.stop_btn.pack(side="right", padx=(4, 0))

        r3 = ctk.CTkFrame(ctrl, fg_color="transparent")
        r3.pack(fill="x", padx=10, pady=(2, 8))
        ctk.CTkLabel(r3, text="Ẩn mũi xe:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        self.ego_mode_var = ctk.StringVar(value="Tự động")
        ctk.CTkSegmentedButton(
            r3, values=["Tắt", "Tự động", "Cắt đáy"], variable=self.ego_mode_var, width=210, command=self._on_ego_mode_change
        ).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(r3, text="Đáy:", font=ctk.CTkFont(size=11)).pack(side="left", padx=(0, 4))
        self.ego_pct_var = ctk.DoubleVar(value=14.0)
        self.ego_pct_lbl = ctk.CTkLabel(r3, text="14%", width=34, font=ctk.CTkFont(size=11, weight="bold"))
        self.ego_pct_lbl.pack(side="left")
        ctk.CTkSlider(
            r3, from_=4.0, to=28.0, number_of_steps=24, variable=self.ego_pct_var, width=100, command=self._on_ego_pct_change
        ).pack(side="left", padx=(2, 12))
        ctk.CTkLabel(
            r3,
            text="Tự động ổn định vùng mũi xe theo thời gian (EMA) & tự reset khi chuyển cảnh",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        prev_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        prev_card.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.info_lbl = ctk.CTkLabel(prev_card, text="Nhấn 🎞 Video mẫu Val hoặc Chọn MP4… để trải nghiệm Temporal EMA Smoothing.", font=ctk.CTkFont(size=12), text_color=COLORS["muted"])
        self.info_lbl.pack(anchor="w", padx=12, pady=(8, 4))
        self.progress = ctk.CTkProgressBar(prev_card, height=8)
        self.progress.set(0.0)
        self.progress.pack(fill="x", padx=12, pady=(0, 8))
        self.preview_lbl = ctk.CTkLabel(prev_card, text="Khung xem trước Video / Webcam", text_color=COLORS["muted"])
        self.preview_lbl.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def _on_ema_toggle(self):
        self._live_ema = bool(self.ema_var.get())

    def _on_alpha_change(self, v):
        self._live_alpha = float(v)
        self.alpha_lbl.configure(text=f"α={self._live_alpha:.2f}")

    def _on_opacity_change(self, v):
        self._live_opacity = float(v)

    def _on_layout_change(self, v):
        self._live_layout = LAYOUT_MAP.get(v, "overlay")

    def _on_ego_mode_change(self, v):
        self._live_ego_mode = EGO_MODE_MAP.get(v, "auto")

    def _on_ego_pct_change(self, v):
        self._live_ego_pct = float(v)
        self.ego_pct_lbl.configure(text=f"{int(round(self._live_ego_pct))}%")
        if self.ego_mode_var.get() != "Cắt đáy":
            self.ego_mode_var.set("Cắt đáy")
            self._live_ego_mode = "manual"

    def _set_running(self, running: bool):
        st = "disabled" if running else "normal"
        for b in (self.pick_btn, self.sample_btn, self.play_btn, self.export_btn, self.webcam_btn):
            b.configure(state=st)
        self.stop_btn.configure(state="normal" if running else "disabled")

    def stop_active(self):
        self._stop_event.set()
        self.status_cb("Đang dừng luồng Video/Webcam…")

    def _schedule_preview(self, bgr, txt, prog=None):
        if self._preview_pending:
            return
        self._preview_pending = True
        fc = bgr.copy()
        self.after(0, lambda f=fc, t=txt, p=prog: self._update_preview(f, t, p))

    def _update_preview(self, bgr, txt, prog=None):
        self._preview_pending = False
        ctk_img = fit_ctk_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), 960, 470)
        self._preview_ref = ctk_img
        self.preview_lbl.configure(text="", image=ctk_img)
        self.info_lbl.configure(text=txt, text_color=COLORS["text"])
        if prog is not None:
            self.progress.set(max(0.0, min(1.0, prog)))

    def _show_first_frame(self, path: Path):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        cap.release()
        if ok:
            self._update_preview(frame, f"Video sẵn sàng: {path.name} ({w}×{h} · {cnt} khung) — Nhấn ▶ Phát Live hoặc 💾 Xuất MP4.", 0.0)

    def _pick_video(self):
        p = filedialog.askopenfilename(title="Chọn video", filetypes=[("Video", "*.mp4;*.avi;*.mov;*.mkv"), ("Tất cả", "*.*")])
        if p:
            self.video_path = Path(p)
            self._show_first_frame(self.video_path)

    def _run_sample(self):
        sp = self.bundle_dir / "sample_bdd100k_drive.mp4"
        if not sp.is_file():
            messagebox.showwarning("Thiếu video mẫu", f"Không tìm thấy {sp}")
            return
        self.video_path = sp
        self._show_first_frame(sp)
        self._start_live()

    def _start_live(self):
        if self.video_path is None:
            self._pick_video()
            if self.video_path is None:
                return
        m_key = self.key_by_label[self.model_var.get()]
        vp = self.video_path
        self._stop_event.clear()
        self._preview_pending = False
        self._set_running(True)

        def _worker():
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                self.after(0, lambda: self._on_done(None, f"Không mở được video: {vp}"))
                return
            tot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            sm = OnnxTemporalEMASmoother(alpha=self._live_alpha if self._live_ema else 0.0)
            ego_tr = EgoHoodTemporalTracker()
            i = 0
            try:
                while not self._stop_event.is_set():
                    ok, fbgr = cap.read()
                    if not ok:
                        break
                    i += 1
                    ea = self._live_alpha if self._live_ema else 0.0
                    sm.alpha = ea
                    rgb = cv2.cvtColor(fbgr, cv2.COLOR_BGR2RGB)
                    res = self.engine.predict_image(Image.fromarray(rgb), m_key, tta_mode="single", return_probs=True)
                    prev_cuts = sm.scene_cuts_detected
                    msk = sm.update(res.probs, frame_rgb=rgb)
                    ego_mode = self._live_ego_mode
                    msk, hid_pct = ego_tr.apply(
                        msk, rgb, mode=ego_mode, manual_bottom_pct=self._live_ego_pct, scene_cut=(sm.scene_cuts_detected > prev_cuts)
                    )
                    top3 = ", ".join(f"{r['name']} {r['pct']:.0f}%" for r in mask_class_coverage(msk, top_k=3))
                    hood_hud = f" | Hood -{hid_pct:.0f}%" if hid_pct > 0 else (f" | Hood:{ego_mode}" if ego_mode != "off" else "")
                    hud = (f"ONNX LIVE | {m_key} | {res.fps:.1f} FPS | EMA a={ea:.2f} | Cut:{sm.scene_cuts_detected}{hood_hud}", f"Top: {top3}")
                    out_bgr = compose_video_frame_np(rgb, msk, layout=self._live_layout, opacity=self._live_opacity, hud_lines=hud)
                    self._schedule_preview(out_bgr, f"Phát Live [{i}/{tot}] · {res.fps:.2f} FPS ({res.provider}) · EMA α={ea:.2f} · Ẩn mũi xe: {hid_pct:.1f}%", i / tot)
                self.after(0, lambda n=i, t=tot, sc=sm.scene_cuts_detected: self._on_done(f"Đã phát xong {n}/{t} khung (tự reset EMA {sc} lần chuyển cảnh).", None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_done(None, e))
            finally:
                cap.release()

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _start_export(self):
        if self.video_path is None:
            self._pick_video()
            if self.video_path is None:
                return
        out = filedialog.asksaveasfilename(title="Lưu MP4", defaultextension=".mp4", filetypes=[("MP4", "*.mp4")], initialfile=f"{self.video_path.stem}_m33_v3.mp4")
        if not out:
            return
        m_key = self.key_by_label[self.model_var.get()]
        vp = self.video_path
        alpha = self._live_alpha if self._live_ema else 0.0
        layout, opacity = self._live_layout, self._live_opacity
        ego_mode, ego_pct = self._live_ego_mode, self._live_ego_pct
        self._stop_event.clear()
        self._preview_pending = False
        self._set_running(True)

        def _worker():
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                self.after(0, lambda: self._on_done(None, f"Không mở được video: {vp}"))
                return
            fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
            sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            tot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            ow = sw * 2 if layout == "side_by_side" else sw
            writer, codec = open_mp4_writer(Path(out), ow, sh, fps)
            sm = OnnxTemporalEMASmoother(alpha=alpha)
            ego_tr = EgoHoodTemporalTracker()
            i = 0
            try:
                while not self._stop_event.is_set():
                    ok, fbgr = cap.read()
                    if not ok:
                        break
                    i += 1
                    rgb = cv2.cvtColor(fbgr, cv2.COLOR_BGR2RGB)
                    res = self.engine.predict_image(Image.fromarray(rgb), m_key, tta_mode="single", return_probs=True)
                    prev_cuts = sm.scene_cuts_detected
                    msk = sm.update(res.probs, frame_rgb=rgb)
                    msk, hid_pct = ego_tr.apply(
                        msk, rgb, mode=ego_mode, manual_bottom_pct=ego_pct, scene_cut=(sm.scene_cuts_detected > prev_cuts)
                    )
                    top3 = ", ".join(f"{r['name']} {r['pct']:.0f}%" for r in mask_class_coverage(msk, top_k=3))
                    hood_hud = f" | Hood -{hid_pct:.0f}%" if hid_pct > 0 else (f" | Hood:{ego_mode}" if ego_mode != "off" else "")
                    hud = (f"M33 v3 ONNX | {m_key} | EMA a={alpha:.2f}{hood_hud}", f"Top: {top3}")
                    obgr = compose_video_frame_np(rgb, msk, layout=layout, opacity=opacity, hud_lines=hud)
                    writer.write(obgr)
                    self._schedule_preview(obgr, f"Đang xuất MP4 [{i}/{tot}] ({codec}) · {res.fps:.2f} FPS · Ẩn mũi xe: {hid_pct:.1f}%", i / tot)
                self.after(0, lambda n=i, c=codec, o=out: self._on_done(f"Đã xuất xong {n} khung ({c}) tại: {o}", None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_done(None, e))
            finally:
                cap.release()
                writer.release()

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _start_webcam(self):
        m_key = self.key_by_label[self.model_var.get()]
        self._stop_event.clear()
        self._preview_pending = False
        self._set_running(True)

        def _worker():
            cap = None
            for be in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
                c = cv2.VideoCapture(0, be)
                if c.isOpened():
                    ok, _ = c.read()
                    if ok:
                        cap = c
                        break
                c.release()
            if cap is None:
                err = "Không tìm thấy Webcam trên máy (Camera 0).\nHãy nhấn '🎞 Video mẫu Val' hoặc 'Chọn MP4…' để test Temporal EMA ngay."
                self.after(0, lambda e=err: self._on_done(None, e))
                return
            sm = OnnxTemporalEMASmoother(alpha=self._live_alpha if self._live_ema else 0.0)
            ego_tr = EgoHoodTemporalTracker()
            try:
                while not self._stop_event.is_set():
                    ok, fbgr = cap.read()
                    if not ok:
                        time.sleep(0.05)
                        continue
                    ea = self._live_alpha if self._live_ema else 0.0
                    sm.alpha = ea
                    rgb = cv2.cvtColor(fbgr, cv2.COLOR_BGR2RGB)
                    res = self.engine.predict_image(Image.fromarray(rgb), m_key, tta_mode="single", return_probs=True)
                    prev_cuts = sm.scene_cuts_detected
                    msk = sm.update(res.probs, frame_rgb=rgb)
                    ego_mode = self._live_ego_mode
                    msk, hid_pct = ego_tr.apply(
                        msk, rgb, mode=ego_mode, manual_bottom_pct=self._live_ego_pct, scene_cut=(sm.scene_cuts_detected > prev_cuts)
                    )
                    hood_hud = f" | Hood -{hid_pct:.0f}%" if hid_pct > 0 else (f" | Hood:{ego_mode}" if ego_mode != "off" else "")
                    obgr = compose_video_frame_np(rgb, msk, layout=self._live_layout, opacity=self._live_opacity, hud_lines=(f"WEBCAM | {res.fps:.1f} FPS | EMA a={ea:.2f}{hood_hud}",))
                    self._schedule_preview(obgr, f"Webcam Live · {res.fps:.2f} FPS · EMA α={ea:.2f} · Ẩn mũi xe: {hid_pct:.1f}%", None)
                self.after(0, lambda: self._on_done("Đã dừng Webcam Live.", None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_done(None, e))
            finally:
                cap.release()

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _on_done(self, msg, err):
        self._set_running(False)
        if err:
            self.info_lbl.configure(text=err.replace("\n", " "), text_color=COLORS["danger"])
            messagebox.showwarning("Video / Webcam", err)
        elif msg:
            self.info_lbl.configure(text=msg, text_color=COLORS["text"])
            self.status_cb(msg)


# ---------------------------------------------------------------------------
# TAB 3: ANALYTICS & REPORTS (ROUND 1 + ROUND 2 + EDA)
# ---------------------------------------------------------------------------
class PortableAnalyticsPage(ctk.CTkFrame):
    def __init__(self, master, bundle_dir: Path, status_cb):
        super().__init__(master, fg_color="transparent")
        self.reports_dir = bundle_dir / "reports"
        self.status_cb = status_cb
        self._img_refs = []
        self._build_ui()
        self._select("Vòng 2 · Tri-Arch 658M")

    def _build_ui(self):
        bar = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        bar.pack(fill="x", padx=12, pady=(10, 6))
        ctk.CTkLabel(bar, text="Báo cáo khoa học:", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=(14, 8), pady=10)
        self.tab_var = ctk.StringVar(value="Vòng 2 · Tri-Arch 658M")
        ctk.CTkSegmentedButton(
            bar, values=["Vòng 2 · Tri-Arch 658M", "Vòng 1 · SegFormer-B5 (4 nhánh)", "EDA 10K & Đối chiếu v6"],
            variable=self.tab_var, command=self._select,
        ).pack(side="left", pady=10)

        self.kpi_row = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_row.pack(fill="x", padx=12, pady=(0, 6))
        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.scroll.pack(fill="both", expand=True, padx=12, pady=(0, 10))

    def _read_json(self, p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def _set_kpis(self, cards):
        for w in self.kpi_row.winfo_children():
            w.destroy()
        for i, (t, v, s) in enumerate(cards):
            self.kpi_row.grid_columnconfigure(i, weight=1)
            c = ctk.CTkFrame(self.kpi_row, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            ctk.CTkLabel(c, text=t, font=ctk.CTkFont(size=11), text_color=COLORS["muted"]).pack(anchor="w", padx=10, pady=(8, 0))
            ctk.CTkLabel(c, text=v, font=ctk.CTkFont(size=19, weight="bold"), text_color=COLORS["accent"]).pack(anchor="w", padx=10, pady=2)
            ctk.CTkLabel(c, text=s, font=ctk.CTkFont(size=10), text_color=COLORS["muted"]).pack(anchor="w", padx=10, pady=(0, 8))

    def _add_table(self, title: str, scores: dict):
        if not scores:
            return
        card = ctk.CTkFrame(self.scroll, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        card.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 6))
        tbl = ctk.CTkFrame(card, fg_color="transparent")
        tbl.pack(fill="x", padx=12, pady=(0, 10))
        hdr = ["Mô hình / Nhánh", "mIoU 19", "mIoU 18", "FW-IoU", "PixAcc", "BF1 @4px", "Canon 798"]
        for c, h in enumerate(hdr):
            tbl.grid_columnconfigure(c, weight=(3 if c == 0 else 1))
            ctk.CTkLabel(tbl, text=h, font=ctk.CTkFont(size=11, weight="bold"), anchor=("w" if c == 0 else "e")).grid(row=0, column=c, sticky="ew", padx=6, pady=4)
        for ri, (name, sc) in enumerate(scores.items(), start=1):
            vals = [name, fmt_pct(sc.get("miou_19")), fmt_pct(sc.get("miou_18")), fmt_pct(sc.get("fw_iou")), fmt_pct(sc.get("pixel_accuracy")), fmt_pct(sc.get("boundary_f1")), fmt_pct(sc.get("canonical_798_miou"))]
            for c, val in enumerate(vals):
                ctk.CTkLabel(tbl, text=val, font=ctk.CTkFont(size=11, weight=("bold" if ("Ensemble" in name or c == 1) else "normal")), anchor=("w" if c == 0 else "e")).grid(row=ri, column=c, sticky="ew", padx=6, pady=3)

    def _add_chart(self, title: str, p: Path, max_w=1040, max_h=640):
        if not p.is_file():
            return
        card = ctk.CTkFrame(self.scroll, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        card.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 6))
        with Image.open(p) as im:
            ci = fit_ctk_image(im.copy(), max_w, max_h)
        self._img_refs.append(ci)
        ctk.CTkLabel(card, text="", image=ci).pack(padx=12, pady=(0, 12))

    def _select(self, label: str):
        for w in self.scroll.winfo_children():
            w.destroy()
        self._img_refs.clear()
        if "Vòng 2" in label:
            d = self.reports_dir / "round2"
            scores = self._read_json(d / "summary.json").get("scores") or {}
            ens = scores.get("Tri-Arch 658M Ensemble + Adaptive MS-TTA") or {}
            self._set_kpis([
                ("mIoU 19 lớp (Full 998)", fmt_pct(ens.get("miou_19")), "Tri-Arch 658M + Adaptive MS-TTA"),
                ("mIoU 18 lớp (bỏ train)", fmt_pct(ens.get("miou_18")), "Vượt 71% · 0% rò rỉ Val"),
                ("FW-IoU / Pixel Acc", f"{fmt_pct(ens.get('fw_iou'))} / {fmt_pct(ens.get('pixel_accuracy'))}", "Tiệm cận 90% FW-IoU"),
                ("Boundary F1 (@4 px)", fmt_pct(ens.get("boundary_f1")), "+13,92 đpt vs Baseline"),
                ("Canonical 798 Eval", fmt_pct(ens.get("canonical_798_miou")), "0.4 B5 · 0.5 DINOv2 · 0.1 ConvNeXt"),
            ])
            self._add_table("Bảng xếp hạng Vòng 2 (Tri-Arch 658M Native-HD Ensemble)", scores)
            self._add_chart("So sánh IoU 19 lớp & Điều kiện Ngày / Đêm / Mưa / Tuyết (Vòng 2)", d / "per_class_comparison.png")
            self._add_chart("Ma trận nhầm lẫn 19×19 · Tri-Arch 658M + Adaptive MS-TTA", d / "confusion_matrix_best.png", 860, 720)
            self._add_chart("Đường cong hội tụ Training Loss & Dev mIoU (3 kiến trúc)", d / "training_curves.png")
        elif "Vòng 1" in label:
            d = self.reports_dir / "round1"
            scores = self._read_json(d / "summary.json").get("scores") or {}
            p12 = scores.get("Pilot-1245 (Full v6) + Adaptive MS-TTA") or {}
            c86 = scores.get("Control-869 (BDD100K GT) + Adaptive MS-TTA") or {}
            p86 = scores.get("Pilot-869 (Mask HV v6) + Adaptive MS-TTA") or {}
            self._set_kpis([
                ("Quán quân · Pilot-1245", fmt_pct(p12.get("miou_19")), "Single 64,77% · Canon 66,03%"),
                ("Đối chứng · Control-869", fmt_pct(c86.get("miou_19")), "GT gốc BDD100K (869 ảnh)"),
                ("Song phẳng · Pilot-869", fmt_pct(p86.get("miou_19")), "Mask HV v6 trên cùng 869 ảnh"),
                ("Boundary F1 · Pilot-1245", fmt_pct(p12.get("boundary_f1")), "Vượt Control-869 (+0,77 đpt)"),
            ])
            self._add_table("Bảng đối chứng 4 nhánh Vòng 1 (SegFormer-B5 2 pha Native-HD)", scores)
            self._add_chart("So sánh 19 lớp & Điều kiện (4 nhánh Vòng 1)", d / "per_class_comparison.png")
            self._add_chart("Đường cong huấn luyện Pha 1 → Pha 2", d / "training_curves.png")
        else:
            d = self.reports_dir / "eda"
            self._set_kpis([
                ("Bộ nhãn học viên v6", "1.245 ảnh", "869 train · 211 test · 15 extra · 150 aug_cp"),
                ("Rò rỉ Val (3 lớp)", "0 / 0 / 0", "0 ID · 0 SHA-256 · 0 Video Clip"),
                ("Khớp GT (869 ảnh)", "94,8% trung vị", "PixAcc 92,32% · 19/19 lớp"),
                ("Boundary F1 Mask v6", "63,33% / 74,72%", "Mean / Micro @4 px"),
            ])
            self._add_chart("Cấu trúc nguồn ảnh bộ v6 (1.245 ảnh)", d / "student_source_composition.png")
            self._add_chart("Chất lượng Mask học viên v6 theo 19 lớp", d / "student_quality_per_class.png")
            self._add_chart("Phân bố 19 lớp BDD100K 10K", d / "class_distribution.png")
            self._add_chart("Phân tầng điều kiện Ngày / Đêm / Mưa / Tuyết (Val 998)", d / "val_conditions.png")
        self.status_cb(f"Đang xem: {label}")


# ---------------------------------------------------------------------------
# TAB 4: ABOUT & MODELS INFO
# ---------------------------------------------------------------------------
class PortableInfoPage(ctk.CTkFrame):
    def __init__(self, master, engine: OnnxInferenceEngine, bundle_dir: Path, status_cb):
        super().__init__(master, fg_color="transparent")
        self.engine = engine
        self.bundle_dir = bundle_dir
        self.status_cb = status_cb
        self._build_ui()

    def _build_ui(self):
        c1 = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        c1.pack(fill="x", padx=12, pady=(10, 8))
        ctk.CTkLabel(c1, text="M33 v3 SegVision Studio · Portable Demo Edition (ONNX)", font=ctk.CTkFont(size=15, weight="bold"), text_color=COLORS["accent"]).pack(anchor="w", padx=14, pady=(12, 4))
        provs = ", ".join(self.engine.providers_available)
        info = (
            f"Hệ điều hành: {platform.system()} {platform.release()} ({platform.machine()}) | ONNXRuntime Providers: {provs}\n"
            f"Thư mục dữ liệu gói: {self.bundle_dir}\n"
            "Phiên bản Portable này chạy trực tiếp bằng ONNXRuntime (không cần cài Python, PyTorch hay CUDA trên máy người test).\n"
            "• Mô hình chạy trực tiếp trong App: SegFormer-B5 HD [Pilot-1245] (65,66% TTA, khớp 100,0% PyTorch) & Baseline 0-shot (56,16%).\n"
            "• Kết quả SOTA đầy đủ Vòng 2 (Tri-Arch 658M Ensemble: 67,79% mIoU / 71,15% 18 lớp / 89,96% FW-IoU / 94,46% PixAcc) có sẵn tại tab Báo cáo."
        )
        ctk.CTkLabel(c1, text=info, justify="left", anchor="w", font=ctk.CTkFont(size=12)).pack(fill="x", padx=14, pady=(0, 10))
        ctk.CTkButton(c1, text="🧹 Giải phóng bộ nhớ RAM phiên ONNX", width=230, command=self._flush).pack(anchor="w", padx=14, pady=(0, 12))

        c2 = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        c2.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        ctk.CTkLabel(c2, text="Các mô hình ONNX đi kèm trong gói Demo", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(10, 6))
        for spec in self.engine.available_specs():
            sz_mb = round(spec.onnx_path.stat().st_size / (1024**2), 1)
            row = ctk.CTkFrame(c2, fg_color=COLORS["bg"], corner_radius=8)
            row.pack(fill="x", padx=14, pady=4)
            ctk.CTkLabel(row, text=f"✅  {spec.display_name}  ({sz_mb} MB · {spec.input_size[0]}×{spec.input_size[1]})", font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w", padx=10, pady=(6, 2))
            ctk.CTkLabel(row, text=f"mIoU 998 Val: {spec.miou_998} | BF1: {spec.bf1_998} — {spec.recommended_for}", font=ctk.CTkFont(size=11), text_color=COLORS["muted"]).pack(anchor="w", padx=10, pady=(0, 6))

    def _flush(self):
        self.engine.clear_cache()
        self.status_cb("Đã giải phóng bộ nhớ phiên ONNX.")


# ---------------------------------------------------------------------------
# MAIN PORTABLE APPLICATION SHELL
# ---------------------------------------------------------------------------
class M33PortableDemoApp(ctk.CTk):
    def __init__(self, bundle_dir: Path | None = None):
        super().__init__()
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.bundle_dir = bundle_dir or resolve_bundle_dir()
        self.engine = OnnxInferenceEngine(self.bundle_dir / "models")

        self.title("M33 v3 · SegVision Studio (Portable Demo — BDD100K 19-Class · 67,79% SOTA)")
        self.geometry("1420x880")
        self.minsize(1180, 740)
        self.configure(fg_color=COLORS["bg"])

        self.pages = {}
        self.nav_buttons = {}
        self._build_shell()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_shell(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        side = ctk.CTkFrame(self, width=230, fg_color=COLORS["sidebar"], corner_radius=0, border_width=1, border_color=COLORS["border"])
        side.grid(row=0, column=0, rowspan=2, sticky="nsew")
        side.grid_propagate(False)

        ctk.CTkLabel(side, text="M33 v3 SegVision", font=ctk.CTkFont(size=20, weight="bold"), text_color=COLORS["accent"]).pack(anchor="w", padx=18, pady=(20, 2))
        ctk.CTkLabel(side, text="Portable ONNX Demo\nBDD100K 19-Class · 67,79%", font=ctk.CTkFont(size=11), text_color=COLORS["muted"], justify="left").pack(anchor="w", padx=18, pady=(0, 18))

        for key, label in (
            ("inspect", "🖼  Soi ảnh & Đối chiếu"),
            ("video", "🎬  Video & Webcam EMA"),
            ("analytics", "📊  Báo cáo Vòng 1–2 & EDA"),
            ("info", "ℹ  Thông tin & Mô hình"),
        ):
            btn = ctk.CTkButton(
                side, text=label, height=40, anchor="w", corner_radius=10,
                fg_color="transparent", text_color=COLORS["text"], hover_color=COLORS["border"],
                font=ctk.CTkFont(size=13, weight="bold"), command=lambda k=key: self.show_page(k),
            )
            btn.pack(fill="x", padx=12, pady=4)
            self.nav_buttons[key] = btn

        tbox = ctk.CTkFrame(side, fg_color="transparent")
        tbox.pack(side="bottom", fill="x", padx=14, pady=16)
        ctk.CTkLabel(tbox, text="Giao diện:", font=ctk.CTkFont(size=11), text_color=COLORS["muted"]).pack(anchor="w", pady=(0, 4))
        self.mode_var = ctk.StringVar(value="Light")
        ctk.CTkSegmentedButton(tbox, values=["Light", "Dark"], variable=self.mode_var, command=lambda m: ctk.set_appearance_mode(m)).pack(fill="x")

        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        sbar = ctk.CTkFrame(self, height=30, fg_color=COLORS["card"], corner_radius=0, border_width=1, border_color=COLORS["border"])
        sbar.grid(row=1, column=1, sticky="ew")
        self.status_lbl = ctk.CTkLabel(
            sbar, text=f"Sẵn sàng · {len(self.engine.specs)} mô hình ONNX · Providers: {', '.join(self.engine.providers_available)}",
            font=ctk.CTkFont(size=11), text_color=COLORS["muted"], anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=12, pady=4)

        self.pages["inspect"] = PortableInspectPage(self.content, self.engine, self.bundle_dir, self.set_status)
        self.pages["video"] = PortableVideoPage(self.content, self.engine, self.bundle_dir, self.set_status)
        self.pages["analytics"] = PortableAnalyticsPage(self.content, self.bundle_dir, self.set_status)
        self.pages["info"] = PortableInfoPage(self.content, self.engine, self.bundle_dir, self.set_status)
        for p in self.pages.values():
            p.grid(row=0, column=0, sticky="nsew")
        self.show_page("inspect")

    def set_status(self, txt: str):
        self.status_lbl.configure(text=txt)

    def show_page(self, key: str):
        self.pages[key].tkraise()
        for k, b in self.nav_buttons.items():
            b.configure(fg_color=(COLORS["accent"] if k == key else "transparent"), text_color=("#ffffff" if k == key else COLORS["text"]))

    def _on_close(self):
        if "video" in self.pages:
            self.pages["video"].stop_active()
        self.engine.clear_cache()
        self.destroy()


def main():
    p = argparse.ArgumentParser(description="M33 v3 SegVision Studio — Portable Demo Edition")
    p.add_argument("--smoke-test", action="store_true", help="Kiểm thử tự động cả 4 trang + suy luận ONNX thật rồi thoát.")
    p.add_argument("--smoke-out", type=Path, default=None, help="Đường dẫn ghi kết quả smoke-test JSON.")
    args, _ = p.parse_known_args()

    if args.smoke_test:
        try:
            app = M33PortableDemoApp()
            app.update()
            for k in ("inspect", "video", "analytics", "info"):
                app.show_page(k)
                app.update()
            ip = app.pages["inspect"]
            assert ip.current_image is not None and ip.current_gt is not None, "Thiếu ảnh mẫu Val trong gói!"
            r_pilot = app.engine.predict_image(ip.current_image, "segformer_b5_pilot1245", tta_mode="single", return_probs=True)
            r_base = app.engine.predict_image(ip.current_image, "baseline_segformer_b5", tta_mode="single")
            ev_p = evaluate_vs_gt(ip.current_gt, r_pilot.mask)
            ev_b = evaluate_vs_gt(ip.current_gt, r_base.mask)
            sm = OnnxTemporalEMASmoother(0.35)
            img_rgb = np.asarray(ip.current_image, dtype=np.uint8)
            sm_mask = sm.update(r_pilot.probs, img_rgb)
            filt_auto, hid_auto = apply_ego_hood_filter(r_pilot.mask, img_rgb, mode="auto")
            filt_man, hid_man = EgoHoodTemporalTracker().apply(sm_mask, img_rgb, mode="manual", manual_bottom_pct=14.0)
            assert filt_auto.shape == r_pilot.mask.shape and hid_man > 10.0, "Bộ lọc Ego-Hood gặp lỗi!"
            payload = {
                "status": "PASS",
                "frozen": bool(getattr(sys, "frozen", False)),
                "models_loaded": list(app.engine.specs.keys()),
                "val_samples_count": len(ip.val_rows),
                "sample_id": ip.val_rows[0]["id"],
                "pilot_miou_pct": round(100.0 * (ev_p["miou"] or 0.0), 2),
                "baseline_miou_pct": round(100.0 * (ev_b["miou"] or 0.0), 2),
                "pilot_latency_ms": r_pilot.latency_ms,
                "ego_hood_auto_hidden_pct": hid_auto,
                "ego_hood_manual_hidden_pct": hid_man,
                "provider": r_pilot.provider,
            }
            if args.smoke_out is not None:
                args.smoke_out.parent.mkdir(parents=True, exist_ok=True)
                args.smoke_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[PORTABLE .EXE SMOKE TEST PASS] {payload}", flush=True)
            app._on_close()
            return 0
        except Exception as exc:
            if args.smoke_out is not None:
                args.smoke_out.parent.mkdir(parents=True, exist_ok=True)
                args.smoke_out.write_text(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2) + "\n", encoding="utf-8")
            raise

    app = M33PortableDemoApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
