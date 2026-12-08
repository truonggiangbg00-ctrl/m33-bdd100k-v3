"""Models, Hardware & Packaging Page: Model Inventory, GPU VRAM Control, and 1-Click ONNX Export."""

import os
import threading
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
import torch

from m33.core.config import resolve_path
from m33.inference.engine import InferenceEngine, discover_models
from m33.inference.onnx_export import export_model_to_onnx
from m33.ui.theme import COLORS, fmt_pct_ui


class SettingsPage(ctk.CTkFrame):
    """Model inventory, RTX 3060 GPU controls, ONNX exporter, and project folder shortcuts."""

    def __init__(self, master, engine: InferenceEngine, status_cb):
        super().__init__(master, fg_color="transparent")
        self.engine = engine
        self.status_cb = status_cb
        self._exporting = False
        self._build_ui()

    def _build_ui(self):
        # Hardware & Quick Actions card
        hw = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        hw.pack(fill="x", padx=14, pady=(12, 8))

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Only"
        total_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        hw_txt = f"Thiết bị suy luận: {gpu_name} ({total_gb:.1f} GB VRAM) | AMP: {self.engine.amp_dtype} | PyTorch {torch.__version__}"
        ctk.CTkLabel(hw, text="Phần cứng & Quản lý VRAM", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(10, 2))
        self.hw_lbl = ctk.CTkLabel(hw, text=hw_txt, font=ctk.CTkFont(size=12), text_color=COLORS["muted"])
        self.hw_lbl.pack(anchor="w", padx=14, pady=(0, 8))

        btn_row = ctk.CTkFrame(hw, fg_color="transparent")
        btn_row.pack(fill="x", padx=14, pady=(0, 12))
        ctk.CTkButton(btn_row, text="🧹 Giải phóng cache VRAM", width=185, command=self._flush_vram).pack(side="left", padx=(0, 8))
        self.onnx_btn = ctk.CTkButton(
            btn_row, text="📦 Xuất ONNX SegFormer-B5 HD (512×896)", width=270, fg_color=COLORS["emerald"], command=self._export_onnx
        )
        self.onnx_btn.pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            btn_row, text="📂 Mở thư mục báo cáo", width=175, fg_color=COLORS["accent"], command=self._open_reports_dir
        ).pack(side="left")

        self.onnx_log = ctk.CTkLabel(
            hw, text="Sẵn sàng xuất ONNX & kiểm chứng sai số trên onnxruntime.",
            font=ctk.CTkFont(size=11), text_color=COLORS["muted"], anchor="w", justify="left",
        )
        self.onnx_log.pack(fill="x", padx=14, pady=(0, 10))

        # Model registry table
        reg = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        reg.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        ctk.CTkLabel(reg, text="Danh mục 7 mô hình M33 v3 đã huấn luyện & đối chứng", font=ctk.CTkFont(size=14, weight="bold")).pack(
            anchor="w", padx=14, pady=(10, 6)
        )

        scroll = ctk.CTkScrollableFrame(reg, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        headers = ["Mô hình", "Tham số", "Size", "Single mIoU", "TTA mIoU", "BF1", "Trạng thái", "Khuyến nghị"]
        for c, h in enumerate(headers):
            scroll.grid_columnconfigure(c, weight=(3 if c in (0, 7) else 1))
            ctk.CTkLabel(scroll, text=h, font=ctk.CTkFont(size=11, weight="bold"), anchor="w").grid(
                row=0, column=c, sticky="ew", padx=6, pady=4
            )

        for r_i, spec in enumerate(discover_models(include_unavailable=True), start=1):
            st_txt = "✅ Sẵn sàng" if spec.available else "⏳ Chưa có"
            st_col = COLORS["emerald"] if spec.available else COLORS["muted"]
            vals = [
                spec.display_name,
                f"{spec.params_m:.1f}M",
                f"{spec.input_size[0]}×{spec.input_size[1]}",
                fmt_pct_ui(spec.miou_single),
                fmt_pct_ui(spec.miou_tta),
                fmt_pct_ui(spec.bf1_tta),
                st_txt,
                spec.recommended_for,
            ]
            for c, v in enumerate(vals):
                ctk.CTkLabel(
                    scroll,
                    text=v,
                    font=ctk.CTkFont(size=11, weight=("bold" if c in (0, 4) else "normal")),
                    text_color=(st_col if c == 6 else COLORS["text"]),
                    anchor="w",
                    wraplength=(260 if c == 7 else 0),
                ).grid(row=r_i, column=c, sticky="ew", padx=6, pady=4)

    def _flush_vram(self):
        self.engine.clear_cache()
        alloc = (torch.cuda.memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
        self.status_cb(f"Đã giải phóng toàn bộ model khỏi GPU cache (VRAM đang dùng: {alloc:.2f} GB).")

    def _open_reports_dir(self):
        p = resolve_path("reports/studies")
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(p))

    def _export_onnx(self):
        if self._exporting:
            return
        src = resolve_path("checkpoints/studies/segformer-b5-v3/pilot_1245/phase2_704x1280/best")
        if not (src / "model.safetensors").is_file():
            messagebox.showwarning("Thiếu checkpoint", f"Không tìm thấy {src}")
            return
        out = resolve_path("exports/segformer_b5_pilot1245_512x896.onnx")
        self._exporting = True
        self.onnx_btn.configure(state="disabled", text="Đang xuất & kiểm chứng ONNX…")
        self.onnx_log.configure(text="Đang xuất SegFormer-B5 HD sang ONNX (opset 17) và kiểm chứng bằng onnxruntime…")

        def _worker():
            try:
                info = export_model_to_onnx(src, out, input_size=(512, 896), opset=17, verify_ort=True)
                msg = (
                    f"✅ Đã xuất thành công: {info['onnx_path']} ({info['size_mb']} MB) | "
                    f"ORT ({info.get('ort_provider', 'N/A')}): max_diff={info.get('max_abs_diff', '—')} | "
                    f"khớp argmax={info.get('argmax_agreement_pct', '—')}% | {info.get('ort_ms_per_image', '—')} ms/ảnh"
                )
                self.after(0, lambda m=msg: self._on_onnx_done(m, None))
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda e=err_msg: self._on_onnx_done(None, e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_onnx_done(self, msg, err):
        self._exporting = False
        self.onnx_btn.configure(state="normal", text="📦 Xuất ONNX SegFormer-B5 HD (512×896)")
        if err:
            self.onnx_log.configure(text=f"❌ Lỗi xuất ONNX: {err}", text_color=COLORS["danger"])
            self.status_cb(f"Lỗi xuất ONNX: {err}")
        else:
            self.onnx_log.configure(text=msg, text_color=COLORS["emerald"])
            self.status_cb(msg)
