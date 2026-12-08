"""Analytics & Reports Page: Interactive KPI cards, Round 1 & Round 2 comparison charts, Confusion Matrix & EDA."""

from pathlib import Path

import customtkinter as ctk
from PIL import Image

from m33.core.config import read_json, resolve_path
from m33.ui.theme import COLORS, fit_ctk_image, fmt_pct_ui


class AnalyticsPage(ctk.CTkFrame):
    """Displays KPI summary cards, Round 2 / Round 1 / EDA charts, confusion matrix, and full study tables."""

    def __init__(self, master, status_cb):
        super().__init__(master, fg_color="transparent")
        self.status_cb = status_cb
        self._img_refs = []
        self._build_ui()
        self._select_dataset("Vòng 2 · Tri-Arch 658M")

    def _build_ui(self):
        # Top switcher bar
        bar = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        bar.pack(fill="x", padx=14, pady=(12, 8))

        ctk.CTkLabel(bar, text="Nguồn báo cáo:", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left", padx=(14, 8), pady=10)
        self.tab_var = ctk.StringVar(value="Vòng 2 · Tri-Arch 658M")
        ctk.CTkSegmentedButton(
            bar,
            values=["Vòng 2 · Tri-Arch 658M", "Vòng 1 · SegFormer-B5 (4 nhánh)", "EDA 10K & Đối chiếu v6"],
            variable=self.tab_var,
            command=self._select_dataset,
        ).pack(side="left", pady=10)

        # KPI cards row
        self.kpi_row = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_row.pack(fill="x", padx=14, pady=(0, 8))

        # Scrollable gallery + summary table
        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.scroll.pack(fill="both", expand=True, padx=14, pady=(0, 12))

    def _add_kpi_cards(self, cards: list[tuple[str, str, str]]):
        for w in self.kpi_row.winfo_children():
            w.destroy()
        for idx, (title, value, sub) in enumerate(cards):
            self.kpi_row.grid_columnconfigure(idx, weight=1)
            card = ctk.CTkFrame(self.kpi_row, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=11), text_color=COLORS["muted"]).pack(anchor="w", padx=12, pady=(8, 0))
            ctk.CTkLabel(card, text=value, font=ctk.CTkFont(size=20, weight="bold"), text_color=COLORS["accent"]).pack(anchor="w", padx=12, pady=2)
            ctk.CTkLabel(card, text=sub, font=ctk.CTkFont(size=10), text_color=COLORS["muted"]).pack(anchor="w", padx=12, pady=(0, 8))

    def _add_chart_card(self, title: str, img_path: Path, max_w: int = 1040, max_h: int = 640):
        if not img_path.is_file():
            return
        card = ctk.CTkFrame(self.scroll, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        card.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 6))
        with Image.open(img_path) as im:
            ctk_img = fit_ctk_image(im.copy(), max_w, max_h)
        self._img_refs.append(ctk_img)
        ctk.CTkLabel(card, text="", image=ctk_img).pack(padx=12, pady=(0, 12))

    def _add_scores_table(self, title: str, scores_dict: dict):
        if not scores_dict:
            return
        card = ctk.CTkFrame(self.scroll, fg_color=COLORS["card"], corner_radius=12, border_width=1, border_color=COLORS["border"])
        card.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=12, pady=(10, 6))

        tbl = ctk.CTkFrame(card, fg_color="transparent")
        tbl.pack(fill="x", padx=12, pady=(0, 10))
        headers = ["Mô hình / Nhánh", "mIoU 19", "mIoU 18", "FW-IoU", "PixAcc", "BF1 @4px", "Canon 798"]
        for c, h in enumerate(headers):
            tbl.grid_columnconfigure(c, weight=(3 if c == 0 else 1))
            ctk.CTkLabel(tbl, text=h, font=ctk.CTkFont(size=11, weight="bold"), anchor=("w" if c == 0 else "e")).grid(
                row=0, column=c, sticky="ew", padx=6, pady=4
            )
        for r_i, (name, sc) in enumerate(scores_dict.items(), start=1):
            vals = [
                name,
                fmt_pct_ui(sc.get("miou_19")),
                fmt_pct_ui(sc.get("miou_18")),
                fmt_pct_ui(sc.get("fw_iou")),
                fmt_pct_ui(sc.get("pixel_accuracy")),
                fmt_pct_ui(sc.get("boundary_f1")),
                fmt_pct_ui(sc.get("canonical_798_miou")),
            ]
            for c, val in enumerate(vals):
                weight = "bold" if ("Ensemble" in name or c == 1) else "normal"
                ctk.CTkLabel(tbl, text=val, font=ctk.CTkFont(size=11, weight=weight), anchor=("w" if c == 0 else "e")).grid(
                    row=r_i, column=c, sticky="ew", padx=6, pady=3
                )

    def _select_dataset(self, label: str):
        for w in self.scroll.winfo_children():
            w.destroy()
        self._img_refs.clear()

        if "Vòng 2" in label:
            r2 = resolve_path("reports/studies/round2-tri-arch-658m")
            summary = read_json(r2 / "summary.json") if (r2 / "summary.json").is_file() else {}
            scores = summary.get("scores") or {}
            ens = scores.get("Tri-Arch 658M Ensemble + Adaptive MS-TTA") or {}
            self._add_kpi_cards([
                ("mIoU 19 lớp (Full 998 Val)", fmt_pct_ui(ens.get("miou_19")), "Tri-Arch 658M + Adaptive MS-TTA"),
                ("mIoU 18 lớp (bỏ train)", fmt_pct_ui(ens.get("miou_18")), "Vượt ngưỡng 71% không rò rỉ"),
                ("FW-IoU / Pixel Accuracy", f"{fmt_pct_ui(ens.get('fw_iou'))} / {fmt_pct_ui(ens.get('pixel_accuracy'))}", "Tiệm cận 90% FW-IoU"),
                ("Boundary F1 (@4 px)", fmt_pct_ui(ens.get("boundary_f1")), "+13,92 đpt so với Baseline"),
                ("Canonical 798 Eval", fmt_pct_ui(ens.get("canonical_798_miou")), "Trọng số 0.4 / 0.5 / 0.1 trên dev"),
            ])
            self._add_scores_table("Bảng xếp hạng Vòng 2 (SegFormer-B5 + DINOv2-L + ConvNeXt-L + Tri-Arch 658M)", scores)
            self._add_chart_card("So sánh IoU 19 lớp & Điều kiện Ngày / Đêm / Mưa / Tuyết (Vòng 2)", r2 / "per_class_comparison.png")
            self._add_chart_card("Ma trận nhầm lẫn 19×19 · Tri-Arch 658M + Adaptive MS-TTA", r2 / "confusion_matrix_best.png", max_w=860, max_h=720)
            self._add_chart_card("Đường cong hội tụ Training Loss & Dev mIoU (3 kiến trúc)", r2 / "training_curves.png")
        elif "Vòng 1" in label:
            r1 = resolve_path("reports/studies/segformer-b5-v3")
            summary = read_json(r1 / "summary.json") if (r1 / "summary.json").is_file() else {}
            scores = summary.get("scores") or {}
            p1245 = scores.get("Pilot-1245 (Full v6) + Adaptive MS-TTA") or {}
            c869 = scores.get("Control-869 (BDD100K GT) + Adaptive MS-TTA") or {}
            p869 = scores.get("Pilot-869 (Mask HV v6) + Adaptive MS-TTA") or {}
            self._add_kpi_cards([
                ("Quán quân · Pilot-1245 (Full v6)", fmt_pct_ui(p1245.get("miou_19")), "Single 64,77% · Canon 66,03%"),
                ("Đối chứng · Control-869 (GT gốc)", fmt_pct_ui(c869.get("miou_19")), "Single 64,57% · Canon 65,51%"),
                ("Song phẳng · Pilot-869 (v6 cắt)", fmt_pct_ui(p869.get("miou_19")), "Đúng cùng 869 ảnh 10k/train"),
                ("Boundary F1 · Pilot-1245", fmt_pct_ui(p1245.get("boundary_f1")), "Vượt Control-869 (+0,77 đpt)"),
            ])
            self._add_scores_table("Bảng tổng hợp 4 nhánh Vòng 1 (SegFormer-B5 2 pha Native-HD)", scores)
            self._add_chart_card("So sánh IoU 19 lớp & Điều kiện (4 nhánh Vòng 1)", r1 / "per_class_comparison.png")
            self._add_chart_card("Đường cong huấn luyện Pha 1 (512×896) → Pha 2 (704×1280)", r1 / "training_curves.png")
        else:
            eda = resolve_path("reports/eda")
            comp = eda / "student_vs_bdd100k"
            self._add_kpi_cards([
                ("Bộ nhãn học viên v6", "1.245 ảnh", "869 train · 211 test · 15 extra · 150 aug_cp"),
                ("Rò rỉ Val (3 lớp)", "0 / 0 / 0", "0 ID · 0 SHA-256 · 0 Video Clip"),
                ("Khớp GT (869 ảnh)", "94,8% trung vị", "PixAcc 92,32% · 19/19 lớp đủ mặt"),
                ("Boundary F1 Mask v6", "63,33% / 74,72%", "Mean / Micro @4 px trên 869 ảnh"),
            ])
            self._add_chart_card("Cấu trúc nguồn ảnh bộ v6 (1.245 ảnh)", comp / "student_source_composition.png")
            self._add_chart_card("Chất lượng Mask học viên v6 theo 19 lớp", comp / "student_quality_per_class.png")
            self._add_chart_card("Phân bố 19 lớp BDD100K 10K (train vs val)", eda / "class_distribution.png")
            self._add_chart_card("Phân tầng điều kiện Ngày / Đêm / Mưa / Tuyết (Val 998)", eda / "val_conditions.png")
        self.status_cb(f"Đang xem mục: {label}")
