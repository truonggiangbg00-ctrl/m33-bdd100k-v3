"""Main Window Shell for M33 v3 SegVision Studio (CustomTkinter Modular Desktop App)."""

import customtkinter as ctk

from m33.inference.engine import InferenceEngine
from m33.ui.analytics_page import AnalyticsPage
from m33.ui.inspect_page import InspectPage
from m33.ui.settings_page import SettingsPage
from m33.ui.theme import COLORS
from m33.ui.video_page import VideoPage


class M33SegVisionV3App(ctk.CTk):
    """M33 v3 SegVision Studio — Interactive Inference, Video EMA, Round 1–2 Analytics, and Packaging."""

    def __init__(self, device: str = "auto"):
        super().__init__()
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.title("M33 v3 · SegVision Studio — BDD100K 19-Class Tri-Arch 658M (67,79% mIoU)")
        self.geometry("1420x880")
        self.minsize(1180, 740)
        self.configure(fg_color=COLORS["bg"])

        self.engine = InferenceEngine(device=device, max_cached_models=2)
        self.pages: dict[str, ctk.CTkFrame] = {}
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        self._active_key = ""

        self._build_shell()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_shell(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left Navigation Sidebar
        side = ctk.CTkFrame(self, width=230, fg_color=COLORS["sidebar"], corner_radius=0, border_width=1, border_color=COLORS["border"])
        side.grid(row=0, column=0, rowspan=2, sticky="nsew")
        side.grid_propagate(False)

        ctk.CTkLabel(side, text="M33 v3 SegVision", font=ctk.CTkFont(size=20, weight="bold"), text_color=COLORS["accent"]).pack(
            anchor="w", padx=18, pady=(20, 2)
        )
        ctk.CTkLabel(
            side, text="BDD100K 19-Class · 67,79% mIoU\nTri-Arch 658M Native-HD",
            font=ctk.CTkFont(size=11), text_color=COLORS["muted"], justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 18))

        nav_items = [
            ("inspect", "🖼  Soi ảnh & Đối chiếu"),
            ("video", "🎬  Video & Webcam EMA"),
            ("analytics", "📊  Báo cáo Vòng 1–2 & EDA"),
            ("settings", "⚙  Mô hình & Xuất ONNX"),
        ]
        for key, label in nav_items:
            btn = ctk.CTkButton(
                side,
                text=label,
                height=40,
                anchor="w",
                corner_radius=10,
                fg_color="transparent",
                text_color=COLORS["text"],
                hover_color=COLORS["border"],
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(fill="x", padx=12, pady=4)
            self.nav_buttons[key] = btn

        # Theme switcher at bottom of sidebar
        theme_box = ctk.CTkFrame(side, fg_color="transparent")
        theme_box.pack(side="bottom", fill="x", padx=14, pady=16)
        ctk.CTkLabel(theme_box, text="Giao diện:", font=ctk.CTkFont(size=11), text_color=COLORS["muted"]).pack(anchor="w", pady=(0, 4))
        self.mode_var = ctk.StringVar(value="Light")
        ctk.CTkSegmentedButton(
            theme_box, values=["Light", "Dark"], variable=self.mode_var,
            command=lambda m: ctk.set_appearance_mode(m),
        ).pack(fill="x")

        # Content container
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        # Status bar
        status_bar = ctk.CTkFrame(self, height=30, fg_color=COLORS["card"], corner_radius=0, border_width=1, border_color=COLORS["border"])
        status_bar.grid(row=1, column=1, sticky="ew")
        self.status_lbl = ctk.CTkLabel(
            status_bar,
            text=f"Sẵn sàng · Thiết bị: {self.engine.device} · {len(self.engine.specs)} mô hình khả dụng",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["muted"],
            anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=12, pady=4)

        # Instantiate 4 modular pages
        self.pages["inspect"] = InspectPage(self.content, self.engine, self.set_status)
        self.pages["video"] = VideoPage(self.content, self.engine, self.set_status)
        self.pages["analytics"] = AnalyticsPage(self.content, self.set_status)
        self.pages["settings"] = SettingsPage(self.content, self.engine, self.set_status)
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

        self.show_page("inspect")

    def set_status(self, text: str):
        self.status_lbl.configure(text=text)

    def show_page(self, key: str):
        if key not in self.pages:
            return
        self._active_key = key
        self.pages[key].tkraise()
        for k, btn in self.nav_buttons.items():
            if k == key:
                btn.configure(fg_color=COLORS["accent"], text_color="#ffffff")
            else:
                btn.configure(fg_color="transparent", text_color=COLORS["text"])

    def _on_close(self):
        if "video" in self.pages:
            self.pages["video"].stop_active()
        self.engine.clear_cache()
        self.destroy()


def main(smoke_test: bool = False, device: str = "auto") -> int:
    app = M33SegVisionV3App(device=device)
    if smoke_test:
        app.update_idletasks()
        for k in ("inspect", "video", "analytics", "settings"):
            app.show_page(k)
            app.update_idletasks()
        app._on_close()
        print("[UI SMOKE TEST] Khởi tạo thành công toàn bộ 4 trang M33 v3 SegVision Studio!", flush=True)
        return 0
    app.mainloop()
    return 0
