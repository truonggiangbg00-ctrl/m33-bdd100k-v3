"""Shared visual theme, colors, fonts, and image-fitting helpers for M33 v3 SegVision Studio."""

import customtkinter as ctk
from PIL import Image

from m33.core.labels import CLASSES, CLASSES_VI, PALETTE

COLORS = {
    "bg": ("#f8fafc", "#0f172a"),
    "sidebar": ("#ffffff", "#111827"),
    "card": ("#ffffff", "#1e293b"),
    "border": ("#e2e8f0", "#334155"),
    "text": ("#0f172a", "#f8fafc"),
    "muted": ("#64748b", "#94a3b8"),
    "accent": ("#2563eb", "#3b82f6"),
    "accent_hover": ("#1d4ed8", "#2563eb"),
    "emerald": ("#059669", "#10b981"),
    "amber": ("#d97706", "#f59e0b"),
    "danger": ("#dc2626", "#ef4444"),
}


def rgb_to_hex(rgb) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def fit_ctk_image(pil_img: Image.Image, max_w: int, max_h: int) -> ctk.CTkImage:
    """Resize PIL image preserving aspect ratio and wrap in CTkImage cleanly."""
    iw, ih = max(1, pil_img.width), max(1, pil_img.height)
    scale = min(max_w / iw, max_h / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = pil_img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)
    return ctk.CTkImage(light_image=resized, dark_image=resized, size=(nw, nh))


def fmt_pct_ui(v) -> str:
    return "—" if v is None else f"{100.0 * float(v):.2f}%"


def build_palette_legend(parent) -> ctk.CTkFrame:
    """Compact wrapped 19-class BDD100K color legend strip."""
    box = ctk.CTkFrame(parent, fg_color=COLORS["card"], corner_radius=10, border_width=1, border_color=COLORS["border"])
    grid = ctk.CTkFrame(box, fg_color="transparent")
    grid.pack(fill="x", padx=10, pady=8)
    cols = 5
    for idx, name in enumerate(CLASSES):
        r, c = divmod(idx, cols)
        cell = ctk.CTkFrame(grid, fg_color="transparent")
        cell.grid(row=r, column=c, sticky="w", padx=(0, 12), pady=2)
        swatch = ctk.CTkLabel(cell, text="  ", width=14, height=14, corner_radius=3, fg_color=rgb_to_hex(PALETTE[idx]))
        swatch.pack(side="left", padx=(0, 6))
        ctk.CTkLabel(
            cell,
            text=f"{idx:02d} {name} ({CLASSES_VI[name]})",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text"],
        ).pack(side="left")
    return box
