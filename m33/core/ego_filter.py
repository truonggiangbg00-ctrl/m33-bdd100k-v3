"""Zero-PyTorch Post-Processing Ego-Vehicle Hood / Dashboard Suppression Filter (Auto Parabolic DP + Manual ROI)."""

import cv2
import numpy as np

from m33.core.labels import IGNORE


def detect_ego_hood_mask(
    rgb: np.ndarray,
    *,
    max_ratio: float = 0.25,
    sensitivity: float = 0.50,
) -> np.ndarray:
    """Detect the ego-vehicle hood/dashboard region at the bottom of a dashcam frame.

    Uses adaptive bottom brightness normalization, strongly horizontal-smoothed vertical Sobel
    gradients, dynamic-programming ridge tracking, and a degree-2 parabolic arch fit.
    Returns a boolean mask (H, W) where True = detected ego hood/dashboard.
    """
    h, w = rgb.shape[:2]
    if h < 48 or w < 64:
        return np.zeros((h, w), dtype=bool)

    y_start = int(h * (1.0 - float(np.clip(max_ratio, 0.08, 0.40))))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    roi_raw = gray[y_start:, :]
    rh = roi_raw.shape[0]
    if rh < 12:
        return np.zeros((h, w), dtype=bool)

    # Normalize dark/night dashboards gently so rim contrast remains detectable
    p85 = max(18.0, float(np.percentile(roi_raw, 85)))
    scale_norm = float(np.clip(80.0 / p85, 0.65, 2.8))
    roi = cv2.GaussianBlur(np.clip(roi_raw * scale_norm, 0.0, 255.0), (9, 5), 0)

    # Normalized Sobel-Y (units of gray-level/px); favors downward transition into dark hood/dash
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=5, scale=1.0 / 48.0)
    edge_score = np.abs(gy) * 0.45 + np.maximum(-gy, 0.0) * 1.05
    edge_h = cv2.GaussianBlur(edge_score, (61, 3), 0)
    edge_h[: min(4, rh), :] = 0.0
    edge_h[max(1, int(rh * 0.93)) :, :] = 0.0

    # Vectorized DP smooth ridge tracking over 128 horizontal columns
    n_cols = min(128, w)
    small = cv2.resize(edge_h, (n_cols, rh), interpolation=cv2.INTER_AREA)
    dp = np.zeros_like(small)
    ptr = np.zeros_like(small, dtype=np.int32)
    dp[:, 0] = small[:, 0]
    row_idx = np.arange(rh, dtype=np.int32)

    for x in range(1, n_cols):
        prev = dp[:, x - 1]
        best_v = np.full(rh, -1e9, dtype=np.float32)
        best_p = np.zeros(rh, dtype=np.int32)
        for d in (-2, -1, 0, 1, 2):
            y0_dst, y1_dst = max(0, d), min(rh, rh + d)
            y0_src, y1_src = max(0, -d), min(rh, rh - d)
            cand = prev[y0_src:y1_src] - abs(d) * 0.55
            better = cand > best_v[y0_dst:y1_dst]
            dst_sel = row_idx[y0_dst:y1_dst][better]
            best_v[dst_sel] = cand[better]
            best_p[dst_sel] = row_idx[y0_src:y1_src][better]
        dp[:, x] = small[:, x] + best_v
        ptr[:, x] = best_p

    path = np.zeros(n_cols, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for x in range(n_cols - 2, -1, -1):
        path[x] = ptr[path[x + 1], x + 1]

    # Fit smooth degree-2 arch (car hood / dashboard curves gently downward toward frame sides)
    xs_norm = np.linspace(-1.0, 1.0, n_cols)
    a, b, c = np.polyfit(xs_norm, path.astype(np.float32), deg=2)
    a = float(np.clip(a, -4.0, 45.0))
    b = float(np.clip(b, -15.0, 15.0))
    xs_full = np.linspace(-1.0, 1.0, w)
    y_curve = np.clip(np.round(a * xs_full**2 + b * xs_full + c), 0, rh - 1).astype(np.int32)

    # Validate rim continuity & downward brightness jump so no-hood scenes stay 100% untouched
    step_x = max(1, w // 320)
    col_vals = edge_h[y_curve[::step_x], np.arange(0, w, step_x)]
    mean_edge = float(col_vals.mean())
    med_edge = float(np.median(col_vals))
    min_edge = float(np.clip(9.2 - 8.0 * float(np.clip(sensitivity, 0.0, 1.0)), 2.5, 11.0))
    strong_frac = float((col_vals >= min_edge * 0.45).mean())

    yy = np.arange(rh)[:, None]
    below = yy >= y_curve[None, :]
    above = (yy < y_curve[None, :]) & (yy >= np.maximum(0, y_curve[None, :] - 35))
    d_luma = (float(roi[above].mean()) if above.any() else 0.0) - (float(roi[below].mean()) if below.any() else 255.0)

    is_hood = (
        mean_edge >= min_edge
        and med_edge >= min_edge * 0.55
        and strong_frac >= 0.55
        and d_luma >= 8.0
    )
    hood_mask = np.zeros((h, w), dtype=bool)
    if is_hood:
        # Include a subtle ~1.2% rim margin above the drop-off ridge to cover bright vent/hood lips
        rim_margin = max(2, int(round(h * 0.012)))
        y_adj = np.clip(y_curve - rim_margin, 0, rh - 1)
        hood_mask[y_start:, :] = yy >= y_adj[None, :]
    return hood_mask


def build_manual_bottom_mask(shape_hw: tuple[int, int], bottom_pct: float = 14.0) -> np.ndarray:
    """Create a gently arched bottom ROI mask covering approximately `bottom_pct`% of frame height."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    pct = float(np.clip(bottom_pct, 0.0, 35.0)) / 100.0
    mask = np.zeros((h, w), dtype=bool)
    if pct <= 1e-4 or h <= 0 or w <= 0:
        return mask
    # Gentle arch (slightly higher at center, slightly lower at corners like a windshield hood)
    xs = np.linspace(-1.0, 1.0, w)
    base_y = h * (1.0 - pct)
    arch = (h * min(0.03, pct * 0.18)) * (xs**2 - 0.35)
    y_curve = np.clip(np.round(base_y + arch), 0, h - 1).astype(np.int32)
    yy = np.arange(h)[:, None]
    mask = yy >= y_curve[None, :]
    return mask


def apply_ego_hood_filter(
    pred_mask: np.ndarray,
    rgb: np.ndarray,
    *,
    mode: str = "auto",
    manual_bottom_pct: float = 14.0,
    sensitivity: float = 0.50,
) -> tuple[np.ndarray, float]:
    """Return (filtered_mask_with_255_on_hood, hidden_area_pct) without modifying input array."""
    m = (mode or "off").lower()
    if m in ("off", "none", "tắt", "tat"):
        return pred_mask, 0.0
    if m in ("manual", "crop", "cắt đáy", "cat day"):
        hood = build_manual_bottom_mask(pred_mask.shape[:2], bottom_pct=manual_bottom_pct)
    else:
        hood = detect_ego_hood_mask(rgb, sensitivity=sensitivity)
    if not hood.any():
        return pred_mask, 0.0
    out = pred_mask.copy()
    out[hood] = IGNORE
    return out, round(100.0 * float(hood.mean()), 2)


class EgoHoodTemporalTracker:
    """Temporally stabilizes Auto Ego-Hood mask across fixed-camera video/webcam frames."""

    def __init__(self, ema_alpha: float = 0.75, sensitivity: float = 0.50):
        self.ema_alpha = float(np.clip(ema_alpha, 0.0, 0.95))
        self.sensitivity = float(sensitivity)
        self._prob_mask: np.ndarray | None = None

    def reset(self):
        self._prob_mask = None

    def apply(
        self,
        pred_mask: np.ndarray,
        rgb: np.ndarray,
        *,
        mode: str = "auto",
        manual_bottom_pct: float = 14.0,
        scene_cut: bool = False,
    ) -> tuple[np.ndarray, float]:
        m = (mode or "off").lower()
        if m in ("off", "none", "tắt", "tat"):
            self._prob_mask = None
            return pred_mask, 0.0
        if m in ("manual", "crop", "cắt đáy", "cat day"):
            self._prob_mask = None
            return apply_ego_hood_filter(pred_mask, rgb, mode="manual", manual_bottom_pct=manual_bottom_pct)

        if scene_cut:
            self._prob_mask = None
        cur = detect_ego_hood_mask(rgb, sensitivity=self.sensitivity).astype(np.float32)
        if self._prob_mask is None or self._prob_mask.shape != cur.shape:
            self._prob_mask = cur
        else:
            self._prob_mask = self.ema_alpha * self._prob_mask + (1.0 - self.ema_alpha) * cur
        hood = self._prob_mask >= 0.45
        if not hood.any():
            return pred_mask, 0.0
        out = pred_mask.copy()
        out[hood] = IGNORE
        return out, round(100.0 * float(hood.mean()), 2)
