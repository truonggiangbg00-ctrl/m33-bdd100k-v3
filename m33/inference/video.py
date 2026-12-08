"""Real-time Video & Webcam Semantic Segmentation with Temporal EMA Probability Smoothing."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from m33.core.ego_filter import EgoHoodTemporalTracker
from m33.core.labels import IGNORE, PALETTE
from m33.inference.engine import InferenceEngine, mask_class_coverage


class TemporalEMASmoother:
    """Pixel-wise Temporal EMA probability filter with automatic scene-cut reset.

    Formula: P_t^smooth = (1 - alpha) * P_t + alpha * P_{t-1}^smooth
    Eliminates flickering on poles, signs, pedestrians, and night frames without ghosting across cuts.
    """

    def __init__(self, alpha: float = 0.35, scene_cut_thresh: float = 28.0):
        self.alpha = float(np.clip(alpha, 0.0, 0.85))
        self.scene_cut_thresh = float(scene_cut_thresh)
        self._ema_probs: torch.Tensor | None = None
        self._prev_thumb: np.ndarray | None = None
        self.scene_cuts_detected: int = 0

    def reset(self):
        self._ema_probs = None
        self._prev_thumb = None

    def update(self, probs_chw: torch.Tensor, frame_rgb: np.ndarray | None = None) -> np.ndarray:
        """Update EMA buffer with current (C, H, W) probabilities and return smoothed uint8 mask (H, W)."""
        if frame_rgb is not None and self.scene_cut_thresh > 0:
            thumb = cv2.resize(frame_rgb, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if self._prev_thumb is not None:
                diff = float(np.abs(thumb - self._prev_thumb).mean())
                if diff >= self.scene_cut_thresh:
                    self._ema_probs = None
                    self.scene_cuts_detected += 1
            self._prev_thumb = thumb

        cur = probs_chw.detach().float()
        if self.alpha <= 1e-6 or self._ema_probs is None or self._ema_probs.shape != cur.shape:
            self._ema_probs = cur.clone()
        else:
            self._ema_probs.mul_(self.alpha).add_(cur, alpha=(1.0 - self.alpha))
        return self._ema_probs.argmax(dim=0).cpu().numpy().astype(np.uint8)


def compose_video_frame(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    layout: str = "overlay",
    opacity: float = 0.48,
    hud_lines: tuple[str, ...] = (),
) -> np.ndarray:
    """Render BGR OpenCV frame (overlay or side-by-side) with clean translucent HUD."""
    alpha = float(np.clip(opacity, 0.0, 1.0))
    overlay = frame_rgb.copy()
    valid = mask != IGNORE
    if valid.any() and alpha > 0.0:
        overlay[valid] = ((1.0 - alpha) * overlay[valid] + alpha * PALETTE[mask[valid]]).astype(np.uint8)

    if layout == "side_by_side":
        composed = np.concatenate([frame_rgb, overlay], axis=1)
    elif layout == "mask_only":
        pure = np.zeros_like(frame_rgb)
        if valid.any():
            pure[valid] = PALETTE[mask[valid]]
        composed = pure
    else:
        composed = overlay

    bgr = cv2.cvtColor(composed, cv2.COLOR_RGB2BGR)
    if hud_lines:
        box_h = 18 + 22 * len(hud_lines)
        box_w = min(bgr.shape[1] - 16, max(280, max(len(s) for s in hud_lines) * 9 + 24))
        sub = bgr[10 : 10 + box_h, 10 : 10 + box_w]
        if sub.size > 0:
            bg = np.full_like(sub, (15, 23, 42))
            bgr[10 : 10 + box_h, 10 : 10 + box_w] = cv2.addWeighted(bg, 0.72, sub, 0.28, 0.0)
        for i, txt in enumerate(hud_lines):
            cv2.putText(
                bgr,
                txt,
                (20, 32 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )
    return bgr


def open_video_writer(out_path: Path, width: int, height: int, fps: float) -> tuple[cv2.VideoWriter, str]:
    """Open MP4 writer preferring H.264 (avc1) with automatic mp4v fallback."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_safe = float(fps) if (fps and fps > 1.0) else 24.0
    for codec in ("mp4v", "avc1", "H264"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_safe, (int(width), int(height)))
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Không thể khởi tạo VideoWriter cho tệp: {out_path}")


def process_video_file(
    engine: InferenceEngine,
    video_path: Path,
    out_path: Path,
    model_key: str,
    *,
    tta_mode: str = "single",
    temporal_alpha: float = 0.35,
    layout: str = "overlay",
    opacity: float = 0.48,
    ego_hood_mode: str = "auto",
    ego_bottom_pct: float = 14.0,
    max_frames: int | None = None,
    stride: int = 1,
    input_size_override: tuple[int, int] | None = None,
    progress_cb=None,
    stop_event=None,
) -> dict:
    """Run segmentation + Temporal EMA smoothing + Ego-Hood suppression over a video file and export annotated MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được tệp video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(stride))
    out_fps = max(1.0, src_fps / step)
    out_w = src_w * 2 if layout == "side_by_side" else src_w
    out_h = src_h

    writer, codec_used = open_video_writer(Path(out_path), out_w, out_h, out_fps)
    smoother = TemporalEMASmoother(alpha=temporal_alpha)
    ego_tracker = EgoHoodTemporalTracker()

    processed = 0
    raw_idx = 0
    t_start = time.perf_counter()
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break
            raw_idx += 1
            if (raw_idx - 1) % step != 0:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            res = engine.predict_image(
                pil_img,
                model_key,
                tta_mode=tta_mode,
                input_size_override=input_size_override,
                return_probs=True,
            )
            prev_cuts = smoother.scene_cuts_detected
            smooth_mask = smoother.update(res.probs, frame_rgb=frame_rgb)
            smooth_mask, hidden_pct = ego_tracker.apply(
                smooth_mask,
                frame_rgb,
                mode=ego_hood_mode,
                manual_bottom_pct=ego_bottom_pct,
                scene_cut=(smoother.scene_cuts_detected > prev_cuts),
            )
            top3 = ", ".join(f"{r['name']} {r['pct']:.0f}%" for r in mask_class_coverage(smooth_mask, top_k=3))
            hood_tag = f" | Hood -{hidden_pct:.0f}%" if hidden_pct > 0 else (f" | Hood:{ego_hood_mode}" if ego_hood_mode != "off" else "")
            hud = (
                f"M33 v3 | {model_key} ({tta_mode}) | {res.fps:.1f} FPS | EMA a={temporal_alpha:.2f}{hood_tag}",
                f"Top: {top3}",
            )
            out_bgr = compose_video_frame(frame_rgb, smooth_mask, layout=layout, opacity=opacity, hud_lines=hud)
            writer.write(out_bgr)
            processed += 1

            if progress_cb is not None:
                est_tot = min(max_frames, max(1, total_src // step)) if max_frames else max(1, total_src // step)
                progress_cb(processed, est_tot, out_bgr, res.fps)

            if max_frames is not None and processed >= int(max_frames):
                break
    finally:
        cap.release()
        writer.release()

    elapsed = max(1e-6, time.perf_counter() - t_start)
    return {
        "input_video": str(video_path),
        "output_video": str(out_path),
        "codec": codec_used,
        "frames_processed": processed,
        "avg_fps": round(processed / elapsed, 2),
        "elapsed_seconds": round(elapsed, 2),
        "temporal_alpha": temporal_alpha,
        "ego_hood_mode": ego_hood_mode,
        "ego_bottom_pct": ego_bottom_pct,
        "scene_cuts_reset": smoother.scene_cuts_detected,
        "resolution": [out_w, out_h],
    }
