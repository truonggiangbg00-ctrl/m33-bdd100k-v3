"""Zero-PyTorch ONNXRuntime + NumPy/OpenCV Engine for M33 v3 Portable Windows .exe."""

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps

from m33.core.labels import CLASSES, CLASSES_VI, IGNORE, PALETTE
from m33.evaluation.metrics import BoundaryF1Metrics, SegmentationMetrics

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


@dataclass(frozen=True)
class OnnxModelSpec:
    key: str
    display_name: str
    onnx_path: Path
    input_size: tuple[int, int]
    params_m: float
    miou_998: str
    bf1_998: str
    recommended_for: str


@dataclass
class OnnxPrediction:
    model_key: str
    tta_mode: str
    input_size: tuple[int, int]
    mask: np.ndarray
    probs: np.ndarray | None
    latency_ms: float
    fps: float
    provider: str
    coverage: list[dict]


def open_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def read_gt_mask(path: Path, expected_size=None) -> np.ndarray:
    with Image.open(path) as img:
        if expected_size is not None and img.size != expected_size:
            img = img.resize(expected_size, Image.Resampling.NEAREST)
        return np.asarray(img, dtype=np.uint8)


def _softmax_chw(logits_chw: np.ndarray) -> np.ndarray:
    m = logits_chw.max(axis=0, keepdims=True)
    e = np.exp(logits_chw - m)
    return e / np.maximum(1e-8, e.sum(axis=0, keepdims=True))


def _preprocess_pil(image: Image.Image, size_hw: tuple[int, int]) -> np.ndarray:
    h, w = int(size_hw[0]), int(size_hw[1])
    resized = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    chw = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray((chw - MEAN) / STD, dtype=np.float32)


def _resize_logits_chw(logits_chw: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = int(target_hw[0]), int(target_hw[1])
    hwc = np.transpose(logits_chw, (1, 2, 0))
    up_hwc = cv2.resize(hwc, (tw, th), interpolation=cv2.INTER_LINEAR)
    return np.transpose(up_hwc, (2, 0, 1))


def mask_class_coverage(mask: np.ndarray, top_k: int | None = None) -> list[dict]:
    total = max(1, int((mask != IGNORE).sum()))
    counts = np.bincount(mask.ravel(), minlength=256)[: len(CLASSES)]
    rows = []
    for cid, cnt in enumerate(counts):
        c_int = int(cnt)
        if c_int > 0:
            name = CLASSES[cid]
            rows.append({
                "id": cid,
                "name": name,
                "name_vi": CLASSES_VI[name],
                "pixels": c_int,
                "pct": 100.0 * c_int / total,
                "color": tuple(int(v) for v in PALETTE[cid]),
            })
    rows.sort(key=lambda r: r["pixels"], reverse=True)
    return rows[:top_k] if top_k is not None else rows


def evaluate_vs_gt(gt_mask: np.ndarray, pred_mask: np.ndarray, boundary_tol: int = 4) -> dict:
    m = SegmentationMetrics()
    m.update(gt_mask, pred_mask)
    s = m.summarize()
    bf = BoundaryF1Metrics(tolerance_px=boundary_tol)
    bf.update(gt_mask, pred_mask)
    return {
        "miou": s["miou"],
        "miou_18": s["miou_18_no_train"],
        "fw_iou": s["fw_iou"],
        "pixel_accuracy": s["pixel_accuracy"],
        "boundary_f1": bf.summarize().get("mean_bf1"),
    }


def render_color_mask(mask: np.ndarray) -> Image.Image:
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask != IGNORE
    if valid.any():
        out[valid] = PALETTE[mask[valid]]
    return Image.fromarray(out)


def render_overlay(image: Image.Image, mask: np.ndarray, opacity: float = 0.50) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    valid = mask != IGNORE
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if valid.any() and alpha > 0.0:
        rgb[valid] = ((1.0 - alpha) * rgb[valid] + alpha * PALETTE[mask[valid]]).astype(np.uint8)
    return Image.fromarray(rgb)


def render_error_map(image: Image.Image, gt_mask: np.ndarray, pred_mask: np.ndarray, opacity: float = 0.60) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    valid = gt_mask != IGNORE
    correct = valid & (gt_mask == pred_mask)
    wrong = valid & (gt_mask != pred_mask)
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if correct.any():
        rgb[correct] = ((1.0 - alpha * 0.45) * rgb[correct] + (alpha * 0.45) * np.array([16, 185, 129])).astype(np.uint8)
    if wrong.any():
        rgb[wrong] = ((1.0 - alpha) * rgb[wrong] + alpha * np.array([239, 68, 68])).astype(np.uint8)
    return Image.fromarray(rgb)


def render_diff_map(image: Image.Image, mask_a: np.ndarray, mask_b: np.ndarray, opacity: float = 0.65) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    changed = mask_a != mask_b
    rgb[~changed] = (rgb[~changed].astype(np.float32) * 0.65).astype(np.uint8)
    valid_b = changed & (mask_b != IGNORE)
    if valid_b.any():
        rgb[valid_b] = ((1.0 - opacity) * rgb[valid_b] + opacity * PALETTE[mask_b[valid_b]]).astype(np.uint8)
    return Image.fromarray(rgb)


def compose_comparison_panel(panels: list[tuple[str, Image.Image]], *, footer_text: str = "", tile_width: int = 460) -> Image.Image:
    ref = panels[0][1]
    tile_h = max(1, int(round(ref.height * tile_width / max(1, ref.width))))
    head_h = 34
    foot_h = 28 if footer_text else 8
    canvas = Image.new("RGB", (tile_width * len(panels), head_h + tile_h + foot_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, pimg) in enumerate(panels):
        x0 = idx * tile_width
        draw.text((x0 + 10, 9), str(title), fill=(248, 250, 252))
        canvas.paste(pimg.convert("RGB").resize((tile_width, tile_h), Image.Resampling.LANCZOS), (x0, head_h))
    if footer_text:
        draw.text((10, head_h + tile_h + 6), footer_text, fill=(148, 163, 184))
    return canvas


class OnnxTemporalEMASmoother:
    """Pure-NumPy pixel-wise Temporal EMA probability filter with automatic scene-cut reset."""

    def __init__(self, alpha: float = 0.35, scene_cut_thresh: float = 28.0):
        self.alpha = float(np.clip(alpha, 0.0, 0.85))
        self.scene_cut_thresh = float(scene_cut_thresh)
        self._ema: np.ndarray | None = None
        self._prev_thumb: np.ndarray | None = None
        self.scene_cuts_detected: int = 0

    def reset(self):
        self._ema = None
        self._prev_thumb = None

    def update(self, probs_chw: np.ndarray, frame_rgb: np.ndarray | None = None) -> np.ndarray:
        if frame_rgb is not None and self.scene_cut_thresh > 0:
            thumb = cv2.resize(frame_rgb, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if self._prev_thumb is not None:
                if float(np.abs(thumb - self._prev_thumb).mean()) >= self.scene_cut_thresh:
                    self._ema = None
                    self.scene_cuts_detected += 1
            self._prev_thumb = thumb

        cur = probs_chw.astype(np.float32, copy=False)
        if self.alpha <= 1e-6 or self._ema is None or self._ema.shape != cur.shape:
            self._ema = cur.copy()
        else:
            self._ema = self.alpha * self._ema + (1.0 - self.alpha) * cur
        return self._ema.argmax(axis=0).astype(np.uint8)


def compose_video_frame_np(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    layout: str = "overlay",
    opacity: float = 0.48,
    hud_lines: tuple[str, ...] = (),
) -> np.ndarray:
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
            cv2.putText(bgr, txt, (20, 32 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (248, 250, 252), 1, cv2.LINE_AA)
    return bgr


def open_mp4_writer(out_path: Path, width: int, height: int, fps: float) -> tuple[cv2.VideoWriter, str]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_safe = float(fps) if (fps and fps > 1.0) else 24.0
    for codec in ("mp4v", "avc1", "H264"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps_safe, (int(width), int(height)))
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f"Không thể khởi tạo VideoWriter cho: {out_path}")


class OnnxInferenceEngine:
    """Thread-safe Pure-ONNXRuntime engine running on ANY Windows PC (GPU if available, else fast multi-thread CPU)."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.specs: dict[str, OnnxModelSpec] = {}
        self._sessions: dict[str, tuple[ort.InferenceSession, str]] = {}
        self._lock = threading.Lock()
        self.providers_available = ort.get_available_providers()
        self._discover()

    def _discover(self):
        candidates = [
            OnnxModelSpec(
                key="segformer_b5_pilot1245",
                display_name="SegFormer-B5 HD · Pilot-1245 (Mask HV v6 · ONNX)",
                onnx_path=self.models_dir / "segformer_b5_pilot1245_512x896.onnx",
                input_size=(512, 896),
                params_m=84.6,
                miou_998="65,66% (TTA) / 64,77% (Single)",
                bf1_998="61,83%",
                recommended_for="Mô hình fine-tune chính trên bộ nhãn học viên v6 (khớp 100% PyTorch)",
            ),
            OnnxModelSpec(
                key="baseline_segformer_b5",
                display_name="Baseline · SegFormer-B5 Cityscapes 0-shot (ONNX)",
                onnx_path=self.models_dir / "baseline_segformer_b5_512x896.onnx",
                input_size=(512, 896),
                params_m=84.6,
                miou_998="56,16%",
                bf1_998="50,51%",
                recommended_for="Mốc nền trước khi fine-tune để đối chiếu trực quan (+9,51 đpt)",
            ),
        ]
        for s in candidates:
            if s.onnx_path.is_file():
                self.specs[s.key] = s

    def available_specs(self) -> list[OnnxModelSpec]:
        return list(self.specs.values())

    def _load_session(self, key: str) -> tuple[ort.InferenceSession, str, OnnxModelSpec]:
        spec = self.specs[key]
        if key in self._sessions:
            sess, prov = self._sessions[key]
            return sess, prov, spec

        sess_opt = ort.SessionOptions()
        sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        pref = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in self.providers_available]
        if not pref:
            pref = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(spec.onnx_path), sess_options=sess_opt, providers=pref)
        active = sess.get_providers()[0]
        self._sessions[key] = (sess, active)
        return sess, active, spec

    def clear_cache(self):
        with self._lock:
            self._sessions.clear()
            gc.collect()

    def predict_image(
        self,
        image: Image.Image,
        model_key: str,
        *,
        tta_mode: str = "single",
        return_probs: bool = False,
    ) -> OnnxPrediction:
        rgb = image.convert("RGB")
        target_hw = (rgb.height, rgb.width)
        with self._lock:
            sess, prov, spec = self._load_session(model_key)
            t0 = time.perf_counter()
            x = _preprocess_pil(rgb, spec.input_size)
            logits = sess.run(["logits"], {"pixel_values": x})[0][0]
            up_logits = _resize_logits_chw(logits, target_hw)
            probs = _softmax_chw(up_logits)

            if (tta_mode or "single").lower() in ("flip", "tta"):
                rgb_f = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                xf = _preprocess_pil(rgb_f, spec.input_size)
                logits_f = sess.run(["logits"], {"pixel_values": xf})[0][0]
                up_f = _resize_logits_chw(logits_f, target_hw)
                probs_f = _softmax_chw(up_f)[:, :, ::-1]
                probs = 0.5 * (probs + probs_f)

            mask = probs.argmax(axis=0).astype(np.uint8)
            elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)

        return OnnxPrediction(
            model_key=model_key,
            tta_mode=tta_mode,
            input_size=spec.input_size,
            mask=mask,
            probs=(probs if return_probs else None),
            latency_ms=round(elapsed_ms, 2),
            fps=round(1000.0 / elapsed_ms, 2),
            provider=prov,
            coverage=mask_class_coverage(mask),
        )
