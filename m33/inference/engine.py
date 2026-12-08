"""Unified Multi-Architecture Inference Engine & Model Registry for M33 v3."""

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from m33.core.config import PROJECT_ROOT, read_json, resolve_path
from m33.core.labels import CLASSES, CLASSES_VI, IGNORE, PALETTE
from m33.evaluation.metrics import BoundaryF1Metrics, SegmentationMetrics
from m33.models.loader import load_model, resolve_amp_dtype, select_device
from m33.models.tta import predict_probs


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    family: str
    source: str
    input_size: tuple[int, int]
    params_m: float
    miou_single: float | None
    miou_tta: float | None
    bf1_tta: float | None
    recommended_for: str
    available: bool


@dataclass
class PredictionResult:
    model_key: str
    tta_mode: str
    input_size: tuple[int, int]
    mask: np.ndarray
    probs: torch.Tensor | None
    latency_ms: float
    fps: float
    vram_gb: float
    coverage: list[dict]


def _has_valid_checkpoint(path_str: str) -> bool:
    p = resolve_path(path_str)
    if not p.is_dir():
        return False
    if (p / "ensemble.json").is_file():
        return True
    return (p / "config.json").is_file() and (p / "model.safetensors").is_file()


def _load_study_score(summary_rel: str, entry_key: str):
    p = resolve_path(summary_rel)
    if not p.is_file():
        return None
    try:
        data = read_json(p)
        return (data.get("scores") or {}).get(entry_key)
    except Exception:
        return None


def discover_models(include_unavailable: bool = False) -> list[ModelSpec]:
    """Discover all trained M33 v3 checkpoints and baseline models with verified benchmark metrics."""
    r1_sum = "reports/studies/segformer-b5-v3/summary.json"
    r2_sum = "reports/studies/round2-tri-arch-658m/summary.json"

    def _sc(sum_p, key, field):
        d = _load_study_score(sum_p, key)
        return None if not d else d.get(field)

    raw_catalog = [
        dict(
            key="tri_arch_658m",
            display_name="Tri-Arch 658M Native-HD Ensemble (Chốt Vòng 2)",
            family="Ensemble (SegFormer-B5 + DINOv2-L + ConvNeXt-L)",
            source="checkpoints/studies/round2-tri-arch-658m/ensemble_658m/best",
            input_size=(704, 1280),
            params_m=658.2,
            miou_single=_sc(r2_sum, "Tri-Arch 658M Ensemble", "miou_19"),
            miou_tta=_sc(r2_sum, "Tri-Arch 658M Ensemble + Adaptive MS-TTA", "miou_19"),
            bf1_tta=_sc(r2_sum, "Tri-Arch 658M Ensemble + Adaptive MS-TTA", "boundary_f1"),
            recommended_for="Độ chính xác cao nhất (67,79% TTA / 66,93% Single)",
        ),
        dict(
            key="dinov2_large",
            display_name="DINOv2-Large UPerNet Native-HD (338.7M)",
            family="Self-Supervised Foundation ViT + UPerNet",
            source="checkpoints/studies/round2-tri-arch-658m/dinov2_large/best",
            input_size=(700, 1260),
            params_m=338.7,
            miou_single=_sc(r2_sum, "DINOv2-Large UPerNet (338.7M)", "miou_19"),
            miou_tta=_sc(r2_sum, "DINOv2-Large UPerNet (338.7M) + Adaptive MS-TTA", "miou_19"),
            bf1_tta=_sc(r2_sum, "DINOv2-Large UPerNet (338.7M) + Adaptive MS-TTA", "boundary_f1"),
            recommended_for="Mô hình đơn mạnh nhất (66,32% TTA · mạnh fence/rider/bicycle)",
        ),
        dict(
            key="segformer_b5_pilot1245",
            display_name="SegFormer-B5 HD · Pilot-1245 (Quán quân Vòng 1)",
            family="Hierarchical MixVisionTransformer (MiT-B5)",
            source="checkpoints/studies/segformer-b5-v3/pilot_1245/phase2_704x1280/best",
            input_size=(704, 1280),
            params_m=84.6,
            miou_single=_sc(r1_sum, "Pilot-1245 (Full v6)", "miou_19"),
            miou_tta=_sc(r1_sum, "Pilot-1245 (Full v6) + Adaptive MS-TTA", "miou_19"),
            bf1_tta=_sc(r1_sum, "Pilot-1245 (Full v6) + Adaptive MS-TTA", "boundary_f1"),
            recommended_for="Nhanh & gọn nhất cho Video/Webcam & xuất ONNX (84,6M)",
        ),
        dict(
            key="convnext_large",
            display_name="ConvNeXt-Large UPerNet HD (234.9M)",
            family="Pure Modern CNN (7×7 Depthwise) + UPerNet",
            source="checkpoints/studies/round2-tri-arch-658m/convnext_large/best",
            input_size=(640, 1152),
            params_m=234.9,
            miou_single=_sc(r2_sum, "ConvNeXt-Large UPerNet (234.0M)", "miou_19"),
            miou_tta=_sc(r2_sum, "ConvNeXt-Large UPerNet (234.0M) + Adaptive MS-TTA", "miou_19"),
            bf1_tta=_sc(r2_sum, "ConvNeXt-Large UPerNet (234.0M) + Adaptive MS-TTA", "boundary_f1"),
            recommended_for="CNN thuần mạnh cảnh trời mưa, người đi bộ & biển báo",
        ),
        dict(
            key="segformer_b5_control869",
            display_name="SegFormer-B5 HD · Control-869 (GT BDD100K)",
            family="Hierarchical MixVisionTransformer (MiT-B5)",
            source="checkpoints/studies/segformer-b5-v3/control_869/phase2_704x1280/best",
            input_size=(704, 1280),
            params_m=84.6,
            miou_single=_sc(r1_sum, "Control-869 (BDD100K GT)", "miou_19"),
            miou_tta=_sc(r1_sum, "Control-869 (BDD100K GT) + Adaptive MS-TTA", "miou_19"),
            bf1_tta=_sc(r1_sum, "Control-869 (BDD100K GT) + Adaptive MS-TTA", "boundary_f1"),
            recommended_for="Đối chứng trực tiếp bằng nhãn gốc BDD100K (869 ảnh)",
        ),
        dict(
            key="segformer_b5_pilot869",
            display_name="SegFormer-B5 HD · Pilot-869 (Mask HV v6)",
            family="Hierarchical MixVisionTransformer (MiT-B5)",
            source="checkpoints/studies/segformer-b5-v3/pilot_869/phase2_704x1280/best",
            input_size=(704, 1280),
            params_m=84.6,
            miou_single=_sc(r1_sum, "Pilot-869 (Mask HV v6)", "miou_19"),
            miou_tta=_sc(r1_sum, "Pilot-869 (Mask HV v6) + Adaptive MS-TTA", "miou_19"),
            bf1_tta=_sc(r1_sum, "Pilot-869 (Mask HV v6) + Adaptive MS-TTA", "boundary_f1"),
            recommended_for="Đối chứng song phẳng 869 ảnh bằng Mask học viên v6",
        ),
        dict(
            key="baseline_segformer_b5",
            display_name="Baseline · SegFormer-B5 Cityscapes (0-shot)",
            family="Hierarchical MixVisionTransformer (MiT-B5 · Pretrained)",
            source="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
            input_size=(704, 1280),
            params_m=84.6,
            miou_single=_sc(r1_sum, "Baseline", "miou_19"),
            miou_tta=None,
            bf1_tta=_sc(r1_sum, "Baseline", "boundary_f1"),
            recommended_for="Mốc nền trước khi fine-tune trên BDD100K (56,16%)",
        ),
    ]

    specs = []
    for item in raw_catalog:
        src = item["source"]
        if src.startswith("checkpoints/"):
            avail = _has_valid_checkpoint(src)
        else:
            bundle = PROJECT_ROOT / "checkpoints" / ".cache" / "pretrained" / src.replace("/", "__")
            avail = (bundle / "model.safetensors").is_file()
        if avail or include_unavailable:
            specs.append(ModelSpec(available=avail, **item))
    return specs


def mask_class_coverage(mask: np.ndarray, top_k: int | None = None) -> list[dict]:
    """Compute per-class pixel count and percentage coverage from a predicted or GT uint8 mask."""
    total = max(1, int((mask != IGNORE).sum()))
    counts = np.bincount(mask.ravel(), minlength=256)[: len(CLASSES)]
    rows = []
    for cid, cnt in enumerate(counts):
        c_int = int(cnt)
        if c_int > 0:
            rows.append({
                "id": cid,
                "name": CLASSES[cid],
                "name_vi": CLASSES_VI[CLASSES[cid]],
                "pixels": c_int,
                "pct": 100.0 * c_int / total,
                "color": tuple(int(v) for v in PALETTE[cid]),
            })
    rows.sort(key=lambda r: r["pixels"], reverse=True)
    return rows[:top_k] if top_k is not None else rows


def evaluate_prediction_vs_gt(gt_mask: np.ndarray, pred_mask: np.ndarray, boundary_tol: int = 4) -> dict:
    """Compute single-image mIoU, Pixel Accuracy, FW-IoU, Boundary F1, and per-class IoU against GT."""
    m = SegmentationMetrics()
    m.update(gt_mask, pred_mask)
    s = m.summarize()
    bf = BoundaryF1Metrics(tolerance_px=boundary_tol)
    bf.update(gt_mask, pred_mask)
    bf1 = bf.summarize().get("mean_bf1")
    present_classes = {
        c: d["iou"]
        for c, d in s["classes"].items()
        if d["gt_pixels"] > 0 or d["pred_pixels"] > 0
    }
    return {
        "miou": s["miou"],
        "miou_18": s["miou_18_no_train"],
        "fw_iou": s["fw_iou"],
        "pixel_accuracy": s["pixel_accuracy"],
        "boundary_f1": bf1,
        "per_class_iou": present_classes,
    }


def render_color_mask(mask: np.ndarray, active_classes: set[int] | None = None) -> Image.Image:
    """Render pure Cityscapes/BDD100K RGB mask (optional class filter)."""
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask != IGNORE
    if active_classes is not None:
        valid = valid & np.isin(mask, list(active_classes))
    if valid.any():
        out[valid] = PALETTE[mask[valid]]
    return Image.fromarray(out)


def render_overlay(
    image: Image.Image,
    mask: np.ndarray,
    opacity: float = 0.50,
    active_classes: set[int] | None = None,
) -> Image.Image:
    """Blend RGB image with semantic segmentation palette mask."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    valid = mask != IGNORE
    if active_classes is not None:
        valid = valid & np.isin(mask, list(active_classes))
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if valid.any() and alpha > 0.0:
        rgb[valid] = ((1.0 - alpha) * rgb[valid] + alpha * PALETTE[mask[valid]]).astype(np.uint8)
    return Image.fromarray(rgb)


def render_error_map(image: Image.Image, gt_mask: np.ndarray, pred_mask: np.ndarray, opacity: float = 0.60) -> Image.Image:
    """Highlight correct pixels in emerald green and misclassified pixels in crimson red (ignoring 255)."""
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
    """Highlight pixels where Model B changed prediction relative to Model A (amber tint + B's palette)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    changed = mask_a != mask_b
    # Dim unchanged area slightly so diffs pop immediately
    rgb[~changed] = (rgb[~changed].astype(np.float32) * 0.65).astype(np.uint8)
    if changed.any():
        valid_b = changed & (mask_b != IGNORE)
        if valid_b.any():
            rgb[valid_b] = ((1.0 - opacity) * rgb[valid_b] + opacity * PALETTE[mask_b[valid_b]]).astype(np.uint8)
    return Image.fromarray(rgb)


def compose_comparison_panel(
    panels: list[tuple[str, Image.Image]],
    *,
    footer_text: str = "",
    tile_width: int = 480,
) -> Image.Image:
    """Assemble clean horizontal comparison strip with slate header and optional footer."""
    if not panels:
        raise ValueError("Cần ít nhất 1 panel ảnh để ghép.")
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


class InferenceEngine:
    """Thread-safe VRAM-aware inference manager supporting all 7 M33 v3 models & Ensemble."""

    def __init__(self, device: str = "auto", max_cached_models: int = 2):
        self.device = select_device(device)
        self.amp_dtype = resolve_amp_dtype("bfloat16", self.device)
        self.max_cached_models = max(1, int(max_cached_models))
        self.specs: dict[str, ModelSpec] = {s.key: s for s in discover_models(include_unavailable=False)}
        self._cache: dict[str, torch.nn.Module] = {}
        self._lru: list[str] = []
        self._lock = threading.Lock()

    def available_specs(self) -> list[ModelSpec]:
        return list(self.specs.values())

    def get_spec(self, model_key: str) -> ModelSpec:
        if model_key not in self.specs:
            raise KeyError(f"Không tìm thấy mô hình '{model_key}'. Khả dụng: {list(self.specs.keys())}")
        return self.specs[model_key]

    def _evict_if_needed(self, incoming_key: str):
        # Always keep VRAM safe on 12 GB RTX 3060 when loading heavy Ensemble (658M) or >max_cached_models
        cap = 1 if incoming_key == "tri_arch_658m" else self.max_cached_models
        while len(self._lru) >= cap and self._lru:
            old_key = self._lru.pop(0)
            old_m = self._cache.pop(old_key, None)
            if old_m is not None:
                del old_m
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def load(self, model_key: str):
        with self._lock:
            if model_key in self._cache:
                self._lru.remove(model_key)
                self._lru.append(model_key)
                return self._cache[model_key], self.specs[model_key]
            spec = self.get_spec(model_key)
            self._evict_if_needed(model_key)
            model = load_model(spec.source, self.device).eval()
            self._cache[model_key] = model
            self._lru.append(model_key)
            return model, spec

    def clear_cache(self):
        with self._lock:
            self._cache.clear()
            self._lru.clear()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def predict_image(
        self,
        image: Image.Image,
        model_key: str,
        *,
        tta_mode: str = "single",
        input_size_override: tuple[int, int] | None = None,
        return_probs: bool = False,
    ) -> PredictionResult:
        model, spec = self.load(model_key)
        sz = tuple(input_size_override) if input_size_override is not None else spec.input_size
        rgb = image.convert("RGB")
        with self._lock:
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            probs = predict_probs(
                model, rgb, sz, self.device, mode=tta_mode, amp_dtype=self.amp_dtype
            )
            mask = probs.argmax(dim=0).cpu().numpy().astype(np.uint8)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                vram_gb = round(float(torch.cuda.max_memory_allocated(self.device) / (1024**3)), 2)
            else:
                vram_gb = 0.0
            elapsed_ms = max(0.01, (time.perf_counter() - t0) * 1000.0)
            out_probs = probs.detach().cpu() if return_probs else None

        return PredictionResult(
            model_key=model_key,
            tta_mode=tta_mode,
            input_size=sz,
            mask=mask,
            probs=out_probs,
            latency_ms=round(elapsed_ms, 2),
            fps=round(1000.0 / elapsed_ms, 2),
            vram_gb=vram_gb,
            coverage=mask_class_coverage(mask),
        )
