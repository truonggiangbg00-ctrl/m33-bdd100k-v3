"""Stage 8 Inference Engine, Video Temporal EMA Smoothing, and ONNX Export."""

from m33.inference.engine import (
    InferenceEngine,
    ModelSpec,
    PredictionResult,
    compose_comparison_panel,
    discover_models,
    evaluate_prediction_vs_gt,
    mask_class_coverage,
    render_color_mask,
    render_diff_map,
    render_error_map,
    render_overlay,
)
from m33.inference.video import (
    TemporalEMASmoother,
    compose_video_frame,
    open_video_writer,
    process_video_file,
)

__all__ = [
    "InferenceEngine",
    "ModelSpec",
    "PredictionResult",
    "TemporalEMASmoother",
    "compose_comparison_panel",
    "compose_video_frame",
    "discover_models",
    "evaluate_prediction_vs_gt",
    "mask_class_coverage",
    "open_video_writer",
    "process_video_file",
    "render_color_mask",
    "render_diff_map",
    "render_error_map",
    "render_overlay",
]
