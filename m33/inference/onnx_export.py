"""ONNX Export & ONNXRuntime Verification/Benchmarking for M33 v3 SegFormer Models."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from m33.core.config import resolve_path
from m33.models.loader import load_model


class _SegOnnxWrapper(nn.Module):
    def __init__(self, seg_model):
        super().__init__()
        self.seg_model = seg_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.seg_model(pixel_values=pixel_values).logits


def export_model_to_onnx(
    checkpoint_source: str | Path,
    out_onnx_path: str | Path,
    *,
    input_size: tuple[int, int] = (512, 896),
    opset: int = 17,
    verify_ort: bool = True,
) -> dict:
    """Export a single PyTorch segmentation model to ONNX and verify numerical parity via onnxruntime."""
    import importlib.util

    if importlib.util.find_spec("onnx") is None:
        raise RuntimeError("Cần cài đặt thư viện 'onnx' để xuất ONNX (chạy: pip install onnx).")

    out_p = resolve_path(out_onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(input_size[0]), int(input_size[1])

    cpu = torch.device("cpu")
    model = load_model(str(checkpoint_source), cpu).eval()
    wrapper = _SegOnnxWrapper(model).eval()

    dummy = torch.randn(1, 3, h, w, dtype=torch.float32)
    with torch.inference_mode():
        pt_logits = wrapper(dummy).numpy()

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_p),
        export_params=True,
        opset_version=int(opset),
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
    )

    info = {
        "source": str(checkpoint_source),
        "onnx_path": out_p.as_posix(),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
        "input_size": [h, w],
        "opset": int(opset),
        "ort_verified": False,
    }

    if verify_ort:
        try:
            import onnxruntime as ort

            avail_providers = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail_providers else ["CPUExecutionProvider"]
            sess = ort.InferenceSession(str(out_p), providers=providers)
            active_prov = sess.get_providers()[0]

            # Warmup + parity + timing
            ort_out = sess.run(["logits"], {"pixel_values": dummy.numpy()})[0]
            t0 = time.perf_counter()
            for _ in range(3):
                ort_out = sess.run(["logits"], {"pixel_values": dummy.numpy()})[0]
            ort_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

            max_diff = float(np.abs(pt_logits - ort_out).max())
            argmax_agree = float((pt_logits.argmax(axis=1) == ort_out.argmax(axis=1)).mean())
            info.update({
                "ort_verified": True,
                "ort_provider": active_prov,
                "max_abs_diff": round(max_diff, 6),
                "argmax_agreement_pct": round(100.0 * argmax_agree, 4),
                "ort_ms_per_image": round(ort_ms, 2),
                "ort_fps": round(1000.0 / max(1e-3, ort_ms), 2),
            })
        except Exception as exc:
            info["ort_error"] = str(exc)

    return info
