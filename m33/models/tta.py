"""Unified softmax-averaged inference: Single-Pass, Flip-TTA, Upward MS-TTA, and Adaptive MS-TTA."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from m33.models.loader import align_pixel_values, image_to_tensor, resolve_amp_dtype


def upward_tta_size(input_size, scale=1.25):
    """Return upward resolution (multiples of 32) for multi-scale TTA."""
    h0, w0 = int(input_size[0]), int(input_size[1])
    h1 = max(h0, int(round((h0 * float(scale)) / 32.0)) * 32)
    w1 = max(w0, int(round((w0 * float(scale)) / 32.0)) * 32)
    return (h1, w1)


def estimate_image_luma(image):
    """Fast mean luminance (0..255) on downsampled image to detect dark/night scenes for Adaptive MS-TTA."""
    thumb = image.resize((128, 72), Image.Resampling.BILINEAR)
    rgb = np.asarray(thumb, dtype=np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return float(luma.mean())


def _forward_logits(model, image, size_hw, device, amp_dtype=None):
    x = image_to_tensor(image, size_hw).unsqueeze(0).to(device, non_blocking=True)
    x = align_pixel_values(model, x)
    if device.type == "cuda" and amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(pixel_values=x).logits
    else:
        logits = model(pixel_values=x).logits
    return logits.float()


@torch.inference_mode()
def predict_probs(
    model,
    image,
    input_size,
    device,
    *,
    mode="single",
    amp_dtype=None,
    night_luma_thresh=65.0,
    ms_scale=1.25,
    max_ms_long_side=1536,
):
    """Predict full-resolution class probabilities (C, H, W) using unified softmax-averaged TTA."""
    target_hw = (image.height, image.width)
    if amp_dtype is None and device.type == "cuda":
        amp_dtype = resolve_amp_dtype("bfloat16", device)

    eff_mode = (mode or "single").lower()
    if eff_mode == "adaptive_ms":
        luma = estimate_image_luma(image)
        eff_mode = "flip" if luma < float(night_luma_thresh) else "ms"

    if eff_mode == "single":
        logits = _forward_logits(model, image, input_size, device, amp_dtype=amp_dtype)
        up = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
        return F.softmax(up, dim=1)[0]

    scales = [tuple(input_size)]
    if eff_mode == "ms":
        up_sz = upward_tta_size(input_size, scale=ms_scale)
        # Guard against excessive VRAM on native-HD 704x1280 by capping long side at max_ms_long_side
        if up_sz[1] > max_ms_long_side:
            ratio = max_ms_long_side / float(up_sz[1])
            up_sz = (
                max(int(input_size[0]), int(round((up_sz[0] * ratio) / 32.0)) * 32),
                max(int(input_size[1]), int(round(max_ms_long_side / 32.0)) * 32),
            )
        if up_sz != tuple(input_size):
            scales.append(up_sz)

    flipped_img = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    acc_probs = None
    for sz in scales:
        l1 = _forward_logits(model, image, sz, device, amp_dtype=amp_dtype)
        p1 = F.softmax(F.interpolate(l1, size=target_hw, mode="bilinear", align_corners=False), dim=1)
        l2 = _forward_logits(model, flipped_img, sz, device, amp_dtype=amp_dtype)
        p2 = torch.flip(
            F.softmax(F.interpolate(l2, size=target_hw, mode="bilinear", align_corners=False), dim=1),
            dims=[3],
        )
        step_p = 0.5 * (p1 + p2)
        acc_probs = step_p if acc_probs is None else (acc_probs + step_p)

    return (acc_probs / float(len(scales)))[0]


@torch.inference_mode()
def predict_mask(
    model,
    image,
    input_size,
    device,
    *,
    mode="single",
    amp_dtype=None,
    night_luma_thresh=65.0,
    ms_scale=1.25,
):
    """Predict full-resolution 19-class uint8 mask (H, W)."""
    probs = predict_probs(
        model,
        image,
        input_size,
        device,
        mode=mode,
        amp_dtype=amp_dtype,
        night_luma_thresh=night_luma_thresh,
        ms_scale=ms_scale,
    )
    return probs.argmax(dim=0).cpu().numpy().astype(np.uint8)
