"""Composite semantic segmentation losses: Weighted CE + OHEM-CE + Soft Dice + optional Boundary Ignore Band."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from m33.core.labels import CLASSES, IGNORE


def apply_boundary_ignore_band(targets, radius=0, ignore_index=IGNORE):
    """Mask out a `radius`-pixel transition band between distinct valid classes to mitigate polygon boundary noise."""
    if radius <= 0:
        return targets
    t = targets.unsqueeze(1).float()  # (B, 1, H, W)
    valid = targets != ignore_index
    k = 2 * int(radius) + 1
    # Replace ignore pixels with sentinel before min/max pool so ignore edges don't trigger false class transitions
    t_max_in = torch.where(valid.unsqueeze(1), t, torch.full_like(t, -1.0))
    t_min_in = torch.where(valid.unsqueeze(1), t, torch.full_like(t, 1e6))
    local_max = F.max_pool2d(t_max_in, kernel_size=k, stride=1, padding=int(radius)).squeeze(1)
    local_min = -F.max_pool2d(-t_min_in, kernel_size=k, stride=1, padding=int(radius)).squeeze(1)
    is_boundary = valid & (local_max > local_min)
    return torch.where(is_boundary, torch.full_like(targets, ignore_index), targets)


class OHEMCrossEntropyLoss(nn.Module):
    """Online Hard Example Mining CE focusing gradient on the hardest valid pixels (small objects & edges)."""

    def __init__(self, keep_ratio=0.25, weight=None, ignore_index=IGNORE, label_smoothing=0.0):
        super().__init__()
        self.keep_ratio = float(keep_ratio)
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, logits, targets):
        pixel_loss = F.cross_entropy(
            logits.float(),
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        valid = targets != self.ignore_index
        valid_losses = pixel_loss[valid]
        if valid_losses.numel() == 0:
            return logits.sum() * 0.0
        k = max(1, int(round(valid_losses.numel() * self.keep_ratio)))
        if k >= valid_losses.numel():
            return valid_losses.mean()
        topk, _ = torch.topk(valid_losses, k=k, sorted=False)
        return topk.mean()


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice loss strictly ignoring unlabeled (255) pixels."""

    def __init__(self, num_classes=len(CLASSES), ignore_index=IGNORE, smooth=1.0):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.smooth = float(smooth)

    def forward(self, logits, targets):
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        probs = F.softmax(logits.float(), dim=1)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        mask = valid.unsqueeze(1)
        probs = probs.masked_fill(~mask, 0.0)
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot.masked_fill(~mask, 0).to(dtype=probs.dtype)

        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        present = one_hot.sum(dim=dims) > 0
        if not present.any():
            return logits.sum() * 0.0
        dice = (2.0 * inter[present] + self.smooth) / (denom[present] + self.smooth)
        return 1.0 - dice.mean()


class CompositeSegmentationLoss(nn.Module):
    """Single-pass CE + optional OHEM-CE + optional SoftDice + optional Boundary Ignore Band."""

    def __init__(
        self,
        *,
        class_weights=None,
        label_smoothing=0.02,
        ohem_weight=0.40,
        ohem_keep_ratio=0.25,
        dice_weight=0.30,
        boundary_ignore_px=0,
    ):
        super().__init__()
        self.ohem_weight = float(ohem_weight)
        self.ohem_keep_ratio = float(ohem_keep_ratio)
        self.dice_weight = float(dice_weight)
        self.label_smoothing = float(label_smoothing)
        self.boundary_ignore_px = int(boundary_ignore_px)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None
        self.dice = SoftDiceLoss() if self.dice_weight > 0.0 else None

    def forward(self, logits, targets):
        eff_targets = (
            apply_boundary_ignore_band(targets, radius=self.boundary_ignore_px)
            if self.boundary_ignore_px > 0
            else targets
        )
        # Compute pixel-wise CE once and reuse for both mean CE and OHEM-CE (halves loss-graph VRAM)
        if self.ohem_weight > 0.0:
            pixel_loss = F.cross_entropy(
                logits.float(),
                eff_targets,
                weight=self.class_weights,
                ignore_index=IGNORE,
                label_smoothing=self.label_smoothing,
                reduction="none",
            )
            valid = eff_targets != IGNORE
            valid_losses = pixel_loss[valid]
            if valid_losses.numel() == 0:
                loss = logits.sum() * 0.0
            else:
                if self.class_weights is not None:
                    w_valid = self.class_weights[eff_targets[valid]].sum().clamp_min(1e-6)
                    ce_loss = valid_losses.sum() / w_valid
                else:
                    ce_loss = valid_losses.mean()
                k = max(1, int(round(valid_losses.numel() * self.ohem_keep_ratio)))
                ohem_loss = valid_losses.mean() if k >= valid_losses.numel() else torch.topk(valid_losses, k=k, sorted=False).values.mean()
                loss = ce_loss + self.ohem_weight * ohem_loss
        else:
            loss = F.cross_entropy(
                logits.float(),
                eff_targets,
                weight=self.class_weights,
                ignore_index=IGNORE,
                label_smoothing=self.label_smoothing,
            )
        if self.dice is not None:
            loss = loss + self.dice_weight * self.dice(logits, targets)
        return loss
