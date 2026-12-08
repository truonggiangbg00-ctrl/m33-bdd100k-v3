"""Unit tests for Stage 3-6: 4-group no_decay AdamW, OHEM+Dice+BoundaryIgnore losses, Adaptive MS-TTA, FW-IoU, splits."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from m33.core.labels import IGNORE
from m33.data.splits import stratified_student_dev_split
from m33.evaluation.metrics import SegmentationMetrics
from m33.models.tta import estimate_image_luma, predict_mask, upward_tta_size
from m33.training.ema import ModelEMA
from m33.training.losses import CompositeSegmentationLoss, apply_boundary_ignore_band
from m33.training.trainer import build_optimizer


class _DummyOutput:
    def __init__(self, logits):
        self.logits = logits


class _TinySegModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.LayerNorm([8, 16, 16]))
        self.decode_head = nn.Conv2d(8, 19, 1)

    def forward(self, pixel_values):
        h = self.encoder[0](pixel_values)
        return _DummyOutput(self.decode_head(h))


class TestStage3To6TrainingContracts(unittest.TestCase):
    def test_four_group_optimizer_no_decay_on_bias_and_norm(self):
        m = _TinySegModel()
        opt = build_optimizer(m, lr=1e-4, head_mult=3.5, weight_decay=0.01)
        by_name = {g["group_name"]: g for g in opt.param_groups}
        self.assertEqual(set(by_name.keys()), {"backbone_decay", "backbone_no_decay", "head_decay", "head_no_decay"})
        self.assertEqual(by_name["backbone_no_decay"]["weight_decay"], 0.0)
        self.assertEqual(by_name["head_no_decay"]["weight_decay"], 0.0)
        self.assertAlmostEqual(by_name["backbone_decay"]["weight_decay"], 0.01)
        self.assertAlmostEqual(by_name["head_decay"]["lr"], 3.5e-4, places=9)

    def test_boundary_ignore_band_and_composite_loss(self):
        targets = torch.zeros((2, 16, 16), dtype=torch.long)
        targets[:, :, 8:] = 13
        targets[:, :2, :] = IGNORE
        banded = apply_boundary_ignore_band(targets, radius=1)
        # Transition columns 7 and 8 should become IGNORE while interior remains intact
        self.assertTrue((banded[:, 4:, 7] == IGNORE).all())
        self.assertTrue((banded[:, 4:, 8] == IGNORE).all())
        self.assertTrue((banded[:, 4:, 2] == 0).all())
        self.assertTrue((banded[:, 4:, 13] == 13).all())

        logits = torch.randn(2, 19, 16, 16, requires_grad=True)
        loss_fn = CompositeSegmentationLoss(
            label_smoothing=0.02, ohem_weight=0.4, ohem_keep_ratio=0.25, dice_weight=0.3, boundary_ignore_px=1
        )
        loss = loss_fn(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_adaptive_ms_tta_and_upward_size(self):
        self.assertEqual(upward_tta_size((512, 896), 1.25), (640, 1120))
        dark = Image.fromarray(np.full((64, 64, 3), 20, dtype=np.uint8))
        bright = Image.fromarray(np.full((64, 64, 3), 150, dtype=np.uint8))
        self.assertLess(estimate_image_luma(dark), 65.0)
        self.assertGreater(estimate_image_luma(bright), 65.0)

        m = _TinySegModel().eval()
        out_dark = predict_mask(m, dark, (32, 32), torch.device("cpu"), mode="adaptive_ms")
        out_bright = predict_mask(m, bright, (32, 32), torch.device("cpu"), mode="adaptive_ms")
        self.assertEqual(out_dark.shape, (64, 64))
        self.assertEqual(out_bright.shape, (64, 64))

    def test_fw_iou_and_miou_18(self):
        gt = np.zeros((10, 10), dtype=np.uint8)
        gt[0, :5] = 16  # train (5 px), road (95 px)
        pr = np.zeros((10, 10), dtype=np.uint8)  # misses all train -> road iou=95/100, train iou=0
        m = SegmentationMetrics()
        m.update(gt, pr)
        s = m.summarize()
        self.assertAlmostEqual(s["miou_18_no_train"], 0.95, places=6)
        self.assertAlmostEqual(s["miou"], 0.475, places=6)
        self.assertAlmostEqual(s["fw_iou"], (95 * 0.95 + 5 * 0.0) / 100.0, places=6)

    def test_stratified_student_dev_split_excludes_aug_cp_from_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(20):
                p = root / f"clip{i:02d}-0001.png"
                arr = np.zeros((16, 16), dtype=np.uint8)
                arr[:8, :] = (i % 5)
                Image.fromarray(arr, mode="L").save(p)
                rows.append({"id": f"clip{i:02d}-0001", "mask": p.as_posix(), "image_sha256": f"s{i}", "mask_sha256": f"m{i}"})
            for i in range(5):
                p = root / f"aug_cp_{i:03d}_clip00.png"
                Image.fromarray(np.zeros((16, 16), dtype=np.uint8), mode="L").save(p)
                rows.append({"id": f"aug_cp_{i:03d}_clip00", "mask": p.as_posix(), "image_sha256": f"a{i}", "mask_sha256": f"am{i}"})
            tr, dv = stratified_student_dev_split(rows, dev_fraction=0.10, seed=33)
            self.assertEqual(len(tr) + len(dv), 25)
            self.assertFalse(any(r["id"].startswith("aug_cp_") for r in dv))
            self.assertEqual(sum(1 for r in tr if r["id"].startswith("aug_cp_")), 5)

    def test_ema_updates_shadow(self):
        m = _TinySegModel()
        ema = ModelEMA(m, decay=0.9)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(1.0)
        ema.update(m)
        diff = (m.decode_head.weight - ema.shadow.decode_head.weight).abs().mean().item()
        self.assertGreater(diff, 0.0)


if __name__ == "__main__":
    unittest.main()
