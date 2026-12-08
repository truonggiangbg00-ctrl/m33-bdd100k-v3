"""CPU-only unit tests for Round 2 multi-architecture support (DINOv2 stride, grad ckpt, freeze, Ensemble)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from m33.core.config import load_config
from m33.models.loader import align_pixel_values, model_stride_divisor, set_model_grad_checkpointing
from m33.training.trainer import apply_backbone_freeze, build_optimizer
from scripts.run_round2 import eval_ensemble_weights_on_dev, optimize_ensemble_weights_on_dev


class _FakeDinoBlock(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, hidden_states, head_mask=None):
        return self.lin(hidden_states)


class _FakeDinoUperNet(nn.Module):
    def __init__(self):
        super().__init__()
        bb_cfg = SimpleNamespace(model_type="dinov2", patch_size=14)
        self.config = SimpleNamespace(model_type="upernet", backbone_config=bb_cfg)
        self.backbone = nn.Module()
        self.backbone.embeddings = nn.Linear(16, 16)
        self.backbone.encoder = nn.Module()
        self.backbone.encoder.layer = nn.ModuleList([_FakeDinoBlock(16) for _ in range(6)])
        self.decode_head = nn.Linear(16, 19)

    def forward(self, x):
        h = self.backbone.embeddings(x)
        for blk in self.backbone.encoder.layer:
            h = blk(h)
        return self.decode_head(h)


class TestRound2MultiArchContracts(unittest.TestCase):
    def test_round2_configs_load_with_stride_validation(self):
        cfg_dino = load_config("configs/round2_dinov2_large_700x1260.json")
        cfg_conv = load_config("configs/round2_convnext_large_640x1152.json")
        self.assertEqual(cfg_dino["model"]["input_size"], [700, 1260])
        self.assertEqual(cfg_conv["model"]["input_size"], [640, 1152])

    def test_dinov2_stride_14_alignment(self):
        model = _FakeDinoUperNet()
        self.assertEqual(model_stride_divisor(model), 14)
        x = torch.randn(1, 3, 704, 1280)
        aligned = align_pixel_values(model, x)
        self.assertEqual(aligned.shape[-2] % 14, 0)
        self.assertEqual(aligned.shape[-1] % 14, 0)

    def test_dinov2_freeze_grad_ckpt_and_optimizer_groups(self):
        model = _FakeDinoUperNet()
        frozen = apply_backbone_freeze(model, freeze_dinov2_blocks=3)
        self.assertGreater(frozen, 0)
        self.assertFalse(next(model.backbone.embeddings.parameters()).requires_grad)
        self.assertFalse(next(model.backbone.encoder.layer[2].parameters()).requires_grad)
        self.assertTrue(next(model.backbone.encoder.layer[3].parameters()).requires_grad)

        set_model_grad_checkpointing(model, enabled=True)
        model.train()
        x = torch.randn(2, 4, 16)
        out = model(x)
        out.sum().backward()
        self.assertIsNotNone(model.backbone.encoder.layer[3].lin.weight.grad)
        set_model_grad_checkpointing(model, enabled=False)

        opt = build_optimizer(model, lr=2.5e-5, head_mult=10.0, weight_decay=0.01)
        names = {g["group_name"]: g for g in opt.param_groups}
        self.assertAlmostEqual(names["head_decay"]["lr"], 2.5e-4, places=9)
        self.assertEqual(names["backbone_no_decay"]["weight_decay"], 0.0)

    def test_ensemble_dev_weight_optimizer_picks_stronger_member(self):
        # 2 images, 3 members: member 1 is perfect, member 0 & 2 are noisy
        h, w = 16, 16
        t0 = np.zeros((h, w), dtype=np.uint8)
        t0[:, 8:] = 1
        t1 = np.full((h, w), 2, dtype=np.uint8)
        t1[:8, :] = 3
        targets = [t0, t1]

        def _make_probs(tgt, acc=1.0):
            p = np.full((19, h, w), (1.0 - acc) / 18.0, dtype=np.float16)
            for c in range(19):
                m = tgt == c
                if m.any():
                    p[c, m] = acc
            return p

        m0 = [_make_probs(np.zeros_like(t), 0.85) for t in targets]
        m1 = [_make_probs(t, 0.60) for t in targets]
        m2 = [_make_probs(np.zeros_like(t), 0.85) for t in targets]

        best_w, best_sc = optimize_ensemble_weights_on_dev([m0, m1, m2], targets, step=0.10, min_w=0.10)
        self.assertGreater(best_w[1], best_w[0])
        self.assertGreater(best_w[1], best_w[2])
        self.assertGreater(best_sc, 0.90)
        self.assertAlmostEqual(sum(best_w), 1.0, places=5)
        self.assertAlmostEqual(eval_ensemble_weights_on_dev([m0, m1, m2], targets, best_w), best_sc, places=6)

    def test_upernet_dinov2_save_reload_and_ensemble_forward(self):
        from transformers import Dinov2Config, UperNetConfig, UperNetForSemanticSegmentation
        from m33.core.config import write_json
        from m33.models.loader import load_model, save_model

        bb_cfg = Dinov2Config(
            image_size=56, patch_size=14, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=2, out_indices=[1, 2], reshape_hidden_states=True,
        )
        up_cfg = UperNetConfig(
            backbone_config=bb_cfg, num_labels=19, hidden_size=32, use_auxiliary_head=False
        )
        net = UperNetForSemanticSegmentation(up_cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            m1_dir = Path(td) / "m1"
            ens_dir = Path(td) / "ens"
            save_model(net, m1_dir)
            reloaded = load_model(m1_dir, torch.device("cpu")).eval()
            x = torch.randn(1, 3, 56, 56)
            out1 = reloaded(pixel_values=x).logits
            self.assertEqual(out1.shape[1], 19)

            write_json(ens_dir / "ensemble.json", {
                "kind": "ensemble",
                "base_input_size": [64, 64],
                "members": [
                    {"key": "m1", "arch": "tiny-dino", "path": str(m1_dir), "input_size": [56, 56], "weight": 0.6},
                    {"key": "m2", "arch": "tiny-dino-2", "path": str(m1_dir), "input_size": [56, 56], "weight": 0.4},
                ],
            })
            ens = load_model(ens_dir, torch.device("cpu")).eval()
            out_ens = ens(pixel_values=torch.randn(1, 3, 64, 64)).logits
            self.assertEqual(out_ens.shape[1], 19)
            self.assertTrue(torch.isfinite(out_ens).all())


if __name__ == "__main__":
    unittest.main()
