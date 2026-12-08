"""Unit tests for Stage 8 Inference Engine, Temporal EMA Smoother, Video Compositor, and Model Registry."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from m33.core.config import resolve_path
from m33.core.ego_filter import (
    EgoHoodTemporalTracker,
    apply_ego_hood_filter,
    build_manual_bottom_mask,
    detect_ego_hood_mask,
)
from m33.core.labels import IGNORE
from m33.data.dataset import open_image
from m33.inference.engine import (
    compose_comparison_panel,
    discover_models,
    evaluate_prediction_vs_gt,
    mask_class_coverage,
    render_color_mask,
    render_diff_map,
    render_error_map,
    render_overlay,
)
from m33.inference.video import TemporalEMASmoother, compose_video_frame, open_video_writer


class TestStage8InferenceAndVideo(unittest.TestCase):
    def test_discover_models_finds_all_trained_v3_checkpoints(self):
        specs = discover_models(include_unavailable=False)
        keys = {s.key for s in specs}
        self.assertIn("tri_arch_658m", keys)
        self.assertIn("dinov2_large", keys)
        self.assertIn("convnext_large", keys)
        self.assertIn("segformer_b5_pilot1245", keys)
        self.assertIn("baseline_segformer_b5", keys)
        ens = next(s for s in specs if s.key == "tri_arch_658m")
        self.assertGreater(ens.miou_tta or 0.0, 0.67)

    def test_visual_renders_and_single_image_metrics(self):
        img = Image.fromarray(np.full((64, 96, 3), 120, dtype=np.uint8))
        gt = np.zeros((64, 96), dtype=np.uint8)
        gt[:, 48:] = 13  # car
        pred = gt.copy()
        pred[:8, :8] = 1  # tiny sidewalk error

        ev = evaluate_prediction_vs_gt(gt, pred)
        self.assertGreater(ev["pixel_accuracy"], 0.95)
        self.assertIsNotNone(ev["boundary_f1"])

        cov = mask_class_coverage(pred)
        self.assertEqual(cov[0]["id"], 13)
        self.assertEqual(render_overlay(img, pred, 0.5).size, (96, 64))
        self.assertEqual(render_color_mask(pred).size, (96, 64))
        self.assertEqual(render_error_map(img, gt, pred).size, (96, 64))
        self.assertEqual(render_diff_map(img, gt, pred).size, (96, 64))
        panel = compose_comparison_panel([("A", img), ("B", render_overlay(img, pred))], footer_text="test", tile_width=120)
        self.assertEqual(panel.width, 240)

    def test_temporal_ema_smoothing_and_scene_cut_reset(self):
        smoother = TemporalEMASmoother(alpha=0.5, scene_cut_thresh=25.0)
        h, w = 16, 24
        frame_a = np.full((h, w, 3), 40, dtype=np.uint8)
        frame_b = np.full((h, w, 3), 220, dtype=np.uint8)  # abrupt scene cut (delta = 180 > 25)

        p0 = torch.zeros((19, h, w), dtype=torch.float32)
        p0[0] = 0.90
        p0[1] = 0.10
        m0 = smoother.update(p0, frame_rgb=frame_a)
        self.assertTrue((m0 == 0).all())

        # Brief 1-frame flicker toward class 1 (0.60 vs 0.40) should be damped by EMA (0.5*0.9+0.5*0.4 = 0.65 > 0.35)
        p_flicker = torch.zeros((19, h, w), dtype=torch.float32)
        p_flicker[0] = 0.40
        p_flicker[1] = 0.60
        m1 = smoother.update(p_flicker, frame_rgb=frame_a)
        self.assertTrue((m1 == 0).all())
        self.assertEqual(smoother.scene_cuts_detected, 0)

        # Abrupt scene cut to frame_b must reset EMA immediately and follow new frame cleanly
        m2 = smoother.update(p_flicker, frame_rgb=frame_b)
        self.assertTrue((m2 == 1).all())
        self.assertEqual(smoother.scene_cuts_detected, 1)

    def test_video_frame_composer_and_writer(self):
        rgb = np.full((72, 128, 3), 100, dtype=np.uint8)
        mask = np.zeros((72, 128), dtype=np.uint8)
        mask[:, 64:] = 11
        ov = compose_video_frame(rgb, mask, layout="overlay", hud_lines=("M33 v3 Test", "Top: road 50%"))
        sbs = compose_video_frame(rgb, mask, layout="side_by_side")
        self.assertEqual(ov.shape, (72, 128, 3))
        self.assertEqual(sbs.shape, (72, 256, 3))

        with tempfile.TemporaryDirectory() as td:
            out_mp4 = Path(td) / "out.mp4"
            writer, codec = open_video_writer(out_mp4, 128, 72, 24.0)
            self.assertIn(codec, ("avc1", "H264", "mp4v"))
            for _ in range(3):
                writer.write(ov)
            writer.release()
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 0)

    def test_ego_hood_filter_modes_and_temporal_tracker(self):
        # Synthetic dashcam image with clear dark hood at bottom 15%
        h, w = 180, 320
        rgb_hood = np.full((h, w, 3), 165, dtype=np.uint8)
        rgb_hood[int(h * 0.85) :, :, :] = 22
        pred = np.zeros((h, w), dtype=np.uint8)  # all road (0)

        # Off mode leaves mask untouched
        m_off, p_off = apply_ego_hood_filter(pred, rgb_hood, mode="off")
        self.assertEqual(p_off, 0.0)
        self.assertTrue((m_off == 0).all())

        # Manual bottom crop masks ~14% gently arched
        m_man, p_man = apply_ego_hood_filter(pred, rgb_hood, mode="manual", manual_bottom_pct=14.0)
        self.assertGreater(p_man, 11.0)
        self.assertLess(p_man, 17.5)
        self.assertTrue((m_man[-1, :] == IGNORE).all())
        self.assertTrue((pred == 0).all())  # never mutates caller's array

        # Auto detects synthetic hood accurately & leaves flat no-hood scene 0% masked
        hood_det = detect_ego_hood_mask(rgb_hood)
        self.assertGreater(float(hood_det.mean()), 0.10)
        self.assertTrue(hood_det[-1, w // 2])
        rgb_flat = np.full((h, w, 3), 120, dtype=np.uint8)
        self.assertEqual(int(detect_ego_hood_mask(rgb_flat).sum()), 0)

        # Temporal tracker stabilizes across frames & resets cleanly on scene cut
        tracker = EgoHoodTemporalTracker(ema_alpha=0.75)
        _, p1 = tracker.apply(pred, rgb_hood, mode="auto")
        self.assertGreater(p1, 10.0)
        # Single noisy miss without scene cut keeps hood stabilized via EMA
        _, p2 = tracker.apply(pred, rgb_flat, mode="auto", scene_cut=False)
        self.assertGreater(p2, 10.0)
        # On scene cut to no-hood frame, tracker resets immediately to 0%
        _, p3 = tracker.apply(pred, rgb_flat, mode="auto", scene_cut=True)
        self.assertEqual(p3, 0.0)

        # Real BDD100K Val checks if dataset is present
        hood_img_p = resolve_path("data/bdd100k/images/10k/val/7d22891c-224788c0.jpg")
        nohood_img_p = resolve_path("data/bdd100k/images/10k/val/7e23ea75-d0830001.jpg")
        if hood_img_p.is_file() and nohood_img_p.is_file():
            hood_real = detect_ego_hood_mask(np.asarray(open_image(hood_img_p), dtype=np.uint8))
            nohood_real = detect_ego_hood_mask(np.asarray(open_image(nohood_img_p), dtype=np.uint8))
            self.assertGreater(float(hood_real.mean()), 0.05)
            self.assertEqual(float(nohood_real.mean()), 0.0)

        # build_manual_bottom_mask edge case 0%
        self.assertEqual(int(build_manual_bottom_mask((64, 96), bottom_pct=0.0).sum()), 0)


if __name__ == "__main__":
    unittest.main()
