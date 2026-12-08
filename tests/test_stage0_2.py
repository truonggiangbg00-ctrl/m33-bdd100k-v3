"""Unit tests for M33 v3 Stage 0-2 contracts: labels, dataset, 3-layer zero-leakage, metrics/BF1, importer, EDA."""

import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from m33.core.labels import CLASS_GROUPS, CLASS_TO_ID, CLASSES, COLORS, IGNORE, PALETTE
from m33.data.dataset import extract_clip_id, normalize_image_id, read_mask
from m33.data.eda import select_annotation_candidates
from m33.data.importer import audit_student_vs_official_masks, import_student_masks
from m33.data.splits import verify_zero_leakage
from m33.data.student_comparison import analyze_student_vs_bdd100k
from m33.data.tags import ConditionMetricTracker, load_condition_tags
from m33.evaluation.metrics import BoundaryF1Metrics, SegmentationMetrics


class TestLabelsTaxonomy(unittest.TestCase):
    def test_19_classes_and_groups_complete(self):
        self.assertEqual(len(CLASSES), 19)
        self.assertEqual(len(COLORS), 19)
        self.assertEqual(IGNORE, 255)
        self.assertEqual(PALETTE.shape, (256, 3))
        grouped = [c for grp in CLASS_GROUPS.values() for c in grp]
        self.assertEqual(len(grouped), 19)
        self.assertEqual(set(grouped), set(CLASSES))


class TestDatasetContracts(unittest.TestCase):
    def test_normalize_image_id_and_clip_id(self):
        self.assertEqual(normalize_image_id("7d06fefd-f7be05a6_train_id.png"), "7d06fefd-f7be05a6")
        self.assertEqual(normalize_image_id("ABC123-XYZ_labelTrainIds.png"), "abc123-xyz")
        self.assertEqual(normalize_image_id("foo-bar_mask.png"), "foo-bar")
        self.assertEqual(extract_clip_id("7d06fefd-f7be05a6_train_id.png"), "7d06fefd")

    def test_read_mask_validates_ids_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_ok = Path(tmp) / "ok.png"
            arr = np.array([[0, 18], [IGNORE, 5]], dtype=np.uint8)
            Image.fromarray(arr, mode="L").save(p_ok)
            out = read_mask(p_ok, expected_size=(2, 2))
            np.testing.assert_array_equal(out, arr)

            with self.assertRaises(ValueError):
                read_mask(p_ok, expected_size=(4, 4))

            p_bad = Path(tmp) / "bad.png"
            Image.fromarray(np.array([[0, 22]], dtype=np.uint8), mode="L").save(p_bad)
            with self.assertRaises(ValueError):
                read_mask(p_bad)


class TestZeroLeakage3Layer(unittest.TestCase):
    def _row(self, img_id, sha):
        return {"id": img_id, "image_sha256": sha, "mask_sha256": sha}

    def test_passes_clean_disjoint_splits(self):
        tr = [self._row("aaaa-0001", "sha1")]
        dv = [self._row("bbbb-0001", "sha2")]
        ev = [self._row("cccc-0001", "sha3")]
        verify_zero_leakage(tr, dv, ev, check_clips=True, check_dev_eval_clips=True)

    def test_catches_id_sha_and_clip_leakage(self):
        # Exact ID leak
        with self.assertRaises(ValueError):
            verify_zero_leakage([self._row("aaaa-0001", "s1")], [], [self._row("aaaa-0001", "s2")])
        # SHA-256 duplicate content leak
        with self.assertRaises(ValueError):
            verify_zero_leakage([self._row("aaaa-0001", "same_sha")], [], [self._row("bbbb-0002", "same_sha")])
        # Video Clip ID leak (different frame from same video!)
        with self.assertRaises(ValueError):
            verify_zero_leakage([self._row("sameclip-0001", "s1")], [], [self._row("sameclip-0002", "s2")], check_clips=True)


class TestMetricsAndBoundaryF1(unittest.TestCase):
    def test_segmentation_metrics_ignores_255(self):
        gt = np.array([[0, 0, IGNORE], [13, 13, IGNORE]], dtype=np.uint8)
        pr = np.array([[0, 13, 10], [13, 13, 10]], dtype=np.uint8)
        m = SegmentationMetrics()
        m.update(gt, pr)
        s = m.summarize()
        # road: tp=1, fp=0, fn=1 -> IoU=0.5; car: tp=2, fp=1, fn=0 -> IoU=2/3
        self.assertAlmostEqual(s["classes"]["road"]["iou"], 0.5, places=6)
        self.assertAlmostEqual(s["classes"]["car"]["iou"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(s["miou"], (0.5 + 2.0 / 3.0) / 2.0, places=6)
        self.assertEqual(s["classes_in_mean"], 2)

    def test_boundary_f1_exact_and_shifted(self):
        gt = np.zeros((40, 40), dtype=np.uint8)
        gt[10:30, 10:30] = CLASS_TO_ID["car"]

        bf_exact = BoundaryF1Metrics(tolerance_px=2)
        bf_exact.update(gt, gt.copy())
        self.assertAlmostEqual(bf_exact.summarize()["mean_bf1"], 1.0, places=6)

        # Shift by 1 px -> still 100% within tolerance_px=2
        pr_near = np.zeros((40, 40), dtype=np.uint8)
        pr_near[11:31, 11:31] = CLASS_TO_ID["car"]
        bf_near = BoundaryF1Metrics(tolerance_px=2)
        bf_near.update(gt, pr_near)
        self.assertAlmostEqual(bf_near.summarize()["classes"]["car"]["bf1"], 1.0, places=6)

        # Far shift -> 0 boundary match for car
        pr_far = np.zeros((40, 40), dtype=np.uint8)
        pr_far[0:6, 0:6] = CLASS_TO_ID["car"]
        bf_far = BoundaryF1Metrics(tolerance_px=1)
        bf_far.update(gt, pr_far)
        self.assertAlmostEqual(bf_far.summarize()["classes"]["car"]["bf1"], 0.0, places=6)


class TestImporterTagsAndCandidateSelector(unittest.TestCase):
    def test_cvat_zip_import_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build synthetic CVAT 1.1 zip
            zip_path = root / "student_sample.zip"
            rgb_mask = np.zeros((32, 32, 3), dtype=np.uint8)
            rgb_mask[:, :16] = COLORS[0]  # road
            rgb_mask[:, 16:] = COLORS[13]  # car
            seg_png = root / "clipa-0001.png"
            Image.fromarray(rgb_mask, mode="RGB").save(seg_png)
            labelmap = f"road:{','.join(map(str, COLORS[0]))}::\ncar:{','.join(map(str, COLORS[13]))}::\nbackground:0,0,0::\n"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("labelmap.txt", labelmap)
                zf.write(seg_png, "SegmentationClass/clipa-0001.png")

            imported = import_student_masks(zip_path, root / "out_masks")
            self.assertEqual(len(imported), 1)
            arr = read_mask(imported[0], expected_size=(32, 32))
            self.assertEqual(int(arr[0, 0]), 0)
            self.assertEqual(int(arr[0, 20]), 13)

            # Audit against identical official mask + verify clip leak detection
            off_path = root / "clipa-0001_train_id.png"
            Image.fromarray(arr, mode="L").save(off_path)
            st_rows = [{"id": "clipa-0001", "mask": imported[0].as_posix(), "image": seg_png.as_posix()}]
            audit = audit_student_vs_official_masks(
                st_rows,
                {"clipa-0001": (off_path, "train")},
                val_ids={"other-9999"},
                val_clip_ids={"clipa"},
                boundary_tolerance_px=2,
            )
            self.assertAlmostEqual(audit["mask_vs_official_all_pixels"]["miou"], 1.0, places=6)
            self.assertAlmostEqual(audit["mask_vs_official_boundary_f1"]["mean_bf1"], 1.0, places=6)
            self.assertEqual(audit["val_leakage_check"]["val_clip_id_overlap"], ["clipa-0001"])

    def test_tags_loader_and_tracker(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "tags.csv"
            csv_p.write_text("id,timeofday,weather,surface\nimg-1,night,rainy,wet\n", encoding="utf-8")
            tags = load_condition_tags(csv_p)
            self.assertEqual(tags["img-1"]["timeofday"], "night")
            tracker = ConditionMetricTracker(tags, compute_boundary=True)
            gt = np.zeros((16, 16), dtype=np.uint8)
            gt[:, 8:] = CLASS_TO_ID["car"]
            tracker.update("img-1", gt, gt)
            summary = tracker.summarize()
            self.assertAlmostEqual(summary["timeofday"]["night"]["miou"], 1.0, places=6)
            self.assertAlmostEqual(summary["boundary"]["mean_bf1"], 1.0, places=6)

    def test_select_annotation_candidates_zero_val_clip_overlap(self):
        zeros = [0] * len(CLASSES)
        c_train = list(zeros)
        c_train[CLASS_TO_ID["train"]] = 5000
        payload = {
            "val_clip_ids": ["valclip"],
            "records": [
                {"id": "valclip-0001", "clip_id": "valclip", "mean_luma": 50.0, "mean_sat": 0.2, "ignore_pct": 5.0, "class_pixels": c_train},
                {"id": "good1-0001", "clip_id": "good1", "mean_luma": 40.0, "mean_sat": 0.2, "ignore_pct": 5.0, "class_pixels": c_train},
                {"id": "good1-0002", "clip_id": "good1", "mean_luma": 45.0, "mean_sat": 0.2, "ignore_pct": 5.0, "class_pixels": c_train},
                {"id": "good2-0001", "clip_id": "good2", "mean_luma": 130.0, "mean_sat": 0.1, "ignore_pct": 5.0, "class_pixels": zeros},
            ],
        }
        res = select_annotation_candidates(payload, count=3, seed=33)
        chosen_clips = {c["clip_id"] for c in res["candidates"]}
        self.assertNotIn("valclip", chosen_clips)
        self.assertEqual(len(chosen_clips), res["selected_count"])  # 1 frame per unique clip

    def test_student_vs_bdd100k_full_comparison_and_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_p = root / "clipx-0001.jpg"
            st_p = root / "clipx-0001.png"
            gt_p = root / "clipx-0001_train_id.png"

            Image.fromarray(np.full((48, 64, 3), 120, dtype=np.uint8), mode="RGB").save(img_p)
            gt = np.zeros((48, 64), dtype=np.uint8)
            gt[:, 32:] = 13  # car
            gt[:8, :] = IGNORE
            st = gt.copy()
            st[20:30, 28:36] = 2  # small confusion on boundary
            st[40:, :] = IGNORE   # omitted strip
            Image.fromarray(gt, mode="L").save(gt_p)
            Image.fromarray(st, mode="L").save(st_p)

            rows = [{"id": "clipx-0001", "image": img_p.as_posix(), "mask": st_p.as_posix()}]
            payload, md_path = analyze_student_vs_bdd100k(
                rows,
                {"clipx-0001": (gt_p, "train")},
                val_ids=set(),
                val_clip_ids=set(),
                boundary_tolerance_px=2,
                out_dir=root / "out_comp",
                worst_previews=1,
                best_previews=0,
            )
            self.assertTrue(md_path.is_file())
            self.assertEqual(len(payload["charts"]), 6)
            for chart_path in payload["charts"].values():
                self.assertTrue(Path(chart_path).is_file())
            self.assertEqual(len(payload["previews"]), 1)
            self.assertGreater(payload["ignore_255_analysis"]["student_omitted_on_gt_valid_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
