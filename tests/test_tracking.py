"""Behavioral checks for identity recovery, MOT evaluation, and real trackers.

Run with: python -m unittest discover -s tests -v
"""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import yaml

from queue_monitoring.data import Sequence, Track, box_iou, load_ground_truth, write_mot
from queue_monitoring.evaluation import (evaluate_mot, gap_events, match_ground_truth,
                                          measure_recovery, natural_occlusions, summarize_recovery)
from queue_monitoring.recovery import RecoveryConfig, TrajectoryRecovery
from queue_monitoring.tracking import (DetectionCache, DetectionConfig, DetectionGap, Detector, ImageCondition,
                                       NumpyDetections, create_tracker, run_tracker)

ROOT = Path(__file__).resolve().parents[1]


def observation(frame, identity=1, x=None):
    x = float(frame if x is None else x)
    return Track(frame, identity, (x, 1, x+10, 21), 0.9)


class RecoveryTests(unittest.TestCase):
    def test_preserves_identity_after_moving_gap_without_synthetic_boxes(self):
        recovery = TrajectoryRecovery(RecoveryConfig(max_gap=5))
        identity = recovery.update(1, [observation(1)])[0].identity
        recovery.update(2, [observation(2)])
        for frame in range(3, 7):
            self.assertEqual(recovery.update(frame, []), [])
        self.assertEqual(recovery.update(7, [observation(7, 40)])[0].identity, identity)
        self.assertEqual(recovery.stitches, 1)

    def test_expired_and_distant_tracks_do_not_merge(self):
        for frame, x in [(8, 8), (4, 200)]:
            with self.subTest(frame=frame):
                recovery = TrajectoryRecovery(RecoveryConfig(max_gap=3))
                identity = recovery.update(1, [observation(1)])[0].identity
                recovery.update(2, [observation(2)])
                self.assertNotEqual(recovery.update(frame, [observation(frame, 20, x)])[0].identity, identity)

    def test_one_to_one_recovery_and_retired_alias(self):
        recovery = TrajectoryRecovery(RecoveryConfig())
        recovery.update(1, [observation(1, 1, 1), observation(1, 2, 40)])
        original = recovery.update(2, [observation(2, 1, 2), observation(2, 2, 41)])
        result = recovery.update(4, [observation(4, 20, 4), observation(4, 30, 43)])
        self.assertEqual([t.identity for t in result], [t.identity for t in original])
        # The old raw ID can return alongside its replacement without duplicate IDs.
        result = recovery.update(5, [observation(5, 1, 4), observation(5, 20, 5)])
        self.assertEqual(len({t.identity for t in result}), 2)

    def test_active_track_cannot_be_stolen(self):
        recovery = TrajectoryRecovery(RecoveryConfig())
        recovery.update(1, [observation(1)])
        recovery.update(2, [observation(2)])
        result = recovery.update(3, [observation(3), observation(3, 20)])
        self.assertEqual(len({t.identity for t in result}), 2)
        self.assertEqual(recovery.stitches, 0)

    def test_rejects_unordered_frames(self):
        recovery = TrajectoryRecovery(RecoveryConfig())
        recovery.update(1, [])
        with self.assertRaises(ValueError):
            recovery.update(1, [])


class SyntheticSequence(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root/"MOT17-99-FRCNN"
        (self.path/"gt").mkdir(parents=True)
        (self.path/"img1").mkdir()
        (self.path/"seqinfo.ini").write_text(
            "[Sequence]\nname=MOT17-99-FRCNN\nframeRate=30\nseqLength=7\n"
            "imWidth=64\nimHeight=48\nimDir=img1\nimExt=.jpg\n")
        rows = []
        for frame in range(1, 8):
            rows.append([frame, 1, frame+1, 2, 10, 20, 1, 1, 0.1 if frame in (3, 4) else 1])
            rows.append([frame, 2, 40, 2, 10, 20, 1, 8, 1])  # MOT17 distractor
            cv2.imwrite(str(self.path/"img1"/f"{frame:06d}.jpg"), np.full((48, 64, 3), 128, np.uint8))
        with (self.path/"gt"/"gt.txt").open("w", newline="") as handle:
            csv.writer(handle).writerows(rows)
        self.sequence = Sequence.load(self.path)

    def tearDown(self):
        self.temporary.cleanup()

    def evaluate(self, tracks, max_frames=None):
        sequence = Sequence.load(self.path, max_frames)
        write_mot(self.root/"trackers"/"test"/"data"/f"{sequence.name}.txt", tracks)
        return evaluate_mot([sequence], self.root/"trackers", ["test"], self.root/"evaluation")[-1]

    def test_official_metrics_perfect_with_distractor_preprocessing(self):
        tracks = [observation(f) for f in range(1, 8)]
        tracks += [Track(f, 90, (39, 1, 49, 21)) for f in range(1, 8)]
        result = self.evaluate(tracks)
        for metric in ("HOTA", "IDF1", "MOTA"):
            self.assertAlmostEqual(result[metric], 1)
        self.assertEqual(result["FP"], 0)
        self.assertEqual(result["IDSW"], 0)

    def test_official_metrics_detect_identity_switch(self):
        result = self.evaluate([observation(f, 1 if f < 4 else 2) for f in range(1, 8)])
        self.assertEqual(result["IDSW"], 1)
        self.assertLess(result["IDF1"], 1)
        self.assertLess(result["HOTA"], 1)
        self.assertAlmostEqual(result["MOTA"], 6/7)

    def test_empty_results_count_misses(self):
        result = self.evaluate([])
        self.assertEqual(result["FN"], 7)
        self.assertEqual(result["HOTA"], 0)

    def test_prefix_evaluation_crops_gt_and_preserves_all_classes(self):
        result = self.evaluate([observation(f) for f in range(1, 4)], 3)
        self.assertEqual(result["TP"], 3)
        staged = self.root/"evaluation"/"evaluation_gt"/self.sequence.name/"gt"/"gt.txt"
        with staged.open(newline="") as handle:
            self.assertEqual(len(list(csv.reader(handle))), 6)

    def test_mot_coordinate_roundtrip(self):
        gt = load_ground_truth(self.sequence)
        self.assertEqual(gt[0].box, (1, 1, 11, 21))
        destination = self.root/"roundtrip.txt"
        write_mot(destination, [observation(1)])
        self.assertEqual(list(map(float, destination.read_text().strip().split(",")))[2:6], [2, 2, 10, 20])

    def test_natural_occlusion_recovery_uses_all_eligible_events(self):
        gt = load_ground_truth(self.sequence)
        events = natural_occlusions(gt)
        self.assertEqual(events, [{"gt_identity": 1, "before": 2, "after": 5, "gap_frames": 2}])
        assignments = match_ground_truth(gt, [observation(1), observation(2), observation(6)])
        rows = measure_recovery(events, assignments, 7)
        summary = summarize_recovery(rows)
        self.assertEqual(summary["identity_recovery_rate"], 1)
        self.assertEqual(summary["mean_recovery_delay_frames"], 1)
        missed = summarize_recovery(measure_recovery(events, {(2, 1): 1}, 7))
        self.assertEqual(missed["eligible_events"], 1)
        self.assertEqual(missed["identity_recovery_rate"], 0)

    def test_untracked_pre_gap_is_reported_and_not_eligible(self):
        gt = load_ground_truth(self.sequence)
        rows = measure_recovery(gap_events(gt, [(3, 4)]), {(5, 1): 1}, 7)
        summary = summarize_recovery(rows)
        self.assertEqual(summary["events"], 1)
        self.assertEqual(summary["eligible_events"], 0)
        self.assertIsNone(summary["identity_recovery_rate"])

    def test_both_real_trackers_advance_empty_frames_and_reset(self):
        frames = [np.array([[f, 1, f+10, 21, 0.9, 0]], np.float32) for f in range(1, 8)]
        cache = DetectionCache(frames, np.ones(7)*0.01, {})
        for name in ("bytetrack", "botsort"):
            with self.subTest(tracker=name):
                tracker = create_tracker(ROOT/"configs"/f"{name}.yaml", 30)
                for frame in range(1, 5):
                    tracker.update(NumpyDetections([]), np.zeros((48, 64, 3), np.uint8))
                self.assertEqual(tracker.frame_id, 4)
                result = run_tracker(self.sequence, cache, ROOT/"configs"/f"{name}.yaml",
                                     gap=DetectionGap(2, 3, 10))
                self.assertFalse(any(t.frame in (3, 4) for t in result.tracks))
                self.assertEqual(len({t.identity for t in result.tracks}), 1)
                rerun = run_tracker(self.sequence, cache, ROOT/"configs"/f"{name}.yaml")
                self.assertEqual(rerun.tracks[0].identity, result.tracks[0].identity)

    def test_missing_consecutive_frame_fails(self):
        (self.path/"img1"/"000004.jpg").unlink()
        frames = [np.empty((0, 6)) for _ in range(7)]
        with self.assertRaises(FileNotFoundError):
            run_tracker(self.sequence, DetectionCache(frames, np.zeros(7), {}), ROOT/"configs"/"bytetrack.yaml")

    def test_recovery_reconnects_real_tracker_after_native_expiration(self):
        frames = [np.array([[f, 1, f+10, 21, 0.9, 0]], np.float32) for f in range(1, 8)]
        cache = DetectionCache(frames, np.ones(7)*0.01, {})
        for name in ("bytetrack", "botsort"):
            with self.subTest(tracker=name):
                config = yaml.safe_load((ROOT/"configs"/f"{name}.yaml").read_text())
                config["track_buffer"] = 1
                path = self.root/f"{name}.yaml"
                path.write_text(yaml.safe_dump(config))
                standard = run_tracker(self.sequence, cache, path, gap=DetectionGap(3, 3, 10))
                recovered = run_tracker(self.sequence, cache, path, gap=DetectionGap(3, 3, 10),
                                        recovery=RecoveryConfig(max_gap=5))
                self.assertEqual(len({t.identity for t in standard.tracks}), 2)
                self.assertEqual(len({t.identity for t in recovered.tracks}), 1)
                self.assertEqual(recovered.timing["stitches"], 1)

    def test_detection_cache_reuses_frames_and_invalidates_degraded_images_and_weights(self):
        detector = Detector.__new__(Detector)
        detector.config = DetectionConfig()
        detector.weights_sha256 = "first-model"
        detector.warmed_up = False

        def predict(image):
            data = np.array([[1, 1, 11, 21, image.mean()/255, 0]], dtype=np.float32)
            return SimpleNamespace(boxes=SimpleNamespace(data=SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: data))))

        detector.predict = Mock(side_effect=predict)
        original = detector.collect(self.sequence, ImageCondition(), self.root/"cache")
        self.assertEqual(detector.predict.call_count, 8)  # One warmup plus seven frames.
        cached = detector.collect(self.sequence, ImageCondition(), self.root/"cache")
        self.assertEqual(detector.predict.call_count, 8)
        for a, b in zip(original.frames, cached.frames):
            np.testing.assert_array_equal(a, b)
        dark = detector.collect(self.sequence, ImageCondition("dark", 0.4), self.root/"cache")
        self.assertEqual(detector.predict.call_count, 15)
        self.assertLess(dark.frames[0][0, 4], original.frames[0][0, 4])
        detector.weights_sha256 = "second-model"
        detector.collect(self.sequence, ImageCondition(), self.root/"cache")
        self.assertEqual(detector.predict.call_count, 22)
        cv2.imwrite(str(self.sequence.image_path(1)), np.zeros((48, 64, 3), np.uint8))
        detector.collect(self.sequence, ImageCondition(), self.root/"cache")
        self.assertEqual(detector.predict.call_count, 29)
        self.assertEqual(list((self.root/"cache").glob("*.tmp")), [])


class PerturbationTests(unittest.TestCase):
    def test_dropout_boundaries_and_complete_intervals(self):
        gap = DetectionGap(5, 3, 10)
        self.assertEqual([f for f in range(1, 9) if gap.contains(f)], [3, 4, 5, 6, 7])
        self.assertEqual(gap.intervals(16), [(3, 7)])
        self.assertEqual(gap.intervals(18), [(3, 7), (13, 17)])

    def test_image_degradation_changes_pixels_without_mutating_original(self):
        image = np.zeros((25, 25, 3), np.uint8)
        image[12, 12] = 200
        dark = ImageCondition("dark", 0.4).apply(image)
        blurred = ImageCondition("blur", blur_kernel=9).apply(image)
        self.assertEqual(int(dark[12, 12, 0]), 80)
        self.assertLess(int(blurred[12, 12, 0]), 200)
        self.assertGreater(int(blurred[12, 13, 0]), 0)
        self.assertEqual(int(image[12, 12, 0]), 200)

    def test_empty_iou_shapes(self):
        self.assertEqual(box_iou([], [(0, 0, 1, 1)]).shape, (0, 1))
        self.assertEqual(box_iou([(0, 0, 1, 1)], []).shape, (1, 0))


if __name__ == "__main__":
    unittest.main()
