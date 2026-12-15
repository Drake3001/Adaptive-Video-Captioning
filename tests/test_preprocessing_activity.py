"""Activity scoring for proportional allocation: synthetic frames, no decoding."""

import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from video_captioning.preprocessing.sampling.activity import (
    ActivityScorer,
    ActivityScoringConfig,
    activity_timeline,
    ema_alpha,
    normalize_robust,
    smooth_centered,
    smoothing_window,
)

H, W = 90, 120
BASE = np.tile(np.linspace(40, 200, W, dtype=np.float32), (H, 1))


def _frame(image: np.ndarray) -> np.ndarray:
    gray = np.clip(image, 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)  # BGR like the readers


def _score(make, fps: float, seconds: float = 6.0, config=None):
    scorer = ActivityScorer(fps, config)
    for index in range(int(round(fps * seconds))):
        scorer.update(make(index, index / fps))
    return scorer.finish()


def _static(_i, _t):
    return _frame(BASE)


def _noise(seed: int, sigma: float):
    rng = np.random.default_rng(seed)
    return lambda _i, _t: _frame(BASE + rng.normal(0, sigma, BASE.shape))


def _cut_at(seconds: float):
    return lambda _i, t: _frame(255 - BASE if t >= seconds else BASE)


def _flash_at(frame_index: int):
    return lambda i, _t: _frame(np.full_like(BASE, 255) if i == frame_index else BASE)


def _moving_square(start: float, stop: float):
    def make(_i, t):
        image = BASE.copy()
        if start <= t < stop:
            x = int((t - start) * 60) % (W - 20)
            image[30:60, x : x + 20] = 0
        return _frame(image)

    return make


class NormalizationTests(unittest.TestCase):
    def test_range_is_p5_to_p95_and_clipped(self) -> None:
        values = np.linspace(0, 100, 101)
        normalized = normalize_robust(values, noise_floor=0, min_range=1)
        self.assertAlmostEqual(normalized[5], 0.0)
        self.assertAlmostEqual(normalized[95], 1.0)
        self.assertAlmostEqual(normalized[50], 0.5)
        self.assertTrue(np.all((normalized >= 0) & (normalized <= 1)))

    def test_constant_signal_has_no_activity_and_no_division_by_zero(self) -> None:
        for value in (0.0, 1.0, 50.0):
            with self.subTest(value=value):
                with np.errstate(all="raise"):
                    normalized = normalize_robust(np.full(200, value), noise_floor=2, min_range=12)
                if value <= 2:
                    self.assertTrue(np.all(normalized == 0))
                # A constant above the floor is a steady level, not a ramp: it maps to
                # one value and never exceeds (value - floor) / min_range.
                self.assertEqual(len(set(normalized.tolist())), 1)
                self.assertLessEqual(normalized.max(), max(0.0, (value - 2) / 12))

    def test_single_rare_peak_survives_an_empty_percentile_range(self) -> None:
        values = np.zeros(1000)
        values[400] = 60.0
        normalized = normalize_robust(values, noise_floor=2, min_range=12)
        self.assertEqual(normalized[400], 1.0)
        self.assertEqual(np.count_nonzero(normalized), 1)

    def test_extreme_rare_peak_does_not_compress_regular_activity(self) -> None:
        rng = np.random.default_rng(0)
        values = rng.uniform(10, 30, 1000)
        values[500] = 10_000.0
        normalized = normalize_robust(values, noise_floor=2, min_range=12)
        self.assertEqual(normalized[500], 1.0)
        self.assertGreater(np.median(normalized), 0.3)  # not squashed towards 0

    def test_values_at_the_noise_floor_become_zero(self) -> None:
        values = np.array([0.5, 1.9, 2.0, 2.5, 40.0, 41.0])
        normalized = normalize_robust(values, noise_floor=2, min_range=12)
        self.assertTrue(np.all(normalized[:3] == 0))
        self.assertGreater(normalized[-1], 0)
        self.assertEqual(normalize_robust(np.array([]), 2, 12).size, 0)


class SmoothingTests(unittest.TestCase):
    def test_window_is_odd_and_scales_with_fps(self) -> None:
        self.assertEqual(smoothing_window(0.2, 30), 7)
        self.assertEqual(smoothing_window(0.2, 60), 13)
        self.assertEqual(smoothing_window(0.2, 24), 5)
        self.assertEqual(smoothing_window(0.0, 30), 1)
        self.assertEqual(smoothing_window(0.01, 30), 1)

    def test_centred_average_keeps_the_peak_on_its_frame(self) -> None:
        values = np.zeros(21)
        values[10] = 7.0
        smoothed = smooth_centered(values, 7)
        self.assertEqual(smoothed[10], smoothed.max())
        self.assertTrue(np.allclose(smoothed, smoothed[::-1]))  # symmetric around frame 10
        self.assertTrue(np.allclose(smoothed[7:14], 1.0))
        self.assertTrue(np.all(smoothed[:7] == 0) and np.all(smoothed[14:] == 0))
        self.assertAlmostEqual(smoothed.sum(), 7.0)

    def test_edges_average_existing_frames_only(self) -> None:
        smoothed = smooth_centered(np.ones(5), 7)
        self.assertTrue(np.allclose(smoothed, 1.0))
        self.assertTrue(np.array_equal(smooth_centered(np.arange(4.0), 1), np.arange(4.0)))
        with self.assertRaises(ValueError):
            smooth_centered(np.ones(5), 4)


class TimelineTests(unittest.TestCase):
    def test_weights_combine_normalised_signals(self) -> None:
        motion = np.array([0.0] * 10 + [50.0] + [0.0] * 10)
        structure = np.zeros(21)
        config = ActivityScoringConfig(smoothing_seconds=0, noise_threshold=0.01)
        timeline = activity_timeline(motion, structure, 30.0, config)
        self.assertAlmostEqual(timeline.activity[10], 0.6)
        only_structure = activity_timeline(structure, motion, 30.0, config)
        self.assertAlmostEqual(only_structure.activity[10], 0.4)
        custom = ActivityScoringConfig(
            motion_weight=3, structure_weight=1, smoothing_seconds=0, noise_threshold=0.01
        )
        self.assertAlmostEqual(activity_timeline(motion, structure, 30.0, custom).activity[10], 0.75)

    def test_noise_threshold_zeroes_small_activity(self) -> None:
        motion = np.array([0.0] * 50 + [2.5] + [60.0] * 5 + [0.0] * 50)
        config = ActivityScoringConfig(smoothing_seconds=0, noise_threshold=0.05)
        timeline = activity_timeline(motion, np.zeros_like(motion), 30.0, config)
        self.assertEqual(timeline.activity[50], 0.0)  # (2.5 - 2) / 58 * 0.6 < 0.05
        self.assertGreater(timeline.activity[52], 0.5)

    def test_timeline_arrays_are_aligned_and_compact(self) -> None:
        timeline = activity_timeline(np.zeros(90), np.zeros(90), 30.0, ActivityScoringConfig())
        self.assertEqual(len(timeline), 90)
        for array in (timeline.timestamps, timeline.motion, timeline.structure, timeline.activity):
            self.assertEqual(array.shape, (90,))
            self.assertEqual(array.dtype, np.float64)
        self.assertTrue(np.array_equal(timeline.indices, np.arange(90)))
        self.assertAlmostEqual(timeline.timestamps[45], 1.5)

    def test_invalid_signals_are_rejected(self) -> None:
        config = ActivityScoringConfig()
        with self.assertRaises(ValueError):
            activity_timeline(np.zeros(3), np.zeros(4), 30.0, config)
        with self.assertRaises(ValueError):
            activity_timeline(np.array([0.0, np.nan]), np.zeros(2), 30.0, config)


class ConfigTests(unittest.TestCase):
    def test_validation(self) -> None:
        for bad in (
            {"motion_weight": 0, "structure_weight": 0},
            {"motion_weight": -1},
            {"blur_kernel": 4},
            {"fast_tau_seconds": 1.0, "slow_tau_seconds": 0.5},
            {"smoothing_seconds": float("nan")},
            {"noise_threshold": 1.0},
            {"unknown": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                ActivityScoringConfig(**bad)

    def test_scorer_rejects_bad_fps(self) -> None:
        for fps in (0, -1, float("nan"), float("inf")):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                ActivityScorer(fps)

    def test_ema_rates_follow_time_not_frames(self) -> None:
        # After 0.5 s the slow EMA has moved the same fraction at any frame rate.
        for fps in (24, 30, 60):
            remaining = (1 - ema_alpha(0.5, fps)) ** (0.5 * fps)
            self.assertAlmostEqual(remaining, np.exp(-1), places=6)


class ScorerSignalTests(unittest.TestCase):
    FPS = (24.0, 30.0, 60.0)

    def test_static_video_has_no_activity(self) -> None:
        for fps in self.FPS:
            with self.subTest(fps=fps):
                timeline = _score(_static, fps, 3)
                self.assertLess(timeline.motion.max(), 1e-3)  # float rounding of the EMAs only
                self.assertTrue(np.all(timeline.activity == 0))

    def test_static_sensor_noise_is_not_activity(self) -> None:
        for fps in self.FPS:
            with self.subTest(fps=fps):
                timeline = _score(_noise(int(fps), 4.0), fps, 4)
                self.assertTrue(np.all(timeline.activity == 0), timeline.activity.max())

    def test_motion_is_found_where_it_happens(self) -> None:
        for fps in self.FPS:
            with self.subTest(fps=fps):
                timeline = _score(_moving_square(2.0, 4.0), fps)
                active = timeline.timestamps[timeline.activity > 0]
                self.assertGreaterEqual(active.min(), 2.0 - 0.15)  # half the smoothing window
                peak = timeline.timestamps[int(np.argmax(timeline.activity))]
                self.assertTrue(2.0 <= peak < 4.0, peak)
                self.assertGreater(timeline.structure.max(), 1.0)  # moving edges have structure

    def test_score_belongs_to_the_current_frame(self) -> None:
        # The first frame that differs already has motion; the one before has none.
        # A flash peaks on its own frame; after a cut the fast EMA needs about
        # three of its time constants (0.15 s) to converge, so the peak may follow.
        for fps in self.FPS:
            with self.subTest(fps=fps):
                event = int(3 * fps)
                for make, max_lag in ((_flash_at(event), 0), (_cut_at(3.0), int(0.15 * fps))):
                    timeline = _score(make, fps)
                    self.assertLess(timeline.motion[event - 1], 1e-3)
                    self.assertGreater(timeline.motion[event], 10.0)
                    self.assertTrue(event <= int(np.argmax(timeline.motion)) <= event + max_lag)
                    peak = timeline.timestamps[int(np.argmax(timeline.activity))]
                    self.assertTrue(3.0 - 1e-9 <= peak <= 3.15, (fps, peak))
                    self.assertAlmostEqual(timeline.timestamps[event], event / fps)

    def test_single_frame_flash_is_a_visible_rare_peak(self) -> None:
        for fps in self.FPS:
            with self.subTest(fps=fps):
                event = int(3 * fps)
                timeline = _score(_flash_at(event), fps)
                self.assertGreater(timeline.activity[event], 0.2)
                self.assertTrue(np.all(timeline.activity[: event - int(0.15 * fps)] == 0))
                # Activity fades out within about a second (slow EMA), not for the rest of the video.
                self.assertTrue(np.all(timeline.activity[event + int(1.5 * fps) :] == 0))

    def test_global_change_has_motion_but_little_structure(self) -> None:
        timeline = _score(_cut_at(3.0), 30.0)
        moving = _score(_moving_square(2.0, 4.0), 30.0)
        self.assertLess(timeline.structure.max(), moving.structure.max())

    def test_memory_does_not_grow_with_frame_size_or_keep_images(self) -> None:
        scorer = ActivityScorer(30.0)
        big = np.zeros((1080, 1920, 3), dtype=np.uint8)
        scorer.update(big)
        tracemalloc.start()
        try:
            for index in range(300):
                big[:] = index % 255
                scorer.update(big)
            current, _peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # 300 frames of 1080p would be ~1.8 GB; two floats per frame plus two
        # 128-px EMAs are a few kilobytes.
        self.assertLess(current, 200_000)
        self.assertEqual(len(scorer.finish()), 301)

    def test_greyscale_and_frame_size_changes_are_accepted(self) -> None:
        scorer = ActivityScorer(30.0)
        scorer.update(np.zeros((40, 60), dtype=np.uint8))
        scorer.update(np.zeros((40, 60, 3), dtype=np.uint8))
        scorer.update(np.zeros((80, 60, 3), dtype=np.uint8))  # re-seeds the averages
        self.assertEqual(len(scorer.finish()), 3)

    def test_default_adaptive_sampling_does_not_compute_activity(self) -> None:
        from test_preprocessing_adaptive_memory import TrackingReader, _sample

        with patch(
            "video_captioning.preprocessing.sampling.activity.ActivityScorer.update",
            side_effect=AssertionError("activity must not be computed"),
        ):
            result = _sample(TrackingReader(200), lambda i: i % 50 == 0, max_frames=8, seed=1)
        self.assertEqual(len(result.frames), 8)


if __name__ == "__main__":
    unittest.main()
