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


def _activity(motion, structure=None, fps: float = 30.0, **config) -> np.ndarray:
    motion = np.asarray(motion, dtype=np.float64)
    structure = np.zeros_like(motion) if structure is None else np.asarray(structure, dtype=np.float64)
    return activity_timeline(motion, structure, fps, ActivityScoringConfig(**config)).activity


class ReviewRegressionTests(unittest.TestCase):
    """Cases reproduced in the review of the first scoring version."""

    FPS = (24.0, 30.0, 60.0)

    def test_distant_outlier_does_not_zero_a_moderate_sparse_segment(self) -> None:
        motion = np.zeros(360)
        motion[40:55] = 10.0
        alone = _activity(motion)
        motion[280] = 110.0
        with_outlier = _activity(motion)
        self.assertAlmostEqual(alone[47], 0.4)  # was 0.4 before the fix too
        self.assertAlmostEqual(with_outlier[47], alone[47])  # was 0.0
        self.assertGreater(with_outlier[280], 0.0)

    def test_moderate_segment_keeps_its_level_with_several_outliers(self) -> None:
        motion = np.zeros(900)
        motion[100:130] = 10.0
        motion[[300, 500, 700]] = [80.0, 200.0, 1000.0]
        activity = _activity(motion)
        self.assertGreater(activity[115], 0.3)
        self.assertTrue(np.all(activity[[300, 500, 700]] > 0.3))

    def test_single_impulse_has_a_unique_maximum_on_its_frame(self) -> None:
        for fps in self.FPS:
            count = int(6 * fps)
            middle = count // 2
            for name, value in (("motion", 50.0), ("structure", 80.0)):
                with self.subTest(fps=fps, signal=name):
                    signal = np.zeros(count)
                    signal[middle] = value
                    activity = (
                        _activity(signal, fps=fps) if name == "motion"
                        else _activity(np.zeros(count), signal, fps=fps)
                    )
                    self.assertEqual(int(np.argmax(activity)), middle)
                    self.assertEqual(int(np.sum(activity == activity.max())), 1)
                    self.assertGreater(activity[middle], 0.2)  # visible at 60 FPS too

    def test_peaks_of_different_strength_keep_their_order(self) -> None:
        motion = np.zeros(300)
        motion[[60, 150, 240]] = [20.0, 60.0, 40.0]
        activity = _activity(motion)
        self.assertTrue(0 < activity[60] < activity[240] < activity[150])

    def test_constant_signal_is_flat(self) -> None:
        # Below the noise floor: no activity. Above it: recognised everywhere,
        # but nothing stands out, so it stays at the lowest recognised level.
        for value, expected in ((0.0, 0.0), (1.5, 0.0), (30.0, 0.05), (500.0, 0.05)):
            with self.subTest(value=value):
                activity = _activity(np.full(300, value))
                self.assertTrue(np.allclose(activity, expected, atol=1e-12))

    def test_dense_signal_uses_the_range_and_keeps_order(self) -> None:
        rng = np.random.default_rng(1)
        motion = np.sort(rng.uniform(5, 60, 600))  # rising activity
        activity = _activity(motion, smoothing_seconds=0)
        self.assertTrue(np.all(np.diff(activity) >= 0))
        self.assertGreater(activity[-1], 0.55)
        self.assertAlmostEqual(activity[0], 0.05)  # weakest, but recognised (5 > floor 2)

    def test_distant_peak_does_not_erase_recognisable_motion(self) -> None:
        # Review of 3a959d5: both reproduced cases gave 0 for the moderate segment.
        motion = np.zeros(600)
        motion[20:53] = 10.0
        alone = _activity(motion)[36]
        motion[300:312] = 110.0
        activity = _activity(motion)
        self.assertAlmostEqual(activity[36], alone)  # the useful 95th percentile is not raised
        self.assertGreater(activity[36], 0.3)
        motion = np.zeros(600)
        motion[20:25] = 10.0
        motion[300] = 255.0
        activity = _activity(motion)
        self.assertGreater(activity[22], 0.0)
        self.assertGreater(activity[300], activity[22])

    def test_moderate_motion_survives_any_distant_peak(self) -> None:
        for fps in self.FPS:
            for count_seconds in (10, 20, 60):
                for seg_frames in (3, 5, 33):
                    for amplitude in (50.0, 110.0, 255.0, 1_000.0, 1e6):
                        for peak_frames in (1, 12):
                            with self.subTest(fps=fps, n=count_seconds, seg=seg_frames,
                                              amp=amplitude, peak=peak_frames):
                                count = int(count_seconds * fps)
                                motion = np.zeros(count)
                                motion[20 : 20 + seg_frames] = 10.0
                                middle = count // 2
                                motion[middle : middle + peak_frames] = amplitude
                                inside = 20 + seg_frames // 2
                                self.assertGreater(_activity(motion, fps=fps)[inside], 0.0)
                                # Per-frame strength (no smoothing): the peak is not weaker.
                                raw = _activity(motion, fps=fps, smoothing_seconds=0)
                                self.assertGreater(raw[inside], 0.0)
                                self.assertGreaterEqual(raw[middle], raw[inside])

    def test_stronger_rare_peaks_stay_ordered(self) -> None:
        for fps in self.FPS:
            with self.subTest(fps=fps):
                count = int(20 * fps)
                positions = [int(k * fps) for k in (3, 7, 11, 15)]
                motion = np.zeros(count)
                motion[positions] = [8.0, 30.0, 90.0, 400.0]
                activity = _activity(motion, fps=fps)[positions]
                self.assertTrue(np.all(activity > 0))
                self.assertTrue(np.all(np.diff(activity) >= 0), activity)
                self.assertGreater(activity[2], activity[0])

    def test_recognition_does_not_depend_on_other_frames(self) -> None:
        # The same weak frame is recognised or not regardless of what else happens.
        for weak, expected in ((2.5, False), (3.2, True)):
            for other in (0.0, 50.0, 5_000.0):
                with self.subTest(weak=weak, other=other):
                    motion = np.zeros(300)
                    motion[50] = weak
                    motion[250] = other
                    self.assertEqual(bool(_activity(motion, smoothing_seconds=0)[50] > 0), expected)

    def test_noise_is_thresholded_before_smoothing(self) -> None:
        # Sub-threshold noise next to a peak is not averaged into neighbours.
        motion = np.zeros(200)
        motion[::2] = 2.6  # (2.6 - 2) / 12 * 0.6 = 0.03 < 0.05
        activity = _activity(motion)
        self.assertTrue(np.all(activity == 0))
        motion[100] = 60.0
        activity = _activity(motion)
        self.assertTrue(np.all(activity[:97] == 0) and np.all(activity[104:] == 0))
        self.assertEqual(int(np.argmax(activity)), 100)

    def test_static_noise_is_not_amplified(self) -> None:
        rng = np.random.default_rng(3)
        for fps in self.FPS:
            with self.subTest(fps=fps):
                count = int(5 * fps)
                motion = np.abs(rng.normal(0, 0.7, count))  # below the 2.0 floor
                structure = np.abs(rng.normal(0, 0.3, count))  # below the 1.0 floor
                self.assertTrue(np.all(_activity(motion, structure, fps=fps) == 0))

    def test_impulses_at_the_edges(self) -> None:
        for position in (0, -1):
            with self.subTest(position=position):
                motion = np.zeros(300)
                motion[position] = 50.0
                activity = _activity(motion)
                self.assertEqual(int(np.argmax(activity)), position % 300)
                self.assertEqual(int(np.sum(activity == activity.max())), 1)

    def test_very_short_clips(self) -> None:
        self.assertEqual(_activity(np.zeros(0)).size, 0)
        self.assertTrue(np.all(_activity(np.array([0.0])) == 0))
        for count in (2, 3, 5):
            with self.subTest(count=count):
                motion = np.zeros(count)
                motion[-1] = 50.0
                activity = _activity(motion)
                self.assertEqual(int(np.argmax(activity)), count - 1)
                self.assertTrue(np.all((activity >= 0) & (activity <= 1)))
        scorer = ActivityScorer(30.0)
        self.assertEqual(len(scorer.finish()), 0)
        scorer.update(np.zeros((8, 8, 3), dtype=np.uint8))
        single = scorer.finish()
        self.assertEqual((len(single), single.activity[0]), (1, 0.0))


class ConfigTests(unittest.TestCase):
    def test_validation(self) -> None:
        for bad in (
            {"motion_weight": 0, "structure_weight": 0},
            {"motion_weight": -1},
            {"blur_kernel": 4},
            {"fast_tau_seconds": 1.0, "slow_tau_seconds": 0.5},
            {"smoothing_seconds": float("nan")},
            {"noise_threshold": 1.0},
            {"raw_weight": 1.5},
            {"raw_weight": -0.1},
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
        # Both saturate the normalised motion for a few frames, so the activity
        # maximum lies on a short plateau: within 0.1 s after a flash and within
        # 0.15 s plus half the smoothing window after a cut.
        for fps in self.FPS:
            with self.subTest(fps=fps):
                event = int(3 * fps)
                for make, max_lag, max_peak in (
                    (_flash_at(event), 0, 3.1), (_cut_at(3.0), int(0.15 * fps), 3.25),
                ):
                    timeline = _score(make, fps)
                    self.assertLess(timeline.motion[event - 1], 1e-3)
                    self.assertGreater(timeline.motion[event], 10.0)
                    self.assertTrue(event <= int(np.argmax(timeline.motion)) <= event + max_lag)
                    peak = timeline.timestamps[int(np.argmax(timeline.activity))]
                    self.assertTrue(3.0 - 1e-9 <= peak <= max_peak, (fps, peak))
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
