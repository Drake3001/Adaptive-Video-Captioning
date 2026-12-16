"""Proportional temporal allocation on synthetic activity signals (no decoding)."""

import time
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from video_captioning.preprocessing.sampling import proportional as proportional_module
from video_captioning.preprocessing.sampling.allocation import (
    AllocationBudget,
    SamplingRandom,
    check_allocation,
)
from video_captioning.preprocessing.sampling.proportional import (
    ProportionalAllocationConfig,
    ProportionalAllocator,
    apportion,
    window_profile,
)

RANDOM = SamplingRandom.from_seed(0)


@dataclass(frozen=True)
class Signal:
    timestamps: np.ndarray
    activity: np.ndarray


def _signal(activity, fps: float = 30.0) -> Signal:
    activity = np.asarray(activity, dtype=np.float64)
    return Signal(np.arange(activity.size) / fps, activity)


def _allocate(signal: Signal, max_frames: int, context: int = 0, **config) -> list[int]:
    allocator = ProportionalAllocator(ProportionalAllocationConfig(**config))
    result = allocator.allocate(signal, AllocationBudget(max_frames, context), RANDOM)
    check_allocation(result, AllocationBudget(max_frames, context), range(len(signal.timestamps)))
    return result


def _min_gap(signal: Signal, indices: list[int]) -> float:
    times = signal.timestamps[indices]
    return float(np.diff(times).min()) if len(times) > 1 else float("inf")


def _bursts(fps: float, seconds: float, bursts: dict[tuple[float, float], float]) -> Signal:
    count = int(round(seconds * fps))
    times = np.arange(count) / fps
    activity = np.zeros(count)
    for (start, stop), value in bursts.items():
        activity[(times >= start) & (times < stop)] = value
    return Signal(times, activity)


class ApportionTests(unittest.TestCase):
    def test_largest_remainder(self) -> None:
        # Ideal 10 * [0.5, 0.3, 0.2] = [5, 3, 2]; 7 * ... = [3.5, 2.1, 1.4] -> [4, 2, 1].
        caps = np.array([100, 100, 100])
        self.assertEqual(apportion(10, np.array([5.0, 3.0, 2.0]), caps).tolist(), [5, 3, 2])
        self.assertEqual(apportion(7, np.array([5.0, 3.0, 2.0]), caps).tolist(), [4, 2, 1])

    def test_ties_go_to_the_larger_weight_then_spread_over_time(self) -> None:
        caps = np.array([10, 10, 10])
        self.assertEqual(apportion(1, np.array([1.0, 1.0, 1.0]), caps).tolist(), [0, 1, 0])
        self.assertEqual(apportion(2, np.array([1.0, 1.0, 1.0]), caps).tolist(), [1, 0, 1])
        # Remainders 0.5 / 0.5 after base [1, 0]: weight 3 wins over weight 1.
        self.assertEqual(apportion(2, np.array([3.0, 1.0]), np.array([10, 10])).tolist(), [2, 0])
        self.assertEqual(apportion(3, np.array([1.0, 1.0]), np.array([10, 10])).tolist(), [1, 2])

    def test_partial_tie_group_is_spread_and_weights_still_rank(self) -> None:
        # 60 equal windows, 3 slots: centres of three equal parts, not the first three.
        shares = apportion(3, np.ones(60), np.full(60, 4))
        self.assertEqual(np.flatnonzero(shares).tolist(), [10, 30, 50])
        # Differences far above the tolerance still decide before the spreading.
        weights = np.ones(60)
        weights[[2, 3]] = 1.5
        # The last slot goes to the middle of the 58 still tied windows.
        self.assertEqual(np.flatnonzero(apportion(3, weights, np.full(60, 4))).tolist(), [2, 3, 31])
        # Differences within the tolerance count as a tie.
        jitter = 1 + 1e-12 * np.random.default_rng(0).standard_normal(60)
        self.assertEqual(np.flatnonzero(apportion(3, jitter, np.full(60, 4))).tolist(), [10, 30, 50])

    def test_capacity_is_respected_and_the_rest_redistributed(self) -> None:
        shares = apportion(10, np.array([8.0, 1.0, 1.0]), np.array([2, 10, 10]))
        self.assertEqual(shares.tolist(), [2, 4, 4])
        shares = apportion(10, np.array([8.0, 1.0, 1.0]), np.array([2, 3, 10]))
        self.assertEqual(shares.tolist(), [2, 3, 5])

    def test_total_is_bounded_by_capacity_and_zero_weights_get_nothing(self) -> None:
        shares = apportion(50, np.array([1.0, 0.0, 2.0]), np.array([3, 9, 4]))
        self.assertEqual(shares.tolist(), [3, 0, 4])
        self.assertEqual(apportion(0, np.array([1.0]), np.array([5])).tolist(), [0])
        self.assertEqual(apportion(5, np.zeros(0), np.zeros(0, dtype=np.int64)).tolist(), [])


class WindowProfileTests(unittest.TestCase):
    def test_strength_is_seventy_percent_mean_thirty_percent_max(self) -> None:
        activity = np.full(60, 0.5)
        activity[10] = 1.0
        profile = window_profile(_signal(activity))
        mean = (29 * 0.5 + 1.0) / 30
        self.assertAlmostEqual(profile.strength[0], 0.7 * mean + 0.3 * 1.0)
        self.assertAlmostEqual(profile.strength[1], 0.5)

    def test_windows_are_half_open(self) -> None:
        # Frame 30 at exactly 1.0 s starts window 1; frame 29 (0.967 s) ends window 0.
        profile = window_profile(_signal(np.ones(90)))
        self.assertEqual(profile.first_frame.tolist(), [0, 30, 60])
        self.assertEqual(profile.stop_frame.tolist(), [30, 60, 90])
        profile = window_profile(_signal(np.ones(60), fps=24.0), ProportionalAllocationConfig(window_seconds=0.5))
        self.assertEqual(profile.first_frame.tolist(), [0, 12, 24, 36, 48])

    def test_last_window_weight_is_scaled_by_its_length(self) -> None:
        profile = window_profile(_signal(np.full(75, 0.5)))
        self.assertEqual(profile.coverage.tolist(), [1.0, 1.0, 0.5])
        self.assertAlmostEqual(profile.weight[2], profile.weight[0] / 2)

    def test_alpha_and_mean_weight(self) -> None:
        activity = np.r_[np.full(30, 0.2), np.full(30, 0.8)]
        profile = window_profile(_signal(activity), ProportionalAllocationConfig(alpha=2.0))
        self.assertAlmostEqual(profile.weight[1] / profile.weight[0], 16.0)
        spiky = np.zeros(30)
        spiky[5] = 1.0
        profile = window_profile(_signal(spiky), ProportionalAllocationConfig(mean_weight=0.0))
        self.assertAlmostEqual(profile.strength[0], 1.0)

    def test_empty_stretches_of_time_allocate_nothing(self) -> None:
        times = np.r_[np.arange(30) / 30, 1e7 + np.arange(30) / 30]
        signal = Signal(times, np.ones(60))
        self.assertEqual(len(window_profile(signal).weight), 2)
        start = time.perf_counter()
        result = _allocate(signal, 8, 2)
        self.assertLess(time.perf_counter() - start, 1.0)
        self.assertEqual(len(result), 8)


class ProportionalAllocationTests(unittest.TestCase):
    def test_frames_follow_window_strength(self) -> None:
        signal = _bursts(30.0, 10.0, {(2.0, 3.0): 0.9, (6.0, 7.0): 0.3})
        result = _allocate(signal, 8, 0, min_interval_seconds=0.0)
        times = signal.timestamps[result]
        self.assertEqual(sum(2.0 <= t < 3.0 for t in times), 6)
        self.assertEqual(sum(6.0 <= t < 7.0 for t in times), 2)

    def test_alpha_sharpens_the_split(self) -> None:
        signal = _bursts(30.0, 10.0, {(2.0, 3.0): 0.9, (6.0, 7.0): 0.3})
        result = _allocate(signal, 10, 0, min_interval_seconds=0.0, alpha=2.0)
        times = signal.timestamps[result]
        self.assertEqual(sum(2.0 <= t < 3.0 for t in times), 9)
        self.assertEqual(sum(6.0 <= t < 7.0 for t in times), 1)

    def test_strongest_frames_are_taken_with_ties_to_the_earlier_frame(self) -> None:
        activity = np.zeros(300)
        activity[[40, 41, 200]] = [0.5, 0.9, 0.9]
        result = _allocate(_signal(activity), 1, 0)
        self.assertEqual(result, [41])  # window 1 (S ~ 0.3) beats window 6 (S ~ 0.29)
        flat = np.zeros(300)
        flat[60:90] = 0.5
        self.assertEqual(_allocate(_signal(flat), 1, 0), [60])

    def test_single_peak(self) -> None:
        activity = np.zeros(300)
        activity[137] = 0.8
        self.assertEqual(_allocate(_signal(activity), 1, 0), [137])
        result = _allocate(_signal(activity), 8, 0)
        self.assertIn(137, result)
        self.assertEqual(len(result), 8)  # unused active slots fill the largest gaps
        self.assertGreaterEqual(_min_gap(_signal(activity), result), 0.25 - 1e-9)

    def test_spacing_holds_across_window_borders(self) -> None:
        activity = np.zeros(120)
        activity[29] = 1.0  # 0.967 s, window 0
        activity[30] = 1.0  # 1.000 s, window 1
        result = _allocate(_signal(activity), 2, 0)
        self.assertIn(29, result)
        self.assertNotIn(30, result)
        self.assertGreaterEqual(_min_gap(_signal(activity), result), 0.25 - 1e-9)

    def test_capacity_shortfall_is_redistributed_to_other_active_windows(self) -> None:
        # Window 1 is strongest but has one active frame; window 5 takes the rest.
        activity = np.zeros(300)
        activity[45] = 1.0
        activity[150:180] = 0.2
        result = _allocate(_signal(activity), 4, 0)
        times = _signal(activity).timestamps[result]
        self.assertIn(45, result)
        self.assertEqual(sum(5.0 <= t < 6.0 for t in times), 3)

    def test_context_goes_to_the_middle_of_the_largest_gaps(self) -> None:
        signal = _bursts(30.0, 20.0, {(1.0, 1.5): 1.0})
        result = _allocate(signal, 3, 2)
        times = signal.timestamps[result]
        self.assertEqual(sum(1.0 <= t < 1.5 for t in times), 1)
        # The 18.5 s gap after the burst is split first, then its larger half.
        self.assertTrue(any(abs(t - 10.6) < 0.2 for t in times), times)
        self.assertTrue(any(abs(t - 15.3) < 0.2 for t in times), times)

    def test_context_respects_spacing_to_active_frames(self) -> None:
        signal = _bursts(30.0, 2.0, {(0.9, 1.1): 1.0})
        result = _allocate(signal, 12, 8)
        self.assertGreaterEqual(_min_gap(signal, result), 0.25 - 1e-9)
        self.assertLessEqual(len(result), 9)  # 2 s at 0.25 s spacing: at most 9 frames

    def test_zero_context_and_context_covering_the_budget(self) -> None:
        signal = _bursts(30.0, 30.0, {(4.0, 8.0): 0.7, (20.0, 21.0): 1.0})
        no_context = _allocate(signal, 6, 0)
        times = signal.timestamps[no_context]
        self.assertTrue(all((4.0 <= t < 8.0) or (20.0 <= t < 21.0) for t in times))
        only_context = _allocate(signal, 4, 10)  # C >= B: spread like static input
        expected = (np.arange(4) + 0.5) * (signal.timestamps[-1] / 4)
        self.assertTrue(np.allclose(signal.timestamps[only_context], expected, atol=1 / 30))

    def test_budget_of_one(self) -> None:
        signal = _bursts(30.0, 10.0, {(3.0, 4.0): 0.4, (7.0, 7.1): 1.0})
        self.assertEqual(len(_allocate(signal, 1, 0)), 1)
        self.assertEqual(len(_allocate(signal, 1, 1)), 1)
        self.assertEqual(len(_allocate(signal, 1, 5)), 1)

    def test_zero_signal_is_covered_uniformly(self) -> None:
        signal = _signal(np.zeros(600))
        result = _allocate(signal, 8, 2)
        times = signal.timestamps[result]
        self.assertEqual(len(result), 8)
        expected = (np.arange(8) + 0.5) * (signal.timestamps[-1] / 8)
        self.assertTrue(np.allclose(times, expected, atol=1 / 30))

    def test_zero_signal_does_not_break_spacing(self) -> None:
        signal = _signal(np.zeros(30))  # 0.967 s
        result = _allocate(signal, 20, 0)
        self.assertLessEqual(len(result), 4)
        self.assertGreaterEqual(_min_gap(signal, result), 0.25 - 1e-9)

    def test_short_clips(self) -> None:
        self.assertEqual(_allocate(Signal(np.zeros(0), np.zeros(0)), 4, 1), [])
        self.assertEqual(_allocate(_signal([0.0]), 4, 1), [0])
        self.assertEqual(_allocate(_signal([0.7]), 4, 1), [0])
        for count in (2, 3, 5, 8):
            with self.subTest(count=count):
                activity = np.linspace(0.1, 1.0, count)
                result = _allocate(_signal(activity), 4, 1)
                self.assertGreaterEqual(len(result), 1)
                self.assertGreaterEqual(_min_gap(_signal(activity), result), 0.25 - 1e-9)
        self.assertEqual(_allocate(_signal(np.linspace(0.1, 1, 5)), 4, 0, min_interval_seconds=0), [1, 2, 3, 4])

    def test_same_moments_at_24_30_and_60_fps(self) -> None:
        bursts = {(1.0, 2.0): 0.3, (4.0, 4.5): 1.0, (8.0, 9.0): 0.6}
        results = {}
        for fps in (24.0, 30.0, 60.0):
            signal = _bursts(fps, 12.0, bursts)
            indices = _allocate(signal, 10, 2)
            results[fps] = signal.timestamps[indices]
            self.assertGreaterEqual(_min_gap(signal, indices), 0.25 - 1e-9)
        counts = {
            fps: [int(np.sum((t >= a) & (t < b))) for a, b in bursts] for fps, t in results.items()
        }
        self.assertEqual(counts[24.0], counts[30.0])
        self.assertEqual(counts[30.0], counts[60.0])
        # The strongest burst lasts 0.5 s: at 0.25 s spacing it holds 2 frames,
        # the rest of its share goes to the other active windows.
        self.assertEqual(counts[30.0], [2, 2, 4])

    def test_large_spacing_terminates_with_few_frames(self) -> None:
        signal = _signal(np.ones(90))
        self.assertEqual(len(_allocate(signal, 50, 5, min_interval_seconds=10.0)), 1)

    def test_long_video_is_fast(self) -> None:
        rng = np.random.default_rng(0)
        activity = np.clip(rng.normal(0.1, 0.2, 18_000), 0, 1)
        start = time.perf_counter()
        result = _allocate(_signal(activity), 240, 8)
        self.assertLess(time.perf_counter() - start, 3.0)
        self.assertEqual(len(result), 240)


def _max_spaced(times: np.ndarray, spacing: float) -> int:
    """Reference: the largest subset with pairwise gaps >= spacing (brute force)."""
    from itertools import combinations

    for size in range(len(times), 0, -1):
        for subset in combinations(range(len(times)), size):
            if all(times[b] - times[a] >= spacing - 1e-9 for a, b in zip(subset, subset[1:])):
                return size
    return 0


class ReviewRegressionTests(unittest.TestCase):
    """Cases reproduced in the review of the first proportional allocator."""

    def test_constant_activity_is_spread_over_the_whole_video(self) -> None:
        times = np.arange(1800) / 30
        for name, activity in (
            ("constant", np.full(1800, 0.5)),
            ("near-constant", 0.5 + 1e-12 * np.random.default_rng(0).standard_normal(1800)),
        ):
            with self.subTest(signal=name):
                result = _allocate(Signal(times, activity), 3, 0)
                self.assertTrue(np.allclose(times[result], [10, 30, 50], atol=1.0), times[result])
        result = _allocate(Signal(times, np.full(1800, 0.5)), 6, 0)
        self.assertTrue(np.allclose(times[result], [5, 15, 25, 35, 45, 55], atol=1.0))

    def test_constant_motion_through_the_scorer_is_spread(self) -> None:
        from video_captioning.preprocessing.sampling.activity import (
            ActivityScoringConfig,
            activity_timeline,
        )

        motion = np.full(1800, 30.0)
        motion[0] = 0.0  # the scorer's first frame has no motion
        for threshold in (0.05, 0.0):
            with self.subTest(noise_threshold=threshold):
                timeline = activity_timeline(
                    motion, np.zeros(1800), 30.0, ActivityScoringConfig(noise_threshold=threshold)
                )
                result = _allocate(timeline, 3, 0)
                self.assertTrue(np.allclose(timeline.timestamps[result], [10, 30, 50], atol=1.0))

    def test_zero_signal_reaches_the_feasible_count(self) -> None:
        signal = _signal(np.zeros(30))  # 0 .. 0.967 s
        result = _allocate(signal, 4, 0)
        self.assertEqual(len(result), 4)
        self.assertGreaterEqual(_min_gap(signal, result), 0.25 - 1e-9)

    def test_context_only_uses_both_ends_when_needed(self) -> None:
        for activity in (np.ones(3), np.zeros(3)):
            with self.subTest(activity=activity.tolist()):
                signal = Signal(np.array([0.0, 0.5, 1.0]), activity)
                self.assertEqual(_allocate(signal, 2, 2, min_interval_seconds=0.75), [0, 2])

    def test_uniform_count_matches_the_brute_force_reference(self) -> None:
        rng = np.random.default_rng(7)
        for case in range(300):
            count = int(rng.integers(1, 11))
            times = np.sort(np.round(rng.uniform(0, 3, count), 2))
            spacing = float(rng.choice([0.0, 0.1, 0.25, 0.5, 1.0]))
            budget = int(rng.integers(1, 12))
            with self.subTest(case=case, times=times.tolist(), spacing=spacing, budget=budget):
                signal = Signal(times, np.zeros(count))
                result = _allocate(signal, budget, 0, min_interval_seconds=spacing)
                self.assertEqual(len(result), min(budget, _max_spaced(times, spacing)))
                self.assertGreaterEqual(_min_gap(signal, result), spacing - 1e-9)

    def test_large_budget_is_bounded_by_spacing_and_fast(self) -> None:
        signal = _signal(np.zeros(18_000))  # 600 s
        start = time.perf_counter()
        result = _allocate(signal, 100_000, 0)
        self.assertLess(time.perf_counter() - start, 2.0)
        # 0.25 s at 30 FPS needs 7.5 frames, so every 8th frame: 18000 / 8.
        self.assertEqual(len(result), 2250)
        self.assertGreaterEqual(_min_gap(signal, result), 0.25 - 1e-9)
        self.assertEqual(len(_allocate(signal, 100_000, 0, min_interval_seconds=0)), 18_000)

    def test_huge_alpha_keeps_weights(self) -> None:
        activity = np.zeros(300)
        activity[:150] = np.linspace(0.05, 0.07, 150)
        profile = window_profile(_signal(activity), ProportionalAllocationConfig(alpha=300))
        self.assertAlmostEqual(float(profile.weight.max()), 1.0)
        result = _allocate(_signal(activity), 4, 0, alpha=300)
        self.assertTrue(all(4.0 <= t < 5.0 for t in _signal(activity).timestamps[result]))

    def test_border_conflict_is_lost_by_the_weaker_window(self) -> None:
        activity = np.zeros(60)
        activity[[18, 29, 30]] = [0.4, 0.6, 1.0]
        self.assertEqual(_allocate(_signal(activity), 2, 0), [18, 30])


class TieAndSpacingRegressionTests(unittest.TestCase):
    """Cases reproduced in the review of 975d96a."""

    def test_tiny_difference_does_not_break_a_tie(self) -> None:
        times = np.arange(128 * 30) / 30  # 128 s at 30 FPS
        constant = np.full(times.size, 0.5)
        perturbed = constant.copy()
        perturbed[:90] += 1e-12  # first three windows, far below the tolerance
        for name, activity in (("constant", constant), ("perturbed", perturbed)):
            with self.subTest(signal=name):
                self.assertEqual(_allocate(Signal(times, activity), 3, 0), [630, 1920, 3180])

    def test_apportion_groups_ties_relative_to_the_leader(self) -> None:
        capacity = np.full(128, 30)
        expected = apportion(3, np.ones(128), capacity)
        rng = np.random.default_rng(3)
        for case in range(50):
            weights = 1.0 + rng.uniform(-1e-9, 1e-9, 128)  # all within the tolerance
            with self.subTest(case=case):
                np.testing.assert_array_equal(apportion(3, weights, capacity), expected)
        # A real difference above the tolerance still decides.
        weights = np.ones(128)
        weights[100] = 1.0 + 1e-3
        self.assertEqual(apportion(1, weights, capacity).argmax(), 100)

    def test_uniform_always_advances_and_checks_real_differences(self) -> None:
        uniform = proportional_module._uniform
        self.assertEqual(uniform(np.array([0.0, 1.0]), 3, 5e-10), [0, 1])
        self.assertEqual(uniform(np.array([1e8, 1e8 + 0.25]), 2, 0.250000005), [0])
        self.assertEqual(uniform(np.array([1e8, 1e8 + 0.25]), 2, 0.25), [0, 1])
        self.assertEqual(uniform(np.array([2.0, 2.0, 2.0]), 5, 0.0), [0, 1, 2])

    def test_subnormal_spacing_does_not_overflow_active_window_capacity(self) -> None:
        signal = _signal([1.0, 1.0, 1.0])
        self.assertEqual(_allocate(signal, 3, min_interval_seconds=1e-310), [0, 1, 2])

    def test_uniform_matches_brute_force_with_large_offsets_and_tiny_spacing(self) -> None:
        rng = np.random.default_rng(11)
        for case in range(300):
            count = int(rng.integers(1, 10))
            offset = float(rng.choice([0.0, 1e8]))
            times = offset + np.sort(np.round(rng.uniform(0, 2, count), 2))
            spacing = float(rng.choice([0.0, 5e-10, 0.25, 0.250000005, 0.5]))
            budget = int(rng.integers(1, 12))
            with self.subTest(case=case, offset=offset, spacing=spacing, budget=budget):
                signal = Signal(times, np.zeros(count))
                result = _allocate(signal, budget, 0, min_interval_seconds=spacing)
                self.assertEqual(len(result), min(budget, _max_spaced(times, spacing)))
                gaps = np.diff(times[result])
                self.assertTrue(np.all(gaps >= spacing - 1e-9), gaps)


class PropertyTests(unittest.TestCase):
    def test_contract_spacing_determinism_and_fill(self) -> None:
        rng = np.random.default_rng(42)
        for case in range(150):
            fps = float(rng.choice([24.0, 25.0, 30.0, 60.0]))
            seconds = float(rng.uniform(0.2, 40.0))
            count = max(1, int(seconds * fps))
            kind = case % 4
            if kind == 0:
                activity = np.zeros(count)
            elif kind == 1:
                activity = np.clip(rng.normal(0.2, 0.3, count), 0, 1)
            elif kind == 2:
                activity = np.zeros(count)
                activity[rng.integers(0, count, size=rng.integers(1, 5))] = rng.uniform(0.1, 1, 1)
            else:
                activity = np.round(rng.uniform(0, 1, count), 1)  # many ties
            signal = _signal(activity, fps)
            max_frames = int(rng.integers(1, 64))
            context = int(rng.integers(0, 12))
            config = {
                "window_seconds": float(rng.choice([0.5, 1.0, 2.0])),
                "alpha": float(rng.choice([0.5, 1.0, 2.0])),
                "mean_weight": float(rng.choice([0.0, 0.7, 1.0])),
                "min_interval_seconds": float(rng.choice([0.0, 0.1, 0.25, 1.0])),
            }
            with self.subTest(case=case, fps=fps, n=count, B=max_frames, C=context, **config):
                result = _allocate(signal, max_frames, context, **config)
                self.assertEqual(result, _allocate(signal, max_frames, context, **config))
                self.assertGreaterEqual(_min_gap(signal, result), config["min_interval_seconds"] - 1e-9)
                self.assertTrue(result)
                duration = signal.timestamps[-1]
                if max_frames * 2 * config["min_interval_seconds"] <= duration and max_frames <= count // 2:
                    self.assertEqual(len(result), max_frames)

    def test_randomness_is_not_used(self) -> None:
        signal = _signal(np.random.default_rng(1).uniform(0, 1, 900))
        allocator = ProportionalAllocator()
        budget = AllocationBudget(20, 3)
        results = {
            tuple(allocator.allocate(signal, budget, SamplingRandom.from_seed(seed))) for seed in (0, 1, None)
        }
        self.assertEqual(len(results), 1)

    def test_works_with_an_activity_timeline(self) -> None:
        from video_captioning.preprocessing.sampling.activity import ActivityScoringConfig, activity_timeline

        motion = np.zeros(300)
        motion[100:110] = 40.0
        timeline = activity_timeline(motion, np.zeros(300), 30.0, ActivityScoringConfig())
        result = _allocate(timeline, 4, 1)
        self.assertTrue(any(95 <= index <= 115 for index in result))


class ValidationTests(unittest.TestCase):
    def test_config(self) -> None:
        for bad in (
            {"window_seconds": 0},
            {"window_seconds": float("inf")},
            {"alpha": 0},
            {"alpha": float("nan")},
            {"mean_weight": 1.5},
            {"mean_weight": -0.1},
            {"min_interval_seconds": -1},
            {"extra": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                ProportionalAllocationConfig(**bad)

    def test_inputs(self) -> None:
        allocator = ProportionalAllocator()
        budget = AllocationBudget(4, 0)
        for signal in (
            Signal(np.zeros(3), np.zeros(4)),
            Signal(np.array([0.0, 1.0, 0.5]), np.zeros(3)),
            Signal(np.arange(3.0), np.array([0.0, -0.1, 0.0])),
            Signal(np.arange(3.0), np.array([0.0, np.nan, 0.0])),
            Signal(np.array([0.0, np.inf, 1.0]), np.zeros(3)),
        ):
            with self.subTest(signal=signal), self.assertRaises(ValueError):
                allocator.allocate(signal, budget, RANDOM)
        with self.assertRaisesRegex(ValueError, "finite max_frames"):
            allocator.allocate(_signal(np.ones(10)), AllocationBudget(None, 0), RANDOM)

    def test_module_has_no_image_or_decoding_dependencies(self) -> None:
        source = Path(proportional_module.__file__).read_text()
        for name in ("cv2", "subprocess", "ffmpeg", "readers", "activity import"):
            self.assertNotIn(f"import {name}", source)
            self.assertNotIn(f"{name} import", source)


if __name__ == "__main__":
    unittest.main()
