"""Allocation contract and the Gaussian allocator, without decoding any video."""

import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import gaussian_scenarios
import numpy as np
from test_preprocessing_adaptive_memory import TrackingReader

from video_captioning.preprocessing.sampling import allocation as allocation_module
from video_captioning.preprocessing.sampling.allocation import (
    AllocationBudget,
    AllocationError,
    FrameMark,
    GaussianAllocator,
    GaussianCandidates,
    SamplingRandom,
    check_allocation,
)

GOLDEN = Path(__file__).parent / "data" / "gaussian_selection_13a50c6.json"


class GaussianRegressionTests(unittest.TestCase):
    """Selections and decoding passes equal those recorded from ``git archive 13a50c6``."""

    def test_selections_and_passes_match_13a50c6(self) -> None:
        recorded = json.loads(GOLDEN.read_text())["selections"]
        scenarios = list(gaussian_scenarios.scenarios())
        self.assertEqual(sorted(key for key, *_ in scenarios), sorted(recorded))
        for key, count, flags, scores, max_frames, context, seed in scenarios:
            with self.subTest(key=key):
                passes, indices = gaussian_scenarios.run(count, flags, scores, max_frames, context, seed)
                self.assertEqual([passes, len(indices), gaussian_scenarios.digest(indices)], recorded[key])

    def test_recorded_scenarios_cover_both_paths_and_score_variety(self) -> None:
        recorded = json.loads(GOLDEN.read_text())["selections"]
        self.assertEqual({passes for passes, *_ in recorded.values()}, {1, 2})
        self.assertTrue(all(recorded[k][0] == 1 for k in recorded if k.startswith("one-pass/")))
        varied = [scores for key, _c, _f, scores, *_ in gaussian_scenarios.scenarios()
                  if key.startswith("varied/")]
        self.assertTrue(all(len(set(scores)) == len(scores) for scores in varied))
        peaks = next(s for key, _c, _f, s, *_ in gaussian_scenarios.scenarios() if key.startswith("peaks/"))
        strengths = [peaks[i] for i in range(0, 6000, 500)]
        self.assertEqual(len(set(strengths)), len(strengths))  # distinct peak ranking


def _marks(indices, fps: float = 30.0, scores=None) -> list[FrameMark]:
    return [
        FrameMark(index=i, timestamp=i / fps, score=(scores[n] if scores else float(i % 13)))
        for n, i in enumerate(indices)
    ]


class GaussianAllocatorTests(unittest.TestCase):
    def _allocate(self, important, background, max_frames, context, seed=0, duration=20.0):
        return GaussianAllocator().allocate(
            GaussianCandidates(important, background, duration),
            AllocationBudget(max_frames, context),
            SamplingRandom.from_seed(seed),
        )

    def test_without_a_limit_keeps_every_change_frame_plus_context(self) -> None:
        important = _marks(range(10, 40))
        background = _marks(range(100, 200, 10))
        result = self._allocate(important, background, None, 3)
        self.assertEqual(len(result), 33)
        self.assertTrue(set(range(10, 40)) <= set(result))
        self.assertEqual(result, sorted(set(result)))

    def test_budget_is_an_upper_bound_and_includes_context(self) -> None:
        important = _marks(range(0, 600))
        background = _marks(range(600, 700, 5))
        for max_frames, context in ((1, 0), (1, 5), (8, 3), (8, 8), (8, 20)):
            with self.subTest(max_frames=max_frames, context=context):
                result = self._allocate(important, background, max_frames, context)
                self.assertEqual(len(result), max_frames)
                in_background = sum(index >= 600 for index in result)
                self.assertEqual(in_background, min(context, max_frames))
                check_allocation(result, AllocationBudget(max_frames, context), set(range(700)))

    def test_background_that_became_important_is_not_selected_twice(self) -> None:
        important = _marks(range(0, 20))
        background = _marks([5, 6, 7, 50])
        result = self._allocate(important, background, None, 4)
        self.assertEqual(result, list(range(0, 20)) + [50])

    def test_same_seed_same_selection_different_seed_differs(self) -> None:
        important = _marks(range(0, 3000), scores=[random.Random(1).random() for _ in range(3000)])
        background = _marks(range(3000, 3500, 7))
        runs = [self._allocate(important, background, 32, 4, seed=s) for s in (5, 5, 6)]
        self.assertEqual(runs[0], runs[1])
        self.assertNotEqual(runs[0], runs[2])

    def test_weights_favour_the_strongest_peak(self) -> None:
        # One strong change at 10 s in a 100 s video: most picks are near it.
        indices = range(0, 3000)
        scores = [100.0 if i == 300 else 1.0 for i in indices]
        important = _marks(indices, scores=scores)
        with patch.object(allocation_module, "PEAK_COUNT", 1):
            result = self._allocate(important, [], 200, 0, duration=100.0, seed=3)
        # Uniform picks would put 35 % of the frames within 25 s of 10 s (0–35 s).
        near = sum(abs(i / 30 - 10.0) < 25.0 for i in result)
        self.assertGreater(near, len(result) * 0.45)


class AllocationContractTests(unittest.TestCase):
    def test_check_allocation_rejects_contract_violations(self) -> None:
        budget = AllocationBudget(3, 0)
        available = {1, 2, 3, 4}
        self.assertEqual(check_allocation((1, 3, 4), budget, available), [1, 3, 4])
        for bad, message in (
            ([3, 1], "strictly increasing"),
            ([1, 1], "strictly increasing"),
            ([1, 2, 3, 4], "more than max_frames"),
            ([1, 9], "not a candidate"),
            ([True, 2], "integers"),
            ([1.0, 2], "integers"),
            ([1, 2.5], "integers"),
            ([np.bool_(True)], "integers"),
            ([np.timedelta64(1)], "integers"),
            ([np.float32(1.0)], "integers"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(AllocationError, message):
                check_allocation(bad, budget, available)

    def test_numpy_integers_are_accepted_and_returned_as_int(self) -> None:
        self.assertEqual(check_allocation([np.uint16(1), np.int32(3)], AllocationBudget(3, 0), {1, 3}), [1, 3])
        result = check_allocation(np.array([1, 3], dtype=np.int64), AllocationBudget(3, 0), {1, 3})
        self.assertEqual(result, [1, 3])
        self.assertTrue(all(type(value) is int for value in result))

    def test_gaussian_candidates_must_be_unique_per_group_and_consistent(self) -> None:
        mark = FrameMark(index=5, timestamp=5 / 30, score=1.0)
        GaussianCandidates([mark], [mark], 1.0)  # same frame in both groups is allowed
        for important, background, message in (
            ([mark, mark], [], "listed twice"),
            ([], [mark, mark], "listed twice"),
            ([mark], [FrameMark(index=5, timestamp=5 / 30, score=2.0)], "different marks"),
            ([FrameMark(index=True, timestamp=0.0, score=0.0)], [], "integers"),
            ([FrameMark(index=1.0, timestamp=0.0, score=0.0)], [], "integers"),
            ([FrameMark(index=np.timedelta64(1), timestamp=0.0, score=0.0)], [], "integers"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                GaussianCandidates(important, background, 1.0)

    def test_budget_validation(self) -> None:
        AllocationBudget(None, 0)
        for bad in ((0, 0), (5, -1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                AllocationBudget(*bad)

    def test_sampler_enforces_the_contract_of_a_custom_allocator(self) -> None:
        from video_captioning.preprocessing.sampling.adaptive import AdaptiveSampler
        from test_preprocessing_adaptive_memory import ScriptedDetector, _config

        class Greedy:
            def allocate(self, candidates, budget, randomness):
                return [mark.index for mark in candidates.important]  # ignores the budget

        sampler = AdaptiveSampler(
            TrackingReader(100),
            detector_factory=lambda: ScriptedDetector(lambda i: True),
            allocator=Greedy(),
        )
        with self.assertRaisesRegex(AllocationError, "more than max_frames"):
            sampler.sample(Path("v.mp4"), _config(max_frames=4, context_frames=0))

    def test_allocator_module_does_not_import_decoding_libraries(self) -> None:
        source = Path(allocation_module.__file__).read_text()
        for name in ("cv2", "subprocess", "ffmpeg", "readers"):
            self.assertNotIn(f"import {name}", source)
            self.assertNotIn(f"{name} import", source)


if __name__ == "__main__":
    unittest.main()
