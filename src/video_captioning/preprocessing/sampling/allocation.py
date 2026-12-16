"""Frame budget allocation on lightweight per-frame metadata.

An allocator decides *which* frame indices to keep; it never sees images and
does not decode, so it can be tested without FFmpeg or OpenCV. A sampler
first scores the video in a streaming pass, hands the allocator compact
candidates (indices, timestamps, scores), and afterwards fetches only the
images of the returned indices.

Contract (checked by :func:`check_allocation`): an allocator returns frame
indices in strictly increasing (chronological) order, without duplicates,
taken from its candidates, and at most ``budget.max_frames`` of them.

``GaussianAllocator`` is the selection of the ``adaptive`` method: background
context frames plus change frames sampled with weights around the strongest
change peaks.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

PEAK_COUNT = 3
PEAK_MIN_SEPARATION_SEC = 1.5


@dataclass(frozen=True, slots=True)
class FrameMark:
    """What allocation needs to know about a frame, without its image."""

    index: int
    timestamp: float
    score: float


@dataclass(frozen=True, slots=True)
class AllocationBudget:
    """Upper bound on selected frames (``None``: no bound) and the number of
    context frames requested within it."""

    max_frames: int | None
    context_frames: int = 0

    def __post_init__(self) -> None:
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be at least 1 or None")
        if self.context_frames < 0:
            raise ValueError("context_frames must not be negative")


@dataclass(frozen=True, slots=True)
class SamplingRandom:
    """The random sources of one sampling run, created once from the seed.

    Scanning and allocation draw from the same instances, in that order, so a
    fixed seed reproduces the whole selection.
    """

    py: random.Random
    np: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int | None) -> SamplingRandom:
        return cls(py=random.Random(seed), np=np.random.default_rng(seed))


CandidatesT_contra = TypeVar("CandidatesT_contra", contravariant=True)


class FrameAllocator(Protocol[CandidatesT_contra]):
    """Chooses frame indices from candidates of the type its scorer produces."""

    def allocate(
        self, candidates: CandidatesT_contra, budget: AllocationBudget, randomness: SamplingRandom
    ) -> list[int]: ...


class AllocationError(ValueError):
    """An allocator broke the allocation contract."""


def _is_index(value: object) -> bool:
    """A Python ``int`` or a NumPy integer scalar (dtype kind ``i``/``u``).

    ``bool``, floats (even ``1.0``) and ``np.timedelta64`` (a NumPy integer
    subclass of kind ``m``) are not indices.
    """
    if isinstance(value, np.generic):
        return value.dtype.kind in "iu"
    return isinstance(value, int) and not isinstance(value, bool)


def check_allocation(
    indices: Sequence[int], budget: AllocationBudget, available: Collection[int]
) -> list[int]:
    """Return ``indices`` as a list of ``int`` if they satisfy the contract, else raise.

    Every index must be an integer (not ``bool`` or ``float``, which would
    otherwise compare equal to an integer candidate).
    """
    values = list(indices)
    if not all(_is_index(value) for value in values):
        raise AllocationError("allocated indices must be integers")
    result = [int(value) for value in values]
    if any(b <= a for a, b in zip(result, result[1:])):
        raise AllocationError("allocated indices must be strictly increasing")
    if budget.max_frames is not None and len(result) > budget.max_frames:
        raise AllocationError(
            f"allocated {len(result)} frames, more than max_frames={budget.max_frames}"
        )
    if any(index not in available for index in result):
        raise AllocationError("allocated an index that is not a candidate")
    return result


@dataclass(frozen=True)
class GaussianCandidates:
    """Candidates found by the change-detector scan.

    ``important`` are change frames with their padding, ``background`` the
    randomly drawn unremarkable frames, both in decode order; ``duration_sec``
    scales the Gaussian weights.
    """

    important: Sequence[FrameMark]
    background: Sequence[FrameMark]
    duration_sec: float

    def __post_init__(self) -> None:
        """Each list names a frame at most once, with an integer index; a frame in
        both lists (a background draw later pulled into a change's padding) must
        carry the same mark in both, so it is one frame, not two."""
        important: dict[int, FrameMark] = {}
        for group, target in ((self.important, important), (self.background, {})):
            for mark in group:
                if not _is_index(mark.index):
                    raise ValueError("candidate indices must be integers")
                if mark.index in target:
                    raise ValueError(f"frame {mark.index} is listed twice in one candidate group")
                target[mark.index] = mark
        for mark in self.background:
            other = important.get(mark.index)
            if other is not None and other != mark:
                raise ValueError(f"frame {mark.index} has different marks in the two groups")


class GaussianAllocator:
    """Up to ``context_frames`` random background frames; the rest of the budget
    goes to change frames, sampled (when there are too many) with weights that
    favour the time around the ``PEAK_COUNT`` strongest, separated change peaks.

    With ``max_frames=None`` every change frame is kept. A background frame that
    is also a change frame counts as a change frame only.
    """

    def allocate(
        self, candidates: GaussianCandidates, budget: AllocationBudget, randomness: SamplingRandom
    ) -> list[int]:
        important = list(candidates.important)
        important_indices = {mark.index for mark in important}
        background = [mark for mark in candidates.background if mark.index not in important_indices]

        context_count = min(budget.context_frames, len(background))
        if budget.max_frames is not None:
            context_count = min(context_count, budget.max_frames)
        context = randomness.py.sample(background, context_count) if context_count > 0 else []

        remaining = len(important) if budget.max_frames is None else budget.max_frames - context_count
        chosen = _select_important(important, remaining, candidates.duration_sec, randomness.np)
        return sorted(mark.index for mark in (*context, *chosen))


def _select_important(
    important: list[FrameMark], budget: int, duration: float, np_rng: np.random.Generator
) -> list[FrameMark]:
    if len(important) <= budget:
        return list(important)

    peaks: list[FrameMark] = []
    for mark in sorted(important, key=lambda m: m.score, reverse=True):
        if all(abs(mark.timestamp - peak.timestamp) > PEAK_MIN_SEPARATION_SEC for peak in peaks):
            peaks.append(mark)
        if len(peaks) >= PEAK_COUNT:
            break

    sigma = duration / 4.0 if duration > 0 else 1.0
    timestamps = np.array([mark.timestamp for mark in important], dtype=np.float64)
    weights = np.zeros(len(important), dtype=np.float64)
    for peak in peaks:
        weights += np.exp(-0.5 * ((timestamps - peak.timestamp) / sigma) ** 2)

    total = weights.sum()
    weights = weights / total if total > 0 else np.full(len(important), 1.0 / len(important))
    weights = 0.5 * weights + 0.5 / len(important)
    weights /= weights.sum()

    indices = np_rng.choice(len(important), size=budget, replace=False, p=weights)
    return [important[i] for i in indices]
