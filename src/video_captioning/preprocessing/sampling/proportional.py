"""Proportional temporal frame allocation on a per-frame activity signal.

The video is cut into fixed windows ``[k*W, (k+1)*W)`` (``window_seconds``).
Each window that contains frames gets a strength

    S = mean_weight * mean(activity) + (1 - mean_weight) * max(activity)

and a weight ``(S / max S)**alpha * coverage``, where ``coverage`` is the
share of the window the video actually covers (below 1 only for a shorter
last window). Dividing by the strongest window first keeps a large ``alpha``
from underflowing every weight; the proportions do not change.
For a budget of ``B = max_frames`` frames with ``C = min(context_frames, B)``
context frames:

1. ``B - C`` frames are apportioned to the windows by weight with the
   largest-remainder method, never above a window's capacity (its active
   frames, and how many fit at ``min_interval_seconds`` apart). What a window
   cannot take goes to the other windows that still can, by weight. Leftover
   slots go to larger remainders, then larger relative weights; windows still
   tied (within :data:`TIE_TOLERANCE` of the largest value of their group, as
   with constant activity) are taken evenly spread over time, so a constant video is covered from start to end
   instead of from its first windows.
2. In every window the strongest frames are taken (ties: earlier frame),
   keeping all selected frames at least ``min_interval_seconds`` apart, across
   window borders too. Stronger windows choose first, so when two frames on
   either side of a border are too close, the weaker window gives way. This
   is greedy, not an optimal packing. A window whose remaining frames are all
   too close to selected ones is exhausted and its share is apportioned again.
3. ``C`` context frames, plus any active slots that could not be used, are
   placed one by one near the middle of the currently largest gap of the
   timeline (the stretches before the first and after the last selected frame
   count as gaps), again at least ``min_interval_seconds`` from every other
   selected frame. This is greedy too: next to selected frames it can place
   fewer frames than an optimal arrangement would.

If no frame has any activity, or no active frame is selected (context only),
the frames are spread evenly over the timeline by :func:`_uniform`, which
reaches the largest count the discrete frame times allow at the given
spacing, up to ``B``. ``B`` is an upper bound: fewer frames are returned when
the spacing cannot be kept otherwise. The result is strictly increasing frame indices
without duplicates. Everything works on compact arrays of the frames and of
the windows that contain frames, never on images; empty stretches of time do
not allocate memory, and every loop places a frame or retires a window or gap,
so it always ends.

Known limits (greedy, by design): on a very irregular time axis (large gaps
or bursts of near-equal timestamps) window capacities are estimated from the
span of a window's frames, so a window may get a slot it cannot use; the slot
then goes to the gaps. With an extreme ``alpha`` (hundreds) weak windows
underflow to weight 0 and get no active frames, which is the intended limit
of a sharper split but leaves them only to context frames.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left, bisect_right, insort
from typing import NamedTuple, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from video_captioning.preprocessing.sampling.allocation import AllocationBudget, SamplingRandom

_EPS = 1e-9


class ActivitySignal(Protocol):
    """Per-frame timestamps (seconds, non-decreasing) and activity (>= 0);
    position ``i`` is frame index ``i``. ``ActivityTimeline`` fits."""

    @property
    def timestamps(self) -> np.ndarray: ...

    @property
    def activity(self) -> np.ndarray: ...


class ProportionalAllocationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    window_seconds: float = Field(1.0, gt=0, description="length of the fixed time windows")
    alpha: float = Field(1.0, gt=0, description="exponent applied to the window strength")
    mean_weight: float = Field(
        0.7, ge=0, le=1, description="share of the mean (vs. the maximum) in the window strength"
    )
    min_interval_seconds: float = Field(
        0.25, ge=0, description="minimum distance between any two selected frames"
    )


class ProportionalAllocator:
    """``FrameAllocator`` for :class:`ActivitySignal` candidates; deterministic,
    the ``randomness`` argument is not used. Needs a finite ``max_frames``."""

    def __init__(self, config: ProportionalAllocationConfig | None = None) -> None:
        self.config = config or ProportionalAllocationConfig()

    def allocate(
        self, candidates: ActivitySignal, budget: AllocationBudget, randomness: SamplingRandom
    ) -> list[int]:
        if budget.max_frames is None:
            raise ValueError("proportional allocation needs a finite max_frames")
        times, activity = _validated(candidates)
        if times.size == 0:
            return []
        total = budget.max_frames
        spacing = self.config.min_interval_seconds
        if not np.any(activity > 0):
            return _uniform(times, total, spacing)

        context = min(budget.context_frames, total)
        windows = _windows(times, activity, self.config)
        selected = _Selection(times, spacing)
        unused = _fill_windows(windows, activity, total - context, selected)
        if len(selected) == 0:  # context only: spread it like static input
            return _uniform(times, context + unused, spacing)
        _fill_gaps(selected, context + unused)
        return selected.indices()


def _validated(candidates: ActivitySignal) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(candidates.timestamps, dtype=np.float64)
    activity = np.asarray(candidates.activity, dtype=np.float64)
    if times.ndim != 1 or times.shape != activity.shape:
        raise ValueError("timestamps and activity must be 1-D arrays of the same length")
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(activity))):
        raise ValueError("timestamps and activity must be finite")
    if np.any(np.diff(times) < 0):
        raise ValueError("timestamps must be non-decreasing")
    if np.any(activity < 0):
        raise ValueError("activity must not be negative")
    return times, activity


class _Windows:
    """Compact per-window data, only for windows that contain frames."""

    def __init__(self, members: list[np.ndarray], weights: np.ndarray, capacity: np.ndarray):
        self.members = members  # active frame indices, strongest first (ties: earlier)
        self.weights = weights
        self.capacity = capacity


def _frame_step(times: np.ndarray) -> float:
    steps = np.diff(times)
    steps = steps[steps > 0]
    return float(np.median(steps)) if steps.size else 0.0


class WindowProfile(NamedTuple):
    """Per-window values, only for windows that contain frames (in time order)."""

    start_seconds: np.ndarray
    first_frame: np.ndarray
    stop_frame: np.ndarray
    strength: np.ndarray
    coverage: np.ndarray
    weight: np.ndarray


def window_profile(
    signal: ActivitySignal, config: ProportionalAllocationConfig | None = None
) -> WindowProfile:
    """Strength ``S``, coverage and weight ``S**alpha * coverage`` of each window
    ``[k*W, (k+1)*W)`` that contains frames. Windows without frames are not
    represented, so long empty stretches of time cost nothing."""
    times, activity = _validated(signal)
    return _profile(times, activity, config or ProportionalAllocationConfig())


def _profile(times: np.ndarray, activity: np.ndarray, config: ProportionalAllocationConfig) -> WindowProfile:
    width = config.window_seconds
    if times.size == 0:
        empty = np.zeros(0)
        return WindowProfile(empty, empty.astype(np.int64), empty.astype(np.int64), empty, empty, empty)
    keys = np.floor(times / width + _EPS).astype(np.int64)
    # Frames are in time order, so each window is one contiguous run.
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    stops = np.r_[starts[1:], times.size]
    means = np.add.reduceat(activity, starts) / (stops - starts)
    maxima = np.maximum.reduceat(activity, starts)
    strength = config.mean_weight * means + (1.0 - config.mean_weight) * maxima

    # The last window may be cut short by the end of the video: its weight is
    # scaled by the share of the window the video covers.
    video_end = times[-1] + _frame_step(times)
    window_starts = keys[starts] * width
    coverage = np.clip((np.minimum(window_starts + width, video_end) - window_starts) / width, 0.0, 1.0)
    if times.size == 1:
        coverage[:] = 1.0
    # Scaled by the strongest window before the power, so a large alpha cannot
    # underflow every weight to 0 (the proportions do not depend on the scale).
    peak = float(strength.max())
    relative = strength / peak if peak > 0 else strength
    weights = np.where(strength > 0, relative**config.alpha, 0.0) * coverage
    return WindowProfile(window_starts.astype(np.float64), starts, stops, strength, coverage, weights)


def _windows(times: np.ndarray, activity: np.ndarray, config: ProportionalAllocationConfig) -> _Windows:
    profile = _profile(times, activity, config)
    starts, stops, weights = profile.first_frame, profile.stop_frame, profile.weight

    order = np.lexsort((np.arange(times.size), -activity))  # strongest first, then earlier
    rank = np.empty(times.size, dtype=np.int64)
    rank[order] = np.arange(times.size)
    members: list[np.ndarray] = []
    capacity = np.zeros(starts.size, dtype=np.int64)
    for w, (start, stop) in enumerate(zip(starts, stops)):
        frames = np.arange(start, stop)
        frames = frames[activity[frames] > 0]
        frames = frames[np.argsort(rank[frames], kind="stable")]
        members.append(frames)
        if weights[w] > 0 and frames.size:
            span = float(times[frames].max() - times[frames].min())
            # Spacings within the selection tolerance impose no constraint.
            fit = frames.size if config.min_interval_seconds <= _EPS else (
                int(math.floor(span / config.min_interval_seconds + _EPS)) + 1
            )
            capacity[w] = min(frames.size, fit)
    return _Windows(members, weights, capacity)


class _Selection:
    """Selected frames, kept in time order, with the minimum-spacing check."""

    def __init__(self, times: np.ndarray, spacing: float) -> None:
        self.times = times
        self.spacing = spacing
        self._chosen: set[int] = set()
        self._sorted_times: list[float] = []
        self._sorted_indices: list[int] = []

    def __len__(self) -> int:
        return len(self._chosen)

    def fits(self, index: int) -> bool:
        index = int(index)
        if index in self._chosen:
            return False
        t = float(self.times[index])
        pos = bisect_left(self._sorted_times, t)
        limit = self.spacing - _EPS
        if pos > 0 and t - self._sorted_times[pos - 1] < limit:
            return False
        if pos < len(self._sorted_times) and self._sorted_times[pos] - t < limit:
            return False
        return True

    def add(self, index: int) -> None:
        index = int(index)
        t = float(self.times[index])
        pos = bisect_left(self._sorted_times, t)
        self._sorted_times.insert(pos, t)
        insort(self._sorted_indices, index)
        self._chosen.add(index)

    def contains(self, index: int) -> bool:
        return int(index) in self._chosen

    def indices(self) -> list[int]:
        return list(self._sorted_indices)

    def sorted_indices(self) -> list[int]:
        return self._sorted_indices


TIE_TOLERANCE = 1e-6
"""Remainders, and weights relative to the largest, within this of the largest
value of their tie group are equal."""


def apportion(total: int, weights: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    """Split ``total`` slots by ``weights`` with the largest-remainder method,
    never above ``capacity``; slots a full window cannot take go to the others.

    Leftover slots go to the largest remainders, then the larger weights.
    Windows still tied after that (equal within :data:`TIE_TOLERANCE`, e.g.
    constant activity) are chosen evenly spread over their time order, not
    from the start. Returns integer shares that sum to ``min(total, capacity
    of the windows with positive weight)``.
    """
    weights = np.asarray(weights, dtype=np.float64)
    capacity = np.asarray(capacity, dtype=np.int64)
    shares = np.zeros(weights.size, dtype=np.int64)
    open_ = (weights > 0) & (capacity > 0)
    remaining = int(min(total, capacity[open_].sum()))
    while remaining > 0:
        positions = np.flatnonzero(open_)
        ideal = remaining * weights[positions] / weights[positions].sum()
        room = capacity[positions] - shares[positions]
        full = ideal >= room
        if np.any(full):  # these windows saturate; split the rest again
            saturated = positions[full]
            remaining -= int(room[full].sum())
            shares[saturated] = capacity[saturated]
            open_[saturated] = False
            continue
        base = np.floor(ideal).astype(np.int64)
        shares[positions] += base
        remaining -= int(base.sum())
        if remaining:  # remaining < len(positions) here
            shares[_largest_remainders(positions, ideal - base, weights[positions], remaining)] += 1
        remaining = 0
    return shares


def _largest_remainders(
    positions: np.ndarray, remainders: np.ndarray, weights: np.ndarray, count: int
) -> np.ndarray:
    """``count`` positions by remainder, then relative weight; a tie group that
    only partly fits contributes members evenly spread over its time order.

    Ties are grouped on the sorted values relative to the group's leader (the
    largest value): everything within :data:`TIE_TOLERANCE` below it is tied.
    Unlike rounding to fixed buckets, a change far below the tolerance can never
    move a value across a bucket border and break a tie."""
    relative = weights / weights.max()
    by_remainder = np.lexsort((positions, -remainders))
    chosen: list[int] = []
    for group in _tie_groups(by_remainder, remainders):
        by_weight = group[np.lexsort((positions[group], -relative[group]))]
        for tied in _tie_groups(by_weight, relative):
            tied = tied[np.argsort(positions[tied], kind="stable")]  # time order
            need = count - len(chosen)
            if tied.size <= need:
                chosen.extend(positions[tied].tolist())
            else:
                picks = np.floor((np.arange(need) + 0.5) * tied.size / need).astype(np.int64)
                chosen.extend(positions[tied[picks]].tolist())
            if len(chosen) >= count:
                return np.asarray(chosen, dtype=np.int64)
    return np.asarray(chosen, dtype=np.int64)


def _tie_groups(order: np.ndarray, values: np.ndarray):
    """Split ``order`` (sorted by ``values``, largest first) into runs whose
    values are within :data:`TIE_TOLERANCE` of the run's first value."""
    start = 0
    while start < order.size:
        leader = values[order[start]]
        stop = start + 1
        while stop < order.size and leader - values[order[stop]] <= TIE_TOLERANCE:
            stop += 1
        yield order[start:stop]
        start = stop


def _fill_windows(windows: _Windows, activity: np.ndarray, slots: int, selected: _Selection) -> int:
    """Place up to ``slots`` frames in the windows; returns the slots left unused."""
    room = windows.capacity.copy()
    pending = [list(frames) for frames in windows.members]  # candidates not yet ruled out
    while slots > 0:
        quotas = apportion(slots, windows.weights, room)
        if quotas.sum() == 0:
            break
        placed_total = 0
        # Stronger windows pick first, so a border conflict is lost by the weaker one.
        for w in sorted(np.flatnonzero(quotas), key=lambda w: (-windows.weights[w], w)):
            placed = 0
            keep: list[int] = []
            for frame in pending[w]:
                if placed < quotas[w] and selected.fits(frame):
                    selected.add(frame)
                    placed += 1
                elif placed >= quotas[w] and not selected.contains(frame):
                    keep.append(frame)  # not examined yet in this round
                # Frames that do not fit now never will: selections only grow.
            pending[w] = keep
            room[w] = 0 if placed < quotas[w] else min(room[w] - placed, len(keep))
            placed_total += placed
        slots -= placed_total
        if placed_total == 0:
            break
    return slots


def _fill_gaps(selected: _Selection, count: int) -> None:
    """Add up to ``count`` frames near the middle of the largest gaps."""
    times = selected.times
    first, last = float(times[0]), float(times[-1])
    spacing = selected.spacing
    heap: list[tuple[float, float, float, bool, bool]] = []

    def push(start: float, end: float, open_start: bool, open_end: bool) -> None:
        if end - start > _EPS or (open_start and open_end):
            heapq.heappush(heap, (-(end - start), start, end, open_start, open_end))

    anchors = [float(times[i]) for i in selected.sorted_indices()]
    if not anchors:
        push(first, last, True, True)
    else:
        push(first, anchors[0], True, False)
        for a, b in zip(anchors, anchors[1:]):
            push(a, b, False, False)
        push(anchors[-1], last, False, True)

    added = 0
    while added < count and heap:
        _, start, end, open_start, open_end = heapq.heappop(heap)
        low = start if open_start else start + spacing
        high = end if open_end else end - spacing
        if high < low - _EPS:
            continue
        target = min(max((start + end) / 2.0, low), high)
        index = _nearest_fitting(selected, target, low, high)
        if index is None:
            continue  # no usable frame in this gap; it is retired
        selected.add(index)
        added += 1
        t = float(times[index])
        push(start, t, open_start, False)
        push(t, end, False, open_end)


def _nearest_fitting(selected: _Selection, target: float, low: float, high: float) -> int | None:
    """The frame nearest to ``target`` within ``[low, high]`` that keeps the
    spacing (ties: the earlier frame)."""
    times = selected.times
    lo = int(np.searchsorted(times, low - _EPS, side="left"))
    hi = int(np.searchsorted(times, high + _EPS, side="right"))
    if lo >= hi:
        return None
    pos = int(np.searchsorted(times, target, side="left"))
    left, right = pos - 1, pos
    while left >= lo or right < hi:
        left_ok = left >= lo
        right_ok = right < hi
        if left_ok and right_ok:
            take_left = target - times[left] <= times[right] - target
        else:
            take_left = left_ok
        candidate = left if take_left else right
        if selected.fits(candidate):
            return candidate
        if take_left:
            left -= 1
        else:
            right += 1
    return None


def _uniform(times: np.ndarray, total: int, spacing: float) -> list[int]:
    """Up to ``total`` frames near the centres of equal parts of the timeline,
    at least ``spacing`` apart, and as many as the discrete frame times allow.

    The largest feasible count comes from a greedy pass from the start. For
    that count, the latest index each pick may take so that the remaining
    picks still fit is computed backwards from the end; every pick is then the
    frame nearest to its target between the earliest index the spacing allows
    and that latest index. Picks always advance by at least one index (so at
    most ``N`` frames, no repeats) and the spacing is checked on the actual
    time differences, not on ``t + spacing``, which large timestamps round.
    Each step is a binary search, so the cost is O(count * log N).
    """
    n = times.size
    total = min(total, n)
    if n == 0 or total <= 0:
        return []
    limit = spacing - _EPS

    count, index = 1, 0
    while count < total:
        index = _next_fitting(times, index, limit)
        if index >= n:
            break
        count += 1

    latest = np.empty(count, dtype=np.int64)
    latest[-1] = n - 1
    for j in range(count - 2, -1, -1):
        latest[j] = _previous_fitting(times, int(latest[j + 1]), limit)

    first, last = float(times[0]), float(times[-1])
    targets = first + (np.arange(count) + 0.5) * ((last - first) / count)
    picks: list[int] = []
    for j, target in enumerate(targets):
        low = 0 if not picks else _next_fitting(times, picks[-1], limit)
        high = int(latest[j])  # low <= high: the backward pass proves it is feasible
        pos = min(max(int(np.searchsorted(times, target, side="left")), low), high)
        if pos > low and target - times[pos - 1] <= times[pos] - target:
            pos -= 1
        picks.append(pos)
    return picks


def _next_fitting(times: np.ndarray, index: int, limit: float) -> int:
    """The first index after ``index`` at least ``limit`` later (``N`` if none)."""
    start = float(times[index])
    return bisect_left(times, limit, lo=index + 1, key=lambda t: float(t) - start)


def _previous_fitting(times: np.ndarray, index: int, limit: float) -> int:
    """The last index before ``index`` at least ``limit`` earlier (-1 if none)."""
    end = float(times[index])
    # end - t >= limit  <=>  t - end <= -limit (float subtraction is sign-symmetric)
    return bisect_right(times, -limit, lo=0, hi=index, key=lambda t: float(t) - end) - 1
