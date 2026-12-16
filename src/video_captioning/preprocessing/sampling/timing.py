"""Presentation times of decoded frames on the source time axis.

The FFmpeg reader reports each frame's presentation timestamp (PTS) in
seconds, or ``None`` when the stream has none. :class:`PresentationClock`
turns that sequence into the times the samplers use:

- Times are seconds since the first decoded frame, so a stream that starts
  at a non-zero PTS (or a negative one, e.g. after an edit list) still starts
  at 0, exactly like ``index / fps`` did.
- A frame without a PTS is placed one nominal frame period after the
  previous one (the first frame at 0). If the first PTS arrives later, the
  origin is chosen so that this frame keeps its extrapolated time.
- Times never go backwards. A PTS slightly earlier than the previous frame's
  time (jitter, reordering) is raised to it; equal times are kept (they are
  valid for the allocators). A clear jump back, more than ``RESET_SECONDS``
  and more than ``RESET_PERIODS`` frame periods (e.g. files concatenated
  byte-wise, whose second part starts its clock again), starts a new
  segment: its first frame is placed one period after the previous frame
  and the following frames keep their spacing from there. A jump is measured
  from the highest observed PTS in this segment, ignoring extrapolated times.
  This is a heuristic. Without segment markers, a temporary reversal larger
  than the threshold also starts a segment and can inflate the duration.

:func:`constant_rate_times` is the constant-frame-rate guard: if every time is
within half a frame period of ``index / fps``, the exact ``index / fps``
values are used instead, so constant-rate videos (and readers that report no
times at all) keep the selection they had before presentation times were
read; small timestamp jitter cannot change it. Only streams whose times
really depart from a constant rate (variable frame rate, long gaps) use the
measured times.
"""

from __future__ import annotations

import math
from array import array

import numpy as np

CFR_TOLERANCE = 0.5
"""Largest deviation from ``index / fps``, in frame periods, still treated as constant rate."""

RESET_SECONDS = 0.5
RESET_PERIODS = 2.0
"""A backward jump must exceed both limits to start a new segment."""


class PresentationClock:
    """Streaming conversion of raw PTS values (seconds or ``None``) to frame times."""

    def __init__(self, fps: float) -> None:
        if not (math.isfinite(fps) and fps > 0):
            raise ValueError("fps must be a finite number greater than 0")
        self.period = 1.0 / fps
        self.times = array("d")
        self.missing = 0
        """Frames without a PTS (placed one period after the previous frame)."""
        self.reordered = 0
        """Frames whose PTS was slightly earlier than the previous frame's time."""
        self.resets = 0
        """Clock resets: new segments whose origin was shifted."""
        self._origin: float | None = None
        self._peak_pts: float | None = None

    def __len__(self) -> int:
        return len(self.times)

    def next(self, pts: float | None) -> float:
        """Time of the next decoded frame, given its raw PTS in seconds."""
        expected = self.times[-1] + self.period if self.times else 0.0
        if pts is None or not math.isfinite(pts):
            self.missing += 1
            time = expected
        else:
            if self._origin is None:
                self._origin = pts - expected
            time = pts - self._origin
            limit = max(RESET_SECONDS, RESET_PERIODS * self.period)
            # Allow one representable step for rounding the sum at the
            # boundary (e.g. 0.18 + 0.5 falls just below 0.68).
            boundary = math.nextafter(pts + limit, math.inf)
            if self._peak_pts is not None and boundary < self._peak_pts:
                self.resets += 1
                self._origin = pts - expected
                self._peak_pts = pts
                time = expected
            else:
                if self._peak_pts is None or pts > self._peak_pts:
                    self._peak_pts = pts
                if self.times and time < self.times[-1]:
                    self.reordered += 1
                    time = self.times[-1]
        self.times.append(time)
        return time


def constant_rate_times(times: np.ndarray | array, fps: float) -> np.ndarray | None:
    """``index / fps`` when ``times`` follow that constant rate, else ``None``."""
    measured = np.asarray(times, dtype=np.float64)
    nominal = np.arange(measured.size, dtype=np.float64) / fps
    if measured.size == 0 or np.all(np.abs(measured - nominal) <= CFR_TOLERANCE / fps):
        return nominal
    return None


def presentation_times(times: np.ndarray | array, fps: float) -> np.ndarray:
    """The times the samplers report: :func:`constant_rate_times` or the measured ones."""
    nominal = constant_rate_times(times, fps)
    return nominal if nominal is not None else np.asarray(times, dtype=np.float64).copy()
