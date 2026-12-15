"""Per-frame visual activity for proportional frame allocation.

:class:`ActivityScorer` is fed every decoded frame once, in decode order, and
keeps only two small greyscale moving averages plus two floats per frame, so
memory is O(N) floats regardless of frame size and no image is retained.
:meth:`ActivityScorer.finish` returns an :class:`ActivityTimeline` of compact
NumPy arrays indexed by frame number.

Per frame ``i`` (after updating both averages with frame ``i``, so the value
belongs to that frame and not to the previous one):

- ``motion``: the 95th percentile of ``|fast EMA - slow EMA|`` (grey levels).
  The percentile, unlike the maximum, ignores a few hot pixels.
- ``structure``: the variance of the Laplacian of that difference, which is
  high for moving edges and low for smooth global changes (exposure, fades).

The EMA rates are set by time constants in seconds, so the signals mean the
same at 24, 30 or 60 FPS. A change shows up on the frame where it happens;
after a lasting change (a cut) the signal still rises for about three fast
time constants (0.15 s by default) and fades within about two slow ones.

Whether a frame shows activity at all is decided on an absolute scale that
does not depend on the rest of the video (:func:`absolute_evidence`: the
amount above ``noise_floor`` in units of ``min_range``, combined with the
weights): frames below ``noise_threshold`` are set to 0 *before* smoothing,
so noise is never spread into neighbouring frames, and a distant strong peak
can never erase recognisable motion elsewhere. How strong a recognised frame
is comes from the robust normalisation (:func:`normalize_robust`), combined
with ``motion_weight`` and ``structure_weight``; a recognised frame keeps at
least ``noise_threshold``, so the order of stronger frames is unchanged. The result mixes the thresholded value
of each frame (``raw_weight``) with a short centred moving average of it (no
time shift): the average joins nearby activity, while the raw part keeps a
single strong impulse visible at any frame rate and its maximum on its own
frame.

This module only scores. It runs only with ``sampling.allocation.method:
proportional``; the default ``gaussian`` allocation keeps its own change
detector and pays nothing for it.
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from video_captioning.preprocessing.sampling.change_detector import downscale, to_gray

MOTION_PERCENTILE = 95.0
ACTIVE_PERCENTILE = 90.0
"""Upper reference among the active values when the 95th percentile is noise."""


class ActivityScoringConfig(BaseModel):
    """Parameters of the activity signal; the defaults suit 0–255 greyscale video."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    motion_weight: float = Field(0.6, ge=0)
    structure_weight: float = Field(0.4, ge=0)
    max_dim: int = Field(128, ge=8, description="longest edge of the greyscale comparison image")
    blur_kernel: int = Field(5, ge=1, description="odd Gaussian blur size against pixel noise")
    fast_tau_seconds: float = Field(0.05, gt=0, description="time constant of the fast EMA")
    slow_tau_seconds: float = Field(0.5, gt=0, description="time constant of the slow EMA")
    motion_noise_floor: float = Field(
        2.0, ge=0, description="raw motion (grey levels) treated as sensor noise"
    )
    motion_min_range: float = Field(
        12.0, gt=0, description="smallest raw motion range stretched to [0, 1]"
    )
    structure_noise_floor: float = Field(1.0, ge=0, description="raw structure treated as noise")
    structure_min_range: float = Field(
        20.0, gt=0, description="smallest raw structure range stretched to [0, 1]"
    )
    smoothing_seconds: float = Field(
        0.2, ge=0, description="centred moving-average window; 0 disables smoothing"
    )
    noise_threshold: float = Field(
        0.05,
        ge=0,
        lt=1,
        description="combined activity below this is set to 0 before smoothing; recognised "
        "frames keep at least this value. With 0, only frames above the noise floor count, "
        "and a constant signal (nothing stands out) gets activity 0, i.e. it is static",
    )
    raw_weight: float = Field(
        0.5, ge=0, le=1, description="share of the unsmoothed value in the final activity"
    )

    @model_validator(mode="after")
    def _check(self) -> ActivityScoringConfig:
        if self.motion_weight + self.structure_weight <= 0:
            raise ValueError("motion_weight + structure_weight must be greater than 0")
        if self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be odd")
        if self.fast_tau_seconds >= self.slow_tau_seconds:
            raise ValueError("fast_tau_seconds must be smaller than slow_tau_seconds")
        return self


@dataclass(frozen=True)
class ActivityTimeline:
    """Activity of every decoded frame; position ``i`` is frame index ``i``.

    ``motion`` and ``structure`` are raw signals, ``activity`` the normalised,
    combined and smoothed value in [0, 1]. All arrays have the same length.
    """

    timestamps: np.ndarray
    motion: np.ndarray
    structure: np.ndarray
    activity: np.ndarray

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def indices(self) -> np.ndarray:
        return np.arange(len(self.timestamps), dtype=np.int64)


def ema_alpha(tau_seconds: float, fps: float) -> float:
    """Per-frame EMA factor for time constant ``tau_seconds`` at ``fps``."""
    return 1.0 - math.exp(-1.0 / (fps * tau_seconds))


class ActivityScorer:
    """Streaming scorer: call :meth:`update` once per decoded frame, then
    :meth:`finish`. Frame ``i`` gets timestamp ``i / fps``."""

    def __init__(self, fps: float, config: ActivityScoringConfig | None = None) -> None:
        if not (math.isfinite(fps) and fps > 0):
            raise ValueError("fps must be a finite number greater than 0")
        self.fps = fps
        self.config = config or ActivityScoringConfig()
        self._fast_alpha = ema_alpha(self.config.fast_tau_seconds, fps)
        self._slow_alpha = ema_alpha(self.config.slow_tau_seconds, fps)
        self._fast: np.ndarray | None = None
        self._slow: np.ndarray | None = None
        self._motion = array("d")
        self._structure = array("d")

    def update(self, frame: np.ndarray) -> None:
        small = self._prepare(frame)
        if self._fast is None or self._slow is None or self._fast.shape != small.shape:
            self._fast = small.copy()
            self._slow = small.copy()
        else:
            # In place, so no new full-size array is allocated per frame.
            cv2.addWeighted(small, self._fast_alpha, self._fast, 1.0 - self._fast_alpha, 0, dst=self._fast)
            cv2.addWeighted(small, self._slow_alpha, self._slow, 1.0 - self._slow_alpha, 0, dst=self._slow)
        difference = cv2.absdiff(self._fast, self._slow)
        self._motion.append(float(np.percentile(difference, MOTION_PERCENTILE)))
        self._structure.append(float(cv2.Laplacian(difference, cv2.CV_32F).var()))

    def finish(self) -> ActivityTimeline:
        motion = np.frombuffer(self._motion, dtype=np.float64).copy()
        structure = np.frombuffer(self._structure, dtype=np.float64).copy()
        return activity_timeline(motion, structure, self.fps, self.config)

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        small = downscale(to_gray(frame), self.config.max_dim).astype(np.float32)
        kernel = self.config.blur_kernel
        return cv2.GaussianBlur(small, (kernel, kernel), 0) if kernel > 1 else small


def activity_timeline(
    motion: np.ndarray, structure: np.ndarray, fps: float, config: ActivityScoringConfig
) -> ActivityTimeline:
    """Normalise, combine, smooth and threshold raw per-frame signals."""
    motion = np.asarray(motion, dtype=np.float64)
    structure = np.asarray(structure, dtype=np.float64)
    if motion.shape != structure.shape or motion.ndim != 1:
        raise ValueError("motion and structure must be 1-D arrays of the same length")
    if not (np.all(np.isfinite(motion)) and np.all(np.isfinite(structure))):
        raise ValueError("motion and structure must be finite")

    total = config.motion_weight + config.structure_weight
    w_motion, w_structure = config.motion_weight / total, config.structure_weight / total
    strength = (
        w_motion * normalize_robust(motion, config.motion_noise_floor, config.motion_min_range)
        + w_structure
        * normalize_robust(structure, config.structure_noise_floor, config.structure_min_range)
    )
    evidence = (
        w_motion * absolute_evidence(motion, config.motion_noise_floor, config.motion_min_range)
        + w_structure
        * absolute_evidence(structure, config.structure_noise_floor, config.structure_min_range)
    )
    recognised = (evidence >= config.noise_threshold) & (evidence > 0)
    combined = np.where(recognised, np.maximum(strength, config.noise_threshold), 0.0)
    smoothed = smooth_centered(combined, smoothing_window(config.smoothing_seconds, fps))
    activity = config.raw_weight * combined + (1.0 - config.raw_weight) * smoothed
    timestamps = np.arange(len(motion), dtype=np.float64) / fps
    return ActivityTimeline(timestamps, motion, structure, np.clip(activity, 0.0, 1.0))


def normalize_robust(values: np.ndarray, noise_floor: float, min_range: float) -> np.ndarray:
    """Map ``values`` to [0, 1] with a robust scale that has a lower bound.

    - Values at or below ``noise_floor`` become 0, so static sensor noise is
      not stretched into activity. The lower reference is the 5th percentile,
      but never below the floor.
    - The upper reference is the 95th percentile. Only when that is noise
      itself (at or below the floor, i.e. activity is rare) the 90th
      percentile of the active values (those above the floor) is used, so
      isolated peaks of different strength keep their order. A useful
      95th percentile is never raised by a few distant outliers.
    - The scale is at least ``min_range``: a nearly constant signal is not
      amplified and a zero range cannot divide by 0.
    - Values above the upper reference are clipped to 1, so a few extreme
      peaks do not compress the rest of the signal.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    low_percentile, high_percentile = np.percentile(values, [5.0, 95.0])
    low = max(float(low_percentile), noise_floor)
    active = values[values > noise_floor]
    high = float(high_percentile)
    if high <= noise_floor and active.size:
        high = float(np.percentile(active, ACTIVE_PERCENTILE))
    scale = max(high - low, min_range)
    normalized = np.clip((values - low) / scale, 0.0, 1.0)
    normalized[values <= noise_floor] = 0.0
    return normalized


def absolute_evidence(values: np.ndarray, noise_floor: float, min_range: float) -> np.ndarray:
    """How far each value is above ``noise_floor``, in units of ``min_range``,
    clipped to [0, 1]. It depends on the value only, not on the other frames."""
    values = np.asarray(values, dtype=np.float64)
    return np.clip((values - noise_floor) / min_range, 0.0, 1.0)


def smoothing_window(seconds: float, fps: float) -> int:
    """Odd number of frames covering about ``seconds`` (1 means no smoothing)."""
    frames = int(round(seconds * fps))
    return max(1, frames + 1 - frames % 2)


def smooth_centered(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average of odd length ``window``.

    The output at frame ``i`` averages frames ``i - w//2 .. i + w//2``, so a peak
    stays at its frame (no lag). At the ends, only existing frames are averaged.
    """
    values = np.asarray(values, dtype=np.float64)
    if window <= 1 or values.size == 0:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("window must be odd")
    half = window // 2
    sums = np.concatenate(([0.0], np.cumsum(values)))
    positions = np.arange(values.size)
    start = np.maximum(positions - half, 0)
    stop = np.minimum(positions + half + 1, values.size)
    return (sums[stop] - sums[start]) / (stop - start)
