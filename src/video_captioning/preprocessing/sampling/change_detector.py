"""Streaming visual-change detector used by adaptive sampling.

Each frame is converted to greyscale, downscaled to ``max_dim`` and blurred.
A fast and a slow exponential moving average (EMA) of these frames track the
current scene and the long-term background; a frame is *important* when the
largest pixel difference between the two EMAs reaches the (optionally
adaptive) threshold. The returned score is the Laplacian variance of that
difference, which favours structured motion over camera shake.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_FAST_ALPHA: float = 0.05
"""Fast EMA smoothing factor. Tracks the immediate state of the scene."""

DEFAULT_SLOW_ALPHA: float = 0.001
"""Slow EMA smoothing factor. Tracks the long-term background."""

DEFAULT_THRESHOLD: float = 30.0
"""Base pixel-difference threshold (0–255 scale)."""

DEFAULT_DIFF_ALPHA: float = 0.05
"""EMA smoothing factor for the difference score itself."""

DEFAULT_DIFF_MULTIPLIER: float = 0.0
"""Multiplier for the difference baseline. A frame is flagged if its
difference exceeds: ``(baseline_diff * multiplier) + base_threshold``."""

DEFAULT_MAX_DIM: int = 128
"""Longest-edge cap for the greyscale comparison images."""


def _to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR frame to single-channel greyscale."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _downscale(gray: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale *gray* so its longest edge is at most *max_dim*."""
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return gray
    scale = max_dim / longest
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


class DetectorState:
    """EMA and adaptive-threshold state, fed one frame at a time."""

    def __init__(
        self,
        fast_alpha: float = DEFAULT_FAST_ALPHA,
        slow_alpha: float = DEFAULT_SLOW_ALPHA,
        threshold: float = DEFAULT_THRESHOLD,
        max_dim: int = DEFAULT_MAX_DIM,
        diff_alpha: float = DEFAULT_DIFF_ALPHA,
        diff_multiplier: float = DEFAULT_DIFF_MULTIPLIER,
    ) -> None:
        self.fast_alpha = fast_alpha
        self.slow_alpha = slow_alpha
        self.threshold = threshold
        self.max_dim = max_dim
        self.diff_alpha = diff_alpha
        self.diff_multiplier = diff_multiplier
        self.fast_ema: np.ndarray | None = None
        self.slow_ema: np.ndarray | None = None
        self.ema_diff: float = 15.0  # Initialised high to suppress start-up noise.

    def process_frame(self, frame: np.ndarray) -> tuple[bool, float]:
        """Evaluate a BGR or greyscale frame. Returns ``(is_important, score)``."""
        gray = _to_gray(frame)
        small = _downscale(gray, self.max_dim).astype(np.float32)
        # Heavy blur suppresses high-frequency noise such as rippling water.
        small = cv2.GaussianBlur(small, (11, 11), 0)

        if self.fast_ema is None or self.slow_ema is None:
            # The first frame always counts as important and seeds the EMAs.
            self.fast_ema = small.copy()
            self.slow_ema = small.copy()
            return True, 0.0

        difference = np.abs(self.fast_ema - self.slow_ema)
        diff = float(np.max(difference))
        dynamic_threshold = (self.ema_diff * self.diff_multiplier) + self.threshold
        is_important = diff >= dynamic_threshold

        lap_var = float(cv2.Laplacian(difference.astype(np.uint8), cv2.CV_64F).var())

        # Always update the EMAs so they track gradual changes.
        self.fast_ema = self.fast_alpha * small + (1.0 - self.fast_alpha) * self.fast_ema
        self.slow_ema = self.slow_alpha * small + (1.0 - self.slow_alpha) * self.slow_ema
        self.ema_diff = self.diff_alpha * diff + (1.0 - self.diff_alpha) * self.ema_diff

        return is_important, lap_var
