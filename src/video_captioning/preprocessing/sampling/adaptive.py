"""Change-based sampling over a single streaming FFmpeg pass.

Frames where the change detector fires are kept together with ``PADDING`` frames
before and after them; about 10 % of the remaining frames are kept as background
candidates. The final selection takes up to ``context_frames`` background frames
and fills the rest of ``max_frames`` with important frames, sampled with weights
that favour the strongest change peaks when there are too many. Only kept frames
stay in memory.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from video_captioning.preprocessing.config import PreprocessingConfig
from video_captioning.preprocessing.readers.ffmpeg import FFmpegReader
from video_captioning.preprocessing.sampling.change_detector import DetectorState
from video_captioning.preprocessing.sampling.types import SampledFrames
from video_captioning.preprocessing.types import Frame, PreprocessingError, VideoMetadata

PADDING = 15
"""Frames kept before and after every detected change."""

BACKGROUND_PROBABILITY = 0.1
"""Probability that an unremarkable frame becomes a background candidate."""

PEAK_COUNT = 3
PEAK_MIN_SEPARATION_SEC = 1.5
FALLBACK_FPS = 30.0


def _effective_fps(fps: float, duration: float, frame_count: int) -> float:
    if fps > 0:
        return fps
    if duration > 0 and frame_count > 0:
        return frame_count / duration
    return FALLBACK_FPS


class AdaptiveSampler:
    def __init__(
        self,
        reader: FFmpegReader | None = None,
        *,
        detector_factory: Callable[[], DetectorState] = DetectorState,
    ) -> None:
        self.reader = reader or FFmpegReader()
        self.detector_factory = detector_factory

    def sample(self, video_path: Path, config: PreprocessingConfig) -> SampledFrames:
        rng = random.Random(config.sampling.seed)
        np_rng = np.random.default_rng(config.sampling.seed)

        metadata = self.reader.probe(video_path)
        native_fps = _effective_fps(metadata.fps, metadata.duration_sec, metadata.frame_count)
        important, background, decoded = self._scan(video_path, config, metadata, native_fps, rng)
        if decoded == 0:
            raise PreprocessingError(f"No frames could be extracted from {video_path}")

        duration = metadata.duration_sec
        if duration <= 0 and native_fps > 0:
            duration = decoded / native_fps
        metadata = metadata.model_copy(update={"duration_sec": duration, "frame_count": decoded})

        max_frames = config.sampling.max_frames
        context_count = min(config.sampling.context_frames, len(background))
        if max_frames is not None:
            context_count = min(context_count, max_frames)
        context = rng.sample(background, context_count) if context_count > 0 else []

        budget = len(important) if max_frames is None else max_frames - context_count
        chosen = _select_important(important, budget, duration, np_rng)

        frames = sorted(context + chosen, key=lambda frame: frame.index)
        if not frames:
            raise PreprocessingError("No frames selected for grid.")
        return SampledFrames(metadata=metadata, frames=frames)

    def _scan(
        self,
        video_path: Path,
        config: PreprocessingConfig,
        metadata: VideoMetadata,
        native_fps: float,
        rng: random.Random,
    ) -> tuple[list[Frame], list[Frame], int]:
        detector = self.detector_factory()
        important: list[Frame] = []
        background: list[Frame] = []
        seen: set[int] = set()
        recent: deque[Frame] = deque(maxlen=PADDING)
        countdown = 0
        decoded = 0

        frames = self.reader.iter_frames(
            video_path, max_dim=config.reading.max_dim, metadata=metadata
        )
        for index, image in enumerate(frames):
            decoded = index + 1
            is_important, score = detector.process_frame(image)
            frame = Frame(index=index, timestamp=index / native_fps, image=image, score=score)

            if is_important:
                for previous in recent:
                    if previous.index not in seen:
                        important.append(previous)
                        seen.add(previous.index)
                if frame.index not in seen:
                    important.append(frame)
                    seen.add(frame.index)
                countdown = PADDING
            elif countdown > 0:
                if frame.index not in seen:
                    important.append(frame)
                    seen.add(frame.index)
                countdown -= 1
            elif rng.random() < BACKGROUND_PROBABILITY:
                background.append(frame)

            recent.append(frame)

        return important, background, decoded


def _select_important(
    important: list[Frame], budget: int, duration: float, np_rng: np.random.Generator
) -> list[Frame]:
    if len(important) <= budget:
        return list(important)

    peaks: list[Frame] = []
    for frame in sorted(important, key=lambda f: f.score, reverse=True):
        if all(abs(frame.timestamp - peak.timestamp) > PEAK_MIN_SEPARATION_SEC for peak in peaks):
            peaks.append(frame)
        if len(peaks) >= PEAK_COUNT:
            break

    sigma = duration / 4.0 if duration > 0 else 1.0
    timestamps = np.array([frame.timestamp for frame in important], dtype=np.float64)
    weights = np.zeros(len(important), dtype=np.float64)
    for peak in peaks:
        weights += np.exp(-0.5 * ((timestamps - peak.timestamp) / sigma) ** 2)

    total = weights.sum()
    weights = weights / total if total > 0 else np.full(len(important), 1.0 / len(important))
    weights = 0.5 * weights + 0.5 / len(important)
    weights /= weights.sum()

    indices = np_rng.choice(len(important), size=budget, replace=False, p=weights)
    return [important[i] for i in indices]
