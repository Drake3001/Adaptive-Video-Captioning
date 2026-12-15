"""Change-based sampling with FFmpeg, in at most two streaming passes.

Selection (unchanged): frames where the change detector fires are kept together
with ``PADDING`` frames before and after them ("important"); about 10 % of the
remaining frames become background candidates (none with ``context_frames: 0``,
so no background images are held then). The result takes up to
``context_frames`` background frames and fills the rest of ``max_frames`` with
important frames, sampled with weights favouring the strongest global change
peaks when there are too many. Frames are returned in chronological order and
no frame is selected twice.

Memory and cost:

- Pass 1 decodes every frame once for the detector and records only small
  per-frame marks (index, timestamp, score) for candidates. With a finite
  ``max_frames`` it also keeps candidate images while their number fits the
  budget, plus the ``PADDING`` most recent frames that may still become
  important. As soon as the candidates exceed the budget, all retained
  images are dropped and only marks are kept.
- The selection is made on the marks. If the retained images cover it (short
  or quiet videos), nothing else is decoded. Otherwise pass 2 decodes the video
  again and keeps only the selected frames, stopping after the last one.

So with ``max_frames`` set, at most ``max_frames + PADDING + 1`` full images are
alive at a time regardless of video length, at the price of decoding long or
busy videos up to twice. With ``max_frames: null`` every important frame is
selected anyway, so pass 1 keeps all candidate images (as before) and memory
grows with the number of candidates.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class _Mark:
    """What selection needs to know about a frame, without its image."""

    index: int
    timestamp: float
    score: float


@dataclass
class _Scan:
    important: list[_Mark]
    background: list[_Mark]
    decoded: int
    images: dict[int, np.ndarray] | None
    """Images of all candidates, or ``None`` when they did not fit the budget."""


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
        max_frames = config.sampling.max_frames

        metadata = self.reader.probe(video_path)
        native_fps = _effective_fps(metadata.fps, metadata.duration_sec, metadata.frame_count)
        scan = self._scan(video_path, config, metadata, native_fps, rng, image_budget=max_frames)
        if scan.decoded == 0:
            raise PreprocessingError(f"No frames could be extracted from {video_path}")

        duration = metadata.duration_sec
        if duration <= 0 and native_fps > 0:
            duration = scan.decoded / native_fps
        metadata = metadata.model_copy(update={"duration_sec": duration, "frame_count": scan.decoded})

        # A background candidate may later be pulled into the padding of a change;
        # it then counts as important only, so no frame can be selected twice.
        important_indices = {mark.index for mark in scan.important}
        background = [mark for mark in scan.background if mark.index not in important_indices]

        context_count = min(config.sampling.context_frames, len(background))
        if max_frames is not None:
            context_count = min(context_count, max_frames)
        context = rng.sample(background, context_count) if context_count > 0 else []

        budget = len(scan.important) if max_frames is None else max_frames - context_count
        chosen = _select_important(scan.important, budget, duration, np_rng)

        selected = sorted(context + chosen, key=lambda mark: mark.index)
        if not selected:
            raise PreprocessingError("No frames selected for grid.")

        images = scan.images
        if images is None:
            images = self._decode_selected(video_path, config, metadata, selected)
        frames = [
            Frame(index=mark.index, timestamp=mark.timestamp, image=images[mark.index], score=mark.score)
            for mark in selected
        ]
        return SampledFrames(metadata=metadata, frames=frames)

    def _scan(
        self,
        video_path: Path,
        config: PreprocessingConfig,
        metadata: VideoMetadata,
        native_fps: float,
        rng: random.Random,
        *,
        image_budget: int | None,
    ) -> _Scan:
        """Pass 1: detector over every frame; marks for all candidates, images only
        while the candidates fit ``image_budget`` (always when it is ``None``)."""
        detector = self.detector_factory()
        collect_background = config.sampling.context_frames > 0
        important: list[_Mark] = []
        background: list[_Mark] = []
        seen: set[int] = set()
        recent: deque[_Mark] = deque(maxlen=PADDING)
        recent_images: dict[int, np.ndarray] = {}
        images: dict[int, np.ndarray] | None = {}
        countdown = 0
        decoded = 0

        def keep(mark: _Mark, image: np.ndarray | None) -> None:
            nonlocal images
            if images is None:
                return
            if image is None:
                image = recent_images.get(mark.index)
            if image is None:  # cannot happen while images are retained
                images = None
                return
            images[mark.index] = image
            if image_budget is not None and len(images) > image_budget:
                images = None  # too many candidates: fall back to a second pass
                recent_images.clear()

        def add_important(mark: _Mark, image: np.ndarray | None) -> None:
            if mark.index not in seen:
                important.append(mark)
                seen.add(mark.index)
                keep(mark, image)

        frames = self.reader.iter_frames(video_path, max_dim=config.reading.max_dim, metadata=metadata)
        with closing(frames):
            for index, image in enumerate(frames):
                decoded = index + 1
                is_important, score = detector.process_frame(image)
                mark = _Mark(index=index, timestamp=index / native_fps, score=score)

                if is_important:
                    for previous in recent:
                        add_important(previous, None)
                    add_important(mark, image)
                    countdown = PADDING
                elif countdown > 0:
                    add_important(mark, image)
                    countdown -= 1
                elif collect_background and rng.random() < BACKGROUND_PROBABILITY:
                    background.append(mark)
                    keep(mark, image)

                if len(recent) == recent.maxlen:
                    recent_images.pop(recent[0].index, None)
                recent.append(mark)
                if images is not None:
                    recent_images[index] = image
                del image

        return _Scan(important=important, background=background, decoded=decoded, images=images)

    def _decode_selected(
        self,
        video_path: Path,
        config: PreprocessingConfig,
        metadata: VideoMetadata,
        selected: list[_Mark],
    ) -> dict[int, np.ndarray]:
        """Pass 2: decode again, keep only the selected frames, stop after the last."""
        wanted = {mark.index for mark in selected}
        last = max(wanted)
        images: dict[int, np.ndarray] = {}
        frames = self.reader.iter_frames(video_path, max_dim=config.reading.max_dim, metadata=metadata)
        with closing(frames):
            for index, image in enumerate(frames):
                if index in wanted:
                    images[index] = image
                if index >= last:
                    break
        if len(images) != len(wanted):
            raise PreprocessingError(
                f"Second decoding pass of {video_path.name} returned fewer frames than the first"
            )
        return images


def _select_important(
    important: list[_Mark], budget: int, duration: float, np_rng: np.random.Generator
) -> list[_Mark]:
    if len(important) <= budget:
        return list(important)

    peaks: list[_Mark] = []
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
