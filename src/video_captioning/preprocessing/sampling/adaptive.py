"""Change-based sampling with FFmpeg, in at most two streaming passes.

Scoring and allocation are separate steps. The streaming scan marks frames
where the change detector fires together with ``PADDING`` frames before and
after them ("important"); about 10 % of the remaining frames become background
candidates (none with ``context_frames: 0``, so no background images are held
then). The scan keeps only lightweight marks (index, timestamp, score); the
:class:`~video_captioning.preprocessing.sampling.allocation.GaussianAllocator`
then chooses indices from them without seeing any image: up to
``context_frames`` background frames, the rest of ``max_frames`` from the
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

from collections import deque
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from video_captioning.preprocessing.config import PreprocessingConfig
from video_captioning.preprocessing.readers.ffmpeg import FFmpegReader
from video_captioning.preprocessing.sampling.allocation import (
    AllocationBudget,
    FrameAllocator,
    FrameMark,
    GaussianAllocator,
    GaussianCandidates,
    SamplingRandom,
    check_allocation,
)
from video_captioning.preprocessing.sampling.change_detector import DetectorState
from video_captioning.preprocessing.sampling.types import SampledFrames
from video_captioning.preprocessing.types import Frame, PreprocessingError, VideoMetadata

PADDING = 15
"""Frames kept before and after every detected change."""

BACKGROUND_PROBABILITY = 0.1
"""Probability that an unremarkable frame becomes a background candidate."""

FALLBACK_FPS = 30.0


@dataclass
class _Scan:
    important: list[FrameMark]
    background: list[FrameMark]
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
        allocator: FrameAllocator[GaussianCandidates] | None = None,
    ) -> None:
        self.reader = reader or FFmpegReader()
        self.detector_factory = detector_factory
        self.allocator = allocator or GaussianAllocator()

    def sample(self, video_path: Path, config: PreprocessingConfig) -> SampledFrames:
        randomness = SamplingRandom.from_seed(config.sampling.seed)
        max_frames = config.sampling.max_frames

        metadata = self.reader.probe(video_path)
        native_fps = _effective_fps(metadata.fps, metadata.duration_sec, metadata.frame_count)
        scan = self._scan(
            video_path, config, metadata, native_fps, randomness, image_budget=max_frames
        )
        if scan.decoded == 0:
            raise PreprocessingError(f"No frames could be extracted from {video_path}")

        duration = metadata.duration_sec
        if duration <= 0 and native_fps > 0:
            duration = scan.decoded / native_fps
        metadata = metadata.model_copy(update={"duration_sec": duration, "frame_count": scan.decoded})

        marks = {mark.index: mark for mark in (*scan.background, *scan.important)}
        budget = AllocationBudget(max_frames, config.sampling.context_frames)
        indices = self.allocator.allocate(
            GaussianCandidates(scan.important, scan.background, duration), budget, randomness
        )
        selected = [marks[index] for index in check_allocation(indices, budget, marks)]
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
        randomness: SamplingRandom,
        *,
        image_budget: int | None,
    ) -> _Scan:
        """Pass 1: detector over every frame; marks for all candidates, images only
        while the candidates fit ``image_budget`` (always when it is ``None``)."""
        detector = self.detector_factory()
        collect_background = config.sampling.context_frames > 0
        rng = randomness.py
        important: list[FrameMark] = []
        background: list[FrameMark] = []
        seen: set[int] = set()
        recent: deque[FrameMark] = deque(maxlen=PADDING)
        recent_images: dict[int, np.ndarray] = {}
        images: dict[int, np.ndarray] | None = {}
        countdown = 0
        decoded = 0

        def keep(mark: FrameMark, image: np.ndarray | None) -> None:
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

        def add_important(mark: FrameMark, image: np.ndarray | None) -> None:
            if mark.index not in seen:
                important.append(mark)
                seen.add(mark.index)
                keep(mark, image)

        frames = self.reader.iter_frames(video_path, max_dim=config.reading.max_dim, metadata=metadata)
        with closing(frames):
            for index, image in enumerate(frames):
                decoded = index + 1
                is_important, score = detector.process_frame(image)
                mark = FrameMark(index=index, timestamp=index / native_fps, score=score)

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
        selected: list[FrameMark],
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
