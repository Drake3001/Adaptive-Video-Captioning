"""Adaptive sampling with FFmpeg, in at most two streaming passes.

Scoring and allocation are separate steps. ``sampling.allocation.method``
chooses the pair: ``gaussian`` (default, described first) or ``proportional``
(see the end of this docstring).

Gaussian: The streaming scan marks frames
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

Proportional (``sampling.allocation.method: proportional``): pass 1 feeds
every decoded frame, in order, to
:class:`~video_captioning.preprocessing.sampling.activity.ActivityScorer`
(``sampling.scoring``), which keeps two small greyscale averages and two
floats per frame (O(N) metadata, no images). While the number of decoded
frames still fits ``max_frames`` (always finite here), the frames themselves
are kept too, so a short video is decoded once; the first frame past the
budget drops them all. The
:class:`~video_captioning.preprocessing.sampling.proportional.ProportionalAllocator`
then chooses indices from the activity timeline alone, and pass 2 (the same
:meth:`AdaptiveSampler._decode_selected` as above) decodes only the selected
frames. At most ``max_frames + 1`` full images are alive at a time; the
scorer adds a small downscaled working set (``scoring.max_dim``). It is
deterministic, so ``seed`` is not used, and the change detector is not run.

Frame times (both allocations): the reader decodes every source frame exactly
once (no constant-rate duplication) and reports its presentation timestamp
from the same decoding pass. :mod:`.timing` turns those into seconds since the
first frame; a constant-rate stream keeps the exact ``index / fps`` times. The
times of variable-frame-rate streams are measured ones, so Gaussian peaks,
proportional windows and ``min_interval_seconds`` all use the source time
axis. Pass 2 must reproduce the times of pass 1 up to the last selected frame,
otherwise it fails instead of pairing an image with another frame's time. The
per-frame times add O(N) floats, like the activity timeline; ``PADDING`` and
the background probability still count frames, not seconds.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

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
from video_captioning.preprocessing.sampling.activity import (
    ActivityScorer,
    ActivityTimeline,
    ScorerFactory,
)
from video_captioning.preprocessing.sampling.change_detector import DetectorState
from video_captioning.preprocessing.sampling.proportional import (
    ProportionalAllocationConfig,
    ProportionalAllocator,
)
from video_captioning.preprocessing.sampling.timing import (
    PresentationClock,
    constant_rate_times,
    presentation_times,
)
from video_captioning.preprocessing.sampling.types import SampledFrames
from video_captioning.preprocessing.types import Frame, PreprocessingError, VideoMetadata

# Imported for annotations only: the config module imports the sampling package.
if TYPE_CHECKING:
    from video_captioning.preprocessing.config import PreprocessingConfig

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
    times: np.ndarray
    """Presentation time of every decoded frame (see :mod:`.timing`)."""


@dataclass
class _ActivityScan:
    timeline: ActivityTimeline
    images: dict[int, np.ndarray] | None
    """Every decoded frame, or ``None`` when the video has more than the budget."""
    clock_times: np.ndarray
    """Unsnapped presentation times, to check the second pass against."""


def _timed_frames(
    reader: object, video_path: Path, config: PreprocessingConfig, metadata: VideoMetadata
) -> Iterator[tuple[float | None, np.ndarray]]:
    """``(pts, image)`` per decoded frame; ``pts`` is ``None`` for readers that
    only yield images (they are treated as constant rate)."""
    max_dim = config.reading.max_dim
    timed = getattr(reader, "iter_timed_frames", None)
    if timed is not None:
        return timed(video_path, max_dim=max_dim, metadata=metadata)
    return _untimed(reader.iter_frames(video_path, max_dim=max_dim, metadata=metadata))


def _untimed(frames: Iterator[np.ndarray]) -> Iterator[tuple[None, np.ndarray]]:
    with closing(frames):
        for image in frames:
            yield None, image
            del image


def _effective_fps(fps: float, duration: float, frame_count: int) -> float:
    if fps > 0:
        return fps
    if duration > 0 and frame_count > 0:
        return frame_count / duration
    return FALLBACK_FPS


def _decoded_metadata(metadata: VideoMetadata, times: np.ndarray, native_fps: float) -> VideoMetadata:
    """Frame count from the decoder. The duration is the probe's, unless it is
    missing or shorter than the frame times (e.g. byte-wise concatenated
    segments): then the last frame's time plus one period, so every frame time
    lies within the duration (``decoded / fps`` at a constant rate)."""
    duration = metadata.duration_sec
    if native_fps > 0 and times.size and (duration <= 0 or float(times[-1]) >= duration):
        duration = float(times[-1]) + 1.0 / native_fps
    return metadata.model_copy(update={"duration_sec": duration, "frame_count": int(times.size)})


class AdaptiveSampler:
    def __init__(
        self,
        reader: FFmpegReader | None = None,
        *,
        detector_factory: Callable[[], DetectorState] = DetectorState,
        allocator: FrameAllocator[GaussianCandidates] | None = None,
        scorer_factory: ScorerFactory = ActivityScorer,
        proportional_factory: Callable[
            [ProportionalAllocationConfig], FrameAllocator[ActivityTimeline]
        ] = ProportionalAllocator,
    ) -> None:
        """``allocator`` serves ``gaussian``; ``proportional`` builds its allocator
        and scorer per call from the configuration with the two factories.
        ``scorer_factory`` is called as ``(fps, scoring_config, frame_period=...)``
        (see :class:`~video_captioning.preprocessing.sampling.activity.ScorerFactory`),
        with the reader's ``nominal_fps`` as the frame period when it has one."""
        self.reader = reader or FFmpegReader()
        self.detector_factory = detector_factory
        self.allocator = allocator or GaussianAllocator()
        self.scorer_factory = scorer_factory
        self.proportional_factory = proportional_factory

    def sample(self, video_path: Path, config: PreprocessingConfig) -> SampledFrames:
        if config.sampling.allocation.method == "proportional":
            return self._sample_proportional(video_path, config)
        return self._sample_gaussian(video_path, config)

    def _sample_gaussian(self, video_path: Path, config: PreprocessingConfig) -> SampledFrames:
        randomness = SamplingRandom.from_seed(config.sampling.seed)
        max_frames = config.sampling.max_frames

        metadata = self.reader.probe(video_path)
        native_fps = _effective_fps(metadata.fps, metadata.duration_sec, metadata.frame_count)
        scan = self._scan(
            video_path, config, metadata, native_fps, randomness, image_budget=max_frames
        )
        if scan.decoded == 0:
            raise PreprocessingError(f"No frames could be extracted from {video_path}")

        times = presentation_times(scan.times, native_fps)
        metadata = _decoded_metadata(metadata, times, native_fps)
        duration = metadata.duration_sec
        important, background = scan.important, scan.background
        if constant_rate_times(scan.times, native_fps) is None:
            important = [replace(mark, timestamp=float(times[mark.index])) for mark in important]
            background = [replace(mark, timestamp=float(times[mark.index])) for mark in background]

        marks = {mark.index: mark for mark in (*background, *important)}
        budget = AllocationBudget(max_frames, config.sampling.context_frames)
        indices = self.allocator.allocate(
            GaussianCandidates(important, background, duration), budget, randomness
        )
        selected = [marks[index] for index in check_allocation(indices, budget, marks)]
        if not selected:
            raise PreprocessingError("No frames selected for grid.")

        images = scan.images
        if images is None:
            images = self._decode_selected(
                video_path, config, metadata, selected, scan.times, native_fps
            )
        frames = [
            Frame(index=mark.index, timestamp=mark.timestamp, image=images[mark.index], score=mark.score)
            for mark in selected
        ]
        return SampledFrames(metadata=metadata, frames=frames)

    def _sample_proportional(self, video_path: Path, config: PreprocessingConfig) -> SampledFrames:
        sampling = config.sampling
        if sampling.max_frames is None:  # the config validator rejects this already
            raise PreprocessingError("proportional allocation needs a finite max_frames")
        budget = AllocationBudget(sampling.max_frames, sampling.context_frames)

        metadata = self.reader.probe(video_path)
        native_fps = _effective_fps(metadata.fps, metadata.duration_sec, metadata.frame_count)
        scan = self._scan_activity(video_path, config, metadata, native_fps, budget.max_frames)
        timeline = scan.timeline
        if len(timeline) == 0:
            raise PreprocessingError(f"No frames could be extracted from {video_path}")
        metadata = _decoded_metadata(metadata, timeline.timestamps, native_fps)

        allocator = self.proportional_factory(sampling.allocation)
        indices = allocator.allocate(timeline, budget, SamplingRandom.from_seed(None))
        selected = check_allocation(indices, budget, range(len(timeline)))
        if not selected:
            raise PreprocessingError("No frames selected for grid.")
        marks = [
            FrameMark(
                index=index,
                timestamp=float(timeline.timestamps[index]),
                score=float(timeline.activity[index]),
            )
            for index in selected
        ]

        images = scan.images
        if images is None:
            images = self._decode_selected(
                video_path, config, metadata, marks, scan.clock_times, native_fps
            )
        frames = [
            Frame(index=mark.index, timestamp=mark.timestamp, image=images[mark.index], score=mark.score)
            for mark in marks
        ]
        return SampledFrames(metadata=metadata, frames=frames)

    def _scan_activity(
        self,
        video_path: Path,
        config: PreprocessingConfig,
        metadata: VideoMetadata,
        native_fps: float,
        image_budget: int,
    ) -> _ActivityScan:
        """Pass 1 for ``proportional``: activity of every frame; the frames
        themselves only while all of them fit ``image_budget``."""
        nominal = getattr(self.reader, "nominal_fps", None)
        nominal_fps = nominal(video_path) if nominal is not None else 0.0
        scorer = self.scorer_factory(
            native_fps,
            config.sampling.scoring_config,
            frame_period=1.0 / nominal_fps if nominal_fps > 0 else None,
        )
        clock = PresentationClock(native_fps)
        images: dict[int, np.ndarray] | None = {}
        frames = _timed_frames(self.reader, video_path, config, metadata)
        with closing(frames):
            for index, (pts, image) in enumerate(frames):
                scorer.update(image, clock.next(pts))
                if images is not None:
                    if index < image_budget:
                        images[index] = image
                    else:
                        images = None  # longer than the budget: decode the selection again
                del image
        return _ActivityScan(
            timeline=scorer.finish(), images=images, clock_times=np.asarray(clock.times)
        )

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

        clock = PresentationClock(native_fps)
        frames = _timed_frames(self.reader, video_path, config, metadata)
        with closing(frames):
            for index, (pts, image) in enumerate(frames):
                decoded = index + 1
                clock.next(pts)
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

        return _Scan(
            important=important,
            background=background,
            decoded=decoded,
            images=images,
            times=np.asarray(clock.times),
        )

    def _decode_selected(
        self,
        video_path: Path,
        config: PreprocessingConfig,
        metadata: VideoMetadata,
        selected: list[FrameMark],
        first_pass_times: np.ndarray,
        native_fps: float,
    ) -> dict[int, np.ndarray]:
        """Pass 2: decode again, keep only the selected frames, stop after the last.

        Every frame up to the last selected one must have the presentation time
        pass 1 measured, so an image can never be paired with another frame's time.
        """
        wanted = {mark.index for mark in selected}
        last = max(wanted)
        images: dict[int, np.ndarray] = {}
        clock = PresentationClock(native_fps)
        frames = _timed_frames(self.reader, video_path, config, metadata)
        with closing(frames):
            for index, (pts, image) in enumerate(frames):
                time = clock.next(pts)
                if index >= len(first_pass_times) or not math.isclose(
                    time, float(first_pass_times[index]), rel_tol=1e-9, abs_tol=1e-6
                ):
                    raise PreprocessingError(
                        f"Second decoding pass of {video_path.name} returned other frame times "
                        "than the first"
                    )
                if index in wanted:
                    images[index] = image
                if index >= last:
                    break
        if len(images) != len(wanted):
            raise PreprocessingError(
                f"Second decoding pass of {video_path.name} returned fewer frames than the first"
            )
        return images
