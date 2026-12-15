"""Turn a local video file into the encoded images a VLM receives."""

from __future__ import annotations

import gc
from pathlib import Path

import structlog

from video_captioning.preprocessing.config import PreprocessingConfig
from video_captioning.preprocessing.encoding import encode_frames
from video_captioning.preprocessing.pruning import AbsDiffPruner, FramePruner
from video_captioning.preprocessing.sampling.adaptive import AdaptiveSampler
from video_captioning.preprocessing.sampling.uniform import UniformSampler
from video_captioning.preprocessing.types import PreprocessedVideo, PreprocessingError

log = structlog.get_logger(__name__)


class VideoProcessor:
    """Read -> sample -> (prune) -> encode, configured by :class:`PreprocessingConfig`.

    Needs no API keys or network access. ``uniform`` sampling uses OpenCV; ``adaptive``
    sampling (``gaussian`` or ``proportional`` allocation, both in at most two
    decoding passes) needs ``ffmpeg`` and ``ffprobe`` on ``PATH``. Samplers and the pruner can
    be injected, e.g. to use fake readers in tests.
    """

    def __init__(
        self,
        config: PreprocessingConfig | None = None,
        *,
        uniform_sampler: UniformSampler | None = None,
        adaptive_sampler: AdaptiveSampler | None = None,
        pruner: FramePruner | None = None,
    ) -> None:
        self.config = config or PreprocessingConfig()
        self.uniform_sampler = uniform_sampler or UniformSampler()
        self.adaptive_sampler = adaptive_sampler or AdaptiveSampler()
        self.pruner = pruner or AbsDiffPruner(threshold=self.config.pruning.threshold)

    def process(self, video_path: str | Path, *, task_id: str | None = None) -> PreprocessedVideo:
        """Process one file. Every failure is raised as :class:`PreprocessingError`."""
        path = Path(video_path)
        if not path.is_file():
            raise PreprocessingError(f"Video file not found: {path}")
        try:
            return self._process(path, task_id or path.stem)
        except PreprocessingError:
            raise
        except Exception as error:
            # Decoder/IO failures of one video must not abort a batch or benchmark run.
            raise PreprocessingError(
                f"{type(error).__name__} while preprocessing {path.name}"
            ) from error

    def _process(self, path: Path, task_id: str) -> PreprocessedVideo:
        config = self.config
        log.info(
            "preprocessing_started",
            task_id=task_id,
            method=config.sampling.method,
            allocation=(
                config.sampling.allocation.method if config.sampling.method == "adaptive" else None
            ),
            max_dim=config.reading.max_dim,
            max_frames=config.sampling.max_frames,
            upload_mode=config.encoding.upload_mode,
        )

        if config.sampling.method == "uniform":
            sampled = self.uniform_sampler.sample(path, config)
            sampled_count = len(sampled.frames)
            frames = self.pruner.prune(sampled.frames)
        else:
            sampled = self.adaptive_sampler.sample(path, config)
            sampled_count = len(sampled.frames)
            frames = sampled.frames
        sampled.frames = []

        timestamps = [frame.timestamp for frame in frames]
        grids, frames_b64 = encode_frames(frames, config.encoding)
        post_pruned_count = len(frames)
        frames.clear()
        gc.collect()

        log.info(
            "preprocessing_complete",
            task_id=task_id,
            duration_sec=sampled.metadata.duration_sec,
            sampled_count=sampled_count,
            post_pruned_count=post_pruned_count,
            num_grids=len(grids),
            num_frames=len(frames_b64),
        )
        return PreprocessedVideo(
            upload_mode=config.encoding.upload_mode,
            metadata=sampled.metadata,
            sampled_count=sampled_count,
            post_pruned_count=post_pruned_count,
            frame_timestamps=timestamps,
            grids=grids,
            frames_b64=frames_b64,
        )


def process_video(
    video_path: str | Path,
    config: PreprocessingConfig | None = None,
    *,
    task_id: str | None = None,
) -> PreprocessedVideo:
    """Module-level helper (picklable for process pools): ``VideoProcessor(config).process``."""
    return VideoProcessor(config).process(video_path, task_id=task_id)
