"""Fixed-rate sampling with OpenCV: every ``round(native_fps / fps)``-th frame."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

from video_captioning.preprocessing.readers.opencv import OpenCVReader
from video_captioning.preprocessing.sampling.types import SampledFrames
from video_captioning.preprocessing.types import Frame, PreprocessingError, VideoMetadata

# Imported for annotations only: the config module imports the sampling package.
if TYPE_CHECKING:
    from video_captioning.preprocessing.config import PreprocessingConfig


def _effective_fps(metadata: VideoMetadata) -> float:
    if metadata.fps > 0:
        return metadata.fps
    if metadata.duration_sec > 0 and metadata.frame_count > 0:
        return metadata.frame_count / metadata.duration_sec
    return 0.0


class UniformSampler:
    """Seeks directly to the target frames when the frame count is known and the step
    is larger than one; otherwise decodes sequentially and keeps every step-th frame.
    At most ``sampling.max_frames`` frames are read."""

    def __init__(self, reader: OpenCVReader | None = None) -> None:
        self.reader = reader or OpenCVReader()

    def sample(self, video_path: Path, config: PreprocessingConfig) -> SampledFrames:
        target_fps = config.sampling.fps
        max_frames = config.sampling.max_frames
        max_dim = config.reading.max_dim

        metadata = self.reader.probe(video_path)
        native_fps = _effective_fps(metadata)
        if native_fps <= 0:
            raise PreprocessingError(f"Could not determine fps for {video_path}")
        step = max(1, round(native_fps / target_fps))

        frames: list[Frame] = []
        if step > 1 and metadata.frame_count > 0:
            targets = list(range(0, metadata.frame_count, step))
            if max_frames is not None:
                targets = targets[:max_frames]
            with closing(self.reader.read_at(video_path, targets, max_dim=max_dim)) as seeked:
                for frame_index, image in seeked:
                    frames.append(
                        Frame(index=len(frames), timestamp=frame_index / native_fps, image=image)
                    )
        else:
            with closing(self.reader.iter_frames(video_path, max_dim=max_dim, step=step)) as decoded:
                for frame_index, image in decoded:
                    frames.append(
                        Frame(index=len(frames), timestamp=frame_index / native_fps, image=image)
                    )
                    if max_frames is not None and len(frames) >= max_frames:
                        break

        if not frames:
            raise PreprocessingError(f"No frames could be extracted from {video_path}")
        return SampledFrames(metadata=metadata, frames=frames)
