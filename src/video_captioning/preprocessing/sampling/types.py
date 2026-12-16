from __future__ import annotations

from dataclasses import dataclass

from video_captioning.preprocessing.types import Frame, VideoMetadata


@dataclass
class SampledFrames:
    """Frames chosen by a sampler, in chronological order, with the video metadata."""

    metadata: VideoMetadata
    frames: list[Frame]
