"""Video preprocessing: read and downscale, sample, prune and encode frames.

    from video_captioning.preprocessing import PreprocessingConfig, VideoProcessor

    result = VideoProcessor(PreprocessingConfig()).process("videos/v1.mp4")

Needs no API keys. See :mod:`video_captioning.preprocessing.config` for the settings.
"""

from video_captioning.preprocessing.config import (
    EncodingConfig,
    GaussianAllocation,
    PreprocessingConfig,
    ProportionalAllocation,
    PruningConfig,
    ReadingConfig,
    SamplingConfig,
    SamplingMethod,
    UploadMode,
)
from video_captioning.preprocessing.encoding import encode_frames
from video_captioning.preprocessing.processor import VideoProcessor, process_video
from video_captioning.preprocessing.pruning import AbsDiffPruner, FramePruner
from video_captioning.preprocessing.readers import FFmpegReader, OpenCVReader
from video_captioning.preprocessing.sampling import AdaptiveSampler, SampledFrames, UniformSampler
from video_captioning.preprocessing.types import (
    Frame,
    GridImage,
    PreprocessedVideo,
    PreprocessingError,
    VideoMetadata,
)

__all__ = [
    "AbsDiffPruner",
    "AdaptiveSampler",
    "EncodingConfig",
    "FFmpegReader",
    "Frame",
    "FramePruner",
    "GaussianAllocation",
    "GridImage",
    "OpenCVReader",
    "PreprocessedVideo",
    "PreprocessingConfig",
    "PreprocessingError",
    "ProportionalAllocation",
    "PruningConfig",
    "ReadingConfig",
    "SampledFrames",
    "SamplingConfig",
    "SamplingMethod",
    "UniformSampler",
    "UploadMode",
    "VideoMetadata",
    "VideoProcessor",
    "encode_frames",
    "process_video",
]
