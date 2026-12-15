"""Video readers. Both probe metadata and downscale frames to ``max_dim`` while reading."""

from video_captioning.preprocessing.readers.ffmpeg import FFmpegReader, ensure_ffmpeg
from video_captioning.preprocessing.readers.opencv import OpenCVReader
from video_captioning.preprocessing.readers.scaling import resize_max_dim, scaled_dims

__all__ = ["FFmpegReader", "OpenCVReader", "ensure_ffmpeg", "resize_max_dim", "scaled_dims"]
