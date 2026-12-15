"""Frame selection: fixed-rate ``uniform`` (OpenCV) or change-based ``adaptive`` (FFmpeg)."""

from video_captioning.preprocessing.sampling.adaptive import AdaptiveSampler
from video_captioning.preprocessing.sampling.change_detector import DetectorState
from video_captioning.preprocessing.sampling.types import SampledFrames
from video_captioning.preprocessing.sampling.uniform import UniformSampler

__all__ = ["AdaptiveSampler", "DetectorState", "SampledFrames", "UniformSampler"]
