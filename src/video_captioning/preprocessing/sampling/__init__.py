"""Frame selection: fixed-rate ``uniform`` (OpenCV) or change-based ``adaptive`` (FFmpeg).

Adaptive sampling is split into streaming scoring and budget allocation on
lightweight per-frame metadata (``allocation``). The default ``gaussian``
allocation uses the change detector; with ``sampling.allocation.method:
proportional``, ``activity`` provides the per-frame activity signal and
``proportional`` the allocator that spreads a frame budget over time by it.
"""

from video_captioning.preprocessing.sampling.activity import (
    ActivityScorer,
    ActivityScoringConfig,
    ActivityTimeline,
)
from video_captioning.preprocessing.sampling.adaptive import AdaptiveSampler
from video_captioning.preprocessing.sampling.allocation import (
    AllocationBudget,
    AllocationError,
    FrameAllocator,
    FrameMark,
    GaussianAllocator,
    GaussianCandidates,
    SamplingRandom,
)
from video_captioning.preprocessing.sampling.change_detector import DetectorState
from video_captioning.preprocessing.sampling.proportional import (
    ActivitySignal,
    ProportionalAllocationConfig,
    ProportionalAllocator,
)
from video_captioning.preprocessing.sampling.types import SampledFrames
from video_captioning.preprocessing.sampling.uniform import UniformSampler

__all__ = [
    "ActivityScorer",
    "ActivitySignal",
    "ActivityScoringConfig",
    "ActivityTimeline",
    "AdaptiveSampler",
    "AllocationBudget",
    "AllocationError",
    "DetectorState",
    "FrameAllocator",
    "FrameMark",
    "GaussianAllocator",
    "GaussianCandidates",
    "ProportionalAllocationConfig",
    "ProportionalAllocator",
    "SampledFrames",
    "SamplingRandom",
    "UniformSampler",
]
