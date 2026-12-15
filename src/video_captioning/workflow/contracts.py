"""The small interfaces the workflow needs from the inference layer.

The workflow never builds model messages or touches SDK classes; it calls these
two methods. ``video_captioning.inference.VideoAnalyzer`` and ``Captioner``
satisfy them, and tests can pass simple fakes.
"""

from __future__ import annotations

from typing import Protocol

from video_captioning.preprocessing import PreprocessedVideo
from video_captioning.schemas import VideoAnalysis


class Analyzer(Protocol):
    async def analyze(self, video: PreprocessedVideo) -> VideoAnalysis: ...


class CaptionWriter(Protocol):
    def supports(self, style: str) -> bool: ...

    async def caption(self, analysis: VideoAnalysis, style: str) -> str: ...
