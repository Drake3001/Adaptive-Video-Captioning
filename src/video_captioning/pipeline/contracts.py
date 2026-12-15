"""The small interfaces the pipeline needs from its collaborators.

The pipeline never builds model messages, touches SDK classes or opens URLs
itself; it calls these methods. ``video_captioning.inference.VideoAnalyzer``
and ``Captioner`` and ``video_captioning.storage.VideoStore`` satisfy them,
and tests can pass simple fakes.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol

from video_captioning.preprocessing import PreprocessedVideo, PreprocessingConfig
from video_captioning.schemas import VideoAnalysis, VideoTask


class Analyzer(Protocol):
    async def analyze(self, video: PreprocessedVideo) -> VideoAnalysis: ...


class CaptionWriter(Protocol):
    def supports(self, style: str) -> bool: ...

    async def caption(self, analysis: VideoAnalysis, style: str) -> str: ...


class VideoSource(Protocol):
    """Blocking lookup or download of a task's video; runs in a worker thread.

    ``cancel`` is set when the run is cancelled; a long fetch should check it
    and stop without publishing anything.

    The returned path must keep its content until the pipeline is done with
    it. A source may also define ``release(path)``: the pipeline calls it once
    per fetched path after the preprocessing that reads it has ended (also
    after a failure or cancellation), from the event loop, so it must be quick.
    """

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path: ...


class PreprocessFn(Protocol):
    """CPU-bound preprocessing, run in a process pool: it must be picklable
    (a module-level function such as ``video_captioning.preprocessing.process_video``)."""

    def __call__(
        self, video_path: Path, config: PreprocessingConfig, *, task_id: str | None = None
    ) -> PreprocessedVideo: ...
