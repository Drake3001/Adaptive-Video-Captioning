"""Turn a local video into the encoded images expected by a VLM."""

from __future__ import annotations

from pathlib import Path

from video_captioning.preprocessing.options import UPLOAD_MODES, PreprocessOptions
from video_captioning.preprocessing.strategies.naive import preprocess_naive
from video_captioning.preprocessing.strategies.smart import preprocess_smart
from video_captioning.preprocessing.types import PreprocessedVideo, PreprocessingError


def preprocess(
    task_id: str,
    video_path: str | Path,
    *,
    options: PreprocessOptions = PreprocessOptions(),
) -> PreprocessedVideo:
    """Run the selected strategy; all images are encoded in memory."""
    if options.upload_mode not in UPLOAD_MODES:
        raise PreprocessingError(f"Unknown upload mode: {options.upload_mode}")
    path = Path(video_path)
    if options.strategy == "naive":
        return preprocess_naive(task_id, path, options)
    if options.strategy == "smart":
        return preprocess_smart(path, options)
    raise PreprocessingError(f"Unknown preprocessing strategy: {options.strategy}")
