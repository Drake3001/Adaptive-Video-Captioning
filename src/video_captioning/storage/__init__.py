"""Local files and downloads: task input, result output and video files.

Nothing here calls models or knows about the pipeline's stages.
"""

from video_captioning.storage.download import (
    DownloadCancelled,
    DownloadError,
    DownloadIncomplete,
    download_video,
)
from video_captioning.storage.results import write_json, write_results
from video_captioning.storage.tasks import read_tasks
from video_captioning.storage.videos import VideoStore, expected_video_path

__all__ = [
    "DownloadCancelled",
    "DownloadError",
    "DownloadIncomplete",
    "VideoStore",
    "download_video",
    "expected_video_path",
    "read_tasks",
    "write_json",
    "write_results",
]
