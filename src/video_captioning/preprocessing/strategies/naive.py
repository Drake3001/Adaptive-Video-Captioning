"""Fixed-rate OpenCV sampling with near-duplicate pruning."""

from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
import structlog

from video_captioning.preprocessing.encoding import frames_to_b64_list, frames_to_grid_b64
from video_captioning.preprocessing.options import (
    DEFAULT_MAX_DIM,
    DEFAULT_MAX_FRAMES,
    DEFAULT_TARGET_FPS,
    PreprocessOptions,
)
from video_captioning.preprocessing.strategies.pruning import AbsDiffPruner, FramePruner
from video_captioning.preprocessing.types import (
    Frame,
    PreprocessedVideo,
    PreprocessingError,
    VideoMetadata,
    metric,
)

log = structlog.get_logger(__name__)


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------

def read_metadata(video_path: Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise PreprocessingError(f"Could not open video: {video_path}")
    try:
        fps = metric(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(metric(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(metric(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(metric(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        duration = frame_count / fps if fps > 0 else 0.0
        return VideoMetadata(
            path=str(video_path),
            duration_sec=duration,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
        )
    finally:
        cap.release()


# --------------------------------------------------------------------------
# Resizing
# --------------------------------------------------------------------------

def _resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image
    scale = max_dim / float(longest)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _effective_fps(metadata: VideoMetadata) -> float:
    if metadata.fps > 0:
        return metadata.fps
    if metadata.duration_sec > 0 and metadata.frame_count > 0:
        return metadata.frame_count / metadata.duration_sec
    return 0.0


# --------------------------------------------------------------------------
# Sample + downscale (single OpenCV pass)
# --------------------------------------------------------------------------

def sample_and_downscale(
    video_path: Path,
    fps: float = DEFAULT_TARGET_FPS,
    max_dim: int = DEFAULT_MAX_DIM,
    max_frames: int | None = DEFAULT_MAX_FRAMES,
) -> tuple[VideoMetadata, list[Frame]]:
    """Sample frames at target fps and downscale in a single cv2 decode pass."""
    metadata = read_metadata(video_path)
    native_fps = _effective_fps(metadata)
    if native_fps <= 0:
        raise PreprocessingError(f"Could not determine fps for {video_path}")

    if fps <= 0:
        raise PreprocessingError("target fps must be positive")

    step = max(1, round(native_fps / fps))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise PreprocessingError(f"Could not open video for sampling: {video_path}")

    frames: list[Frame] = []
    try:
        if step > 1 and metadata.frame_count > 0:
            target_indices = []
            curr_idx = 0
            while curr_idx < metadata.frame_count:
                target_indices.append(curr_idx)
                curr_idx += step
                if max_frames is not None and len(target_indices) >= max_frames:
                    break

            for target_idx in target_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ok, img = cap.read()
                if not ok or img is None:
                    break
                ts = target_idx / native_fps
                frames.append(
                    Frame(
                        index=len(frames),
                        timestamp=ts,
                        image=_resize_max_dim(img, max_dim),
                    )
                )
        else:
            idx = 0
            while True:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                if idx % step == 0:
                    ts = idx / native_fps
                    frames.append(
                        Frame(
                            index=len(frames),
                            timestamp=ts,
                            image=_resize_max_dim(img, max_dim),
                        )
                    )
                    if max_frames is not None and len(frames) >= max_frames:
                        break
                idx += 1
    finally:
        cap.release()

    if not frames:
        raise PreprocessingError(f"No frames could be extracted from {video_path}")

    return metadata, frames


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def preprocess_naive(
    task_id: str,
    video_path: Path,
    options: PreprocessOptions,
    *,
    pruner: FramePruner | None = None,
) -> PreprocessedVideo:
    """Full pipeline: sample+downscale -> prune -> in-memory base64 grids or frames."""
    if not video_path.is_file():
        raise PreprocessingError(f"Video file not found: {video_path}")

    log.info(
        "preprocessing_started",
        task_id=task_id,
        path=str(video_path),
        fps=options.fps,
        max_dim=options.max_dim,
        prune_threshold=options.prune_threshold,
        grid_cols=options.grid_cols,
        grid_rows=options.grid_rows,
        upload_mode=options.upload_mode,
    )

    metadata, sampled = sample_and_downscale(
        video_path,
        fps=options.fps,
        max_dim=options.max_dim,
        max_frames=options.max_frames,
    )
    sampled_count = len(sampled)

    pruner = pruner or AbsDiffPruner(threshold=options.prune_threshold)
    post_pruned = pruner.prune(sampled)
    sampled.clear()
    post_pruned_count = len(post_pruned)
    timestamps = [f.timestamp for f in post_pruned]

    if options.upload_mode == "frames":
        frames_b64 = frames_to_b64_list(post_pruned)
        grids = []
    else:
        frames_b64 = []
        grids = frames_to_grid_b64(post_pruned, cols=options.grid_cols, rows=options.grid_rows)

    post_pruned.clear()
    gc.collect()

    log.info(
        "preprocessing_complete",
        task_id=task_id,
        duration_sec=metadata.duration_sec,
        sampled_count=sampled_count,
        post_pruned_count=post_pruned_count,
        num_grids=len(grids),
        num_frames=len(frames_b64),
        upload_mode=options.upload_mode,
    )

    return PreprocessedVideo(
        upload_mode=options.upload_mode,
        metadata=metadata,
        sampled_count=sampled_count,
        post_pruned_count=post_pruned_count,
        grids=grids,
        frame_timestamps=timestamps,
        frames_b64=frames_b64,
    )
