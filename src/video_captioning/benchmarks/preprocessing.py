"""
Timing benchmark for the preprocessing pipeline.

Reads tasks from a JSON file, optionally downloads videos renamed to
task ids, then preprocesses each video sequentially while measuring
per-phase timings. Writes a JSON report under output/processing/.

Usage:
    uv run bench-preprocessing
    uv run bench-preprocessing --tasks input/tasks.json --skip_download=True
    uv run bench-preprocessing --fps 2 --max_dim 384 --prune_threshold 8
"""

from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import fire
import structlog

from video_captioning.cli_logging import configure_cli_logging
from video_captioning.schemas import VideoTask, require_valid_tasks
from video_captioning.pipeline.errors import public_error
from video_captioning.storage import VideoStore, read_tasks

from video_captioning.preprocessing import (
    PreprocessingConfig,
    PreprocessingError,
    SamplingMethod,
    VideoProcessor,
)
from video_captioning.preprocessing.config import (
    DEFAULT_GRID_COLS,
    DEFAULT_GRID_ROWS,
    DEFAULT_MAX_DIM,
    DEFAULT_MAX_FRAMES,
    DEFAULT_PRUNE_THRESHOLD,
    DEFAULT_TARGET_FPS,
)

log = structlog.get_logger(__name__)

DEFAULT_TASKS_PATH = Path("input/tasks.json")
DEFAULT_VIDEOS_DIR = Path("videos")
DEFAULT_OUTPUT_DIR = Path("output")
BENCH_SUBDIR = "processing"


def benchmark_preprocessing_config(
    method: SamplingMethod,
    *,
    fps: float = DEFAULT_TARGET_FPS,
    max_dim: int = DEFAULT_MAX_DIM,
    prune_threshold: float = DEFAULT_PRUNE_THRESHOLD,
    grid_cols: int = DEFAULT_GRID_COLS,
    grid_rows: int = DEFAULT_GRID_ROWS,
    max_frames: int | None = DEFAULT_MAX_FRAMES,
) -> PreprocessingConfig:
    """Validated preprocessing settings from the benchmark command-line flags."""
    return PreprocessingConfig.model_validate({
        "reading": {"max_dim": max_dim},
        "sampling": {"method": method, "fps": fps, "max_frames": max_frames},
        "pruning": {"threshold": prune_threshold},
        "encoding": {"grid_cols": grid_cols, "grid_rows": grid_rows},
    })


def _write_report(output_dir: Path, report: dict) -> Path:
    bench_dir = output_dir / BENCH_SUBDIR
    bench_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = bench_dir / f"bench_{timestamp}.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return report_path


def _b64_sizes(grids_b64: list[str]) -> dict:
    per_grid = []
    total_b64 = 0
    total_decoded = 0
    for i, s in enumerate(grids_b64):
        b64_bytes = len(s)
        padding = s.count("=")
        decoded_bytes = (len(s) * 3) // 4 - padding
        per_grid.append(
            {
                "grid_index": i,
                "b64_bytes": b64_bytes,
                "b64_kb": round(b64_bytes / 1024, 2),
                "decoded_bytes": decoded_bytes,
                "decoded_kb": round(decoded_bytes / 1024, 2),
            }
        )
        total_b64 += b64_bytes
        total_decoded += decoded_bytes
    n = len(grids_b64)
    return {
        "per_grid": per_grid,
        "total_b64_bytes": total_b64,
        "total_b64_kb": round(total_b64 / 1024, 2),
        "total_decoded_bytes": total_decoded,
        "total_decoded_kb": round(total_decoded / 1024, 2),
        "avg_b64_bytes": round(total_b64 / n) if n else 0,
    }


def process_task(
    task: VideoTask,
    videos_dir: Path,
    skip_download: bool,
    fps: float,
    max_dim: int,
    prune_threshold: float,
    grid_cols: int,
    grid_rows: int,
    max_frames: int | None,
) -> dict:
    task_id = task.task_id
    t0 = time.perf_counter()

    video_path = VideoStore(videos_dir, download=not skip_download).fetch(task)
    t1 = time.perf_counter()

    config = benchmark_preprocessing_config(
        "uniform",
        fps=fps,
        max_dim=max_dim,
        prune_threshold=prune_threshold,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        max_frames=max_frames,
    )
    result = VideoProcessor(config).process(video_path, task_id=task_id)
    t2 = time.perf_counter()

    gc.collect()
    t3 = time.perf_counter()

    meta = result.metadata
    return {
        "task_id": task_id,
        "video_path": str(video_path),
        "metadata": {
            "duration_sec": meta.duration_sec,
            "fps": meta.fps,
            "frame_count": meta.frame_count,
            "width": meta.width,
            "height": meta.height,
            "resolution": f"{meta.width}x{meta.height}",
        },
        "counts": {
            "sampled": result.sampled_count,
            "post_pruned": result.post_pruned_count,
            "grids": len(result.grids_b64),
        },
        "base64_sizes": _b64_sizes(result.grids_b64),
        "timings_s": {
            "resolve_video": round(t1 - t0, 4),
            "preprocess": round(t2 - t1, 4),
            "cleanup": round(t3 - t2, 4),
            "total": round(t3 - t0, 4),
        },
        "status": "ok",
    }


def main(
    tasks: str = str(DEFAULT_TASKS_PATH),
    videos_dir: str = str(DEFAULT_VIDEOS_DIR),
    output_dir: str = str(DEFAULT_OUTPUT_DIR),
    fps: float = DEFAULT_TARGET_FPS,
    max_dim: int = DEFAULT_MAX_DIM,
    prune_threshold: float = DEFAULT_PRUNE_THRESHOLD,
    grid_cols: int = DEFAULT_GRID_COLS,
    grid_rows: int = DEFAULT_GRID_ROWS,
    max_frames: int | None = DEFAULT_MAX_FRAMES,
    skip_download: bool = False,
    runs: int = 1,
) -> None:
    """Benchmark preprocessing for all tasks in a JSON file."""
    configure_cli_logging()

    if runs < 1:
        raise ValueError("runs must be >= 1")

    tasks_path = Path(tasks)
    videos_path = Path(videos_dir)
    out_path = Path(output_dir)

    task_list = require_valid_tasks(read_tasks(tasks_path))
    params = {
        "tasks": str(tasks_path),
        "videos_dir": str(videos_path),
        "output_dir": str(out_path),
        "fps": fps,
        "max_dim": max_dim,
        "prune_threshold": prune_threshold,
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "max_frames": max_frames,
        "skip_download": skip_download,
        "runs": runs,
    }

    log.info("benchmark_started", **params, num_tasks=len(task_list))

    all_runs: list[dict] = []
    for run_idx in range(runs):
        run_results: list[dict] = []
        for task in task_list:
            try:
                result = process_task(
                    task,
                    videos_path,
                    skip_download,
                    fps,
                    max_dim,
                    prune_threshold,
                    grid_cols,
                    grid_rows,
                    max_frames,
                )
            except (PreprocessingError, KeyError, FileNotFoundError, OSError) as exc:
                result = {
                    "task_id": task.task_id,
                    "status": "failed",
                    "error": public_error(exc),
                }
                log.error("task_failed", task_id=result["task_id"], error=public_error(exc))

            run_results.append(result)
            if result.get("status") == "ok":
                log.info(
                    "task_complete",
                    run=run_idx + 1,
                    runs=runs,
                    task_id=result["task_id"],
                    total_s=result["timings_s"]["total"],
                    sampled=result["counts"]["sampled"],
                    post_pruned=result["counts"]["post_pruned"],
                    grids=result["counts"]["grids"],
                    total_b64_kb=result["base64_sizes"]["total_b64_kb"],
                )

        all_runs.append({"run": run_idx + 1, "tasks": run_results})

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "params": params,
        "runs": all_runs,
    }

    if runs == 1:
        report["tasks"] = all_runs[0]["tasks"]

    report_path = _write_report(out_path, report)
    log.info("benchmark_report_written", path=str(report_path))


def cli() -> None:
    fire.Fire(main)


if __name__ == "__main__":
    cli()
