"""Benchmark report records and aggregates.

Task records hold ids, statuses, stage timings and counts only: no video
URL, no file path (``metrics.video.path`` is dropped), no raw error text
(only the error category before the first ``:``), no unknown style names
(unrecognized caption styles are recorded as ``<unknown>``), no prompts and,
unless asked for, no caption text.

Aggregates state their denominators. A stage's statistics cover only the
tasks that have a measurement for it (``n``); tasks that failed before it
are counted separately and never enter as zeros. Medians and p95 use the
nearest-rank method on the measured values.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from video_captioning.inference import list_caption_styles
from video_captioning.pipeline import PreprocessOutcome, TaskOutcome

UNKNOWN_STYLE = "<unknown>"
PREPROCESS_TIMINGS = ("fetch_s", "preprocess_s", "total_s")
FULL_TIMINGS = ("fetch_s", "preprocess_s", "analysis_s", "captions_s", "total_s")
COUNTS = ("sampled_count", "post_pruned_count", "image_count")
VIDEO_FIELDS = ("duration_sec", "fps", "frame_count", "width", "height")


def error_category(message: str | None) -> str | None:
    """``DownloadError`` from ``DownloadError: HTTP 403``; the detail is dropped."""
    if not message:
        return None
    if message.startswith("No caption client configured for style "):
        return "No caption client configured for style"
    return message.split(":", 1)[0].strip()[:80] or None


def _metrics_record(metrics: Any, timings: Sequence[str]) -> dict[str, Any]:
    record: dict[str, Any] = {name: getattr(metrics, name) for name in timings}
    record.update({name: getattr(metrics, name) for name in COUNTS})
    record["upload_mode"] = metrics.upload_mode
    record["selected_frames"] = len(metrics.frame_timestamps)
    record["video"] = {name: getattr(metrics.video, name) for name in VIDEO_FIELDS}
    return record


def preprocess_record(outcome: PreprocessOutcome) -> dict[str, Any]:
    record: dict[str, Any] = {
        "task_id": outcome.task_id,
        "status": outcome.status,
        "failed_stage": outcome.failed_stage,
        "error": error_category(outcome.error),
    }
    if outcome.metrics is not None:
        record["metrics"] = _metrics_record(outcome.metrics, PREPROCESS_TIMINGS)
    return record


def full_record(outcome: TaskOutcome, *, include_captions: bool = False) -> dict[str, Any]:
    result = outcome.result
    known_styles = frozenset(list_caption_styles())
    captions = []
    for caption in result.captions:
        style = caption.style if caption.style in known_styles else UNKNOWN_STYLE
        entry: dict[str, Any] = {"style": style, "ok": caption.text is not None}
        if caption.text is not None:
            entry["chars"] = len(caption.text)
            if include_captions:
                entry["text"] = caption.text
        else:
            entry["error"] = error_category(caption.error)
        captions.append(entry)
    record: dict[str, Any] = {
        "task_id": result.task_id,
        "status": result.status,
        "failed_stage": outcome.failed_stage,
        "error": error_category(result.error),
        "captions": captions,
    }
    if outcome.metrics is not None:
        record["metrics"] = _metrics_record(outcome.metrics, FULL_TIMINGS)
    return record


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float:
    rank = max(1, math.ceil(percentile / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def describe(values: Iterable[float]) -> dict[str, Any] | None:
    """``n``, mean, median, p95 and max of the measured values; ``None`` without any."""
    ordered = sorted(values)
    if not ordered:
        return None
    return {
        "n": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 4),
        "median": nearest_rank(ordered, 50),
        "p95": nearest_rank(ordered, 95),
        "max": ordered[-1],
    }


def summarize(records: Sequence[Mapping[str, Any]], wall_s: float, timings: Sequence[str]) -> dict[str, Any]:
    """Counts, per-stage statistics and throughput of the records of one or more runs."""
    measured = [r["metrics"] for r in records if "metrics" in r]
    statuses = Counter(r["status"] for r in records)
    failed_stages = Counter(r["failed_stage"] for r in records if r.get("failed_stage"))
    return {
        "tasks": len(records),
        "with_metrics": len(measured),
        "without_metrics": len(records) - len(measured),
        "status": dict(sorted(statuses.items())),
        "failed_stage": dict(sorted(failed_stages.items())),
        "wall_s": round(wall_s, 4),
        "throughput": {
            "tasks_per_s": round(len(records) / wall_s, 4) if wall_s > 0 else None,
            "measured_tasks_per_s": round(len(measured) / wall_s, 4) if wall_s > 0 else None,
            "denominator": "wall_s of the runs",
        },
        "timings_s": {name: describe(m[name] for m in measured if name in m) for name in timings},
        "counts": {name: describe(m[name] for m in measured) for name in (*COUNTS, "selected_frames")},
    }
