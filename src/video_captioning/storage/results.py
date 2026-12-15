"""Write results and reports as JSON."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from video_captioning.schemas import VideoResult, dump_results


def write_json(data: Any, path: str | Path) -> Path:
    """Write ``data`` as indented UTF-8 JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


def write_results(results: Sequence[VideoResult], path: str | Path) -> Path:
    """Write results in the public output format (unset ``text``/``error`` omitted)."""
    return write_json(dump_results(results), path)
