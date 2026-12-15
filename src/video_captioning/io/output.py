import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

log = structlog.get_logger(__name__)

DEFAULT_OUTPUT_DIR = "output"


def resolve_output_dir(output_dir: str | Path | None = None) -> Path:
    """Resolve the output directory, defaulting to `output/`."""
    return Path(output_dir or DEFAULT_OUTPUT_DIR)


def write_json(data: Any, path: Path) -> None:
    """Write the pipeline's JSON representation to the given path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_output(
    data: list[dict],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    filename_prefix: str = "results",
) -> Path:
    """Write a list of dictionaries to a single timestamped JSON file.

    Creates `output_dir` if it does not exist. The entire list is written
    into one file named `{filename_prefix}_YYYYMMDD_HHMMSS.json`.
    """
    directory = resolve_output_dir(output_dir)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = directory / f"{filename_prefix}_{timestamp}.json"

    log.info("writing_output", path=str(output_path), count=len(data))

    write_json(data, output_path)

    log.info("output_written", path=str(output_path))
    return output_path
