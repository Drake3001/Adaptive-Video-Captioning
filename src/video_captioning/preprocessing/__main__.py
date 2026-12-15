"""Run naive preprocessing for one local video and print a short summary."""

import sys

from video_captioning.preprocessing.api import preprocess
from video_captioning.preprocessing.types import PreprocessingError


def cli() -> None:
    if len(sys.argv) < 3:
        print("usage: python -m video_captioning.preprocessing <task_id> <video_path>")
        sys.exit(1)
    task_id, path = sys.argv[1:3]
    try:
        result = preprocess(task_id, path)
    except PreprocessingError as error:
        print(f"{task_id}: FAILED - {error}")
        sys.exit(1)
    meta = result.metadata
    print(
        f"{task_id}: {result.post_pruned_count} frames -> {len(result.grids)} grids, "
        f"duration={meta.duration_sec:.1f}s, size={meta.width}x{meta.height}"
    )


if __name__ == "__main__":
    cli()
