"""Preprocess one local video and print a short summary (no API keys needed).

usage: python -m video_captioning.preprocessing <video_path> [uniform|adaptive] [grid|frames]
"""

import sys

from video_captioning.preprocessing import PreprocessingConfig, PreprocessingError, VideoProcessor


def cli() -> None:
    args = sys.argv[1:]
    if not 1 <= len(args) <= 3:
        print(__doc__.strip().splitlines()[-1])
        sys.exit(1)
    path = args[0]
    try:
        config = PreprocessingConfig.model_validate({
            "sampling": {"method": args[1] if len(args) > 1 else "adaptive"},
            "encoding": {"upload_mode": args[2] if len(args) > 2 else "grid"},
        })
        result = VideoProcessor(config).process(path)
    except (PreprocessingError, ValueError) as error:
        print(f"{path}: FAILED - {error}")
        sys.exit(1)
    meta = result.metadata
    print(
        f"{path}: {result.post_pruned_count} frames -> {len(result.grids)} grids / "
        f"{len(result.frames_b64)} frames, duration={meta.duration_sec:.1f}s, "
        f"size={meta.width}x{meta.height}"
    )


if __name__ == "__main__":
    cli()
