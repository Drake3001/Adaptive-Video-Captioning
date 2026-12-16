"""Benchmarks of the caption pipeline, run from a source checkout.

Not part of the installed package. They use only the public API of
``video_captioning`` (``Pipeline``, ``PipelineConfig``, ``storage``)::

    uv run python -m benchmarks.run --help
    uv run python -m benchmarks.show output/benchmarks/<report>.json
"""
