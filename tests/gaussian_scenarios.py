"""Scenarios for the Gaussian (adaptive) selection regression test.

This module uses only the public sampler API that already existed at commit
13a50c6 (``AdaptiveSampler`` with a reader and a detector factory), so the
recorded reference can be produced by running it against an exported copy of
that commit::

    git archive 13a50c6 src | tar -x -C /tmp/ref
    PYTHONPATH=/tmp/ref/src:tests python -c \\
        "import gaussian_scenarios as g, json; print(json.dumps(g.record()))"

Each scenario feeds a scripted detector (flags and scores per frame) into the
sampler and records the decoding passes and the selected frame indices.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from video_captioning.preprocessing import AdaptiveSampler, PreprocessingConfig, VideoMetadata

FPS = 30.0


class CountingReader:
    """Streams ``count`` tiny frames and counts decoding passes."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.passes = 0

    def probe(self, path: Path) -> VideoMetadata:
        return VideoMetadata(path=str(path), duration_sec=self.count / FPS, fps=FPS,
                             frame_count=self.count, width=4, height=4)

    def iter_frames(self, path: Path, *, max_dim: int, metadata: VideoMetadata | None = None):
        self.passes += 1
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        for _ in range(self.count):
            yield image


class ScriptedDetector:
    def __init__(self, flags: list[bool], scores: list[float]) -> None:
        self.flags = flags
        self.scores = scores
        self.position = 0

    def process_frame(self, image) -> tuple[bool, float]:
        index = self.position
        self.position += 1
        return self.flags[index], self.scores[index]


def _flags(pattern: str, count: int, seed: int) -> list[bool]:
    rnd = random.Random(1000 + seed)
    if pattern == "sparse":
        return [i == 0 or rnd.random() < 0.01 for i in range(count)]
    if pattern == "dense":
        return [rnd.random() < 0.3 for _ in range(count)]
    return [i % 250 == 0 for i in range(count)]


def _identical_scores(count: int, seed: int) -> list[float]:
    """The original suite's scores: a fresh generator per frame, so every frame
    gets the same score (kept to stay comparable with earlier records)."""
    return [random.Random(seed * 31 + 5).random() * 100 for _ in range(count)]


def _varied_scores(count: int, seed: int) -> list[float]:
    """One generator per scenario: every frame gets its own score."""
    rnd = random.Random(seed * 31 + 5)
    return [rnd.random() * 100 for _ in range(count)]


def _ranked_peaks(count: int, seed: int) -> tuple[list[bool], list[float]]:
    """Changes every 500 frames, each with a different peak strength, over low
    background scores; the peak ranking decides the Gaussian centres."""
    rnd = random.Random(seed)
    flags = [i % 500 == 0 for i in range(count)]
    scores = [rnd.random() for _ in range(count)]
    strengths = list(range(10, 10 + 10 * (count // 500 + 1), 10))
    rnd.shuffle(strengths)
    for n, index in enumerate(range(0, count, 500)):
        scores[index] = float(strengths[n])
    return flags, scores


def scenarios() -> Iterator[tuple[str, int, list[bool], list[float], int | None, int, int]]:
    """``(key, count, flags, scores, max_frames, context_frames, seed)``."""
    for count in (400, 6000):
        for seed in (0, 7, 123):
            for max_frames in (None, 10, 32):
                for context in (0, 3, 8):
                    for pattern in ("sparse", "dense", "periodic"):
                        key = f"identical/{count}/{seed}/{max_frames}/{context}/{pattern}"
                        yield (key, count, _flags(pattern, count, seed),
                               _identical_scores(count, seed), max_frames, context, seed)
    for count in (400, 6000):
        for seed in (0, 7):
            for max_frames in (None, 10, 32):
                for context in (0, 3):
                    for pattern in ("sparse", "dense", "periodic"):
                        key = f"varied/{count}/{seed}/{max_frames}/{context}/{pattern}"
                        yield (key, count, _flags(pattern, count, seed),
                               _varied_scores(count, seed), max_frames, context, seed)
    for seed in range(6):
        for context in (0, 4):
            flags, scores = _ranked_peaks(6000, seed)
            yield f"peaks/6000/{seed}/24/{context}", 6000, flags, scores, 24, context, seed
    # Finite limit, candidates fit the budget: decoded once, images kept from pass 1.
    for seed in range(4):
        for context in (0, 4):
            count = 120
            flags = [i in (0, 60) for i in range(count)]
            yield (f"one-pass/{count}/{seed}/80/{context}", count, flags,
                   _varied_scores(count, seed), 80, context, seed)


def run(count: int, flags: list[bool], scores: list[float], max_frames: int | None,
        context: int, seed: int) -> tuple[int, list[int]]:
    reader = CountingReader(count)
    sampler = AdaptiveSampler(reader, detector_factory=lambda: ScriptedDetector(flags, scores))
    config = PreprocessingConfig.model_validate(
        {"sampling": {"max_frames": max_frames, "context_frames": context, "seed": seed}}
    )
    result = sampler.sample(Path("scripted.mp4"), config)
    return reader.passes, [frame.index for frame in result.frames]


def digest(indices: list[int]) -> str:
    return hashlib.sha256(json.dumps(indices).encode()).hexdigest()[:16]


def record() -> dict[str, list]:
    """``key -> [decoding passes, selected count, digest of the indices]``."""
    out = {}
    for key, count, flags, scores, max_frames, context, seed in scenarios():
        passes, indices = run(count, flags, scores, max_frames, context, seed)
        out[key] = [passes, len(indices), digest(indices)]
    return out
