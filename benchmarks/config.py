"""Benchmark configurations: one validated ``PipelineConfig`` per execution mode.

The pipeline YAML is the starting point. Only what the user set in it is
carried over (``model_dump(exclude_unset=True)``), so an omitted key keeps
its default and an explicit ``null`` stays ``null``, also in per-style
caption overrides. On top of it come, in this order:

1. the sampling choice (``uniform``, ``gaussian`` or ``proportional``;
   ``config`` keeps the YAML's own choice),
2. explicit ``--set dotted.key=value`` overrides (values parsed as YAML),
3. a fixed ``seed`` for Gaussian selection when none is set, so repeated runs
   select the same frames (proportional is deterministic and takes no seed),

and the result is validated again by ``PipelineConfig``. The modes then
differ only in ``execution``: ``sequential`` processes one video at a time
with every stage limit at 1; ``parallel`` uses the configured limits.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import yaml

from video_captioning.config import ConfigError, PipelineConfig

Mode = Literal["sequential", "parallel"]
Sampling = Literal["config", "uniform", "gaussian", "proportional"]

MODES: tuple[Mode, ...] = ("sequential", "parallel")
SAMPLINGS: tuple[Sampling, ...] = ("config", "uniform", "gaussian", "proportional")
DEFAULT_GAUSSIAN_SEED = 0

SEQUENTIAL_EXECUTION = {
    "max_download_workers": 1,
    "max_preprocess_workers": 1,
    "max_inference_workers": 1,
    "max_in_flight_tasks": 1,
}


class BenchmarkConfigError(ValueError):
    """An override or sampling choice that does not give a valid configuration."""


def parse_override(text: str) -> tuple[list[str], Any]:
    """``dotted.key=value`` -> (key parts, YAML-parsed value)."""
    key, sep, raw = text.partition("=")
    parts = key.strip().split(".")
    if not sep or not all(part.strip() for part in parts):
        raise BenchmarkConfigError(f"override must look like dotted.key=value, got {text!r}")
    try:
        value = yaml.safe_load(raw) if raw.strip() else None
    except yaml.YAMLError as error:
        raise BenchmarkConfigError(f"override {key!r}: value is not valid YAML") from error
    return [part.strip() for part in parts], value


def _set(data: dict, parts: Sequence[str], value: Any) -> None:
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise BenchmarkConfigError(f"cannot set {'.'.join(parts)}: {part!r} is not a section")
        node = child
    node[parts[-1]] = value


def _apply_sampling(data: dict, sampling: Sampling) -> None:
    if sampling == "config":
        return
    section = data.setdefault("preprocessing", {}).setdefault("sampling", {})
    allocation = section.get("allocation") or {}
    if sampling == "uniform":
        section["method"] = "uniform"
        for key in ("allocation", "scoring", "seed"):
            section.pop(key, None)
    elif sampling == "gaussian":
        section["method"] = "adaptive"
        section["allocation"] = {"method": "gaussian"}
        section.pop("scoring", None)
    else:
        section["method"] = "adaptive"
        if allocation.get("method") != "proportional":
            allocation = {"method": "proportional"}
        section["allocation"] = allocation
        section.pop("seed", None)


def _fix_gaussian_seed(data: dict) -> None:
    if "preprocessing" not in data:
        data["preprocessing"] = {}
    preprocessing = data["preprocessing"]
    if not isinstance(preprocessing, dict):
        return
    if "sampling" not in preprocessing:
        preprocessing["sampling"] = {}
    section = preprocessing["sampling"]
    if not isinstance(section, dict):
        return
    if "allocation" in section:
        allocation = section["allocation"]
        if not isinstance(allocation, dict):
            return
        allocation_method = allocation.get("method", "gaussian")
    else:
        allocation_method = "gaussian"
    if (
        section.get("method", "adaptive") == "adaptive"
        and allocation_method == "gaussian"
        and section.get("seed") is None
    ):
        section["seed"] = DEFAULT_GAUSSIAN_SEED


def benchmark_config(
    base: PipelineConfig,
    *,
    sampling: Sampling = "config",
    overrides: Sequence[str] = (),
) -> PipelineConfig:
    """The common configuration of all modes (``execution`` still as configured)."""
    data = copy.deepcopy(base.model_dump(mode="json", exclude_unset=True))
    _apply_sampling(data, sampling)
    for text in overrides:
        _set(data, *parse_override(text))
    _fix_gaussian_seed(data)
    try:
        return PipelineConfig.from_mapping(data, source="benchmark settings")
    except ConfigError as error:
        raise BenchmarkConfigError(str(error)) from error


def mode_config(config: PipelineConfig, mode: Mode) -> PipelineConfig:
    """``config`` with the execution limits of ``mode``; nothing else changes."""
    if mode == "parallel":
        return config
    data = config.model_dump(mode="json", exclude_unset=True)
    data["execution"] = dict(SEQUENTIAL_EXECUTION)
    return PipelineConfig.from_mapping(data, source="sequential benchmark")


def mode_configs(config: PipelineConfig, modes: Sequence[Mode]) -> Mapping[Mode, PipelineConfig]:
    return {mode: mode_config(config, mode) for mode in modes}
