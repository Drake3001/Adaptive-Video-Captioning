"""Execution limits of the pipeline stages."""

import os

from pydantic import BaseModel, ConfigDict, Field


class ConcurrencyConfig(BaseModel):
    """Stage limits.

    ``max_preprocess_workers=None`` uses min(tasks, CPU count). The stage
    limits bound each stage separately, so with all of them at 1 one task's
    download still overlaps another task's preprocessing or model calls.
    ``max_in_flight_tasks`` bounds how many tasks are between the start of
    their fetch and their final result (``None``: no extra bound); ``1``
    processes the videos strictly one after another within one process pool.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_download_workers: int = Field(2, ge=1)
    max_preprocess_workers: int | None = Field(None, ge=1)
    max_inference_workers: int = Field(3, ge=1)
    max_in_flight_tasks: int | None = Field(None, ge=1)

    def preprocess_workers(self, num_tasks: int) -> int:
        return self.max_preprocess_workers or max(1, min(num_tasks, os.cpu_count() or 2))
