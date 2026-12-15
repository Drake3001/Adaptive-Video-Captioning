"""Public pipeline API: stage outcomes, model-free preprocessing, task limits,
cancellation and logging side effects. No network, no models, no API keys."""

import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
import time
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from test_async_pipeline import _preprocessed_payload
from test_pipeline_cancellation import Hanging

from video_captioning.config import ConcurrencyConfig, PipelineConfig
from video_captioning.pipeline import (
    InvalidTask,
    Pipeline,
    PreprocessMetrics,
    TaskMetrics,
    VideoTask,
)
from video_captioning.pipeline import pipeline as pipeline_module
from video_captioning.pipeline.execution import gather_or_cancel
from video_captioning.schemas import GenericAnalysis, parse_tasks
from video_captioning.storage import DownloadCancelled

REPO_ROOT = Path(__file__).resolve().parents[1]
SIGNED = "https://cdn.private.test/{}.mp4?X-Amz-Signature=SIGNATURE_SECRET"
STEP = 0.02


def _task(task_id: str, styles: list[str] | None = None) -> VideoTask:
    return VideoTask(task_id=task_id, video_url=SIGNED.format(task_id), styles=styles or ["formal"])


class InFlight:
    """Counts tasks between the start of their fetch and the end of their last stage."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def start(self) -> None:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def end(self) -> None:
        with self.lock:
            self.active -= 1


class FakeVideos:
    """A ``VideoSource``: ``fail`` ids raise with the signed URL in the message;
    ``block`` ids wait for the cancel event."""

    def __init__(self, tracker: InFlight | None = None, *, fail=(), block=()) -> None:
        self.tracker = tracker
        self.fail = set(fail)
        self.block = set(block)
        self.fetched: list[str] = []
        self.blocking = threading.Event()
        self.cancelled = threading.Event()

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path:
        self.fetched.append(task.task_id)
        if self.tracker:
            self.tracker.start()
        if task.task_id in self.block:
            self.blocking.set()
            assert cancel is not None and cancel.wait(5), "fetch was not cancelled"
            self.cancelled.set()
            raise DownloadCancelled("download cancelled")
        time.sleep(STEP)
        if task.task_id in self.fail:
            raise ConnectionError(f"could not open {task.video_url}")
        return Path(f"videos/{task.task_id}.mp4")


def make_preprocess(tracker: InFlight | None = None, *, fail=(), end_task: bool = False):
    def preprocess(video_path: Path, config, *, task_id: str | None = None):
        time.sleep(STEP)
        try:
            if task_id in fail:
                raise ValueError("corrupt video")
            return _preprocessed_payload(task_id or "x")
        finally:
            if tracker and end_task:
                tracker.end()

    return preprocess


class Analyzer:
    def __init__(self, fail=()) -> None:
        self.fail = set(fail)

    async def analyze(self, video) -> GenericAnalysis:
        await asyncio.sleep(STEP)
        if Path(video.metadata.path).stem in self.fail:
            raise RuntimeError("model said no")
        return GenericAnalysis.model_validate({"ok": True})


class Captioner:
    def __init__(self, tracker: InFlight | None = None, *, empty: bool = False) -> None:
        self.tracker = tracker
        self.empty = empty

    def supports(self, style: str) -> bool:
        return style == "formal"

    async def caption(self, analysis, style: str) -> str:
        try:
            await asyncio.sleep(STEP)
            return "" if self.empty else "a caption"
        finally:
            if self.tracker:
                self.tracker.end()


def threads_instead_of_processes():
    """Run ``preprocess_fn`` in threads so tests can pass closures and count overlap."""
    return patch("video_captioning.pipeline.execution.ProcessPoolExecutor", ThreadPoolExecutor)


def _no_clients(**_kwargs):
    raise AssertionError("no model client may be created")


class StageOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_detailed_reports_where_each_task_stopped(self) -> None:
        videos = FakeVideos(fail={"fetchfail"})
        tasks = [
            _task("ok"),
            _task("fetchfail"),
            _task("prepfail"),
            _task("vlmfail"),
            InvalidTask(index=4, task_id="#4", error="video_url: bad"),
            _task("OK"),
        ]
        pipeline = Pipeline(
            Analyzer(fail={"vlmfail"}),
            Captioner(),
            videos=videos,
            preprocess_fn=make_preprocess(fail={"prepfail"}),
        )
        with threads_instead_of_processes():
            async with pipeline:
                outcomes = await pipeline.run_detailed(tasks)

        self.assertEqual(
            [(o.result.task_id, o.result.status, o.failed_stage) for o in outcomes],
            [
                ("ok", "success", None),
                ("fetchfail", "failed", "fetch"),
                ("prepfail", "failed", "preprocess"),
                ("vlmfail", "failed", "analysis"),
                ("#4", "failed", "input"),
                ("#5", "failed", "input"),
            ],
        )
        self.assertIsInstance(outcomes[0].metrics, TaskMetrics)
        self.assertGreater(outcomes[0].metrics.analysis_s, 0)
        self.assertTrue(all(o.metrics is None for o in outcomes[1:]))
        self.assertNotIn("OK", videos.fetched)  # a duplicate id is never fetched
        dumped = json.dumps([o.model_dump(mode="json") for o in outcomes])
        self.assertNotIn("SIGNATURE_SECRET", dumped)
        self.assertNotIn("cdn.private.test/fetchfail", dumped)

    async def test_all_styles_failing_is_a_captions_failure_with_metrics(self) -> None:
        pipeline = Pipeline(
            Analyzer(), Captioner(empty=True), videos=FakeVideos(), preprocess_fn=make_preprocess()
        )
        with threads_instead_of_processes():
            async with pipeline:
                [outcome] = await pipeline.run_detailed([_task("v1")])
        self.assertEqual((outcome.result.status, outcome.failed_stage), ("failed", "captions"))
        self.assertIsNotNone(outcome.metrics)

    async def test_preprocess_detailed_needs_no_model_client_or_key(self) -> None:
        cfg = PipelineConfig.model_validate({"inference": {"analysis": {"provider": "fireworks"}}})
        videos = FakeVideos(fail={"fetchfail"})
        tasks = [_task("ok"), _task("fetchfail"), _task("prepfail"), _task("Ok")]
        with (
            threads_instead_of_processes(),
            patch.dict(os.environ, {}, clear=True),
            patch.object(pipeline_module, "process_video", make_preprocess(fail={"prepfail"})),
        ):
            async with Pipeline.from_config(cfg, videos=videos, client_factory=_no_clients) as pipeline:
                outcomes = await pipeline.preprocess_detailed(tasks)

        self.assertEqual(
            [(o.task_id, o.status, o.failed_stage) for o in outcomes],
            [("ok", "ok", None), ("fetchfail", "failed", "fetch"),
             ("prepfail", "failed", "preprocess"), ("#3", "failed", "input")],
        )
        self.assertIs(type(outcomes[0].metrics), PreprocessMetrics)
        self.assertEqual(outcomes[0].metrics.image_count, 1)
        self.assertNotIn("SIGNATURE_SECRET", json.dumps([o.model_dump(mode="json") for o in outcomes]))


class InFlightLimitTests(unittest.IsolatedAsyncioTestCase):
    TASKS = [_task(f"v{i}") for i in range(4)]

    async def _run_peak(self, limit: int | None) -> int:
        tracker = InFlight()
        execution = ConcurrencyConfig(max_download_workers=4, max_in_flight_tasks=limit)
        pipeline = Pipeline(
            Analyzer(), Captioner(tracker), videos=FakeVideos(tracker),
            preprocess_fn=make_preprocess(), execution=execution,
        )
        with threads_instead_of_processes():
            async with pipeline:
                outcomes = await pipeline.run_detailed(self.TASKS)
        self.assertEqual([o.result.task_id for o in outcomes], ["v0", "v1", "v2", "v3"])
        self.assertEqual(tracker.active, 0)
        return tracker.peak

    async def _preprocess_peak(self, limit: int | None) -> int:
        tracker = InFlight()
        execution = ConcurrencyConfig(max_download_workers=4, max_in_flight_tasks=limit)
        pipeline = Pipeline(
            Analyzer(), Captioner(), videos=FakeVideos(tracker),
            preprocess_fn=make_preprocess(tracker, end_task=True), execution=execution,
        )
        with threads_instead_of_processes():
            async with pipeline:
                outcomes = await pipeline.preprocess_detailed(self.TASKS)
        self.assertEqual([o.task_id for o in outcomes], ["v0", "v1", "v2", "v3"])
        return tracker.peak

    async def test_one_video_at_a_time_when_captioning(self) -> None:
        self.assertEqual(await self._run_peak(1), 1)
        self.assertGreater(await self._run_peak(None), 1)  # the probe does see overlap

    async def test_one_video_at_a_time_when_only_preprocessing(self) -> None:
        self.assertEqual(await self._preprocess_peak(1), 1)
        self.assertGreater(await self._preprocess_peak(None), 1)

    async def test_limit_above_one_is_respected(self) -> None:
        self.assertLessEqual(await self._run_peak(2), 2)


class CancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_preprocess_run_stops_the_fetch_and_starts_no_queued_task(self) -> None:
        videos = FakeVideos(block={"v0"})
        pipeline = Pipeline(
            Analyzer(), Captioner(), videos=videos, preprocess_fn=make_preprocess(),
            execution=ConcurrencyConfig(max_in_flight_tasks=1),
        )
        with threads_instead_of_processes():
            async with pipeline:
                run = asyncio.create_task(pipeline.preprocess_detailed([_task("v0"), _task("v1")]))
                await asyncio.to_thread(videos.blocking.wait, 5)
                run.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await run
                self.assertTrue(videos.cancelled.is_set())
                self.assertEqual(videos.fetched, ["v0"])
                # the pipeline stays usable after a cancelled run
                self.assertEqual(
                    [o.status for o in await pipeline.preprocess_detailed([_task("v2")])], ["ok"]
                )

    async def test_closed_pipeline_refuses_new_runs(self) -> None:
        pipeline = Pipeline(Analyzer(), Captioner(), videos=FakeVideos())
        await pipeline.aclose()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await pipeline.run([_task("v1")])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await pipeline.preprocess_detailed([_task("v1")])

    async def test_iterator_error_cancels_started_children_and_starts_no_more(self) -> None:
        hanging = Hanging()
        created: list[str] = []

        def children():
            created.append("first")
            yield hanging()
            raise RuntimeError("bad iterator")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaisesRegex(RuntimeError, "bad iterator"):
                await gather_or_cancel(children())
            gc.collect()
        self.assertEqual(created, ["first"])
        self.assertEqual(asyncio.all_tasks() - {asyncio.current_task()}, set())
        self.assertFalse([w for w in caught if "never awaited" in str(w.message)])


class DuplicateRecordTests(unittest.TestCase):
    def test_an_invalid_record_owns_its_id_too(self) -> None:
        parsed = parse_tasks([
            {"task_id": "v1", "video_url": "nope"},
            {"task_id": "V1", "video_url": SIGNED.format("v1")},
            {"task_id": "v2", "video_url": "nope"},
            {"task_id": "v2", "video_url": "also nope"},
            {"task_id": "v3", "video_url": SIGNED.format("v3")},
        ])
        self.assertEqual([p.task_id for p in parsed], ["v1", "#1", "v2", "#3", "v3"])
        self.assertIn("duplicate of the task at index 0", parsed[1].error)
        self.assertIn("video_url", parsed[3].error)
        self.assertEqual([type(p).__name__ for p in parsed][-1], "VideoTask")

    def test_pipeline_results_have_unique_ids_and_skip_duplicates(self) -> None:
        videos = FakeVideos()
        tasks = [InvalidTask(index=0, task_id="v1", error="video_url: bad"), _task("v1")]

        async def run():
            async with Pipeline(Analyzer(), Captioner(), videos=videos) as pipeline:
                return await pipeline.run(tasks)

        results = asyncio.run(run())
        self.assertEqual([(r.task_id, r.status) for r in results], [("v1", "failed"), ("#1", "failed")])
        self.assertEqual(videos.fetched, [])


def _python(code: str, **env: str) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if k != "OPENAI_LOG"}
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={**clean, **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )


class LoggingSideEffectTests(unittest.TestCase):
    def test_importing_the_package_changes_no_logging_configuration(self) -> None:
        code = """
import json, logging, structlog
def state():
    return [logging.getLogger().level, len(logging.getLogger().handlers)] + [
        logging.getLogger(n).level for n in ("httpx", "httpcore", "openai")]
before = state()
import video_captioning, video_captioning.cli, video_captioning.pipeline
import video_captioning.storage, video_captioning.config, video_captioning.inference
print(json.dumps({"same": before == state(), "structlog": structlog.is_configured()}))
"""
        self.assertEqual(json.loads(_python(code).stdout), {"same": True, "structlog": False})

    def test_cli_logging_silences_transport_payloads_even_with_openai_log_debug(self) -> None:
        code = """
import logging
from video_captioning.cli_logging import configure_cli_logging
configure_cli_logging()
for name in ("httpx", "httpcore", "openai"):
    assert not logging.getLogger(name).isEnabledFor(logging.INFO), name
logging.getLogger("httpx").info("HTTP Request: POST https://api.test/v1?key=LEAKED_SECRET")
logging.getLogger("openai").debug("Request options: {'messages': 'LEAKED_PROMPT'}")
print("done")
"""
        done = _python(code, OPENAI_LOG="debug")
        self.assertEqual(done.stdout.strip().splitlines()[-1], "done")
        self.assertNotIn("LEAKED", done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
