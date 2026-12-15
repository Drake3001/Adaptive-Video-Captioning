"""Public pipeline API: stage outcomes, model-free preprocessing, task limits,
cancellation and logging side effects. No network, no models, no API keys."""

import asyncio
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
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
from video_captioning.pipeline.execution import gather_or_cancel, wait_until_done
from video_captioning.schemas import GenericAnalysis, parse_tasks
from video_captioning.storage import DownloadCancelled, VideoStore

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
    def test_invalid_default_styles_are_rejected_before_fetch(self) -> None:
        videos = FakeVideos()
        for styles in (["missing", "missing"], ["formal", " formal "], [], [" "]):
            with self.subTest(styles=styles), self.assertRaises(ValueError):
                Pipeline(Analyzer(), Captioner(), videos=videos, default_styles=styles)
        with self.assertRaises(TypeError):
            Pipeline(Analyzer(), Captioner(), videos=videos, default_styles="formal")
        self.assertEqual(videos.fetched, [])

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


class GatedVideos:
    """A ``VideoSource`` whose fetches of ``gated`` ids wait for ``gate``."""

    def __init__(self, gated=()) -> None:
        self.gated = set(gated)
        self.gate = threading.Event()
        self.entered = threading.Event()
        self.fetched: list[str] = []

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path:
        self.fetched.append(task.video_url)
        if task.task_id in self.gated:
            self.entered.set()
            assert self.gate.wait(5), "gate was not opened"
        return Path(f"videos/{task.task_id}.mp4")


class RunSerializationTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_of_one_pipeline_execute_one_after_another(self) -> None:
        videos = GatedVideos(gated={"v1"})
        pipeline = Pipeline(Analyzer(), Captioner(), videos=videos, preprocess_fn=make_preprocess())
        first = VideoTask(task_id="v1", video_url="https://a.test/first.mp4")
        second = VideoTask(task_id="v1", video_url="https://b.test/second.mp4", styles=["formal"])
        with threads_instead_of_processes():
            async with pipeline:
                run_a = asyncio.create_task(pipeline.preprocess_detailed([first]))
                await asyncio.to_thread(videos.entered.wait, 5)
                run_b = asyncio.create_task(pipeline.run_detailed([second]))
                for _ in range(20):
                    await asyncio.sleep(0)
                self.assertEqual(videos.fetched, [first.video_url])  # B waits for A
                videos.gate.set()
                [a], [b] = await run_a, await run_b
        self.assertEqual((a.status, b.result.status), ("ok", "success"))
        self.assertEqual(videos.fetched, [first.video_url, second.video_url])


class SharedDirectoryTests(unittest.IsolatedAsyncioTestCase):
    """Two pipelines, one ``videos`` directory, one task id, different URLs."""

    async def asyncSetUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bodies = {"https://a.test/v.mp4": b"AAAA", "https://b.test/v.mp4": b"BBBB"}
        self.enterContext(patch(
            "video_captioning.storage.download.urlopen", lambda url, timeout: io.BytesIO(bodies[url])
        ))
        self.enterContext(threads_instead_of_processes())
        self.read: dict[str, bytes] = {}
        self.a_entered = threading.Event()
        self.resume_a = threading.Event()

    def _preprocess(self, label: str, *, wait: bool):
        def preprocess(video_path: Path, config, *, task_id: str | None = None):
            if wait:
                self.a_entered.set()
                assert self.resume_a.wait(5), "A was not resumed"
            self.read[label] = video_path.read_bytes()
            return _preprocessed_payload(task_id or "x")

        return preprocess

    def _pipeline(self, label: str, *, wait: bool) -> Pipeline:
        return Pipeline(Analyzer(), Captioner(), videos=VideoStore(self.dir),
                        preprocess_fn=self._preprocess(label, wait=wait))

    def _snapshots(self) -> list[Path]:
        return sorted(self.dir.glob(".read-*"))

    async def test_each_pipeline_reads_its_own_download_until_it_is_done(self) -> None:
        async with self._pipeline("A", wait=True) as a, self._pipeline("B", wait=False) as b:
            run_a = asyncio.create_task(
                a.preprocess_detailed([VideoTask(task_id="v1", video_url="https://a.test/v.mp4")])
            )
            await asyncio.to_thread(self.a_entered.wait, 5)
            [outcome_b] = await b.preprocess_detailed(
                [VideoTask(task_id="v1", video_url="https://b.test/v.mp4")]
            )
            self.resume_a.set()
            [outcome_a] = await run_a
        self.assertEqual((outcome_a.status, outcome_b.status), ("ok", "ok"))
        self.assertEqual(self.read, {"A": b"AAAA", "B": b"BBBB"})
        self.assertEqual((self.dir / "v1.mp4").read_bytes(), b"BBBB")  # published last
        self.assertEqual(self._snapshots(), [])

    async def test_a_cancelled_run_keeps_its_file_until_the_read_has_ended(self) -> None:
        async with self._pipeline("A", wait=True) as a:
            run_a = asyncio.create_task(
                a.preprocess_detailed([VideoTask(task_id="v1", video_url="https://a.test/v.mp4")])
            )
            await asyncio.to_thread(self.a_entered.wait, 5)
            for _ in range(3):
                run_a.cancel()
                await asyncio.sleep(0)
            self.assertFalse(run_a.done())
            self.assertEqual(len(self._snapshots()), 1)  # still being read
            self.resume_a.set()
            with self.assertRaises(asyncio.CancelledError):
                await run_a
        self.assertEqual(self.read, {"A": b"AAAA"})
        self.assertEqual(self._snapshots(), [])

    def test_local_files_are_read_through_a_snapshot(self) -> None:
        (self.dir / "v1.mp4").write_bytes(b"OLD")
        store = VideoStore(self.dir, download=False)
        path = store.fetch(VideoTask(task_id="v1", video_url="https://a.test/v.mp4"))
        os.replace(self._write(b"NEW"), self.dir / "v1.mp4")  # another writer publishes
        self.assertEqual(path.read_bytes(), b"OLD")
        store.release(path)
        store.release(self.dir / "v1.mp4")  # not a snapshot of this store: left alone
        self.assertEqual(((self.dir / "v1.mp4").read_bytes(), self._snapshots()), (b"NEW", []))
        with self.assertRaisesRegex(FileNotFoundError, "Expected video not found"):
            store.fetch(VideoTask(task_id="v2", video_url="https://a.test/v.mp4"))

    def _write(self, data: bytes) -> Path:
        path = self.dir / "incoming.tmp"
        path.write_bytes(data)
        return path


def slow_preprocess(video_path: Path, config, *, task_id: str | None = None):
    """Picklable preprocessing for the process pool: marks its start and end next to the video."""
    (video_path.parent / "started").touch()
    time.sleep(0.4)
    (video_path.parent / "finished").touch()
    return _preprocessed_payload(task_id or "x")


class MarkerVideos:
    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.released_after_finish: list[bool] = []

    def fetch(self, task: VideoTask, cancel: threading.Event | None = None) -> Path:
        path = self.dir / f"{task.task_id}.mp4"
        path.touch()
        return path

    def release(self, path: Path) -> None:
        self.released_after_finish.append((self.dir / "finished").exists())


class ProcessPoolCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelling_during_preprocessing_never_blocks_the_event_loop(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        videos = MarkerVideos(directory)
        pipeline = Pipeline(Analyzer(), Captioner(), videos=videos, preprocess_fn=slow_preprocess,
                            execution=ConcurrencyConfig(max_preprocess_workers=1))
        gaps: list[float] = []
        stop = asyncio.Event()

        async def ticker() -> None:
            last = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        async with pipeline:
            run = asyncio.create_task(pipeline.preprocess_detailed([_task("v1")]))
            for _ in range(1000):
                if (directory / "started").exists():
                    break
                await asyncio.sleep(0.01)
            timer = asyncio.create_task(ticker())
            for _ in range(3):
                run.cancel()
                await asyncio.sleep(0.02)
            with self.assertRaises(asyncio.CancelledError):
                await run
            stop.set()
            await timer
        self.assertTrue((directory / "finished").exists())
        self.assertEqual(videos.released_after_finish, [True])
        self.assertLess(max(gaps), 0.15, f"event loop blocked for {max(gaps):.3f} s")


class ClosingClient:
    """A model client whose ``aclose`` waits for ``release`` and may fail."""

    def __init__(self, state: "CloseState", **_kwargs) -> None:
        self.state = state
        state.created += 1

    async def chat(self, messages, **kwargs) -> str:
        raise AssertionError("not used")

    async def aclose(self) -> None:
        self.state.closing.set()
        await self.state.release.wait()
        self.state.closed += 1
        if self.state.on_closed is not None:
            self.state.on_closed()
        if self.state.error:
            raise RuntimeError("close failed")


class CloseState:
    def __init__(self, *, error: bool = False) -> None:
        self.created = 0
        self.closed = 0
        self.error = error
        self.on_closed = None
        self.closing = asyncio.Event()
        self.release = asyncio.Event()


class WaitUntilDoneTests(unittest.IsolatedAsyncioTestCase):
    async def _waiting(self, future: asyncio.Future) -> asyncio.Task:
        caller = asyncio.create_task(wait_until_done(future))
        await asyncio.sleep(0)
        return caller

    async def test_caller_cancelled_in_the_turn_the_future_finishes_is_re_raised(self) -> None:
        future = asyncio.get_running_loop().create_future()
        caller = await self._waiting(future)
        future.set_result("done")
        caller.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await caller

    async def test_a_cancelled_future_alone_just_ends_the_wait(self) -> None:
        future = asyncio.get_running_loop().create_future()
        caller = await self._waiting(future)
        future.cancel()
        self.assertIsNone(await caller)
        self.assertFalse(caller.cancelled())

    async def test_repeated_cancellation_waits_for_the_future_then_raises_once(self) -> None:
        future = asyncio.get_running_loop().create_future()
        caller = await self._waiting(future)
        for _ in range(3):
            caller.cancel()
            await asyncio.sleep(0)
            self.assertFalse(caller.done())
        future.set_exception(RuntimeError("job failed"))  # read by the caller, not raised
        with self.assertRaises(asyncio.CancelledError):
            await caller

    async def test_future_errors_are_retrieved_not_raised(self) -> None:
        future = asyncio.get_running_loop().create_future()
        caller = await self._waiting(future)
        future.set_exception(RuntimeError("job failed"))
        self.assertIsNone(await caller)


class AcloseTests(unittest.IsolatedAsyncioTestCase):
    async def _pipeline(self, state: CloseState, videos=None) -> Pipeline:
        self.enterContext(threads_instead_of_processes())
        pipeline = Pipeline.from_config(
            PipelineConfig(),
            videos=videos or FakeVideos(fail={"v1"}),
            client_factory=lambda **kw: ClosingClient(state, **kw),
        )
        if videos is None:
            [outcome] = await pipeline.run_detailed([_task("v1")])  # creates the clients
            self.assertEqual(outcome.failed_stage, "fetch")
            self.assertGreater(state.created, 0)
        return pipeline

    async def test_cancelled_aclose_still_closes_and_a_second_call_waits(self) -> None:
        state = CloseState()
        pipeline = await self._pipeline(state)
        first = asyncio.create_task(pipeline.aclose())
        await state.closing.wait()
        first.cancel()
        await asyncio.sleep(0)
        second = asyncio.create_task(pipeline.aclose())
        await asyncio.sleep(0)
        self.assertFalse(first.done() or second.done())
        state.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await second
        self.assertEqual(state.closed, state.created)
        await pipeline.aclose()  # already closed: returns, closes nothing again
        self.assertEqual(state.closed, state.created)

    async def test_repeatedly_cancelled_aexit_waits_for_the_cleanup(self) -> None:
        state = CloseState()
        pipeline = await self._pipeline(state)
        exiting = asyncio.create_task(pipeline.__aexit__(None, None, None))
        await state.closing.wait()
        for _ in range(3):
            exiting.cancel()
            await asyncio.sleep(0)
            self.assertFalse(exiting.done())
        state.release.set()
        with self.assertRaises(asyncio.CancelledError):
            await exiting
        self.assertEqual(state.closed, state.created)

    async def test_every_caller_sees_a_close_error(self) -> None:
        state = CloseState(error=True)
        state.release.set()
        pipeline = await self._pipeline(state)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "close failed"):
                await pipeline.aclose()
        self.assertEqual(state.closed, state.created)

    async def test_cancel_scheduled_by_the_last_close_callback_is_not_lost(self) -> None:
        for method in ("aclose", "__aexit__"):
            with self.subTest(method=method):
                state = CloseState()
                state.release.set()
                pipeline = await self._pipeline(state)
                callers: list[asyncio.Task] = []

                def cancel_caller_when_the_last_client_closed() -> None:
                    if state.closed == state.created:
                        asyncio.get_running_loop().call_soon(callers[0].cancel)

                state.on_closed = cancel_caller_when_the_last_client_closed
                args = (None, None, None) if method == "__aexit__" else ()
                callers.append(asyncio.create_task(getattr(pipeline, method)(*args)))
                with self.assertRaises(asyncio.CancelledError):
                    await callers[0]
                self.assertEqual(state.closed, state.created)
                await pipeline.aclose()  # closed once: a later call returns normally

    async def test_aclose_waits_for_a_started_run(self) -> None:
        state = CloseState()
        state.release.set()
        videos = GatedVideos(gated={"v1"})
        pipeline = await self._pipeline(state, videos=videos)
        run = asyncio.create_task(pipeline.run_detailed([_task("v1")]))
        await asyncio.to_thread(videos.entered.wait, 5)
        closing = asyncio.create_task(pipeline.aclose())
        for _ in range(20):
            await asyncio.sleep(0)
        self.assertFalse(closing.done())
        self.assertFalse(state.closing.is_set())  # no client closed under the run
        videos.gate.set()
        await run
        await closing
        self.assertEqual(state.closed, state.created)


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
import sys
import video_captioning, video_captioning.cli, video_captioning.pipeline
import video_captioning.storage, video_captioning.config, video_captioning.inference
from video_captioning.pipeline import Pipeline
print(json.dumps({"same": before == state(), "structlog": structlog.is_configured(),
                  "sdk": "openai" in sys.modules or "httpx" in sys.modules}))
"""
        expected = {"same": True, "structlog": False, "sdk": False}
        for env in ({}, {"OPENAI_LOG": "debug"}):
            with self.subTest(env=env):
                self.assertEqual(json.loads(_python(code, **env).stdout), expected)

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
