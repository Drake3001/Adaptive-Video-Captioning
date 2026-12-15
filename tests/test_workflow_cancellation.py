"""Cancellation never leaves a sibling running while shared clients are closed."""

import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_async_pipeline import FakeAnalyzer, _preprocessed_payload

from video_captioning.config import PipelineConfig
from video_captioning.preprocessing import PreprocessingConfig
from video_captioning.schemas import GenericAnalysis, VideoTask
from video_captioning.workflow import application
from video_captioning.workflow.async_pipeline import run_workflow_task, run_workflow_tasks
from video_captioning.workflow.execution import ConcurrencyConfig, StageWorkers, gather_or_cancel


class Hanging:
    """A coroutine factory that blocks until cancelled and records its cleanup."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = False

    async def __call__(self, *_args, **_kwargs) -> str:
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)  # cleanup that itself needs the loop
            self.finished = True
        raise AssertionError("unreachable")


async def _cancel_self_after(event: asyncio.Event) -> str:
    await event.wait()
    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    await asyncio.sleep(0)
    raise AssertionError("unreachable")


class GatherOrCancelTests(unittest.IsolatedAsyncioTestCase):
    async def test_self_cancelled_child_cancels_and_awaits_its_sibling(self) -> None:
        hanging = Hanging()
        with self.assertRaises(asyncio.CancelledError):
            await gather_or_cancel([hanging(), _cancel_self_after(hanging.started)])
        self.assertTrue(hanging.finished)

    async def test_failure_cancels_siblings_before_it_propagates(self) -> None:
        hanging = Hanging()

        async def fail() -> str:
            await hanging.started.wait()
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            await gather_or_cancel([hanging(), fail()])
        self.assertTrue(hanging.finished)

    async def test_outer_cancellation_waits_for_children(self) -> None:
        hanging = Hanging()
        outer = asyncio.create_task(gather_or_cancel([hanging()]))
        await hanging.started.wait()
        outer.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await outer
        self.assertTrue(hanging.finished)

    async def test_results_keep_input_order(self) -> None:
        async def value(delay: float, result: int) -> int:
            await asyncio.sleep(delay)
            return result

        self.assertEqual(await gather_or_cancel([value(0.02, 1), value(0, 2)]), [1, 2])
        self.assertEqual(await gather_or_cancel([]), [])


class CancellingCaptioner:
    """``formal`` hangs; ``sarcastic`` cancels itself once ``formal`` is in flight."""

    def __init__(self) -> None:
        self.hanging = Hanging()

    def supports(self, style: str) -> bool:
        return style in {"formal", "sarcastic"}

    async def caption(self, analysis, style: str) -> str:
        if style == "formal":
            return await self.hanging()
        return await _cancel_self_after(self.hanging.started)


def _task(task_id: str = "v1", styles=("formal", "sarcastic")) -> VideoTask:
    return VideoTask(task_id=task_id, video_url=f"https://example.test/{task_id}.mp4", styles=list(styles))


@patch("video_captioning.workflow.execution.StageWorkers.preprocess")
@patch("video_captioning.workflow.execution.StageWorkers.download")
class WorkflowCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_caption_cancellation_propagates_after_siblings_finished(
        self, download: AsyncMock, preprocess: AsyncMock
    ) -> None:
        download.return_value = Path("videos/v1.mp4")
        preprocess.return_value = _preprocessed_payload("v1")
        captioner = CancellingCaptioner()

        with self.assertRaises(asyncio.CancelledError):
            await run_workflow_tasks(
                [_task()],
                analyzer=FakeAnalyzer(),
                captioner=captioner,
                videos_dir=Path("videos"),
                styles_resolver=lambda task: list(task.styles),
                config=ConcurrencyConfig(max_preprocess_workers=1),
            )
        self.assertTrue(captioner.hanging.finished)

    async def test_task_cancellation_cancels_the_other_tasks(
        self, download: AsyncMock, preprocess: AsyncMock
    ) -> None:
        download.side_effect = lambda task, *_: Path(f"videos/{task.task_id}.mp4")
        preprocess.side_effect = lambda task_id, *_: _preprocessed_payload(task_id)
        hanging = Hanging()

        class Analyzer:
            async def analyze(self, video):
                if video.metadata.path.endswith("v1.mp4"):
                    return await hanging()
                return await _cancel_self_after(hanging.started)

        captioner = CancellingCaptioner()
        with self.assertRaises(asyncio.CancelledError):
            await run_workflow_tasks(
                [_task("v1", ["formal"]), _task("v2", ["formal"])],
                analyzer=Analyzer(),
                captioner=captioner,
                videos_dir=Path("videos"),
                styles_resolver=lambda task: list(task.styles),
                config=ConcurrencyConfig(max_preprocess_workers=1),
            )
        self.assertTrue(hanging.finished)

    async def test_ordinary_caption_errors_still_give_partial(
        self, download: AsyncMock, preprocess: AsyncMock
    ) -> None:
        download.return_value = Path("videos/v1.mp4")
        preprocess.return_value = _preprocessed_payload("v1")

        class Captioner:
            def supports(self, style: str) -> bool:
                return True

            async def caption(self, analysis, style: str) -> str:
                if style == "sarcastic":
                    raise RuntimeError("provider said sk-SECRET")
                return "ok"

        async with asyncio.timeout(5):
            result = await run_workflow_task(
                _task(),
                analyzer=FakeAnalyzer(),
                captioner=Captioner(),
                videos_dir=Path("videos"),
                styles=["formal", "sarcastic"],
                workers=StageWorkers(asyncio.Semaphore(1), asyncio.Semaphore(1), None),  # type: ignore[arg-type]
                preprocessing=PreprocessingConfig(),
            )
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.captions[1].error, "RuntimeError")


@patch("video_captioning.workflow.execution.StageWorkers.preprocess")
@patch("video_captioning.workflow.execution.StageWorkers.download")
class ApplicationCancellationTests(unittest.TestCase):
    def test_clients_are_closed_only_after_every_request_finished(
        self, download: AsyncMock, preprocess: AsyncMock
    ) -> None:
        download.return_value = Path("videos/v1.mp4")
        preprocess.return_value = _preprocessed_payload("v1")
        in_flight = 0
        closed_while_busy: list[int] = []
        hanging = Hanging()

        class Client:
            def __init__(self, **kwargs) -> None:
                self.model = kwargs["model"]

            async def chat(self, messages, **kwargs) -> str:
                nonlocal in_flight
                in_flight += 1
                try:
                    if self.model == "slow":
                        return await hanging()
                    return await _cancel_self_after(hanging.started)
                finally:
                    in_flight -= 1

            async def aclose(self) -> None:
                closed_while_busy.append(in_flight)

        class Analyzer:
            def __init__(self, *args) -> None:
                pass

            async def analyze(self, video) -> GenericAnalysis:
                return GenericAnalysis.model_validate({"ok": True})

        cfg = PipelineConfig.model_validate({
            "inference": {
                "analysis": {"model": "vlm"},
                "captions": {"model": "slow", "styles": {"formal": {}, "sarcastic": {"model": "fast"}}},
            },
            "execution": {"max_preprocess_workers": 1},
        })
        with patch.object(application, "VideoAnalyzer", Analyzer), self.assertRaises(asyncio.CancelledError):
            asyncio.run(application.caption_videos(
                cfg, [_task()], videos_dir=Path("videos"), client_factory=Client,
            ))
        self.assertTrue(hanging.finished)
        self.assertEqual(closed_while_busy, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
