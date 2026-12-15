import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from video_captioning.inference import Prompt
from video_captioning.benchmarks.model import run_model_benchmark_tasks
from video_captioning.preprocessing import PreprocessingConfig, UploadMode
from video_captioning.preprocessing.types import GridImage, PreprocessedVideo, VideoMetadata
from video_captioning.inference.messages import build_frame_grids_messages
from video_captioning.config import ConcurrencyConfig
from video_captioning.pipeline import Pipeline
from video_captioning.storage import VideoStore
from video_captioning.schemas import CaptionResult, GenericAnalysis, VideoTask

TEST_PROMPT = Prompt(name="test", system="System", user="User")


async def run_pipeline(tasks, *, analyzer, captioner, config=ConcurrencyConfig()):
    """Run tasks through a ``Pipeline`` composed from injected fakes."""
    videos = VideoStore("videos", download=False)
    async with Pipeline(analyzer, captioner, videos=videos, execution=config) as pipeline:
        return await pipeline.run(tasks)


class FakeAnalyzer:
    """Satisfies the pipeline's ``Analyzer`` protocol; records calls and concurrency."""

    def __init__(self, tracker: "SlotTracker | None" = None) -> None:
        self.videos: list[PreprocessedVideo] = []
        self.tracker = tracker

    async def analyze(self, video: PreprocessedVideo) -> GenericAnalysis:
        self.videos.append(video)
        if self.tracker:
            await self.tracker.hold()
        return GenericAnalysis.model_validate({"ok": True})


class FakeCaptioner:
    """Satisfies the pipeline's ``CaptionWriter`` protocol."""

    def __init__(self, replies: dict[str, list[str]], tracker: "SlotTracker | None" = None) -> None:
        self.replies = {style: list(texts) for style, texts in replies.items()}
        self.calls: list[tuple[str, object]] = []
        self.tracker = tracker

    def supports(self, style: str) -> bool:
        return style in self.replies

    async def caption(self, analysis, style: str) -> str:
        self.calls.append((style, analysis))
        if self.tracker:
            await self.tracker.hold()
        return self.replies[style].pop(0)


class SlotTracker:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def hold(self) -> None:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1


class AsyncPipelineTests(unittest.IsolatedAsyncioTestCase):
    @patch("video_captioning.pipeline.execution.StageWorkers.preprocess")
    @patch("video_captioning.pipeline.execution.StageWorkers.download")
    async def test_pipeline_preserves_task_order(
        self,
        download_video: AsyncMock,
        preprocess_video: AsyncMock,
    ) -> None:
        download_video.side_effect = [
            "videos/v1.mp4",
            "videos/v2.mp4",
        ]
        preprocess_video.side_effect = [
            _preprocessed_payload("v1"),
            _preprocessed_payload("v2"),
        ]
        analyzer = FakeAnalyzer()
        captioner = FakeCaptioner({"formal": ["caption-a", "caption-b"]})

        tasks = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4", styles=["formal"]),
            VideoTask(task_id="v2", video_url="https://example.test/v2.mp4", styles=["formal"]),
        ]

        with patch("video_captioning.pipeline.execution.ProcessPoolExecutor", return_value=MagicMock()):
            results = await run_pipeline(
                tasks,
                analyzer=analyzer,
                captioner=captioner,
                config=ConcurrencyConfig(max_preprocess_workers=1),
            )

        self.assertEqual([result.task_id for result in results], ["v1", "v2"])
        self.assertEqual([result.status for result in results], ["success", "success"])
        self.assertEqual(results[0].captions, [CaptionResult(style="formal", text="caption-a")])
        self.assertEqual(results[1].captions, [CaptionResult(style="formal", text="caption-b")])
        self.assertEqual([video.metadata.path for video in analyzer.videos], ["videos/v1.mp4", "videos/v2.mp4"])
        self.assertEqual([style for style, _ in captioner.calls], ["formal", "formal"])
        self.assertTrue(all(analysis.model_dump() == {"ok": True} for _, analysis in captioner.calls))

    @patch("video_captioning.benchmarks.model.run_model_benchmark_task")
    async def test_run_bench_tasks_runs_all_tasks(
        self,
        run_bench_task: AsyncMock,
    ) -> None:
        run_bench_task.side_effect = [
            {"task_id": "v1", "status": "ok"},
            {"task_id": "v2", "status": "ok"},
        ]

        model_client = AsyncMock()
        tasks = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4"),
            VideoTask(task_id="v2", video_url="https://example.test/v2.mp4"),
        ]

        with patch("video_captioning.pipeline.execution.ProcessPoolExecutor", return_value=MagicMock()):
            results = await run_model_benchmark_tasks(
                tasks,
                model_client=model_client,
                videos_dir=Path("videos"),
                skip_download=True,
                prompts=[TEST_PROMPT],
                include_responses=False,
                preprocessing=PreprocessingConfig(),
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(run_bench_task.await_count, 2)

    @patch("video_captioning.pipeline.execution.StageWorkers.preprocess")
    @patch("video_captioning.pipeline.execution.StageWorkers.download")
    async def test_model_benchmark_passes_grid_metadata_and_keeps_report_shape(
        self, download_video: AsyncMock, preprocess_video: AsyncMock
    ) -> None:
        download_video.return_value = Path("videos/v1.mp4")
        payload = _preprocessed_payload("v1")
        preprocess_video.return_value = payload
        client = MagicMock()
        client.chat = AsyncMock(return_value='{"summary":"ok"}')
        task = VideoTask(task_id="v1", video_url="https://example.test/v1.mp4")
        preprocessing = PreprocessingConfig.model_validate({"sampling": {"method": "uniform"}})
        with patch("video_captioning.pipeline.execution.ProcessPoolExecutor"):
            (report,) = await run_model_benchmark_tasks(
                [task],
                model_client=client,
                videos_dir=Path("videos"),
                skip_download=True,
                prompts=[TEST_PROMPT],
                include_responses=True,
                preprocessing=preprocessing,
            )
        preprocess_video.assert_awaited_once_with("v1", Path("videos/v1.mp4"), preprocessing)
        client.chat.assert_awaited_once_with(
            build_frame_grids_messages(
                ["grid1"], TEST_PROMPT.system, TEST_PROMPT.user, grids_meta=payload.grids_meta
            )
        )
        self.assertEqual(report["metadata"]["resolution"], "1920x1080")
        self.assertEqual(report["counts"], {
            "sampled": 6, "post_pruned": 6, "grids": 1, "model_requests": 1,
        })
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["outputs"][0]["valid_json"])
        self.assertEqual(report["outputs"][0]["response"], '{"summary":"ok"}')

    async def test_tasks_overlap_across_stages(self) -> None:
        events: list[str] = []

        async def fake_download(task, *_args, **_kwargs):
            task_id = task.task_id
            events.append(f"download_start:{task_id}")
            if task_id == "v1":
                await asyncio.sleep(0.08)
            else:
                await asyncio.sleep(0.01)
            events.append(f"download_end:{task_id}")
            return f"videos/{task_id}.mp4"

        async def fake_preprocess(task_id, *_args, **_kwargs):
            events.append(f"preprocess_start:{task_id}")
            await asyncio.sleep(0.02)
            events.append(f"preprocess_end:{task_id}")
            return _preprocessed_payload(task_id)

        analyzer = FakeAnalyzer()
        captioner = FakeCaptioner({"formal": ["caption", "caption"]})

        tasks = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4", styles=["formal"]),
            VideoTask(task_id="v2", video_url="https://example.test/v2.mp4", styles=["formal"]),
        ]

        with (
            patch("video_captioning.pipeline.execution.StageWorkers.download", side_effect=fake_download),
            patch("video_captioning.pipeline.execution.StageWorkers.preprocess", side_effect=fake_preprocess),
            patch("video_captioning.pipeline.execution.ProcessPoolExecutor", return_value=MagicMock()),
        ):
            await run_pipeline(
                tasks,
                analyzer=analyzer,
                captioner=captioner,
                config=ConcurrencyConfig(max_preprocess_workers=2, max_inference_workers=2),
            )

        self.assertIn("download_start:v1", events)
        self.assertIn("download_start:v2", events)
        preprocess_v2_start = events.index("preprocess_start:v2")
        download_v1_end = events.index("download_end:v1")
        self.assertLess(
            preprocess_v2_start,
            download_v1_end,
            "v2 should begin preprocessing before v1 finishes downloading",
        )
        self.assertEqual(len(analyzer.videos), 2)
        self.assertEqual(len(captioner.calls), 2)

    @patch("video_captioning.pipeline.execution.StageWorkers.preprocess")
    @patch("video_captioning.pipeline.execution.StageWorkers.download")
    async def test_model_calls_respect_the_inference_limit_and_unknown_styles_fail_alone(
        self,
        download_video: AsyncMock,
        preprocess_video: AsyncMock,
    ) -> None:
        download_video.side_effect = lambda task, *_: Path(f"videos/{task.task_id}.mp4")
        preprocess_video.side_effect = lambda task_id, *_: _preprocessed_payload(task_id, "frames")
        tracker = SlotTracker()
        analyzer = FakeAnalyzer(tracker)
        captioner = FakeCaptioner({"formal": ["a", "b", "c"], "sarcastic": ["d", "e", "f"]}, tracker)
        tasks = [
            VideoTask(task_id=f"v{i}", video_url=f"https://example.test/v{i}.mp4",
                      styles=["formal", "sarcastic", "unknown"])
            for i in range(3)
        ]

        with patch("video_captioning.pipeline.execution.ProcessPoolExecutor", return_value=MagicMock()):
            results = await run_pipeline(
                tasks,
                analyzer=analyzer,
                captioner=captioner,
                config=ConcurrencyConfig(max_preprocess_workers=1, max_inference_workers=2),
            )

        self.assertEqual(tracker.peak, 2)
        self.assertEqual({result.status for result in results}, {"partial"})
        self.assertEqual(
            results[0].captions[2],
            CaptionResult(style="unknown", error="No caption client configured for style 'unknown'"),
        )
        self.assertEqual(analyzer.videos[0].upload_mode, "frames")


def _preprocessed_payload(task_id: str, mode: UploadMode = "grid") -> PreprocessedVideo:
    frames = mode == "frames"
    return PreprocessedVideo(
        upload_mode=mode,
        metadata=VideoMetadata(path=f"videos/{task_id}.mp4", duration_sec=6.0, fps=25.0, frame_count=150, width=1920, height=1080),
        sampled_count=2 if frames else 6,
        post_pruned_count=2 if frames else 6,
        frame_timestamps=[0.0, 1.0] if frames else [0.0],
        grids=[] if frames else [GridImage("grid1", 8, 16, 8, 4, 4, 512, 512)],
        frames_b64=["frame1", "frame2"] if frames else [],
    )


if __name__ == "__main__":
    unittest.main()
