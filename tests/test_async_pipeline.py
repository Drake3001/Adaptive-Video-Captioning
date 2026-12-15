import asyncio
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from video_captioning.models.prompts import Prompt
from video_captioning.benchmarks.model import run_model_benchmark_tasks
from video_captioning.preprocessing import PreprocessingConfig, UploadMode
from video_captioning.preprocessing.types import GridImage, PreprocessedVideo, VideoMetadata
from video_captioning.workflow.async_pipeline import CaptionParams, run_workflow_tasks
from video_captioning.workflow.execution import ConcurrencyConfig
from video_captioning.schemas import CaptionResult, VideoTask

TEST_PROMPT = Prompt(name="test", system="System", user="User")


class AsyncPipelineTests(unittest.IsolatedAsyncioTestCase):
    @patch("video_captioning.workflow.async_pipeline.async_generate_caption")
    @patch("video_captioning.workflow.execution.StageWorkers.preprocess")
    @patch("video_captioning.workflow.execution.StageWorkers.download")
    async def test_run_workflow_tasks_preserves_task_order(
        self,
        download_video: AsyncMock,
        preprocess_video: AsyncMock,
        async_generate_caption: AsyncMock,
    ) -> None:
        download_video.side_effect = [
            "videos/v1.mp4",
            "videos/v2.mp4",
        ]
        preprocess_video.side_effect = [
            _preprocessed_payload("v1"),
            _preprocessed_payload("v2"),
        ]
        async_generate_caption.side_effect = ["caption-a", "caption-b"]

        vlm_client = AsyncMock()
        vlm_client.generate_from_frame_grids = AsyncMock(return_value='{"ok": true}')
        caption_client = AsyncMock()
        caption_clients = {"formal": caption_client}

        tasks = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4", styles=["formal"]),
            VideoTask(task_id="v2", video_url="https://example.test/v2.mp4", styles=["formal"]),
        ]

        with patch("video_captioning.workflow.execution.ProcessPoolExecutor", return_value=MagicMock()):
            results = await run_workflow_tasks(
                tasks,
                vlm_client=vlm_client,
                caption_clients=caption_clients,
                caption_params_for_style=lambda _style: CaptionParams(),
                analysis_prompt=TEST_PROMPT,
                videos_dir=Path("videos"),
                styles_resolver=lambda task: task.styles,
                config=ConcurrencyConfig(max_preprocess_workers=1),
            )

        self.assertEqual([result.task_id for result in results], ["v1", "v2"])
        self.assertEqual([result.status for result in results], ["success", "success"])
        self.assertEqual(results[0].captions, [CaptionResult(style="formal", text="caption-a")])
        self.assertEqual(results[1].captions, [CaptionResult(style="formal", text="caption-b")])
        vlm_client.generate_from_frame_grids.assert_awaited()
        self.assertEqual(async_generate_caption.await_count, 2)
        for call in async_generate_caption.await_args_list:
            self.assertIs(call.args[0], caption_client)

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

        with patch("video_captioning.workflow.execution.ProcessPoolExecutor", return_value=MagicMock()):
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

    @patch("video_captioning.workflow.execution.StageWorkers.preprocess")
    @patch("video_captioning.workflow.execution.StageWorkers.download")
    async def test_model_benchmark_passes_grid_metadata_and_keeps_report_shape(
        self, download_video: AsyncMock, preprocess_video: AsyncMock
    ) -> None:
        download_video.return_value = Path("videos/v1.mp4")
        payload = _preprocessed_payload("v1")
        preprocess_video.return_value = payload
        client = MagicMock()
        client.generate_from_frame_grids = AsyncMock(return_value='{"summary":"ok"}')
        task = VideoTask(task_id="v1", video_url="https://example.test/v1.mp4")
        preprocessing = PreprocessingConfig.model_validate({"sampling": {"method": "uniform"}})
        with patch("video_captioning.workflow.execution.ProcessPoolExecutor"):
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
        client.generate_from_frame_grids.assert_awaited_once_with(
            ["grid1"], TEST_PROMPT.system, TEST_PROMPT.user, grids_meta=payload.grids_meta
        )
        self.assertEqual(report["metadata"]["resolution"], "1920x1080")
        self.assertEqual(report["counts"], {
            "sampled": 6, "post_pruned": 6, "grids": 1, "model_requests": 1,
        })
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["outputs"][0]["valid_json"])
        self.assertEqual(report["outputs"][0]["response"], '{"summary":"ok"}')

    @patch("video_captioning.workflow.async_pipeline.async_generate_caption", new_callable=AsyncMock)
    async def test_tasks_overlap_across_stages(
        self,
        async_generate_caption: AsyncMock,
    ) -> None:
        events: list[str] = []
        async_generate_caption.return_value = "caption"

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

        vlm_client = AsyncMock()
        vlm_client.generate_from_frame_grids = AsyncMock(return_value='{"ok": true}')
        caption_client = AsyncMock()
        caption_clients = {"formal": caption_client}

        tasks = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4", styles=["formal"]),
            VideoTask(task_id="v2", video_url="https://example.test/v2.mp4", styles=["formal"]),
        ]

        with (
            patch("video_captioning.workflow.execution.StageWorkers.download", side_effect=fake_download),
            patch("video_captioning.workflow.execution.StageWorkers.preprocess", side_effect=fake_preprocess),
            patch("video_captioning.workflow.execution.ProcessPoolExecutor", return_value=MagicMock()),
        ):
            await run_workflow_tasks(
                tasks,
                vlm_client=vlm_client,
                caption_clients=caption_clients,
                caption_params_for_style=lambda _style: CaptionParams(),
                analysis_prompt=TEST_PROMPT,
                videos_dir=Path("videos"),
                styles_resolver=lambda task: task.styles,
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
        vlm_client.generate_from_frame_grids.assert_awaited()
        caption_client.generate_from_frame_grids.assert_not_awaited()

    @patch("video_captioning.workflow.async_pipeline.async_generate_caption")
    @patch("video_captioning.workflow.execution.StageWorkers.preprocess")
    @patch("video_captioning.workflow.execution.StageWorkers.download")
    async def test_run_workflow_tasks_uses_individual_frames_when_configured(
        self,
        download_video: AsyncMock,
        preprocess_video: AsyncMock,
        async_generate_caption: AsyncMock,
    ) -> None:
        download_video.return_value = "videos/v1.mp4"
        preprocess_video.return_value = _preprocessed_payload("v1", "frames")
        async_generate_caption.return_value = "caption-a"

        vlm_client = AsyncMock()
        vlm_client.generate_from_individual_frames = AsyncMock(return_value='{"ok": true}')
        caption_clients = {"formal": AsyncMock()}

        tasks = [
            VideoTask(task_id="v1", video_url="https://example.test/v1.mp4", styles=["formal"]),
        ]

        with patch("video_captioning.workflow.execution.ProcessPoolExecutor", return_value=MagicMock()):
            results = await run_workflow_tasks(
                tasks,
                vlm_client=vlm_client,
                caption_clients=caption_clients,
                caption_params_for_style=lambda _style: CaptionParams(),
                analysis_prompt=TEST_PROMPT,
                videos_dir=Path("videos"),
                styles_resolver=lambda task: task.styles,
                config=ConcurrencyConfig(max_preprocess_workers=1),
            )

        self.assertEqual(results[0].captions, [CaptionResult(style="formal", text="caption-a")])
        vlm_client.generate_from_individual_frames.assert_awaited_once()
        vlm_client.generate_from_frame_grids.assert_not_awaited()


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
