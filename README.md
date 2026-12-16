# Video Captioning Pipeline

*Originally built for AMD Hackathon Track 2 and refactored into a modular Python library and Typer CLI for multi-style video analysis and caption generation.*

The pipeline turns remote video URLs or local recordings into captions across multiple styles. Rather than sending video frames repeatedly for every requested tone, it samples and encodes representative frames once, asks a vision-language model (VLM) for a schema-validated visual analysis, and fans that structured text out to per-style language models.

- [Architecture and data flow](docs/architecture.md)
- [YAML configuration and environment variables](docs/configuration.md)
- [CLI and benchmark command reference](SCRIPT_README.md)

## Overview

```mermaid
flowchart LR
    TASKS["Tasks JSON + Pipeline YAML"] --> STORE["VideoStore (atomic download + private snapshot)"]
    STORE --> SAMPLE["Sampling (FFmpeg adaptive VFR / OpenCV uniform + prune)"]
    SAMPLE --> ENCODE["JPEG Encoding (contact-sheet grids or frames)"]
    ENCODE --> VLM["VideoAnalyzer (VLM -> validated JSON analysis)"]
    VLM --> CAP["Captioner (concurrent per-style LLM requests)"]
    CAP --> OUT["Results JSON (input-ordered VideoResult array)"]
```

### Engineering Highlights

- **VFR-aware adaptive FFmpeg sampling**: Streams raw frames from `ffmpeg` (`-fps_mode passthrough -copyts -start_at_zero` with `showinfo` PTS tracking, timestamp-reset handling, and bounded memory via an optional second decoding pass) into pluggable `FrameAllocator` strategies — **Gaussian** change-based selection around visual cuts plus context frames, or deterministic **proportional** activity allocation using P95 fast/slow EMA motion and Laplacian structure scores across time windows.
- **Uniform OpenCV sampling and pruning**: Fixed-rate `OpenCVReader` extraction paired with mean-absolute-difference near-duplicate pruning for constant-rate clips without requiring external FFmpeg binaries.
- **Grid and individual-frame JPEG encoding**: Encodes selected frames either as contact-sheet grids with layout metadata (`grid`) or as individual timestamped JPEGs (`frames`, switching the default prompt to `detailed_chronological_frames`).
- **Decoupled VLM + multi-style LLM inference**: `VideoAnalyzer` parses and validates VLM JSON output against per-prompt schemas before `Captioner` generates styled captions (`formal`, `sarcastic`, `humorous_tech`, `humorous_non_tech`) with per-style provider, model, temperature, and token overrides. Both depend solely on the async `ChatModel` protocol, allowing offline fakes in tests and custom model backends without importing the `openai` SDK.
- **Bounded async concurrency and snapshot isolation**: An `asyncio` orchestrator coordinates bounded download threads, a CPU `ProcessPoolExecutor` for frame decoding/encoding, shared inference semaphores, optional `max_in_flight_tasks`, and structured cancellation. `VideoStore` publishes atomic `.part` downloads and hands workers private hard-link or `0600` copy snapshots (falling back to temporary directories on `:ro` mounts) so concurrent readers never see mutated bytes.
- **Pydantic contracts and redacted error boundaries**: Strict Pydantic v2 models (`PipelineConfig`, `PreprocessingConfig`, `VideoTask`, `VideoResult`) validate YAML and task inputs offline without API keys. Secrets live in `SecretStr` settings, transport loggers are capped at `WARNING`, and failures surface only short `Category: detail` strings without URLs, query parameters, provider payloads, or keys.

## Setup

Requires **Python 3.13+** and [`uv`](https://docs.astral.sh/uv/).

The default `adaptive` sampling method also requires `ffmpeg` and `ffprobe` (5.1 or newer) on `PATH` (both are preinstalled in the Docker image). The `uniform` sampling method uses headless OpenCV and runs without FFmpeg executables.

```bash
uv sync --frozen
cp credentials/.env.example credentials/.env   # git-ignored; populate your API keys and default models
```

## CLI Quickstart

The package installs the `video-caption` CLI (also runnable as `python -m video_captioning`).

Validate a pipeline YAML offline (requires no API keys, network access, or task files):

```bash
uv run video-caption config validate config/pipeline.example.yaml
```

Preprocess a single local video offline to inspect frame selection and grid/frame encoding counts without calling any model:

```bash
uv run video-caption preprocess videos/demo.mp4 --method adaptive --upload-mode grid --max-frames 16
```

Run the full captioning pipeline (set `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`, or `FIREWORKS_API_KEY` and `FIREWORKS_MODEL`, in `credentials/.env`; model calls may incur provider charges):

```bash
# Default paths: input/tasks.json -> output/results.json, downloading into videos/
uv run video-caption run --config config/pipeline.example.yaml

# Explicit task/output paths using pre-downloaded videos in videos/
uv run video-caption run \
  --config config/pipeline.yaml \
  --tasks input/tasks2.json \
  --output output/output48_frames_shop.json \
  --videos-dir videos \
  --skip-download

# Module entry point
uv run python -m video_captioning --help
```

### Input and Output Format

The tasks file is a JSON array:

```json
[
  {
    "task_id": "demo",
    "video_url": "https://example.com/demo.mp4",
    "styles": ["formal", "sarcastic"]
  }
]
```

`styles` is optional (defaults to the styles configured in YAML). Records are validated before any download or model call: `task_id` allows ASCII letters, digits, `.`, `_`, and `-` (and must be case-insensitively unique; later duplicates fail in place), `video_url` must be an absolute `http(s)` URL, and `styles` must be non-empty without duplicates. Invalid tasks become `failed` entries without halting the batch.

Results are written in input order:

```json
[
  {
    "task_id": "demo",
    "status": "partial",
    "captions": [
      {"style": "formal", "text": "A demonstration of the application workflow."},
      {"style": "sarcastic", "error": "ModelRequestError: status 429"}
    ]
  },
  {
    "task_id": "bad",
    "status": "failed",
    "captions": [],
    "error": "Invalid task: video_url: Input should be a valid URL"
  }
]
```

`status` is `success` (all requested styles produced `text`), `partial` (at least one style succeeded and one failed), or `failed` (no caption succeeded; task-level `error` gives the redacted reason).

## Python Library Quickstart

Importing `video_captioning` neither imports HTTP/model SDKs nor configures global logging, making it safe to embed inside larger services.

### End-to-End Pipeline and Offline Preprocessing

```python
import asyncio

from video_captioning import (
    Pipeline,
    PipelineConfig,
    PreprocessingConfig,
    VideoProcessor,
    VideoTask,
    load_pipeline_config,
    read_tasks,
    write_results,
)


async def run_batch() -> None:
    # YAML validation is offline and requires no API keys
    config: PipelineConfig = load_pipeline_config("config/pipeline.example.yaml")
    entries = read_tasks("input/tasks.json") or [
        VideoTask(task_id="demo", video_url="https://example.com/demo.mp4", styles=["formal"]),
    ]
    async with Pipeline.from_config(config, videos_dir="videos") as pipeline:
        results = await pipeline.run(entries)
    write_results(results, "output/results.json")


def inspect_frames_offline(video_path: str) -> int:
    # Standalone frame sampling + JPEG encoding (no API keys or model clients)
    prep_cfg = PreprocessingConfig.model_validate({"sampling": {"method": "uniform", "fps": 1.0}})
    preprocessed = VideoProcessor(prep_cfg).process(video_path)
    return preprocessed.post_pruned_count


if __name__ == "__main__":
    asyncio.run(run_batch())
```

`Pipeline.run_detailed` adds per-task stage timings and `failed_stage`, `Pipeline.preprocess_detailed` executes bounded fetching and preprocessing without creating model clients, and `Pipeline(analyzer, captioner, videos=...)` accepts injected collaborators directly.

### Lower-Level Inference API (`video_captioning.inference`)

`video_captioning.inference` wraps OpenAI-compatible chat completion endpoints (OpenRouter and Fireworks). Credentials and fallback defaults are read from environment variables or `credentials/.env`:

```env
MODEL_PROVIDER=openrouter
OPENROUTER_API_KEY=YOUR_OPENROUTER_API_KEY
OPENROUTER_MODEL=YOUR_OPENROUTER_MODEL
FIREWORKS_API_KEY=YOUR_FIREWORKS_API_KEY
FIREWORKS_MODEL=YOUR_FIREWORKS_MODEL
MODEL_TIMEOUT_SECONDS=60
MODEL_TEMPERATURE=0.7
MODEL_MAX_TOKENS=512
```

Run preprocessing, VLM analysis, and styled captioning directly:

```python
import asyncio

from video_captioning import PreprocessingConfig, VideoProcessor
from video_captioning.inference import (
    Captioner,
    StyleModel,
    VideoAnalyzer,
    create_async_chat_client,
)


async def caption_local_video(path: str) -> str:
    video = VideoProcessor(PreprocessingConfig()).process(path)
    async with create_async_chat_client(provider="openrouter") as client:
        analysis = await VideoAnalyzer(client, "detailed_chronological").analyze(video)
        captioner = Captioner({"formal": StyleModel(client)})
        return await captioner.caption(analysis, "formal")


if __name__ == "__main__":
    print(asyncio.run(caption_local_video("videos/demo.mp4")))
```

`VideoAnalyzer` and `Captioner` accept any implementation of the `ChatModel` protocol (`async def chat(messages, *, temperature, max_tokens, timeout_seconds) -> str`). Synchronous scripts can use `ChatClient` and `create_chat_client`.

## Docker

Build the image (includes Python 3.13, locked dependencies, packaged prompts, and `ffmpeg`/`ffprobe`):

```bash
docker build -t video-captioning .
```

The container defaults to `CMD ["video-caption", "run"]` and honors three runtime mount points:

- `/input` — when `/input/tasks.json` exists, it becomes the default `--tasks` input.
- `/output` — when `/output` is mounted, `/output/results.json` becomes the default `--output` path.
- `/config` — optional; `/config/pipeline.yaml` overrides the baked example config at `/app/config/pipeline.yaml`.

Pass secrets strictly at runtime via `--env-file` or `-e` (never bake API keys into image layers with `ENV` or `--build-arg`):

```bash
docker run --rm \
  --env-file credentials/.env \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  video-captioning
```

Mount a custom configuration directory or override `CMD` to run offline validation or subcommands:

```bash
# Custom config mount
docker run --rm \
  -e OPENROUTER_API_KEY -e OPENROUTER_MODEL \
  -v "$PWD/config:/config:ro" \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  video-captioning

# Offline config check inside the container (no API keys required)
docker run --rm video-captioning video-caption config validate /app/config/pipeline.yaml
```

## Benchmarks

The benchmark harness lives in the top-level `benchmarks/` directory of the source checkout (outside the installed `video_captioning` wheel) and drives the public `Pipeline` API. By default it measures fetching and preprocessing only — no model clients are created and no API keys are needed unless `--with-inference` is supplied:

```bash
# Offline preprocessing benchmark (sequential + parallel modes)
uv run python -m benchmarks.run --skip-download

# Inspect a saved JSON report
uv run python -m benchmarks.show output/benchmarks/bench_preprocess_config_both_<timestamp>.json
```

See [`SCRIPT_README.md`](SCRIPT_README.md) and [`test_suite.txt`](test_suite.txt) for sampling comparisons and `--set` override recipes.

## Local Checks

The unit test suite runs completely offline and makes no external model or network API calls:

```bash
uv run --frozen python -m unittest discover -s tests
uv run --frozen video-caption --help
uv run --frozen video-caption config validate config/pipeline.example.yaml
```

When running an individual test module directly instead of `discover -s tests`, include `tests` on `PYTHONPATH` so shared test fixtures resolve:

```bash
PYTHONPATH=tests uv run --frozen python -m unittest tests/test_cli_and_public_api.py
```
