# AMD

This hackathon project turns video URLs or local recordings into captions in
multiple styles. It selects and encodes video frames, asks a vision-language
model (VLM) for structured analysis, then sends that analysis to a text model
to write captions.

- [Command reference](SCRIPT_README.md)
- [Architecture and data flow](docs/architecture.md)
- [YAML configuration and environment variables](docs/configuration.md)

## Setup

Use Python 3.13 or newer with `uv`. The default `adaptive` sampling method also
needs `ffmpeg` and `ffprobe` (5.1 or newer) on `PATH`; the Docker image includes both. The
`uniform` method uses OpenCV and does not require the FFmpeg executables.

```bash
uv sync --frozen
cp credentials/.env.example credentials/.env   # then fill in your own keys (git-ignored)
```

## Running the pipeline

For a first run, set `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` in
`credentials/.env`. Choose a model that supports images and text. The example
downloads videos from `input/tasks.json` and uses the same model for analysis
and captioning. Model calls may incur charges.

```bash
uv run run --config config/pipeline.example.yaml
```

The YAML holds processing settings only. Tasks, output and video locations
are CLI arguments (defaults: `input/tasks.json`, `output/results.json`,
`videos/`). The team's `config/pipeline.yaml` uses Fireworks and OpenRouter
and expects already downloaded videos:

```bash
uv run run --config config/pipeline.yaml --tasks input/tasks2.json \
  --output output/output48_frames_shop.json --skip_download
```

The input is a JSON array, for example:

```json
[{"task_id": "demo", "video_url": "https://example.com/demo.mp4", "styles": ["formal"]}]
```

`styles` is optional. Tasks are validated before any download or model call:
`task_id` may only contain letters, digits, `.`, `_` and `-` (it becomes a file
name), `video_url` must be an absolute http(s) URL and `styles`, when given, a
non-empty list without duplicates. An invalid record does not stop the batch.

The result is a JSON array in input order:

```json
[
  {"task_id": "demo", "status": "partial", "captions": [
    {"style": "formal", "text": "A demo of the application."},
    {"style": "sarcastic", "error": "ModelRequestError: ..."}
  ]},
  {"task_id": "bad", "status": "failed", "captions": [], "error": "Invalid task: video_url: ..."}
]
```

`status` is `success` (every style has `text`), `partial` (some styles have
`error`) or `failed` (no caption; the task-level `error` explains why).
Choose `preprocessing.encoding.upload_mode: grid` for JPEG contact sheets or
`frames` for individual JPEGs. Error texts in results and logs are short
categories (for example `DownloadError: HTTP 403`); URLs, query strings,
provider payloads and keys are never copied into them. Task IDs must be unique
(case-insensitively); later duplicates fail without being processed.

### Docker

```bash
docker build -t amd-track2 .
docker run --rm --env-file credentials/.env \
  -v "$PWD/input:/input:ro" -v "$PWD/output:/output" \
  amd-track2
# Optional: add -v "$PWD/my-config:/config:ro" before the image name.
```

With these mounts, the container reads `/input/tasks.json` and writes
`/output/results.json` (explicit `--tasks`/`--output` arguments override them). The optional config mount must contain `pipeline.yaml`;
otherwise the default uses the example config installed at `/app/config/pipeline.yaml`.
Pass keys at runtime (`--env-file` or `-e OPENROUTER_API_KEY -e FIREWORKS_API_KEY`);
do not use `--build-arg` or `ENV` for secrets, as they can persist in image layers.

## Local checks

```bash
uv run --frozen python -m unittest discover -s tests
uv run --frozen run --help
```

The test suite does not call external model APIs. To measure the pipeline,
run the benchmarks from the checkout (they are not installed with the
package): `uv run python -m benchmarks.run --skip-download` measures fetching
and preprocessing without any model; add `--with-inference` to include the
configured model calls. See the [command reference](SCRIPT_README.md).

## Pipeline API

The `run` command is a thin wrapper around the public pipeline:

```python
import asyncio

from video_captioning.config import load_pipeline_config
from video_captioning.pipeline import Pipeline
from video_captioning.storage import read_tasks, write_results


async def main() -> None:
    config = load_pipeline_config()  # validating YAML needs no API keys
    async with Pipeline.from_config(config, videos_dir="videos") as pipeline:
        results = await pipeline.run(read_tasks("input/tasks.json"))
    write_results(results, "output/results.json")


asyncio.run(main())
```

`run_detailed` adds per-task stage timings and the `failed_stage`, and
`preprocess_detailed` fetches and preprocesses without any model or key. The
constructor `Pipeline(analyzer, captioner, videos=...)` accepts injected
fakes. Importing the package configures no logging; see
[the architecture notes](docs/architecture.md#python-api).

## Inference API

`video_captioning.inference` calls OpenAI-compatible chat completion APIs
(OpenRouter or Fireworks) through the official `openai` SDK. Keys come from
the environment or `credentials/.env`:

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

Analyse a preprocessed video and caption it (clients are closed by `async with`):

```python
import asyncio

from video_captioning.inference import Captioner, StyleModel, VideoAnalyzer, create_async_chat_client
from video_captioning.preprocessing import PreprocessingConfig, VideoProcessor


async def caption(path: str) -> str:
    video = VideoProcessor(PreprocessingConfig()).process(path)  # no API keys needed
    async with create_async_chat_client(provider="openrouter") as client:
        analysis = await VideoAnalyzer(client, "detailed_chronological").analyze(video)
        return await Captioner({"formal": StyleModel(client)}).caption(analysis, "formal")


print(asyncio.run(caption("videos/demo.mp4")))
```

`VideoAnalyzer` and `Captioner` accept any object with an async
`chat(messages, *, temperature, max_tokens, timeout_seconds)` method (the
`ChatModel` protocol), so tests can pass fakes. `ChatClient` /
`create_chat_client` are blocking equivalents for scripts.
