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
needs `ffmpeg` and `ffprobe` on `PATH`; the Docker image includes both. The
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

The test suite does not call external model APIs. Use `bench-preprocessing`
(`bench`) to measure video preprocessing, or `bench-model` (`bench2`) to
include configured model calls. See the [command reference](SCRIPT_README.md)
for the sampling method used by each benchmark mode.

## Output

Write a list of dicts to a timestamped JSON file in any directory:

```python
from video_captioning.io.api import configure_logging, save_output

configure_logging()
output_path = save_output(tasks, output_dir="output")
```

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

## Google Drive Upload (OAuth)

Upload JSON files from a local output directory to your personal Google Drive folder. After each successful upload, the local file is deleted to avoid duplicate uploads.

### 1. Enable Google Drive API

1. Open [Google Cloud Console](https://console.cloud.google.com/).
2. Create or select a project and enable the **Google Drive API**.
3. Configure the **OAuth consent screen** (External is fine for personal use; add your email as a test user if the app is in Testing mode).
4. Create an **OAuth client ID** of type **Desktop app**.
5. Download the JSON and save it as `credentials/oauth-client.json`.

### 2. Configure `credentials/.env`

Copy `credentials/.env.example` to `credentials/.env` and set:

```env
GOOGLE_DRIVE=https://drive.google.com/drive/folders/YOUR_FOLDER_ID
GDRIVE_OAUTH_CLIENT_FILE=credentials/oauth-client.json
GDRIVE_OAUTH_TOKEN_FILE=credentials/token.json
```

`GOOGLE_DRIVE` accepts either a shared folder URL or a raw folder ID. You can also use `GDRIVE_FOLDER_ID` instead.

### 3. Authorize once

```bash
uv run upload-drive login
```

This opens a browser so you can sign in with your Google account and grant Drive access. The token is saved locally to `credentials/token.json`.

### 4. Validate

```bash
uv run upload-drive check
```

### 5. Upload outputs

```bash
uv run upload-drive upload --output_dir output
uv run upload-drive upload --output_dir output --subfolder_name run_2026_07_09
```

Or from Python:

```python
from video_captioning.io.api import configure_logging, save_output, upload_to_drive

configure_logging()

output_path = save_output(tasks, output_dir="output")
uploaded_ids = upload_to_drive("output", subfolder_name="run_2026_07_08")
```

If `subfolder_name` is provided, the uploader creates that subfolder under the configured Drive folder when it does not already exist.
