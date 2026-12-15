# Scripts

Run these examples from the repository root.

Install dependencies and register scripts first:

```bash
uv sync --frozen
```

---

## `bench-preprocessing` (alias: `bench`)

**Purpose:** Benchmark `uniform` preprocessing (OpenCV sampling, duplicate
pruning and grid encoding). Processes videos sequentially and makes no model
calls. Downloads default to `{task_id}.mp4` when the URL has no file extension.

**Defined in:** `pyproject.toml` → `[project.scripts]`

**Usage:**

```bash
uv run bench-preprocessing --tasks input/tasks.json --skip_download=True
uv run bench-preprocessing --fps 2 --max_dim 384 --prune_threshold 8 --grid_cols 3 --grid_rows 3
uv run bench-preprocessing --runs 3
uv run bench-preprocessing --help
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--tasks` | str | `input/tasks.json` | Path to tasks JSON file (always read) |
| `--videos_dir` | str | `videos` | Directory for downloaded videos |
| `--output_dir` | str | `output` | Base output directory; reports go to `output/processing/` |
| `--fps` | float | `1.0` | Target frames per second to sample |
| `--max_dim` | int | `512` | Max longest edge when resizing frames |
| `--prune_threshold` | float | `5.0` | Min mean abs-diff to keep a frame (drops near-duplicates) |
| `--grid_cols` | int | `4` | Columns in each base64 grid montage |
| `--grid_rows` | int | `4` | Rows in each base64 grid montage |
| `--max_frames` | int | `240` | Safety cap on sampled frames |
| `--skip_download` | bool | `False` | Skip download; assume `videos/{task_id}.ext` exists |
| `--runs` | int | `1` | Repeat full benchmark N times |

**Output:** `output/processing/bench_YYYYMMDD_HHMMSS.json` with run parameters, per-video metadata, frame/grid counts, and per-phase timings.

---

## `bench-model` (alias: `bench2`)

Measures preprocessing and VLM requests using grid images. It does not run
caption generation or score model quality. It reads model credentials and
defaults from the environment, not pipeline YAML. Model calls may incur charges.

```bash
uv run bench-model --skip_download=True --prompt detailed_chronological --max_frames 32
uv run bench-model --sequential=True --include_responses=True
uv run bench-model --help
```

It accepts the input, output, frame and repeat arguments listed for
`bench-preprocessing`, plus:

| Argument | Default | Description |
|----------|---------|-------------|
| `--prompt` | all analysis prompts | Limit the run to one named prompt |
| `--include_responses` | `False` | Include full model responses in the JSON report |
| `--temperature`, `--max_tokens`, `--timeout_seconds` | model defaults | Override model settings |
| `--sequential` | `False` | Use sequential execution and `uniform` preprocessing |
| `--max_download_workers` | `2` | Download limit in parallel mode |
| `--max_preprocess_workers` | automatic | Preprocessing process count in parallel mode |
| `--max_inference_workers` | `3` | Concurrent VLM requests in parallel mode |

Parallel mode uses `adaptive` preprocessing, so `--fps` and `--prune_threshold`
are accepted but only affect sequential mode. A parallel versus sequential
comparison therefore also changes the sampling method.

Reports identify tasks by `task_id` only; video URLs are not written.

Reports are written to `output/vlm_output/bench_YYYYMMDD_HHMMSS.json` by default.
They include per-task timings, input counts, prompt-level response previews and
statuses, plus optional full responses. No measured results are bundled here.
See [manual benchmark examples](test_suite.txt) for commands that vary these settings.

## `show-output`

Print the model outputs recorded for one task in a `bench-model` report.
Bare filenames are also resolved under `output/vlm_output/`.

```bash
uv run show-output --file bench_YYYYMMDD_HHMMSS.json --task_id demo
```

---

## `upload-drive`

**Purpose:** Upload JSON output files to Google Drive using OAuth. After each successful upload, local files are deleted to avoid duplicate uploads.

**Defined in:** `pyproject.toml` → `[project.scripts]`

### One-time setup

1. Enable **Google Drive API** in Google Cloud Console.
2. Create an **OAuth client ID** (Desktop app) and save the JSON as `credentials/oauth-client.json`.
3. Copy `credentials/.env.example` to `credentials/.env` and set your target folder:

```env
GOOGLE_DRIVE=https://drive.google.com/drive/folders/YOUR_FOLDER_ID
GDRIVE_OAUTH_CLIENT_FILE=credentials/oauth-client.json
GDRIVE_OAUTH_TOKEN_FILE=credentials/token.json
```

4. Authorize once (opens browser):

```bash
uv run upload-drive login
```

### Commands

```bash
# Validate OAuth config, token, and folder access
uv run upload-drive check

# Upload all *.json from a local directory
uv run upload-drive upload --output_dir output
uv run upload-drive upload --output_dir output/processing --subfolder_name bench_results

# Help
uv run upload-drive upload --help
```

**Subcommands:**

| Subcommand | Description |
|------------|-------------|
| `login` | Sign in via browser and save OAuth token to `credentials/token.json` |
| `check` | Verify `.env`, OAuth client/token, and access to the target Drive folder |
| `upload` | Upload all `*.json` files from `--output_dir` to Drive |

**Upload arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--output_dir` | str | `output` | Local directory containing JSON files to upload |
| `--subfolder_name` | str | *(none)* | Optional subfolder created under `GOOGLE_DRIVE` |

### Example end-to-end flow

```bash
# 1. Run benchmark (writes JSON to output/processing/)
uv run bench-preprocessing

# 2. Upload benchmark results to Drive
uv run upload-drive upload --output_dir output/processing --subfolder_name bench_results
```

Or with the `run` workflow output:

```bash
uv run run
uv run upload-drive upload --output_dir output
```

**Notes:**
- Only top-level `*.json` files in `--output_dir` are uploaded (not nested subdirectories).
- Re-run `uv run upload-drive login` if the token expires or scopes change.

---

## `run`

**Purpose:** Run the full caption workflow: read tasks, download/preprocess videos (grid or
frames mode), call the VLM and caption models, and write results JSON.

**Defined in:** `video_captioning.cli`, installed as `run`.

**Usage:**

```bash
uv run run --config config/pipeline.example.yaml
uv run run --tasks input/tasks2.json --output output/results.json --skip_download
uv run python -m video_captioning --config config/pipeline.yaml --videos_dir /data/videos
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config` | str | `/config/pipeline.yaml` if mounted, else `config/pipeline.yaml` | Pipeline YAML (processing settings only); a supplied path must exist |
| `--tasks` | str | `/input/tasks.json` if present, else `input/tasks.json` | Tasks JSON |
| `--output` | str | `/output/results.json` if `/output` exists, else `output/results.json` | Results JSON |
| `--videos_dir` | str | `videos` | Download directory, or location of local videos |
| `--skip_download` | bool | `False` | Use existing `{videos_dir}/{task_id}{ext}` files |

Default paths are relative to the project root; explicit relative paths to the
current directory. API keys come from the environment or `credentials/.env`.
`uv run python src/main.py` remains a compatibility launcher in the checkout.

---

## `python -m video_captioning.preprocessing`

**Purpose:** Preprocess one local video (read, sample, prune for `uniform`,
encode) and print a summary. Needs no API keys; `adaptive` needs `ffmpeg`.

**Usage:**

```bash
uv run python -m video_captioning.preprocessing videos/v1.mp4 [uniform|adaptive] [grid|frames]
```

**Arguments:**

| Argument | Required | Description |
|----------|----------|-------------|
| `video_path` | yes | Path to the local video file |
| method | no | `adaptive` (default) or `uniform` |
| upload mode | no | `grid` (default) or `frames` |

The command prints a summary; it does not write the encoded images. From
Python, use `VideoProcessor(PreprocessingConfig(...)).process(path)` from
`video_captioning.preprocessing` to get the images and metadata.

---

## Adding a new script

1. Add a `cli()` entry point (or similar) in your module.
2. Register it in `pyproject.toml`:

```toml
[project.scripts]
my-script = "mypackage.mymodule:cli"
```

3. Run `uv sync` to install the new script.
4. Document it in this file.
