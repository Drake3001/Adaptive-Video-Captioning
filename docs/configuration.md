# Pipeline configuration

Configuration is split by responsibility:

| What | Where | Validated by |
|------|-------|--------------|
| How videos are processed | Pipeline YAML | `video_captioning.config.PipelineConfig` |
| Which tasks, where results and videos go | CLI arguments (`--tasks`, `--output`, `--videos_dir`, `--skip_download`) | `video_captioning.cli` |
| API keys and client fallbacks | Environment / `credentials/.env` | `video_captioning.models.settings.ModelSettings` |

Loading and validating a YAML file needs no API keys and no task or video
files. Keys are only read when model clients are created for a run.

```python
from video_captioning.config import PipelineConfig

cfg = PipelineConfig.from_yaml("config/pipeline.example.yaml")  # raises ConfigError
options = cfg.preprocess_options       # options for video_captioning.preprocessing
```

See [the example](../config/pipeline.example.yaml) for a starting point.

## Files and paths

- With no `--config`, the CLI looks for `/config/pipeline.yaml` first, then
  `config/pipeline.yaml` in the current directory and finally in the project
  root. A supplied `--config` must resolve to a file; relative paths are
  looked up in the current directory and then the project root.
- `--tasks` defaults to `/input/tasks.json` when it exists, otherwise
  `input/tasks.json`; `--output` defaults to `/output/results.json` when
  `/output` exists, otherwise `output/results.json`; `--videos_dir` defaults
  to `videos/`. Defaults are relative to the project root (`/app` in Docker),
  explicit relative paths to the current directory.
- With `--skip_download`, videos must already exist as
  `{videos_dir}/{task_id}{ext}`, where `ext` is the lowercased URL path
  extension or `.mp4`.

## YAML schema

Every key is optional; omitted keys use the defaults below. Unknown keys are
rejected (including typos inside sections), as is the old flat layout
(`input`, `output`, `pipeline`, `vlm`, `captions`).

### `preprocessing`

| Key | Default | Constraint | Meaning |
|-----|---------|------------|---------|
| `strategy` | `smart` | `smart` \| `naive` | `smart` needs `ffmpeg` and `ffprobe` |
| `sampling.fps` | `1.0` | > 0 | `naive` only: target sampling rate |
| `sampling.max_frames` | `240` | ≥ 1 or `null` | Cap before pruning (`naive`) or on selected frames (`smart`); `null` disables |
| `sampling.context_frames` | `4` | ≥ 0 | `smart` only: background context frames to keep |
| `sampling.prune_threshold` | `5.0` | ≥ 0 | `naive` only: mean absolute-difference pruning threshold |
| `encoding.upload_mode` | `grid` | `grid` \| `frames` | JPEG contact sheets or individual JPEGs |
| `encoding.max_dim` | `512` | ≥ 16 | Longest edge of each frame in pixels |
| `encoding.grid_cols`, `encoding.grid_rows` | `4`, `4` | ≥ 1 | Grid layout; unused in `frames` mode |

### `inference`

`inference.analysis` configures the VLM call, `inference.captions` the
caption calls. Both accept the model-stage keys:

| Key | `analysis` default | `captions` default | Constraint |
|-----|--------------------|--------------------|------------|
| `provider` | `null` | `null` | `openrouter` \| `fireworks` \| `null` (env `MODEL_PROVIDER`) |
| `model` | `null` | `null` | `null` uses `OPENROUTER_MODEL` / `FIREWORKS_MODEL` |
| `temperature` | `0.0` | `null` (style default) | 0–2 |
| `max_tokens` | `1024` | `512` | ≥ 1 |
| `timeout_seconds` | `60` | `60` | > 0 |

`analysis.prompt` (default `detailed_chronological`) must be one of
`concise_factual`, `detailed_chronological`, `detailed_chronological_frames`,
`structured_breakdown`. In `frames` mode `detailed_chronological` switches to
`detailed_chronological_frames`.

`captions.styles` is `null` (all styles), a list of names, or a mapping from
style name to overrides. Names must be unique and one of `formal`,
`humorous_non_tech`, `humorous_tech`, `sarcastic`. In a mapping, only the keys
written for a style replace the `captions` values (an explicit `null` resets a
value); `{}` inherits everything. The default request temperature is `0.7` for
`formal` and `1.0` for the other styles when the resolved temperature is `null`.

```yaml
inference:
  captions:
    provider: openrouter
    styles:
      formal: {}
      sarcastic:
        temperature: 0.4
        max_tokens: 300
```

### `execution`

| Key | Default | Constraint | Meaning |
|-----|---------|------------|---------|
| `max_download_workers` | `2` | ≥ 1 | Simultaneous video resolutions |
| `max_preprocess_workers` | `null` | ≥ 1 or `null` | Process count; `null` uses min(task count, CPU count) |
| `max_inference_workers` | `3` | ≥ 1 | Shared limit on concurrent VLM and caption requests |

## Environment and secrets

Set secrets in the process environment or `credentials/.env`, never in YAML.
Process environment variables take precedence over the dotenv file; empty
values count as unset. Keys are held as `SecretStr` and are not shown in
`repr` output; client configs hide the key from their `repr` too.

| Variable | Use |
|----------|-----|
| `MODEL_PROVIDER` | Fallback when no provider is configured; defaults to `openrouter` |
| `OPENROUTER_API_KEY`, `FIREWORKS_API_KEY` | Required for each provider in use |
| `OPENROUTER_MODEL`, `FIREWORKS_MODEL` | Model fallback when no model is configured |
| `MODEL_BASE_URL` | Optional shared override for the provider API base URL |
| `MODEL_TIMEOUT_SECONDS`, `MODEL_TEMPERATURE`, `MODEL_MAX_TOKENS` | Client fallbacks when a stage value is `null` (defaults `60`, `0.7`, `512`; validated as > 0, 0–2, ≥ 1) |
