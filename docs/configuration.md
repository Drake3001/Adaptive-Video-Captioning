# Pipeline configuration

The `run` command merges the selected YAML mapping over built-in defaults.
See [the example](../config/pipeline.example.yaml) for a runnable starting
point once model environment variables are set.

## Files and paths

- With no `--config`, the CLI looks for `/config/pipeline.yaml` first, then
  `config/pipeline.yaml` in the current directory and finally in the project
  root. A supplied `--config` must resolve to a file; relative paths are
  looked up in the current directory and then the project root.
- Relative `input.tasks`, `input.videos_dir` and `output.path` are always
  resolved from the project root, even for YAML stored elsewhere. The source
  checkout uses the repository root; the installed package uses the current
  working directory (`/app` in Docker).
- An existing `/input/tasks.json` replaces `input.tasks`, and an existing
  `/output` directory sends results to `/output/results.json`. The image
  copies `pipeline.example.yaml` to `/app/config/pipeline.yaml`, so it uses
  OpenRouter and enables downloads unless a mounted config changes that.
- The team's checked-in `config/pipeline.yaml` uses `input/tasks2.json`,
  existing local video files, `smart` frame uploads and both Fireworks and
  OpenRouter. Its output path is `output/output48_frames_shop.json`.

## Input and output

| Key | Built-in default | Meaning |
|-----|------------------|---------|
| `input.tasks` | `input/tasks.json` | Task JSON file |
| `input.videos_dir` | `videos` | Download or local-video directory |
| `input.skip_download` | `false` | Read files already named `{task_id}.{ext}` |
| `output.path` | `output/results.json` | Destination for the complete results array |

Use the extension from the URL path (lowercased), or `.mp4` if the path does
not specify one. A task may override the YAML caption style selection with
its own `styles` array.

## Preprocessing and concurrency

| `pipeline` key | Built-in default | Meaning |
|----------------|------------------|---------|
| `strategy` | `smart` | `smart` or `naive`; `smart` needs `ffmpeg` and `ffprobe` |
| `upload_mode` | `grid` | JPEG contact sheets (`grid`) or individual JPEGs (`frames`) |
| `context_frames` | `4` | `smart` only: maximum background context frames to keep |
| `fps` | `1.0` | `naive` only: target sampling rate |
| `max_dim` | `512` | Maximum longest edge when resizing selected frames |
| `prune_threshold` | `5.0` | `naive` only: mean absolute-difference pruning threshold |
| `grid_cols`, `grid_rows` | `4`, `4` | Grid layout; unused in `frames` mode |
| `max_frames` | `240` | Cap on samples before pruning (`naive`) or on final selected frames (`smart`); `null` disables the cap |
| `concurrency.max_download_workers` | `2` | Simultaneous video resolutions |
| `concurrency.max_preprocess_workers` | `null` | Process count; `null` chooses the smaller of task count and CPU count |
| `concurrency.max_inference_workers` | `3` | Shared limit on concurrent VLM and caption requests |

Use positive numbers for dimensions, FPS, frame caps and worker limits.
The bundled example overrides `max_frames` to `32`.

## Models and prompts

| Key | `vlm` default | `captions` default |
|-----|---------------|--------------------|
| `provider` | `null` | `null` |
| `model` | `null` | `null` |
| `temperature` | `0.0` | `null` (style default for caption requests) |
| `max_tokens` | `1024` | `512` |
| `timeout_seconds` | `60.0` | `60.0` |
| `prompt` | `detailed_chronological` | Not applicable |
| `styles` | Not applicable | `null` (all built-in styles) |

Analysis prompt names: `concise_factual`, `detailed_chronological`,
`detailed_chronological_frames`, `structured_breakdown`. In `frames` mode
`detailed_chronological` switches to `detailed_chronological_frames`; other
explicit prompt names are used as supplied.

Caption style names: `formal`, `humorous_non_tech`, `humorous_tech`, `sarcastic`.
The default request temperature is `0.7` for `formal` and `1.0` for the
other styles. `captions.styles` accepts `null`, a list of names, or a mapping
from style name to model-stage overrides. Mapping entries inherit unset
fields from `captions`; an empty mapping for a style inherits all fields.

```yaml
captions:
  provider: openrouter
  styles:
    formal: {}
    sarcastic:
      temperature: 0.4
      max_tokens: 300
```

Set secrets in the process environment or `credentials/.env`, not in YAML.
Existing process environment variables take precedence over the dotenv file.

| Variable | Use |
|----------|-----|
| `MODEL_PROVIDER` | Fallback when no provider is specified; defaults to `openrouter` |
| `OPENROUTER_API_KEY`, `FIREWORKS_API_KEY` | Required for the selected provider(s) |
| `OPENROUTER_MODEL`, `FIREWORKS_MODEL` | Model fallback for each provider when no model is specified |
| `MODEL_BASE_URL` | Optional shared override for the provider API base URL |
| `MODEL_TIMEOUT_SECONDS`, `MODEL_TEMPERATURE`, `MODEL_MAX_TOKENS` | Client fallbacks when stage settings are `null`; built-in defaults are `60`, `0.7`, `512`. The caption style temperature still applies to caption requests when the stage temperature is `null`. |
