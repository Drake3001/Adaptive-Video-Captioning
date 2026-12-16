# Pipeline configuration

Configuration is split by responsibility:

| What | Where | Validated by |
|------|-------|--------------|
| How videos are processed | Pipeline YAML | `video_captioning.PipelineConfig` (`video-caption config validate`) |
| Which tasks, where results and videos go | `video-caption run` CLI options (`--tasks`, `--output`, `--videos-dir`, `--skip-download`) | `video_captioning.cli` |
| API keys and client fallbacks | Environment / `credentials/.env` | `video_captioning.inference.ModelSettings` |

Loading and validating a YAML file needs no API keys, no network access, and no
task or video files. Keys are only read when model clients are created for a
run.

From the command line, validate the resolved default configuration or an
explicit YAML file offline (exits `0` with a summary of sampling, upload mode,
prompt, and styles, or `2` on invalid YAML/schema without configuring logging or
importing HTTP/model SDKs):

```bash
uv run video-caption config validate
uv run video-caption config validate config/pipeline.example.yaml
```

From Python:

```python
from video_captioning import PipelineConfig, load_pipeline_config

cfg = PipelineConfig.from_yaml("config/pipeline.example.yaml")  # raises ConfigError
default_cfg = load_pipeline_config()                            # resolves /config or config/pipeline.yaml
cfg.preprocessing                                               # a PreprocessingConfig instance
```

The `preprocessing` section is the package's `PreprocessingConfig`, so it can
also be used on its own without a pipeline file or API keys:

```python
from video_captioning import PreprocessingConfig, VideoProcessor

config = PreprocessingConfig.model_validate({"sampling": {"method": "uniform", "fps": 2.0}})
result = VideoProcessor(config).process("videos/demo.mp4")  # raises PreprocessingError
```

See [the example](../config/pipeline.example.yaml) for a starting point.

## Files and paths

- With no `--config` on `video-caption run` (or no `PATH` argument on
  `video-caption config validate`), the CLI looks for `/config/pipeline.yaml`
  first, then `config/pipeline.yaml` in the current directory and finally in
  the project root. A supplied `--config` (or `PATH`) must resolve to a file;
  relative paths are looked up in the current directory and then the project
  root (if a matching path is a directory, loading fails immediately instead of
  falling back). (`video-caption preprocess` uses built-in `PreprocessingConfig()`
  defaults unless `--config` is explicitly provided.)
- On `video-caption run`, `--tasks` defaults to `/input/tasks.json` when it
  exists, otherwise `input/tasks.json`; `--output` defaults to
  `/output/results.json` when `/output` exists, otherwise
  `output/results.json`; `--videos-dir` defaults to `videos/`. Defaults are
  relative to the project root (`/app` in Docker), explicit relative paths to
  the current directory.
- With `--skip-download`, videos must already exist as
  `{videos_dir}/{task_id}{ext}`, where `ext` is the lowercased URL path
  extension or `.mp4`.

## YAML schema

Every key is optional; omitted keys use the defaults below. Unknown keys are
rejected (including typos inside sections), as is the old flat layout
(`input`, `output`, `pipeline`, `vlm`, `captions`). Numbers must be finite
(`.inf` and `.nan` are rejected).

### `preprocessing`

| Key | Default | Constraint | Meaning |
|-----|---------|------------|---------|
| `reading.max_dim` | `512` | ≥ 16 | Longest edge of each decoded frame in pixels |
| `sampling.method` | `adaptive` | `adaptive` \| `uniform` | `adaptive`: FFmpeg decoding, frames chosen by `sampling.allocation` (needs `ffmpeg` and `ffprobe`); `uniform`: OpenCV, fixed rate |
| `sampling.fps` | `1.0` | > 0 | `uniform` only: target sampling rate |
| `sampling.max_frames` | `240` | ≥ 1 or `null` | Cap before pruning (`uniform`) or on selected frames (`adaptive`); `null` disables (not allowed with `proportional`). For `adaptive` it also bounds memory: at most `max_frames` + 16 decoded frames (`gaussian`) or `max_frames` + 1 (`proportional`) are held, at the cost of a second decoding pass for long or busy videos; with `null` all candidate frames are held |
| `sampling.context_frames` | `4` | ≥ 0 | `adaptive` only. `gaussian`: random background frames to keep; with `0` no background candidates are collected or held. `proportional`: frames placed in the largest gaps of the timeline; must not exceed `max_frames` |
| `sampling.seed` | `null` | integer or `null` | `adaptive` with `gaussian` only (rejected with `proportional`, which is deterministic): fixes the random selection, so repeated runs of the same package version select the same frames. Selections may differ from older versions for the same seed (for example, a frame is no longer selected twice as background and important) |
| `sampling.allocation.method` | `gaussian` | `gaussian` \| `proportional` | `adaptive` only. `gaussian`: frames around detected changes, sampled with Gaussian weights, plus background frames (unchanged default). `proportional`: activity-proportional spread over time, see below; rejected with `method: uniform` |
| `sampling.allocation.window_seconds` | `1.0` | > 0 | `proportional` only: length of the fixed time windows `[k·W, (k+1)·W)` |
| `sampling.allocation.alpha` | `1.0` | > 0 | `proportional` only: exponent on the window strength; > 1 concentrates frames on the most active windows, < 1 evens them out |
| `sampling.allocation.mean_weight` | `0.7` | 0–1 | `proportional` only: window strength `S = mean_weight·mean + (1 − mean_weight)·max` of the frame activity |
| `sampling.allocation.min_interval_seconds` | `0.25` | ≥ 0 | `proportional` only: minimum time between any two selected frames, across windows; may return fewer than `max_frames` frames for short clips |
| `sampling.scoring` | `null` | mapping or `null` | `proportional` only (rejected otherwise); `null` uses the defaults below |
| `sampling.scoring.motion_weight`, `sampling.scoring.structure_weight` | `0.6`, `0.4` | ≥ 0, sum > 0 | Weights of motion (P95 of the fast/slow moving-average difference) and structure (Laplacian variance of that difference) |
| `sampling.scoring.*` (advanced) | see `ActivityScoringConfig` | validated | `max_dim` (128, comparison image size), `blur_kernel` (5, odd), `fast_tau_seconds` (0.05) < `slow_tau_seconds` (0.5), `motion_noise_floor` (2.0), `motion_min_range` (12.0), `structure_noise_floor` (1.0), `structure_min_range` (20.0), `smoothing_seconds` (0.2), `noise_threshold` (0.05, < 1), `raw_weight` (0.5, 0–1) |
| `pruning.threshold` | `5.0` | ≥ 0 | `uniform` only: mean absolute-difference threshold for dropping near-duplicates |
| `encoding.upload_mode` | `grid` | `grid` \| `frames` | JPEG contact sheets or individual JPEGs |
| `encoding.grid_cols`, `encoding.grid_rows` | `4`, `4` | ≥ 1 | Grid layout; unused in `frames` mode |
| `encoding.jpeg_quality` | `85` | 1–100 | JPEG quality of grids and frames |

#### Proportional allocation

`sampling.allocation.method: proportional` spends the frame budget where the
video is active instead of around single detected changes:

```yaml
preprocessing:
  sampling:
    method: adaptive
    max_frames: 32               # required (finite) for proportional
    context_frames: 4            # placed in the largest gaps; <= max_frames
    allocation:
      method: proportional
      window_seconds: 1.0
      alpha: 1.0
      mean_weight: 0.7
      min_interval_seconds: 0.25
    scoring:                     # optional; omitted keys use the defaults
      motion_weight: 0.6
      structure_weight: 0.4
```

Behaviour:

- Every decoded frame gets an activity value in [0, 1] (motion and
  structure on an absolute noise scale, robustly normalised, lightly
  smoothed). Time constants are in seconds, so 24, 30 and 60 FPS behave the
  same.
- The timeline is cut into windows of `window_seconds`. `max_frames −
  context_frames` frames are split between the windows in proportion to
  `(S / max S)^alpha` (largest remainders, never more than a window can hold
  at `min_interval_seconds`); each window takes its strongest frames.
  Windows with no activity get no active frames. Equal windows (e.g. a
  constant signal) are chosen spread over time.
- `context_frames` and any slots that could not be used go to the middle of
  the largest gaps, still at least `min_interval_seconds` apart.
- A clip with no activity at all (static) is covered evenly.
- The result is chronological, without duplicates and repeatable (no
  randomness; `seed` is rejected). Fewer than `max_frames` frames are
  returned when the spacing does not allow more.

Cost: one decoding pass scores every frame (a downscaled greyscale copy and
two floats per frame, no images kept); a video with more frames than
`max_frames` is decoded a second time to fetch only the selected frames, and
that pass stops after the last one. At most `max_frames` + 1 full frames are
in memory. The per-frame scoring (resize, blur, two moving averages, a
percentile and a Laplacian on a 128-pixel image) is the extra CPU compared to
`gaussian`; the default `gaussian` allocation does not run it. The placement
is greedy: near selected frames it can leave a slot of the optimum unused.

Keys of the previous layout are rejected with a hint: `strategy` is now
`sampling.method` (`smart` → `adaptive`, `naive` → `uniform`),
`encoding.max_dim` is `reading.max_dim` and `sampling.prune_threshold` is
`pruning.threshold`.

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
| `max_in_flight_tasks` | `null` | ≥ 1 or `null` | Tasks between the start of their fetch and their result; `1` processes videos strictly one after another, `null` adds no bound |

The stage limits apply to each stage separately, so even with all of them at
`1` one task's download overlaps another task's preprocessing or model calls;
only `max_in_flight_tasks: 1` makes a run fully sequential. It applies to
captioning and to model-free preprocessing runs alike.

## Environment and secrets

Set secrets in the process environment or `credentials/.env`, never in YAML.
Process environment variables take precedence over the dotenv file; empty or
whitespace-only values count as unset, and surrounding whitespace is stripped.
Numbers must be finite. Keys are held as `SecretStr` and are not shown in
`repr` output; client configs hide the key from their `repr` too.

| Variable | Use |
|----------|-----|
| `MODEL_PROVIDER` | Fallback when no provider is configured; defaults to `openrouter` |
| `OPENROUTER_API_KEY`, `FIREWORKS_API_KEY` | Required for each provider in use |
| `OPENROUTER_MODEL`, `FIREWORKS_MODEL` | Model fallback when no model is configured |
| `MODEL_BASE_URL` | Optional shared override for the provider API base URL |
| `MODEL_TIMEOUT_SECONDS`, `MODEL_TEMPERATURE`, `MODEL_MAX_TOKENS` | Client fallbacks when a stage value is `null` (defaults `60`, `0.7`, `512`; validated as > 0, 0–2, ≥ 1) |
