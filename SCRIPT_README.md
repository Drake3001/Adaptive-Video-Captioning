# CLI and Benchmark Reference

Run these commands from the repository root after installing locked dependencies:

```bash
uv sync --frozen
```

---

## Pipeline CLI: `video-caption`

**Defined in:** `video_captioning.cli:cli` (installed as `video-caption`, and also available via `python -m video_captioning`).

```bash
uv run video-caption --help
uv run python -m video_captioning --help
```

### `video-caption run`

**Purpose:** Run the end-to-end captioning pipeline — load and validate the pipeline YAML and tasks JSON, download or resolve local videos, sample and encode frames (`grid` or `frames` mode), execute VLM analysis and per-style caption requests, and write the input-ordered results JSON.

```bash
uv run video-caption run --config config/pipeline.example.yaml
uv run video-caption run --tasks input/tasks2.json --output output/results.json --skip-download
uv run python -m video_captioning run --config config/pipeline.yaml --videos-dir /data/videos --skip-download
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--config` | path | `/config/pipeline.yaml` if mounted, else `config/pipeline.yaml` | Pipeline YAML (processing settings only); an explicit path must exist |
| `--tasks` | path | `/input/tasks.json` if present, else `input/tasks.json` | Tasks JSON array |
| `--output` | path | `/output/results.json` if `/output` exists, else `output/results.json` | Results JSON output file |
| `--videos-dir` | path | `videos/` | Download directory or location of existing local videos |
| `--skip-download` | flag | `False` | Read existing `{videos_dir}/{task_id}{ext}` files instead of downloading |

Default paths are resolved relative to the project root (`/app` in Docker); explicit relative paths resolve against the current working directory. API keys and provider fallbacks come from the environment or `credentials/.env`. Exits `0` when results are written (individual task failures are recorded in the output JSON), `2` on invalid configuration or unreadable inputs, and `1` if writing the output file fails.

---

### `video-caption preprocess`

**Purpose:** Preprocess a single local video offline (decode, sample, prune for `uniform`, and encode JPEG grids or frames) and print a summary line. Needs no API keys, configures no logging, and does not import HTTP/model SDKs (`adaptive` requires `ffmpeg` and `ffprobe` on `PATH`).

```bash
uv run video-caption preprocess videos/v1.mp4
uv run video-caption preprocess videos/v1.mp4 --method uniform --upload-mode frames --max-frames 16
uv run video-caption preprocess videos/v1.mp4 --config config/pipeline.example.yaml --upload-mode grid
```

| Argument / Option | Required | Default | Description |
|-------------------|----------|---------|-------------|
| `VIDEO` | yes | — | Local video file to preprocess |
| `--config` | no | built-in `PreprocessingConfig()` | Optional pipeline YAML providing base preprocessing settings |
| `--method` | no | from `--config` or `adaptive` | `adaptive` or `uniform` (switching to `uniform` clears adaptive-only `allocation`, `scoring`, and `seed` settings from `--config`) |
| `--upload-mode` | no | from `--config` or `grid` | `grid` or `frames` |
| `--max-frames` | no | from `--config` or `240` | Maximum number of frames to sample |

Prints `<video>: <count> frames -> <grids> grids / <frames> frames, duration=<sec>s, size=<W>x<H>` and does not write encoded images to disk. Exits `0` on success, `2` on invalid configuration/options, and `1` on `PreprocessingError`. From Python, call `VideoProcessor(PreprocessingConfig(...)).process(path)` imported from `video_captioning` to obtain the encoded images and metadata.

---

### `video-caption config validate`

**Purpose:** Validate a pipeline YAML file offline without API keys, network access, logging side effects, or HTTP/model SDK imports.

```bash
uv run video-caption config validate
uv run video-caption config validate config/pipeline.example.yaml
```

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `PATH` | no | `/config/pipeline.yaml` if mounted, else `config/pipeline.yaml` | Pipeline YAML path to validate |

Prints the resolved path and effective summary (`sampling`, `upload_mode`, `prompt`, `styles`) and exits `0`, or writes `error: ...` to `stderr` and exits `2`.

---

## Benchmarks: `python -m benchmarks.run` and `python -m benchmarks.show`

**Purpose:** Measure the pipeline across a tasks file. The benchmark tools live in the top-level `benchmarks/` directory of the source checkout (they are not part of the installed wheel) and drive the public `Pipeline` API (`preprocess_detailed`, or `run_detailed` with `--with-inference`).

```bash
uv run python -m benchmarks.run --tasks input/tasks.json --skip-download
uv run python -m benchmarks.run --sampling proportional --set preprocessing.sampling.max_frames=16
uv run python -m benchmarks.run --mode sequential --runs 3
uv run python -m benchmarks.run --with-inference          # calls the configured models; may incur charges
uv run python -m benchmarks.run --help
```

By default only fetching and preprocessing are measured: no model client is created and no API key is needed. `--with-inference` runs VLM analysis and styled captioning as well.

| Option | Default | Description |
|--------|---------|-------------|
| `--config` | as `video-caption run` | Base pipeline YAML; its settings are preserved |
| `--tasks` | `input/tasks.json` | Tasks JSON |
| `--videos-dir` | `videos` | Download directory or location of local videos |
| `--skip-download` | off | Read existing `{task_id}{ext}` files instead of downloading |
| `--mode` | `both` | `sequential` (one video at a time, every stage limit `1`), `parallel` (configured `execution`), or `both` |
| `--sampling` | `config` | `uniform`, `gaussian`, `proportional`, or `config` to keep the YAML's choice |
| `--set KEY=VALUE` | none | Override a config value (YAML syntax, repeatable), e.g. `preprocessing.reading.max_dim=384` |
| `--runs` | `1` | Repetitions per mode (`>= 1`) |
| `--with-inference` | off | Run the full pipeline (VLM analysis and captions) |
| `--include-captions` | off | Keep caption texts in the report (requires `--with-inference`) |
| `--output-dir` | `output/benchmarks` | Directory for JSON reports |

Both modes use identical settings except `execution`. Gaussian selection uses fixed seed `0` unless the YAML or `--set` supplies one; proportional selection is deterministic and takes no seed. Every effective configuration is re-validated through `PipelineConfig`, preserving per-style caption overrides (omitted keys inherit; explicit `null` remains `null`).

**Report** (`output/benchmarks/bench_<stage>_<sampling>_<mode>_<timestamp>.json`, suffixed `_2`, `_3`, ... on collision): records effective preprocessing and execution settings per mode (plus inference settings under `--with-inference`), status and `failed_stage` counts, wall time, throughput, and per-stage `n`, mean, median, p95 (nearest rank), and max. Statistics include only tasks with a measurement (`n`); failed tasks without one are counted separately and never averaged in as zeros. Reports omit URLs, file paths, secrets, prompts, raw error details (keeping only the error category), unrecognized style names (recorded as `<unknown>`), and caption texts (unless `--include-captions` is passed).

Keep `videos/` and the tasks file unchanged across comparison runs: each fetch reads an isolated snapshot, so separate runs are only comparable when the underlying files stay fixed.

Inspect a saved report:

```bash
uv run python -m benchmarks.show output/benchmarks/bench_preprocess_config_both_<timestamp>.json
uv run python -m benchmarks.show <report> --task demo
```

See [`test_suite.txt`](test_suite.txt) for manual benchmark recipes.

---

## Adding a New CLI Subcommand or Script

1. Add a Typer command on `app` (or a sub-Typer group) in `src/video_captioning/cli/main.py`, or register a separate entry point under `[project.scripts]` in `pyproject.toml`.
2. Run `uv sync` to refresh installed entry points in `.venv/bin`.
3. Document the command and its options in this file and add tests in `tests/`.
