# Scripts

Run these examples from the repository root.

Install dependencies and register scripts first:

```bash
uv sync --frozen
```

---

## Benchmarks: `python -m benchmarks.run`

**Purpose:** Measure the caption pipeline on a tasks file. The benchmarks live
in the top-level `benchmarks/` directory of the checkout and are not part of
the installed package; they drive the public `Pipeline` API
(`preprocess_detailed`, or `run_detailed` with inference).

```bash
uv run python -m benchmarks.run --tasks input/tasks.json --skip-download
uv run python -m benchmarks.run --sampling proportional --set preprocessing.sampling.max_frames=16
uv run python -m benchmarks.run --mode sequential --runs 3
uv run python -m benchmarks.run --with-inference          # calls the configured models; may cost
uv run python -m benchmarks.run --help
```

By default only fetching and preprocessing are measured: no model client is
created and no API key is needed. `--with-inference` runs analysis and
captions too.

| Argument | Default | Description |
|----------|---------|-------------|
| `--config` | as `run` | Pipeline YAML; its settings are kept |
| `--tasks` | `input/tasks.json` | Tasks JSON |
| `--videos-dir` | `videos` | Download directory, or location of local videos |
| `--skip-download` | off | Read existing `{task_id}{ext}` files |
| `--mode` | `both` | `sequential` (one video at a time, every stage limit 1), `parallel` (configured `execution`) or `both` |
| `--sampling` | `config` | `uniform`, `gaussian`, `proportional`, or `config` to keep the YAML's choice |
| `--set KEY=VALUE` | none | Override a config value (YAML syntax, repeatable), e.g. `preprocessing.reading.max_dim=384` |
| `--runs` | `1` | Repetitions per mode |
| `--with-inference` | off | Run the full pipeline (VLM analysis and captions) |
| `--include-captions` | off | Keep caption texts in the report (needs `--with-inference`) |
| `--output-dir` | `output/benchmarks` | Report directory |

Both modes use identical settings except `execution`. Gaussian selection gets
the fixed seed `0` unless the configuration or `--set` provides one;
proportional selection is deterministic and takes no seed. Every combination
is validated like a pipeline YAML. Per-style caption overrides keep their
meaning: an omitted key inherits, an explicit `null` stays `null`.

**Report** (`output/benchmarks/bench_<stage>_<sampling>_<mode>_<timestamp>.json`):
the effective preprocessing and execution settings of each mode (plus
inference settings with `--with-inference`), and per run and overall: status
and `failed_stage` counts, wall time, throughput, and per-stage `n`, mean,
median, p95 (nearest rank) and max. Statistics cover only tasks with a
measurement (`n`); failed tasks without one are counted, never averaged in as
zeros. Task records hold ids, statuses, timings, frame counts and video
metadata; no URLs, file paths, secrets, prompts, raw error texts (only the
error category) or caption texts (unless `--include-captions`).

Keep the videos and tasks unchanged between runs: each fetch reads a private
snapshot of its file, but nothing ties separate runs to the same contents.

Inspect a report:

```bash
uv run python -m benchmarks.show output/benchmarks/bench_preprocess_config_both_<timestamp>.json
uv run python -m benchmarks.show <report> --task demo
```

See [manual benchmark examples](test_suite.txt) for comparisons.

---

## `run`

**Purpose:** Run the full caption pipeline: read tasks, download/preprocess videos (grid or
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
