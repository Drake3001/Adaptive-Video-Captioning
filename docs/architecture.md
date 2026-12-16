# Architecture

The pipeline generates styled captions from the visual content of a video.
It sends selected JPEG images to a vision-language model (VLM), then sends
the resulting analysis, without the images, to the caption models.

```mermaid
flowchart TD
    YAML["Pipeline YAML"] --> CLI["CLI: load settings and tasks"]
    TASKS["Tasks JSON"] --> CLI
    CLI --> VIDEO["Resolve video: download or use a local file"]
    VIDEO --> METHOD{"sampling.method"}
    METHOD -->|uniform| UNIFORM["OpenCV reader: fixed-rate sampling, then pruning"]
    METHOD -->|adaptive| ADAPTIVE["FFmpeg reader: gaussian (change-based) or proportional (activity) allocation"]
    UNIFORM --> IMAGES["Encoding: JPEG grids or frames + metadata"]
    ADAPTIVE --> IMAGES
    PROMPTS["Packaged Markdown prompts"] --> VLM["VLM: structured visual analysis"]
    IMAGES --> VLM
    VLM --> PARSE["Parse and validate analysis JSON (per-prompt schema)"]
    PARSE --> CAPTIONS["Text model: one request per style"]
    PROMPTS --> CAPTIONS
    CAPTIONS --> JOIN["Collect VideoResult entries in input order"]
    INVALID["Invalid task record: failed result, no download"] --> JOIN
    ERROR["Per-task failure: failed result"] --> JOIN
    JOIN --> OUTPUT["Results JSON"]
```

## Code boundaries

All package code is in `src/video_captioning/`; the benchmarks are a separate
top-level `benchmarks/` directory of the checkout.

| Module | Responsibility |
|--------|----------------|
| `__init__.py` | Top-level public library surface (`Pipeline`, `PipelineConfig`, `load_pipeline_config`, `ConcurrencyConfig`, `ConfigError`, `VideoProcessor`, `PreprocessingConfig`, `PreprocessedVideo`, `PreprocessingError`, `VideoTask`, `InvalidTask`, `VideoResult`, `CaptionResult`, `TaskStatus`, `VideoMetadata`, `TaskOutcome`, `TaskMetrics`, `PreprocessOutcome`, `PreprocessMetrics`, `VideoStore`, `read_tasks`, `write_results`); zero HTTP/model SDK imports and zero logging side effects on import |
| `cli/` (`__init__.py`, `main.py`, `paths.py`), `__main__.py` | Typer CLI `video-caption` (`run`, `preprocess`, `config validate`) and `python -m video_captioning` entry point; local/container path precedence (`/config/pipeline.yaml`, `/input/tasks.json`, `/output/results.json`), reading tasks, writing results, and exit-code mapping (`2` for configuration/input errors, `1` for output/preprocessing runtime failures) |
| `cli_logging.py` | Structured console logging configured only by `video-caption run` and `benchmarks.run` — never by `video-caption preprocess`, `video-caption config validate`, or library imports; caps `httpx`/`httpcore`/`openai` loggers at `WARNING`, overriding `OPENAI_LOG=debug` |
| `schemas/` | Pydantic contracts at the boundaries: `VideoTask`, `VideoMetadata`, per-prompt analysis models, `VideoResult`/`CaptionResult`; depends only on pydantic |
| `config/` | Typed YAML (`PipelineConfig`: `preprocessing` (the preprocessing package's `PreprocessingConfig`), `inference.analysis/captions` with per-style overrides, `execution` (`ConcurrencyConfig`)), validation and config-file resolution; no paths, no secrets |
| `storage/` | Local files and downloads: `read_tasks`, `write_results`/`write_json`, `VideoStore` (download into a directory, or look up existing `{task_id}{ext}` files) and the atomic `download_video`; knows nothing about models or pipeline stages |
| `preprocessing/` | Public API: `PreprocessingConfig` (`reading`, `sampling`, `pruning`, `encoding`), `VideoProcessor(config).process(path)` and the picklable `process_video`; needs no API keys |
| `preprocessing/readers/` | `OpenCVReader` (seek or sequential decoding) and `FFmpegReader` (streaming pipe, ffprobe metadata; the process is killed and reaped with bounded waiting when a consumer stops early); both scale frames to `reading.max_dim` and are closed deterministically by the samplers |
| `preprocessing/sampling/` | `UniformSampler` (fixed rate) and `AdaptiveSampler` (visual-change detector, padding, context frames, optional seed; images bounded by `max_frames` via an optional second decoding pass). Scoring and allocation are separate: the streaming scan produces lightweight per-frame marks and `allocation.py` (`GaussianAllocator` behind the `FrameAllocator` contract: chronological unique indices within `max_frames`) chooses indices without images, FFmpeg or OpenCV. `activity.py` scores per-frame activity (P95 EMA motion + Laplacian structure; frames are recognised as active on an absolute scale, their strength comes from a robust P5–P95 normalisation; raw value mixed with centred smoothing). `proportional.py` (`ProportionalAllocator`) splits a finite budget over fixed time windows by `S = 0.7·mean + 0.3·max` activity (largest remainders, window capacity, redistribution), takes each window's strongest frames at least `min_interval_seconds` apart, then places context frames in the largest gaps; static input is covered uniformly. Both are used by `AdaptiveSampler` only with `sampling.allocation.method: proportional` (pass 1 scores every frame and keeps images only while the video fits `max_frames`; pass 2 decodes just the selection); the default `gaussian` allocation does not compute them |
| `preprocessing/pruning.py`, `preprocessing/encoding.py` | Mean absolute-difference pruning (uniform only); shared JPEG grid/frame encoding |
| `inference/` | Public API for model access. `VideoAnalyzer` (grid or frames messages, frames prompt variant, JSON parsing, validation to `VideoAnalysis`) and `Captioner` (style templates, per-style model and temperature); both depend only on the `ChatModel` protocol |
| `inference/client.py`, `config.py`, `settings.py` | The only `openai` SDK client code (`AsyncChatClient`/`ChatClient`, closable); provider resolution; `ModelSettings` (pydantic-settings, keys as `SecretStr`) from the environment / `credentials/.env` |
| `inference/messages.py`, `parsing.py`, `prompts/` | OpenAI-style message building; JSON extraction from replies; packaged Markdown prompts (4 analysis prompts, 4 caption styles) loaded independently of the working directory |
| `pipeline/` | Public `Pipeline` (`pipeline.py`): `from_config` creates clients only for the known styles the tasks request and closes them; the constructor takes injected parts. `orchestrator.py` runs the stages per task against small protocols (`Analyzer`, `CaptionWriter`, `VideoSource`, `PreprocessFn` in `contracts.py`); `execution.py` holds the stage limits and structured cancellation; `metrics.py` the per-task outcomes (`TaskOutcome`, `PreprocessOutcome`, `failed_stage`); `errors.py` turns exceptions into short, redacted `Category: detail` messages for results, reports and logs |
| `benchmarks/` (top level, not installed) | `python -m benchmarks.run`: the pipeline YAML plus sampling choice and `--set` overrides, validated again; sequential and parallel modes differ only in `execution`; one path through `Pipeline.preprocess_detailed` (no model clients) or, opt-in, `run_detailed`; collision-free report filenames `bench_<stage>_<sampling>_<mode>_<timestamp>.json` (suffixed `_2`, `_3`, ... if already present); redacted reports without URLs, paths, prompts, raw errors, or unrecognized style names (redacted as `<unknown>`). `python -m benchmarks.show` prints a report. Uses only the public `cli_logging`, `config`, `inference`, `pipeline` and `storage` APIs |

Dependencies point one way: `__main__` → `cli` → `cli_logging`, `pipeline`,
`config`, `storage`, `preprocessing`, `inference`, `schemas`; top-level
`__init__` re-exports `pipeline`, `config`, `storage`, `preprocessing` and
`schemas` without importing `cli` or `cli_logging`; `pipeline` → `config`,
`storage`, `inference`, `preprocessing`, `schemas`; `config` → `inference`,
`preprocessing`; `storage`, `inference` and `preprocessing` → `schemas`.
`inference` and `preprocessing` do not import each other, `config`, `pipeline`,
`storage` or `cli`; only `inference/client.py` creates SDK clients.

## Python API

```python
from video_captioning import (
    Pipeline,
    PreprocessingConfig,
    VideoProcessor,
    load_pipeline_config,
    read_tasks,
    write_results,
)
from video_captioning.inference import Captioner, StyleModel, VideoAnalyzer, create_async_chat_client

# End-to-end batch orchestration via top-level exports
config = load_pipeline_config("config/pipeline.example.yaml")
async with Pipeline.from_config(config, videos_dir="videos") as pipeline:
    results = await pipeline.run(read_tasks("input/tasks.json"))
write_results(results, "output/results.json")

# Standalone preprocessing + lower-level inference submodule
video = VideoProcessor(PreprocessingConfig()).process("videos/demo.mp4")
async with create_async_chat_client(provider="openrouter") as client:
    analysis = await VideoAnalyzer(client, "detailed_chronological").analyze(video)
    caption = await Captioner({"formal": StyleModel(client)}).caption(analysis, "formal")
```

- `run(tasks)` returns one `VideoResult` per entry, in input order.
  `run_detailed(tasks)` returns `TaskOutcome`s: the result, stage timings and
  selection counts (`metrics`, present once captioning was reached) and
  `failed_stage` (`input`, `fetch`, `preprocess`, `analysis` or `captions`)
  for a failed task.
- `preprocess_detailed(tasks)` fetches and preprocesses with the same
  validation, limits, ordering and cleanup, but creates no model client and
  needs no API key; it returns `PreprocessOutcome`s with metrics only.
- `Pipeline(analyzer, captioner, videos=..., preprocessing=..., execution=...,
  preprocess_fn=...)` composes the same pipeline from injected parts, so
  tests and other applications need no YAML, CLI or keys. `preprocess_fn`
  runs in a process pool and must be picklable.
- Runs of one pipeline (`run`, `run_detailed`, `preprocess_detailed`)
  execute one after another; the tasks within a run stay concurrent. The
  `execution` limits therefore hold per pipeline instance.
- `aclose()` (or leaving `async with`) refuses new runs, waits for every
  started one and then closes the clients `from_config` created, once. All
  calls share one closing task: a cancelled caller (also cancelled
  repeatedly, e.g. in `__aexit__`, or in the very loop turn in which closing
  finishes) waits for it before re-raising its cancellation, and later calls
  wait for it too and see its error, if any.
- Importing `video_captioning` (or running `video-caption preprocess` or
  `video-caption config validate`) imports neither the `openai` SDK nor
  `httpx` and changes no logging settings; the SDK is imported only when a
  model client is created (it then applies `OPENAI_LOG`) or when
  `configure_cli_logging()` runs in `video-caption run` and `benchmarks.run`,
  which caps those transport loggers at `WARNING`.

## Data flow

1. The input file contains a JSON array of task objects with `task_id`,
   `video_url` and optional `styles`, validated as `VideoTask`. Invalid records
   become `failed` results in place and are never downloaded. The video is downloaded or resolved to
   an existing file in `videos_dir`. Its local name is the task ID plus the
   lowercased URL path extension, or `.mp4` if no extension is present.
2. `uniform` sampling reads frames at a target rate with OpenCV and prunes
   visually similar frames. `adaptive` sampling streams frames from FFmpeg;
   with the default `gaussian` allocation it selects frames near changes and
   samples background context; with `proportional` allocation it spreads the
   budget over time in proportion to per-frame activity, deterministically.
   The `gaussian` selection
   varies between runs unless `sampling.seed` is set (a seed makes runs of the
   same package version repeatable; it does not reproduce older versions,
   whose selection could contain duplicate frames). Both methods
   return chronological timestamps, video metadata, and either base64 JPEG
   grids with grid metadata or one base64 JPEG per selected frame.

   Frame times of `adaptive` sampling are presentation times on the source
   time axis. FFmpeg decodes every source frame exactly once
   (`-fps_mode passthrough`, so variable-frame-rate input is not padded with
   duplicated frames) and the `showinfo` filter reports each frame's exact
   PTS in the same decoding pass. `-copyts -start_at_zero` keeps the source
   timestamps, so a real jump (e.g. in MPEG-TS, where ffmpeg would otherwise
   "repair" discontinuities) stays a gap. Times are seconds since the first
   decoded frame, so a stream with a non-zero start time still begins at 0.
   If every time lies within half a frame period of `index / fps`, the exact
   `index / fps` values are used, so constant-rate videos (also with
   timestamps quantised by a coarse time base) select the same frames as
   before. Otherwise the measured times are used: smoothing, proportional
   windows and `min_interval_seconds` use seconds, Gaussian peaks are placed
   in seconds, and the activity averages follow real time. Their step is the
   local frame interval (the median of the last 15 gaps of at most
   `scoring.slow_tau_seconds`, or the stream's nominal `r_frame_rate` before
   any such gap is known), never the average rate of the whole video, which
   long gaps lower arbitrarily; longer gaps are freezes and never set the
   step, even when several come first. A long freeze therefore settles the
   averages on the frozen picture and the next change scores like a cut.
   A clear jump of the clock back (more than 0.5 s and two frame periods,
   e.g. byte-wise concatenated files whose second part starts at 0 again)
   starts a new segment one period after the previous frame, keeping the
   spacing within the segment; the duration is extended to cover the last
   frame time if the probe reported less. The second decoding pass must
   reproduce the first pass's times or the task fails.

   The video stream is chosen once per file, the same way for probing and
   decoding: cover art (`attached_pic`) is skipped, the first stream marked
   `default` wins, else the first video stream in file order. (ffmpeg's own
   automatic choice, the largest picture, is not used.)

   Limits: a frame without a PTS is placed one nominal period after the
   previous frame, and a PTS slightly earlier than the previous frame's time
   is raised to it (times never decrease); the real gap between reset
   segments is unknown and becomes one period. Timing jitter below half a frame period is
   ignored on constant-rate streams. A change right after a long gap at the
   very start relies on `r_frame_rate`; if that is implausible (e.g. a
   container's 1000 FPS time base) the first such change scores weaker.
   Very slow sequences (seconds per frame, such as slide shows) score little
   motion with the default time constants, at constant and variable rate
   alike. `uniform` sampling (OpenCV) still uses `index / fps` and is meant
   for constant-rate input. The Gaussian `PADDING` and the background
   probability count frames, not seconds.
3. `VideoAnalyzer` sends grids with layout metadata or individual frames with
   timestamps. It parses the VLM response as JSON (including supported
   fenced responses) and validates it against the schema of the analysis
   prompt (`detailed_chronological[_frames]`, `concise_factual`,
   `structured_breakdown`; any JSON object for unregistered prompts). In
   `frames` mode the default analysis prompt is switched to
   `detailed_chronological_frames`.
4. `Captioner` requests use the same validated analysis and a separate prompt for
   each selected style. The task result is a `VideoResult` with `task_id`,
   `status` (`success`/`partial`/`failed`) and one `CaptionResult` per style
   carrying either `text` or `error`. The CLI writes all results to the
   configured path.

## Concurrency and errors

- One asyncio event loop coordinates the tasks. Blocking video downloads
  run in threads, bounded by `max_download_workers`. CPU-heavy preprocessing
  runs in a shared process pool sized by `max_preprocess_workers` or, by
  default, the smaller of the task count and available CPU count.
- VLM calls and caption calls share a semaphore sized by
  `max_inference_workers`. Different tasks can be in different stages at
  the same time. One task's caption styles can also run concurrently after
  its VLM analysis is ready. Results are collected in input order.
  `max_in_flight_tasks` bounds how many tasks are between their fetch and
  their result; `1` processes the videos one after another.
- Records are validated before any I/O. The first record with a task id owns
  it, valid or not; every later record with the same id (case-insensitively)
  fails in place as `#{index}`, so result ids are unique and no file is
  downloaded twice.
- Invalid configuration, unreadable input or failure to initialize the
  shared analysis model client stops the run before per-task processing. A
  caption style whose client cannot be configured (e.g. its provider has no
  API key) fails on its own with a `ModelConfigError` on that style, like an
  unknown style; a task left without any available style fails before
  download and preprocessing. A failing caption request only marks its own
  style with `error` (task `partial`). A failure in download, preprocessing,
  the VLM call or analysis validation marks the task `failed` with the error
  on every requested style; other tasks still finish. Failure to write the
  final JSON is reported as a command failure.
- Cancellation is not converted into a result: if a task or caption request
  is cancelled (or the run is), its siblings are cancelled and awaited before
  the cancellation propagates, so model clients are closed only after no
  request uses them.
- Model request errors carry only safe fields (SDK exception class, kind,
  HTTP status). The SDK exception is not chained (neither `__cause__` nor
  `__context__`), so tracebacks never show provider response text; logs show
  the endpoint as `scheme://host[:port]` only.
- Downloads write to a short private temporary file (`.dl-*.part`, independent
  of the target name's length) next to the target and rename it into place
  only after a complete read. The socket timeout limits inactivity: reads use
  `read1`, so one body read does not wait for a whole buffer, but HTTP headers
  and chunk trailers may still need several socket reads before control
  returns. The deadline is checked between reads, after end of file and
  right before the rename; an expired download is discarded and never
  published, but the deadline cannot interrupt a blocking HTTP operation and
  does not guarantee when the call returns. A body that does not match its
  `Content-Length` is rejected. A failed, expired or cancelled download
  leaves no partial file and keeps an existing one. A cancelled download
  thread is told to stop and keeps its download slot until it has finished;
  cancellation and the deadline are re-checked under a lock right before the
  rename, so it cannot overwrite a newer download of the same file. Once that
  check has passed the rename completes and the file is returned.
- Videos are read from private snapshots. `VideoStore` publishes every video
  as `{task_id}{ext}` and keeps it, but hands the pipeline a snapshot whose
  content cannot change while it is read; both passes of the adaptive
  sampler read the same bytes, even if another pipeline or process publishes
  the same task id into the same directory meanwhile. The snapshot is removed
  after its preprocessing job has ended, also on failure or cancellation.
  - Downloads: a hidden `.read-<random>{ext}` hard link to the checked
    private temporary file, or a `0600` copy of it where hard links are not
    supported, made before publishing. Cancellation and the deadline are
    checked again under the publish lock right before the rename, so a slow
    copy can never let a cancelled or expired download replace the existing
    file; on failure the snapshot and the `.part` file are removed.
  - Existing files (`download=False`; symlinks are followed, the snapshot is
    never a link): a hard link in the video directory. If that is impossible
    a private `0600` copy is always made, also on a read-only mount: a `:ro`
    bind mount can have a writable alias elsewhere where another process may
    rename a new file into place. The copy goes to the video directory, or
    to the system temporary directory when the video directory is not
    writable (e.g. mode `0555` or a `:ro` mount). Reading needs no write
    access and never creates the video directory.
  - Hard links share the file's inode, so writers must replace video files
    atomically (`rename`) and never modify them in place. Copies are only
    made where links are impossible and cost the full file size in I/O and
    space.
  - New snapshot files are created exclusively, so an existing file is
    never overwritten or deleted. Across processes this relies only on the
    filesystem's atomic rename and hard links (or copies); a process that
    crashes may leave `.read-*` files or `video-read-*` temporary
    directories behind, which can be deleted. Network filesystems without
    atomic rename are not supported.
- Preprocessing runs in a process pool. A job that has started cannot be
  stopped: on cancellation it is awaited (a queued job is withdrawn) before
  its snapshot is released, and the pool is shut down in a thread, so the
  event loop keeps running; the run returns or propagates the cancellation
  only after the pool has shut down, also when cancelled repeatedly.
- The CLI does not write intermediate analyses or images (`video-caption
  preprocess` prints a one-line summary only) and does not checkpoint
  in-progress tasks.

This describes the implemented pipeline. The benchmarks record timings,
counts and statuses, not caption-quality scores or comparative performance
claims.
