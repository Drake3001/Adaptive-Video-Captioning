# Architecture

The workflow generates styled captions from the visual content of a video.
It sends selected JPEG images to a vision-language model (VLM), then sends
the resulting analysis, without the images, to the caption models.

```mermaid
flowchart TD
    YAML["Pipeline YAML"] --> CLI["CLI: load settings and tasks"]
    TASKS["Tasks JSON"] --> CLI
    CLI --> VIDEO["Resolve video: download or use a local file"]
    VIDEO --> STRATEGY{"Preprocessing strategy"}
    STRATEGY -->|naive| NAIVE["OpenCV sampling and duplicate pruning"]
    STRATEGY -->|smart| SMART["FFmpeg decoding and change-based selection"]
    NAIVE --> IMAGES["JPEG grids or frames + metadata"]
    SMART --> IMAGES
    PROMPTS["Packaged Markdown prompts"] --> VLM["VLM: structured visual analysis"]
    IMAGES --> VLM
    VLM --> PARSE["Parse analysis JSON"]
    PARSE --> CAPTIONS["Text model: one request per style"]
    PROMPTS --> CAPTIONS
    CAPTIONS --> JOIN["Collect entries in input order"]
    ERROR["Per-task failure: empty captions"] --> JOIN
    JOIN --> OUTPUT["Results JSON"]
```

## Code boundaries

All implementation code is in `src/video_captioning/`.

| Module | Responsibility |
|--------|----------------|
| `cli.py`, `__main__.py` | Entry points, local/container path precedence, reading tasks and writing results |
| `config.py` | YAML defaults, validation, model overrides and path resolution |
| `io/` | JSON input and output, video download and local lookup, report viewer and optional Drive upload |
| `preprocessing/` | Typed options and result, selection of `naive` or `smart`, shared image encoding |
| `preprocessing/strategies/` | Fixed-rate OpenCV sampling with mean absolute-difference pruning, or FFmpeg decoding with visual-change scoring and context frames |
| `models/` | OpenRouter/Fireworks clients, request construction, analysis JSON parsing and caption generation |
| `models/prompts/` | Packaged Markdown prompts and resource loading independent of working directory |
| `workflow/` | Pipeline setup, task orchestration, execution limits and per-task fallback |
| `benchmarks/` | Separate preprocessing and preprocessing-plus-VLM commands; independent of the caption workflow's YAML |

## Data flow

1. The input file contains a JSON array of task objects with `task_id`,
   `video_url` and optional `styles`. The video is downloaded or resolved to
   an existing file in `videos_dir`. Its local name is the task ID plus the
   lowercased URL path extension, or `.mp4` if no extension is present.
2. `naive` samples at a target rate and prunes visually similar frames.
   `smart` decodes with FFmpeg, selects frames near changes and samples
   background context. Its selection can vary between runs. Both strategies
   return chronological timestamps, video metadata, and either base64 JPEG
   grids with grid metadata or one base64 JPEG per selected frame.
3. The workflow sends grids with layout metadata or individual frames with
   timestamps. It parses the VLM response as JSON (including supported
   fenced responses). In `frames` mode the default analysis prompt is
   switched to `detailed_chronological_frames`.
4. Caption requests use the same parsed analysis and a separate prompt for
   each selected style. The task result contains only `task_id` and the
   `captions` mapping. The CLI writes all results to the configured path.

## Concurrency and errors

- One asyncio event loop coordinates the tasks. Blocking video downloads
  run in threads, bounded by `max_download_workers`. CPU-heavy preprocessing
  runs in a shared process pool sized by `max_preprocess_workers` or, by
  default, the smaller of the task count and available CPU count.
- VLM calls and caption calls share a semaphore sized by
  `max_inference_workers`. Different tasks can be in different stages at
  the same time. One task's caption styles can also run concurrently after
  its VLM analysis is ready. Results are collected in input order.
- Invalid configuration, unreadable input or failure to initialize a model
  client stops the run before per-task processing. A failure during an
  individual task is logged and gives that task an entry with empty captions,
  even if other styles had succeeded; other tasks can still finish. Failure
  to write the final JSON is reported as a command failure.
- The CLI does not write intermediate analyses or images and does not
  checkpoint in-progress tasks. Drive upload is a separate command.

This describes the implemented pipeline. The benchmarks record timings and
responses, not caption-quality scores or comparative performance claims.
