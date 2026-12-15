FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

# System lib required by opencv-python-headless (libgthread from glib)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# Cache locked dependencies before installing the application.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Install the package and its prompt resources (no credentials or task data).
COPY README.md ./
COPY src/video_captioning/ ./src/video_captioning/
RUN uv sync --frozen --no-dev --no-editable
COPY config/pipeline.example.yaml ./config/pipeline.yaml

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# Runtime contract (see README "Running"):
#   /input/tasks.json      -> default --tasks when present
#   /output/results.json   -> default --output when /output is mounted
#   /config/pipeline.yaml  -> optional mounted config (overrides the baked one)
# API keys are NOT baked into the image; pass them at runtime, e.g.
#   docker run --env-file credentials/.env ...   or   -e OPENROUTER_API_KEY -e FIREWORKS_API_KEY
CMD ["python", "-m", "video_captioning"]
