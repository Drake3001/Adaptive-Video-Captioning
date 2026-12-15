"""Console logging for the command-line tools (never called by the library itself).

Importing :mod:`video_captioning` changes no logging configuration; an
application embedding the library keeps its own. The CLIs call
:func:`configure_cli_logging`, which also caps the HTTP transport loggers:
at ``INFO`` ``httpx`` logs every request URL (provider endpoints and paths),
and ``OPENAI_LOG=debug`` makes the ``openai`` SDK log full request options,
including prompts and analysis text.
"""

from __future__ import annotations

import logging

import structlog

TRANSPORT_LOGGERS = ("httpx", "httpcore", "openai")
"""Loggers that can expose request URLs, headers or payloads."""


def configure_cli_logging(level: int = logging.INFO) -> None:
    """Structured console output at ``level``; transport loggers only at ``WARNING``.

    The cap overrides levels the ``openai`` SDK set from ``OPENAI_LOG`` when it
    was imported, so an inherited environment variable cannot turn on payload
    logging in the CLI.
    """
    import openai  # noqa: F401  (the SDK applies OPENAI_LOG on import; cap it afterwards)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    for name in TRANSPORT_LOGGERS:
        logging.getLogger(name).setLevel(max(level, logging.WARNING))
