from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"

# Не выводить дебаг отсюда
_QUIET_LOGGERS = (
    "httpx",
    "httpcore",
    "httpx2",
    "httpcore2",
    "urllib3",
    "huggingface_hub",
    "charset_normalizer",
    "filelock",
)


def configure_logging(level: str | int = "INFO") -> None:
    logging.basicConfig(
        level=level.upper() if isinstance(level, str) else level,
        format=_FORMAT,
        datefmt=_DATE_FORMAT,
        force=True,
    )
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
