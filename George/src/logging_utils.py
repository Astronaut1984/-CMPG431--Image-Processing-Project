"""One-call logging setup: same messages to the console and to a log file."""

import logging
from pathlib import Path

FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> None:
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=level, format=FORMAT, datefmt="%H:%M:%S", handlers=handlers, force=True
    )
