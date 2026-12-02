"""The opt-in debug log: VIN_DEBUG=1 writes timing notes to ~/.vin/logs/debug.log, never content or secrets."""

import logging
from logging.handlers import RotatingFileHandler
from collections.abc import Mapping
import os
from pathlib import Path
from vin.paths import LOG_DIR

DEBUG_LOG_PATH = LOG_DIR / "debug.log"


def setup_debug_log(
    environ: Mapping[str, str] = os.environ, path: Path = DEBUG_LOG_PATH
) -> None:
    logger = logging.getLogger("vin")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    if environ.get("VIN_DEBUG") != "1":
        logger.addHandler(logging.NullHandler())
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    path.touch(mode=0o600)
    handler = RotatingFileHandler(
        path, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
