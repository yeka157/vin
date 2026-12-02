"""The opt-in debug log: VIN_DEBUG=1 writes timing notes to ~/.vin/logs/debug.log, never content or secrets."""

from collections import Counter
import json
import logging
from logging.handlers import RotatingFileHandler
from collections.abc import Mapping
import os
from pathlib import Path
from time import monotonic
from typing import cast
from vin.paths import LOG_DIR

DEBUG_LOG_PATH = LOG_DIR / "debug.log"
GAP_SECONDS = 2.0

log = logging.getLogger("vin.provider")


def setup_debug_log(
    environ: Mapping[str, str] = os.environ, path: Path = DEBUG_LOG_PATH
) -> None:
    for name in ("vin", "openai"):
        for handler in list(logging.getLogger(name).handlers):
            logging.getLogger(name).removeHandler(handler)
            handler.close()
        logging.getLogger(name).setLevel(logging.NOTSET)
    logger = logging.getLogger("vin")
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
    openai_log = logging.getLogger("openai")
    openai_log.addHandler(handler)
    openai_log.setLevel(logging.INFO)
    openai_log.propagate = False


class StreamTimer:
    def __init__(
        self, provider: str, model: str, inputs: object, subagent: bool
    ) -> None:
        self.started = monotonic()
        self.last: float | None = None
        self.last_kind = ""
        self.counts: Counter[str] = Counter()
        if not log.isEnabledFor(logging.DEBUG):
            return
        items = len(cast(list[object], inputs)) if isinstance(inputs, list) else 0
        chars = len(json.dumps(inputs, default=str))
        log.debug(
            "request %s %s%s items=%d chars=%d",
            provider,
            model,
            " (subagent)" if subagent else "",
            items,
            chars,
        )

    def event(self, kind: str) -> None:
        now = monotonic()
        if self.last is None:
            log.debug("first event after %.2fs", now - self.started)
        elif now - self.last > GAP_SECONDS:
            log.debug(
                "stream gap %.1fs before %s (after %s)",
                now - self.last,
                kind,
                self.last_kind,
            )
        self.last, self.last_kind = now, kind
        self.counts[kind] += 1

    def done(self) -> None:
        counts = " ".join(
            f"{kind}={count}" for kind, count in sorted(self.counts.items())
        )
        log.debug("stream done %.1fs events: %s", monotonic() - self.started, counts)
