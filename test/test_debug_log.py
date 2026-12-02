"""The opt-in debug log (eng/03 step 1): VIN_DEBUG=1 only, private file, rotation, never the terminal."""

import contextlib
import io
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vin import debug_log
from vin.debug_log import DEBUG_LOG_PATH, setup_debug_log
from vin.paths import LOG_DIR


class DebugLogSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / ".vin" / "logs" / "debug.log"
        self.addCleanup(setup_debug_log, {})  # leave logging off for the other tests

    def write_a_line(self) -> str:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            logging.getLogger("vin.provider").debug("request openrouter items=%d", 3)
        return stderr.getvalue()

    def test_the_log_lives_in_vins_log_folder(self) -> None:
        self.assertEqual(DEBUG_LOG_PATH, LOG_DIR / "debug.log")

    def test_off_by_default_no_file_and_nothing_on_the_terminal(self) -> None:
        for environ in ({}, {"VIN_DEBUG": "0"}, {"VIN_DEBUG": "true"}):
            with self.subTest(environ=environ):
                setup_debug_log(environ, self.path)
                self.assertEqual(self.write_a_line(), "")
                self.assertFalse(self.path.parent.exists())

    def test_on_writes_lines_to_a_private_file_and_never_to_the_terminal(self) -> None:
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        self.assertEqual(self.write_a_line(), "")
        logging.getLogger("vin").handlers[0].flush()
        line = self.path.read_text(encoding="utf-8")
        self.assertRegex(line, r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ vin\.provider request openrouter items=3\n$")
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700)

    def test_an_existing_open_logs_folder_is_made_private(self) -> None:
        self.path.parent.mkdir(parents=True, mode=0o755)
        self.path.parent.chmod(0o755)
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        self.assertEqual(self.path.parent.stat().st_mode & 0o777, 0o700,
                         "~/.vin/logs already exists for the MCP logs; rotated files must stay private too.")

    def test_the_file_rotates_at_one_megabyte_keeping_two_old_files(self) -> None:
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        logger = logging.getLogger("vin.test")
        for _ in range(3_000):
            logger.debug("x" * 1_000)
        names = sorted(file.name for file in self.path.parent.iterdir())
        self.assertEqual(names, ["debug.log", "debug.log.1", "debug.log.2"])
        self.assertLessEqual(self.path.stat().st_size, 1_000_000)

    def test_setting_up_twice_writes_each_line_once(self) -> None:
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        _ = self.write_a_line()
        logging.getLogger("vin").handlers[0].flush()
        self.assertEqual(self.path.read_text(encoding="utf-8").count("items=3"), 1)
        self.assertEqual(len(logging.getLogger("vin").handlers), 1)



class StreamTimerTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "logs" / "debug.log"
        self.addCleanup(setup_debug_log, {})
        self.clock = [100.0]
        self.enterContext(patch.object(debug_log, "monotonic", lambda: self.clock[0]))

    def lines(self) -> list[str]:
        for handler in logging.getLogger("vin").handlers:
            handler.flush()
        return [line.split(" ", 2)[2] for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_a_stream_logs_its_size_first_event_gaps_and_counts(self) -> None:
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        history = [{"role": "user", "content": "SECRET123 do the thing"}, {"type": "message"}]
        timer = debug_log.StreamTimer("openrouter", "test/model", history, subagent=True)
        for step, kind in ((0.8, "other"), (0.1, "content"), (3.2, "content"), (0.5, "tool_call")):
            self.clock[0] += step
            timer.event(kind)
        self.clock[0] += 0.4
        timer.done()
        chars = len(json.dumps(history))
        self.assertEqual(self.lines(), [
            f"vin.provider request openrouter test/model (subagent) items=2 chars={chars}",
            "vin.provider first event after 0.80s",
            "vin.provider stream gap 3.2s before content (after content)",
            "vin.provider stream done 5.0s events: content=2 other=1 tool_call=1",
        ])
        self.assertNotIn("SECRET123", self.path.read_text(encoding="utf-8"))

    def test_with_the_log_off_the_history_is_never_measured(self) -> None:
        setup_debug_log({}, self.path)

        class Unprintable:
            def __str__(self) -> str:
                raise AssertionError("The history was serialized with the log off.")

        timer = debug_log.StreamTimer("chatgpt", "m", [Unprintable()], subagent=False)
        timer.event("response.output_text.delta")
        timer.done()
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    _ = unittest.main()
