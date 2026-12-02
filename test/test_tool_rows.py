"""Trace-style tool rows (#24): the row text, kept output, opening a row, and saving it."""

from typing import cast
import unittest
from unittest.mock import patch

from prompt_toolkit.data_structures import Point
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

from vin.sessions.records import new_session, snapshot_session, validate_session
from vin.sessions.transcript import encode_transcript
from vin.tui import tool_rows, transcript
from vin.tui.tool_rows import (
    KEEP_CHARS,
    end_tool,
    failure_reason,
    interrupt_tool,
    keep_output,
    output_text,
    row_text,
    short_duration,
    start_tool,
)
from vin.tui.transcript import TranscriptControl
from vin.types.transcript import ToolEntry, TranscriptEntry

EDIT_DIFF = "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,2 @@\n-old\n+new\n same\n"


def finished(name: str, detail: str, output: str, *, status: str = "finished", seconds: float = 1.5) -> ToolEntry:
    entry = start_tool(name, detail, 100.0)
    end_tool(entry, "failed" if status == "failed" else "finished", output, 100.0 + seconds)
    return entry


class RowTextTests(unittest.TestCase):
    def test_each_status_has_its_mark_and_description(self) -> None:
        running = start_tool("bash", "uv run pytest", 100.0)
        self.assertEqual(row_text(running).plain, "● bash uv run pytest")
        self.assertEqual(row_text(running, now=112.3).plain[1:], " bash uv run pytest · 12s")
        self.assertIn(row_text(running, now=112.3).plain[0], tool_rows.SPINNER)

        self.assertEqual(str(finished("read", "src/app.py", "1: x", seconds=0.12)["content"]),
                         "✓ read src/app.py · 0.1s")
        failed = finished("bash", "uv run pytest", "Exit code: 1\nFAILED (failures=1)", status="failed", seconds=7.84)
        self.assertEqual(str(failed["content"]), "✗ bash uv run pytest · exit 1 · 7.8s")

        interrupted = start_tool("bash", "make test", 100.0)
        interrupt_tool(interrupted, "interrupted", 103.0)
        self.assertEqual(str(interrupted["content"]), "◌ bash make test · interrupted · 3.0s")

    def test_edit_rows_show_the_diff_size(self) -> None:
        entry = start_tool("edit", "f.py", 100.0)
        entry["diff"] = EDIT_DIFF
        end_tool(entry, "finished", "Edited f.py", 100.1)
        self.assertEqual(str(entry["content"]), "✓ edit f.py · +1 −1 · 0.1s")

    def test_styles_mark_failures_red_and_interruptions_yellow(self) -> None:
        failed = finished("read", "x", "Error (ValueError): Missing file", status="failed")
        row = row_text(failed)
        styles = {row.plain[span.start:span.end]: str(span.style) for span in row.spans}
        self.assertEqual((styles["✗"], styles["read x"], styles["Missing file"]), ("red", "red", "red"))

    def test_a_long_title_is_cut_to_the_width_and_the_description_is_kept(self) -> None:
        failed = finished("bash", "ls /usr/share/this/path/does/not/exist", "Exit code: 1", status="failed",
                          seconds=7.84)
        self.assertEqual(row_text(failed, width=30).plain, "✗ bash ls /us… · exit 1 · 7.8s")
        self.assertEqual(row_text(failed, width=80).plain,
                         "✗ bash ls /usr/share/this/path/does/not/exist · exit 1 · 7.8s")
        self.assertTrue(row_text(failed, width=10).plain.endswith("… · exit 1 · 7.8s"))

    def test_rows_saved_before_this_change_still_show_their_target(self) -> None:
        old: ToolEntry = {"role": "tool", "name": "read", "detail": "a.py", "status": "finished", "content": "x"}
        self.assertEqual(row_text(old).plain, "✓ read a.py")

    def test_a_finished_task_row_shows_its_calls_and_tokens(self) -> None:
        entry = start_tool("task", "Find sessions", 100.0)
        entry["calls"] = "5 tool calls · 1.2k tokens"
        end_tool(entry, "finished", "Found them.", 145.0)
        self.assertEqual(str(entry["content"]), "✓ task Find sessions · 5 tool calls · 1.2k tokens · 45s")
        self.assertEqual((tool_rows.short_tokens(999), tool_rows.short_tokens(1234)), ("999", "1.2k"))

    def test_durations(self) -> None:
        for seconds, text in ((0.04, "0.0s"), (9.96, "10.0s"), (12.4, "12s"), (75, "1m 15s"), (3600, "60m 0s")):
            with self.subTest(seconds=seconds):
                self.assertEqual(short_duration(seconds), text)


class OutputTests(unittest.TestCase):
    def test_short_output_is_kept_as_plain_text(self) -> None:
        self.assertEqual(keep_output("\x1b[31mred\x1b[0m\tok\x07\nnext"), "red\tok\nnext")

    def test_long_output_keeps_the_head_and_the_tail(self) -> None:
        text = "h" * 3000 + "m" * 5000 + "t" * 3000
        kept = keep_output(text)
        self.assertEqual(len(kept), KEEP_CHARS + 3)
        self.assertTrue(kept.startswith("h" * 2000) and kept.endswith("t" * 2000))
        self.assertIn("\n…\n", kept)

    def test_failure_reasons(self) -> None:
        cases = {
            ("bash", "Exit code: 2\nboom"): "exit 2",
            ("bash", "Exit code: -9\n"): "exit -9",
            ("read", "Error (FileNotFoundError): No such file: x.py"): "No such file: x.py",
            ("task", "Error: subagent failed: limit reached"): "subagent failed: limit reached",
            ("read", "Error (ValueError): " + "x" * 100): "x" * 59 + "…",
            ("bash", "weird first line\nmore"): "weird first line",
        }
        for (name, output), reason in cases.items():
            with self.subTest(output=output[:30]):
                self.assertEqual(failure_reason(name, output), reason)

    def test_an_open_row_shows_twelve_lines_then_how_many_more(self) -> None:
        many = "\n".join(f"line {n}" for n in range(1, 31))
        self.assertEqual(output_text(finished("read", "x", many)).plain,
                         "\n".join(f"line {n}" for n in range(1, 13)) + "\n… 18 more lines")
        failed = finished("bash", "x", many, status="failed")
        self.assertEqual(output_text(failed).plain,
                         "… 18 earlier lines\n" + "\n".join(f"line {n}" for n in range(19, 31)))
        self.assertEqual(output_text(finished("read", "x", "one\ntwo\n")).plain, "one\ntwo")


class OpenRowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.read = finished("read", "src/app.py", "1: import os\n2: print('hi')")
        self.running = start_tool("bash", "sleep 9", 100.0)
        self.entries: list[TranscriptEntry] = [self.read]
        self.control = TranscriptControl(lambda: self.entries)

    def screen(self) -> list[str]:
        content = self.control.create_content(80, 40)
        return ["".join(part[1] for part in content.get_line(row)) for row in range(content.line_count)]

    def click(self, row: int) -> None:
        for kind in (MouseEventType.MOUSE_DOWN, MouseEventType.MOUSE_UP):
            _ = self.control.mouse_handler(MouseEvent(position=Point(x=2, y=row), event_type=kind,
                                                      button=MouseButton.LEFT, modifiers=frozenset()))

    def test_clicking_a_row_opens_its_output_and_clicking_again_closes_it(self) -> None:
        self.assertEqual(self.screen()[0].strip(), "▸ 1 tool call · 1 finished")
        self.click(0)  # open the group
        lines = self.screen()
        row = next(i for i, line in enumerate(lines) if "read src/app.py" in line)
        self.assertNotIn("print('hi')", "\n".join(lines))
        self.click(row)
        self.assertIn("    2: print('hi')", [line.rstrip() for line in self.screen()])
        self.click(row)
        self.assertNotIn("print('hi')", "\n".join(self.screen()))

    def test_clicking_a_task_row_opens_its_subagent_instead_of_its_output(self) -> None:
        task = finished("task", "Find sessions", "Found them.")
        task["task_id"] = "call_task"
        task["expanded"] = True
        self.entries[:] = [task]
        viewed: list[str] = []
        self.control = TranscriptControl(lambda: self.entries, None, lambda: (), viewed.append)
        lines = self.screen()
        row = next(i for i, line in enumerate(lines) if "task Find sessions" in line)
        self.click(row)
        self.assertEqual(viewed, ["call_task"])
        self.assertNotIn("open", task)
        self.assertNotIn("Found them.", "\n".join(self.screen()))

    def test_a_running_row_has_nothing_to_open_and_its_timer_moves(self) -> None:
        self.entries[:] = [self.running, {"role": "notice", "content": "⠋ Thinking…", "transient": True}]
        with patch.object(transcript, "monotonic", return_value=103.0):
            first = self.screen()
        with patch.object(transcript, "monotonic", return_value=104.5):
            second = self.screen()
        self.assertIn("bash sleep 9 · 3.0s", first[0])
        self.assertIn("bash sleep 9 · 4.5s", second[0])
        self.assertEqual([flag for *_, flag in self.control.group_headers], [])


class ActivityLineTests(unittest.TestCase):
    def test_the_status_line_names_the_running_tool(self) -> None:
        from vin.tui.app import VinApp

        app = VinApp()
        self.assertEqual(app.activity(), "Thinking…")
        app.tool_status = ("bash", "running")
        self.assertEqual(app.activity(), "Running bash…")
        app.tool_status = ("bash", "finished")
        self.assertEqual(app.activity(), "Thinking…")
        app.tool_status = ("mcp__playwright__browser_wait_for", "running")
        self.assertEqual(app.activity(), "Running playwright browser_wait_for…")


class SavedRowTests(unittest.TestCase):
    def test_rows_save_duration_output_and_reason_but_not_the_clock(self) -> None:
        failed = finished("bash", "pytest", "Exit code: 1\nFAILED", status="failed")
        failed["open"] = True
        encoded, = encode_transcript([failed])
        self.assertNotIn("started_at", encoded)
        self.assertEqual((encoded.get("duration"), encoded.get("output"), encoded.get("summary"), encoded.get("open")),
                         (1.5, "Exit code: 1\nFAILED", "exit 1", True))
        self.assertIn("started_at", failed, "the live row keeps its clock")

        record = snapshot_session(new_session(".", "p"), [], [failed], active_turn=None)
        validate_session(record, ".")

    def test_task_rows_save_their_subagent_and_calls(self) -> None:
        task = finished("task", "Find sessions", "Found them.")
        task["task_id"] = "call_task"
        task["calls"] = "5 tool calls · 1.2k tokens"
        record = snapshot_session(new_session(".", "p"), [], [task], active_turn=None)
        validate_session(record, ".")
        saved = record["transcript"][0]
        self.assertEqual((saved.get("task_id"), saved.get("calls")), ("call_task", "5 tool calls · 1.2k tokens"))

    def test_invalid_saved_row_fields_are_rejected(self) -> None:
        for field, value in (("duration", -1), ("duration", "1s"), ("output", 5), ("summary", None), ("open", "yes"),
                             ("task_id", 7), ("calls", ["5 tool calls"])):
            with self.subTest(field=field, value=value):
                entry = finished("read", "x", "ok")
                record = snapshot_session(new_session(".", "p"), [], [entry], active_turn=None)
                saved = cast(dict[str, object], record["transcript"][0])
                saved[field] = value
                with self.assertRaises(ValueError):
                    validate_session(record, ".")


if __name__ == "__main__":
    _ = unittest.main()
