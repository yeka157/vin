"""Subagent chats in the transcript and the agent panel under the composer."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal, cast
import unittest
from unittest.mock import patch

from prompt_toolkit import PromptSession
from prompt_toolkit.application.current import create_app_session, set_app
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.input import DummyInput
from prompt_toolkit.key_binding import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, HSplit, Window
from prompt_toolkit.layout.layout import walk
from prompt_toolkit.output import DummyOutput
from rich.markdown import Markdown
from rich.text import Text

from tui_typing_helpers import key_event
from vin.provider.events import ReplyEvents
from vin.settings import DEFAULT_SETTINGS
from vin.types.events import ReplyEvent, ToolStarted
from vin.sessions import storage
from vin.sessions.records import new_session
from vin.tui import app as app_module, bindings, layout, subagents, transcript
from vin.tui import turns as turns_module
from vin.tui.app import VinApp
from vin.tui.layout import build_workspace
from vin.types.auth import Credentials
from vin.types.history import History
from vin.tui.tool_rows import end_tool, start_tool
from vin.types.transcript import GroupHeader, Subagent, ToolEntry, TranscriptEntry


TASK_STARTED: ToolStarted = {"name": "task", "detail": "Find sessions", "task_id": "call_task",
                             "prompt": "Find where sessions are saved."}


def tagged(event: ReplyEvent, task_id: str = "call_task") -> ReplyEvent:
    return ("subagent", {"task_id": task_id, "event": event})


def rows(entries: list[TranscriptEntry] | None = None, *, of: Subagent | None = None) -> list[tuple[str, str]]:
    source = of["transcript"] if of is not None else entries or []
    return [(entry["role"], str(entry["content"])) for entry in source]


class SubagentTranscriptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.owner = app_module.VinApp()
        self.owner.session = PromptSession(input=DummyInput(), output=DummyOutput())
        self.owner.session.default_buffer = Buffer(document=Document("draft"))
        self.now = 100.0
        for module in (app_module, turns_module, bindings, layout, transcript, subagents):
            self.enterContext(patch.object(module, "monotonic", side_effect=lambda: self.now, create=True))

    async def wait_until(self, predicate: Callable[[], bool]) -> None:
        async with asyncio.timeout(2):
            while not predicate():
                await asyncio.sleep(.001)

    async def start_turn(self) -> tuple[asyncio.Task[Literal["error", "rate_limit"] | None], ReplyEvents]:
        entered, release, stopped = Event(), Event(), Event()
        queues: SimpleQueue[ReplyEvents] = SimpleQueue()

        def worker(_credentials: Credentials | None, _model: str | None, _messages: History,
                   events: ReplyEvents, _cancel_event: Event, **_options: object) -> None:
            try:
                queues.put(events)
                entered.set()
                release.wait(5)
            finally:
                stopped.set()

        self.stream = self.enterContext(patch.object(turns_module, "stream_chatgpt_response", side_effect=worker))
        self.owner.transcript.append({"role": "user", "content": "Delegate it."})
        task = asyncio.create_task(self.owner.stream_reply("Delegate it."))
        self.owner.pending_reply = task

        async def cleanup() -> None:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self.wait_until(stopped.is_set)

        self.addAsyncCleanup(cleanup)
        await self.wait_until(entered.is_set)
        return task, queues.get_nowait()

    async def emit(self, events: ReplyEvents, *items: ReplyEvent) -> None:
        for item in items:
            events.put(item)
        await self.wait_until(events.empty)
        await asyncio.sleep(0)

    async def test_subagent_events_build_its_own_chat_and_stay_out_of_the_main_one(self) -> None:
        task, events = await self.start_turn()
        await self.emit(events, ("tool_started", TASK_STARTED),
                        tagged(("text", "Look")), tagged(("text", "ing.")),
                        tagged(("tool_started", {"name": "edit", "detail": "storage.py"})),
                        tagged(("tool_diff", "-old\n+new")), tagged(("tool_finished", "edit")),
                        tagged(("usage", {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100})),
                        tagged(("text", "Found it.")))
        self.now = 105.0
        await self.emit(events, ("tool_finished", "task"), ("text", "Done"), ("complete", None))
        await asyncio.wait_for(task, 2)

        subagent, = self.owner.subagents
        self.assertEqual(rows(of=subagent), [
            ("user", "Find where sessions are saved."),
            ("assistant", "Looking."),
            ("tool", "✓ edit storage.py · 0.0s"),
            ("assistant", "Found it."),
        ])
        tool = subagent["transcript"][2]
        assert tool["role"] == "tool"
        self.assertEqual(tool.get("diff"), "-old\n+new")
        self.assertFalse(any(entry.get("streaming") for entry in subagent["transcript"]))
        self.assertEqual((subagent["id"], subagent["description"], subagent["status"]),
                         ("call_task", "Find sessions", "finished"))
        self.assertEqual((subagent["duration"], subagent["tokens"]), (5.0, 100))

        main = rows(self.owner.transcript)
        self.assertIn(("tool", "✓ task Find sessions · 1 tool call · 100 tokens · 5.0s"), main)
        task_row = next(entry for entry in self.owner.transcript if entry["role"] == "tool")
        self.assertEqual(task_row.get("task_id"), "call_task")
        self.assertFalse(any(text in content for _, content in main for text in ("Looking.", "Found it.", "storage.py")))
        self.assertIsNone(self.owner.last_usage)

    async def test_the_panel_shows_only_running_subagents_and_a_new_turn_clears_the_selection(self) -> None:
        old: Subagent = {"id": "call_old", "description": "x", "status": "finished", "started_at": 0.0,
                         "duration": 1.0, "tokens": 0, "transcript": []}
        self.owner.subagents = [old]
        self.owner.panel_index = 1
        task, events = await self.start_turn()

        self.assertIsNone(self.owner.panel_index)
        self.assertEqual(self.owner.panel_agents(), [])
        await self.emit(events, ("tool_started", TASK_STARTED))
        self.assertEqual([agent["id"] for agent in self.owner.panel_agents()], ["call_task"])
        self.owner.panel_index = 1
        await self.emit(events, ("tool_finished", "task"))
        self.assertEqual((self.owner.panel_agents(), self.owner.panel_index), ([], None))
        await self.emit(events, ("text", "Done"), ("complete", None))
        await asyncio.wait_for(task, 2)

        self.owner.panel_index = 0
        compaction = asyncio.create_task(self.owner.stream_reply("", compact_only=True))
        self.owner.pending_reply = compaction
        await asyncio.sleep(0)
        self.assertEqual(self.owner.panel_index, 0, "Compaction leaves the selection alone.")
        await self.wait_until(lambda: self.stream.call_count == 2)
        self.assertNotIn("subagents", self.stream.call_args.kwargs)
        compaction.cancel()
        await asyncio.gather(compaction, return_exceptions=True)

    async def test_a_turn_passes_the_saved_subagent_settings(self) -> None:
        self.owner.settings = {**DEFAULT_SETTINGS, "subagents": False, "subagent_budget": 3}
        await self.start_turn()

        options = cast(dict[str, object], self.stream.call_args.kwargs)
        self.assertEqual((options["subagents"], options["subagent_budget"]), (False, 3))

    async def test_a_turn_passes_web_search_on_when_it_is_on(self) -> None:
        self.owner.search_key = "tvly-key"
        self.owner.settings = {**DEFAULT_SETTINGS, "search": True}
        await self.start_turn()
        self.assertIs(cast(dict[str, object], self.stream.call_args.kwargs)["search"], True)

    async def test_a_turn_passes_web_search_off_when_it_is_off(self) -> None:
        self.owner.search_key = "tvly-key"
        self.owner.settings = {**DEFAULT_SETTINGS, "search": False}
        await self.start_turn()
        self.assertIs(cast(dict[str, object], self.stream.call_args.kwargs)["search"], False)

    async def test_a_turn_passes_web_fetch_on_by_default(self) -> None:
        await self.start_turn()
        self.assertIs(cast(dict[str, object], self.stream.call_args.kwargs)["fetch"], True)

    async def test_a_turn_passes_web_fetch_off_when_it_is_off(self) -> None:
        self.owner.settings = {**DEFAULT_SETTINGS, "fetch": False}
        await self.start_turn()
        self.assertIs(cast(dict[str, object], self.stream.call_args.kwargs)["fetch"], False)

    async def test_a_turn_passes_web_search_off_without_a_key(self) -> None:
        self.owner.search_key = None
        self.owner.settings = {**DEFAULT_SETTINGS, "search": True}
        await self.start_turn()
        self.assertIs(cast(dict[str, object], self.stream.call_args.kwargs)["search"], False)

    async def test_a_failed_task_marks_its_subagent_failed(self) -> None:
        task, events = await self.start_turn()
        await self.emit(events, ("tool_started", TASK_STARTED), tagged(("text", "Trying")),
                        ("tool_failed", "task"), ("text", "It failed."), ("complete", None))
        await asyncio.wait_for(task, 2)

        subagent, = self.owner.subagents
        self.assertEqual(subagent["status"], "failed")
        self.assertIn(("tool", "✗ task Find sessions · 0.0s"), rows(self.owner.transcript))

    async def test_cancelling_during_a_subagent_marks_it_and_its_running_tool_interrupted(self) -> None:
        task, events = await self.start_turn()
        await self.emit(events, ("tool_started", TASK_STARTED),
                        tagged(("tool_started", {"name": "bash", "detail": "make test"})))
        self.now = 103.0
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        subagent, = self.owner.subagents
        self.assertEqual((subagent["status"], subagent["duration"]), ("interrupted", 3.0))
        self.assertEqual(rows(of=subagent)[-1], ("tool", "◌ bash make test · interrupted · 3.0s"))

    async def test_events_for_an_unknown_task_are_ignored(self) -> None:
        task, events = await self.start_turn()
        await self.emit(events, tagged(("text", "stray"), "call_other"), ("text", "Done"), ("complete", None))
        await asyncio.wait_for(task, 2)

        self.assertEqual(self.owner.subagents, [])
        self.assertNotIn("stray", str(rows(self.owner.transcript)))

    def test_clear_forgets_subagents(self) -> None:
        self.owner.subagents.append({"id": "call_task", "description": "x", "status": "finished", "started_at": 0.0,
                                     "duration": 1.0, "tokens": 0, "transcript": []})
        self.owner.header = Markdown("Vin")
        self.owner.handle_command("/clear")
        self.assertEqual(self.owner.subagents, [])


class NestedTaskRowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task: ToolEntry = start_tool("task", "Find sessions", 100.0)
        self.task["task_id"] = "call_task"
        self.task["expanded"] = True
        self.calls: list[ToolEntry] = []
        for name in "abcde":
            call = start_tool("read", f"{name}.py", 100.0)
            end_tool(call, "finished", f"contents of {name}", 100.1)
            self.calls.append(call)
        self.agent: Subagent = {"id": "call_task", "description": "Find sessions", "status": "running",
                                "started_at": 100.0, "duration": None, "tokens": 0,
                                "transcript": [{"role": "user", "content": "Find them."}, *self.calls]}

    def render(self) -> tuple[list[str], list[GroupHeader]]:
        headers: list[GroupHeader] = []
        lines = transcript.transcript_lines([self.task, {"role": "assistant", "content": "Done."}], 80, 24,
                                            group_headers=headers, subagents=[self.agent])
        return ["".join(fragment[1] for fragment in line).rstrip() for line in lines], headers

    def test_a_running_task_row_shows_its_latest_three_calls_under_it(self) -> None:
        text, headers = self.render()
        self.assertTrue(text[1].startswith("  ") and "task Find sessions" in text[1])
        self.assertEqual(text[2:6], ["    … 2 earlier calls", "    ✓ read c.py · 0.1s",
                                     "    ✓ read d.py · 0.1s", "    ✓ read e.py · 0.1s"])
        self.assertEqual([(start, target) for start, _, target, flag in headers if flag == "open"],
                         [(3, self.calls[2]), (4, self.calls[3]), (5, self.calls[4])],
                         "Each nested row opens its own output.")

    def test_one_hidden_call_is_named_in_the_singular(self) -> None:
        self.agent["transcript"] = self.agent["transcript"][:5]
        text, _ = self.render()
        self.assertEqual(text[2], "    … 1 earlier call")

    def test_a_short_task_has_no_earlier_line_and_a_finished_one_has_no_nested_rows(self) -> None:
        self.agent["transcript"] = self.agent["transcript"][:3]
        text, _ = self.render()
        self.assertEqual(text[2:4], ["    ✓ read a.py · 0.1s", "    ✓ read b.py · 0.1s"])
        self.agent["status"] = "finished"
        end_tool(self.task, "finished", "Found them.", 104.0)
        text, _ = self.render()
        self.assertFalse(any("read" in line for line in text))


class ApplySubagentEventTests(unittest.TestCase):
    def subagent(self) -> Subagent:
        return {"id": "t", "description": "d", "status": "running", "started_at": 0.0, "duration": None,
                "tokens": 0, "transcript": [{"role": "user", "content": "p"}]}

    def test_failed_tool_and_non_edit_diff(self) -> None:
        subagent = self.subagent()
        events: list[ReplyEvent] = [("tool_started", "bash"), ("tool_diff", "ignored"), ("tool_failed", "bash")]
        for event in events:
            subagents.apply_subagent_event(subagent, event)

        role, row = rows(of=subagent)[-1]
        self.assertEqual(role, "tool")
        self.assertRegex(row, r"^✗ bash · \d+\.\ds$")
        self.assertNotIn("diff", subagent["transcript"][-1])

    def test_text_after_finish_starts_a_new_message(self) -> None:
        subagent = self.subagent()
        subagents.apply_subagent_event(subagent, ("text", "One"))
        subagents.finish_subagent(subagent, "finished")
        subagents.apply_subagent_event(subagent, ("text", "Two"))

        self.assertEqual(rows(of=subagent), [("user", "p"), ("assistant", "One"), ("assistant", "Two")])


def subagent(task_id: str, description: str,
             status: Literal["running", "finished"] = "finished") -> Subagent:
    return {"id": task_id, "description": description, "status": status, "started_at": 0.0,
            "duration": 4.0, "tokens": 900,
            "transcript": [{"role": "user", "content": f"Prompt for {description}"},
                           {"role": "assistant", "content": f"Answer for {description}"}]}


def plain(fragments: StyleAndTextTuples) -> list[str]:
    return "".join(fragment[1] for fragment in fragments).split("\n")


class PanelTextTests(unittest.TestCase):
    def test_rows_show_the_viewed_agent_activity_time_and_tokens(self) -> None:
        running = subagent("call_a", "Find sessions")
        running.update(status="running", duration=None, started_at=10.0, tokens=12400,
                       transcript=[{"role": "user", "content": "p"},
                                   {"role": "tool", "name": "read", "label": "read storage.py", "status": "running",
                                    "content": Text("● read storage.py · running")}])
        thinking = subagent("call_b", "Plan")
        thinking.update(status="running", duration=None, started_at=10.0, transcript=[{"role": "user", "content": "p"}])
        failed = subagent("call_c", "Run tests")
        failed.update(status="failed", duration=65.0, tokens=50)

        with patch.object(subagents, "monotonic", return_value=50.0):
            fragments = subagents.panel_text([running, thinking, failed], "call_a", 3, "Review the queue")

        self.assertEqual(plain(fragments), [
            " ○ Review the queue",
            " ● task Find sessions · read storage.py 40s · ↓ 12.4k tokens",
            " ○ task Plan · working 40s · ↓ 900 tokens",
            " ○ task Run tests · failed 1m 5s · ↓ 50 tokens",
        ])
        styles = [fragment[0] for fragment in fragments if fragment[1] != "\n"]
        self.assertEqual(styles, ["class:placeholder"] * 3 + ["fg:#a5b4fc bold"])

    def test_main_is_marked_when_no_subagent_is_viewed(self) -> None:
        self.assertEqual(plain(subagents.panel_text([subagent("call_a", "Find")], None, None, "main"))[0], " ● main")


class AgentPanelKeyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name) / "project"
        self.project.mkdir()
        self.enterContext(patch.object(storage, "SESSIONS_DIR", Path(temporary.name) / "sessions"))
        self.enterContext(create_app_session(input=DummyInput(), output=DummyOutput()))
        self.owner = VinApp()
        self.owner.project_dir = self.project
        self.owner.header = Markdown("Vin")
        build_workspace(self.owner)
        self.enterContext(set_app(self.owner.app))
        self.buffer = self.owner.session.default_buffer
        self.buffer.accept_handler = self.owner.accept_input
        self.owner.transcript = [{"role": "user", "content": "Main prompt"}]
        self.owner.subagents = [subagent("call_old", "Earlier"), subagent("call_a", "Find sessions", "running"),
                                subagent("call_b", "Run tests", "running")]
        self.buffer.document = Document("line one\nline two", cursor_position=len("line one\nline two"))

    async def asyncTearDown(self) -> None:
        await self.owner.app.cancel_and_wait_for_background_tasks()

    def press(self, *keys: Keys) -> None:
        for key in keys:
            self.owner.app.key_processor.feed(KeyPress(key))
        self.owner.app.key_processor.process_keys()

    def escape(self) -> None:
        bindings = self.owner.app.key_bindings
        assert bindings is not None
        binding = next(item for item in bindings.get_bindings_for_keys((Keys.Escape,))
                       if item.handler.__name__ == "return_to_main")
        self.assertTrue(binding.filter())
        self.assertFalse(binding.eager(), "An eager Escape would break Alt+Enter.")
        _ = binding.handler(key_event(self.owner.app, Keys.Escape))

    def visible(self) -> list[str]:
        return [str(entry["content"]) for entry in self.owner.get_transcript_entries()]

    async def test_panel_lists_only_running_subagents_under_the_session_title(self) -> None:
        self.owner.session_record = new_session(self.project, "Review the queue")
        self.assertEqual([agent["id"] for agent in self.owner.panel_agents()], ["call_a", "call_b"])
        window_text = plain(subagents.panel_text(self.owner.panel_agents(), None, None, "Review the queue"))
        self.assertEqual(window_text[0], " ● Review the queue")

    async def test_down_on_the_last_line_enters_the_panel_and_enter_opens_a_read_only_subagent(self) -> None:
        self.press(Keys.Down)
        self.assertEqual(self.owner.panel_index, 0)
        self.press(Keys.Down, Keys.Down, Keys.Down)
        self.assertEqual(self.owner.panel_index, 2, "Down stops at the last agent.")
        self.press(Keys.Up)
        self.assertEqual(self.owner.panel_index, 1)

        self.press(Keys.ControlM)
        self.assertEqual((self.owner.viewed, self.owner.panel_index), ("call_a", None))
        self.assertEqual(self.visible(), ["Prompt for Find sessions", "Answer for Find sessions"])
        self.assertIn("Viewing task · Find sessions", self.owner.model_indicator_text())
        self.assertEqual(self.buffer.text, "line one\nline two")

        self.press(Keys.ControlM)
        self.assertEqual(self.buffer.text, "line one\nline two", "Enter in a subagent view sends nothing.")
        self.assertTrue(self.owner.submitted.empty())

        self.press(Keys.Down)
        self.assertEqual(self.owner.panel_index, 1, "Re-entering the panel selects the viewed agent.")

    async def test_up_from_the_top_row_and_escape_return_to_the_main_input(self) -> None:
        self.press(Keys.Down, Keys.Up)
        self.assertIsNone(self.owner.panel_index)
        self.assertEqual(self.buffer.text, "line one\nline two")

        self.owner.viewed = "call_b"
        self.owner.panel_index = 2
        self.escape()
        self.assertEqual((self.owner.viewed, self.owner.panel_index), (None, None))
        self.assertEqual(self.visible(), ["Main prompt"])

    async def test_alt_enter_still_inserts_a_newline_in_a_subagent_view(self) -> None:
        self.owner.viewed = "call_a"
        self.press(Keys.Escape, Keys.ControlM)
        self.assertEqual(self.buffer.text, "line one\nline two\n")
        self.assertEqual(self.owner.viewed, "call_a")

    async def test_down_keeps_moving_the_cursor_when_not_on_the_last_line_or_with_no_panel(self) -> None:
        self.buffer.document = Document("line one\nline two", cursor_position=0)
        self.press(Keys.Down)
        self.assertIsNone(self.owner.panel_index)
        self.assertEqual(self.buffer.document.cursor_position_row, 1)

        for agent in self.owner.subagents:
            agent["status"] = "finished"
        self.press(Keys.Down)
        self.assertIsNone(self.owner.panel_index)

    async def test_down_with_a_completion_menu_open_does_not_enter_the_panel(self) -> None:
        self.buffer.document = Document("/he")
        self.buffer.start_completion(select_first=False)
        for _ in range(100):
            if self.buffer.complete_state is not None and self.buffer.complete_state.completions:
                break
            await asyncio.sleep(0)
        assert self.buffer.complete_state is not None
        self.press(Keys.Down)
        self.assertIsNone(self.owner.panel_index)

    async def test_clear_resets_the_panel_and_view(self) -> None:
        self.owner.viewed = "call_a"
        self.owner.handle_command("/clear")
        self.assertEqual((self.owner.subagents, self.owner.viewed), ([], None))

    def row_mode_transcript(self) -> tuple[ToolEntry, ToolEntry, ToolEntry]:
        first, second = start_tool("read", "a.py", 100.0), start_tool("read", "b.py", 100.0)
        for entry in (first, second):
            end_tool(entry, "finished", f"contents of {entry.get('detail')}", 100.1)
        first["expanded"] = True
        task = start_tool("task", "Find sessions", 100.0)
        task["task_id"] = "call_a"
        end_tool(task, "finished", "Found them.", 101.0)
        self.owner.transcript = [{"role": "user", "content": "Main prompt"}, first, second, task]
        return first, second, task

    def focused(self, height: int = 30) -> list[str]:
        content = self.owner.transcript_control.create_content(80, height)
        lines = [content.get_line(row) for row in range(content.line_count)]
        return ["".join(part[1] for part in line).strip() for line in lines
                if line and all("reverse" in part[0] for part in line)]

    async def test_ctrl_o_selects_the_newest_row_and_up_down_enter_esc_work_it(self) -> None:
        first, _, _ = self.row_mode_transcript()
        self.focused()
        self.press(Keys.ControlO)
        self.assertEqual(self.focused(), ["✓ task Find sessions · 1.0s"])
        self.press(Keys.Up, Keys.Up)
        self.assertEqual(self.focused(), ["✓ read a.py · 0.1s"])
        self.press(Keys.Up, Keys.Up)
        self.assertEqual(self.focused(), ["▾ 3 tool calls · 3 finished"], "Up stops at the first row.")
        self.press(Keys.Down, Keys.ControlM)
        self.assertTrue(first.get("open"))
        content = self.owner.transcript_control.create_content(80, 30)
        drawn = ["".join(part[1] for part in content.get_line(row)) for row in range(content.line_count)]
        self.assertIn("contents of a.py", "\n".join(drawn))
        self.assertEqual(self.buffer.text, "line one\nline two", "Enter in row mode sends nothing.")
        self.assertTrue(self.owner.submitted.empty())

        armed = self.owner.exit_armed_until
        self.escape()
        self.assertIsNone(self.owner.transcript_control.focused_row)
        self.assertEqual(self.owner.exit_armed_until, armed, "Esc in row mode does not arm exit.")
        self.assertEqual(self.focused(), [])

    async def test_enter_on_a_task_row_opens_its_chat_and_leaves_row_mode(self) -> None:
        self.row_mode_transcript()
        self.focused()
        self.press(Keys.ControlO, Keys.ControlM)
        self.assertEqual(self.owner.viewed, "call_a")
        self.focused()
        self.assertIsNone(self.owner.transcript_control.focused_row)

    async def test_row_mode_keeps_down_out_of_the_panel_and_ctrl_o_toggles(self) -> None:
        self.row_mode_transcript()
        self.focused()
        self.press(Keys.ControlO, Keys.Down)
        self.assertIsNone(self.owner.panel_index)
        self.press(Keys.ControlO)
        self.assertIsNone(self.owner.transcript_control.focused_row)

        self.owner.transcript = [{"role": "user", "content": "Main prompt"}]
        self.focused()
        self.press(Keys.ControlO)
        self.assertIsNone(self.owner.transcript_control.focused_row, "No rows, nothing to select.")

    async def test_the_selected_row_scrolls_into_view(self) -> None:
        self.row_mode_transcript()
        self.owner.transcript[:0] = [{"role": "assistant", "content": f"Line {n}"} for n in range(30)]
        self.focused(height=5)
        self.press(Keys.ControlO)
        self.press(Keys.Up, Keys.Up, Keys.Up)
        self.assertEqual(self.focused(height=5), ["▾ 3 tool calls · 3 finished"])

    async def test_opening_a_subagent_and_escape_return_to_the_same_scroll_position(self) -> None:
        self.owner.transcript_control.top_line = 7
        self.owner.view_subagent("call_a")
        self.assertEqual((self.owner.viewed, self.owner.transcript_control.top_line), ("call_a", None))
        self.owner.view_subagent("call_b")
        self.escape()
        self.assertEqual((self.owner.viewed, self.owner.transcript_control.top_line), (None, 7))

        self.owner.view_subagent("call_gone")
        self.assertIsNone(self.owner.viewed, "A subagent that is gone (after /clear) does not open.")

    async def test_down_while_browsing_history_moves_through_history_not_into_the_panel(self) -> None:
        self.buffer.history.append_string("first")
        self.buffer.history.append_string("second")
        self.buffer.reset()
        self.buffer.load_history_if_not_yet_loaded()
        for _ in range(100):
            if self.buffer.working_index == 2:
                break
            await asyncio.sleep(0)
        self.press(Keys.Up)
        self.assertEqual(self.buffer.text, "second")
        self.press(Keys.Down)
        self.assertEqual((self.buffer.text, self.owner.panel_index), ("", None))
        self.press(Keys.Down)
        self.assertEqual(self.owner.panel_index, 0, "At the end of history Down enters the panel.")

    async def test_a_subagent_ending_keeps_the_selection_on_a_row_that_exists(self) -> None:
        self.owner.panel_index = 2
        self.owner.subagents[2]["status"] = "finished"
        self.owner.clamp_panel()
        self.assertEqual(self.owner.panel_index, 1)
        self.owner.subagents[1]["status"] = "finished"
        self.owner.clamp_panel()
        self.assertIsNone(self.owner.panel_index, "With none running the panel is gone, so is the selection.")

    async def test_the_panel_sits_below_the_input_box(self) -> None:
        parent = next(item for item in walk(self.owner.app.layout.container)
                      if isinstance(item, HSplit) and self.owner.input_window in item.children)
        below = parent.children[parent.children.index(self.owner.input_window) + 1:]
        self.assertIsInstance(below[0], Window)
        self.assertEqual(cast(Window, below[0]).char, "─")
        self.assertIsInstance(below[1], ConditionalContainer)


if __name__ == "__main__":
    unittest.main()
