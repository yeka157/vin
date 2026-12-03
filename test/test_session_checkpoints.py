"""Conversation checkpoints using real temporary storage and no provider calls."""

from copy import deepcopy
import asyncio
from contextlib import nullcontext
from collections.abc import Callable, Coroutine, Sequence
from typing import Literal, cast
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import AsyncMock, Mock, patch

from prompt_toolkit import Application, PromptSession
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput
from rich.markdown import Markdown
from rich.text import Text

from vin.agent import SUMMARY_PREFIX
from vin.sessions import storage
from vin.sessions.records import new_session, snapshot_session
from vin.tui import app, conversations
from vin.tui import turns as turns_module
from vin.types.auth import Credentials
from vin.types.history import History
from vin.types.models import ModelMetadata
from vin.types.sessions import SessionRecord
from vin.provider.events import ReplyEvents
from vin.types.events import ReplyEvent, TokenUsage
from tui_application_helpers import patch_app
from session_typing_helpers import list_value, present, record_value, string_value, text_value


class SessionCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.destination = self.root / "session-data"
        location = patch.object(storage, "SESSIONS_DIR", self.destination)
        location.start()
        self.addCleanup(location.stop)
        self.owner = app.VinApp()
        self.owner.project_dir = self.project

    def checkpoint(self, *, force: bool = False) -> bool:
        return self.owner.checkpoint_session(force=force)

    def test_checkpoint_saves_current_state_and_keeps_independent_baseline_for_updates(self) -> None:
        self.owner.session_record = new_session(self.project, "Review the queue")
        self.owner.messages = [{"metadata": {"nested": ["original"]}}]
        self.owner.transcript = [
            {"role": "user", "content": "Review the queue"},
            {"role": "notice", "content": Text("Notice", style="yellow")},
            {"role": "assistant", "content": "Checking", "streaming": True},
        ]
        self.owner.active_turn = {"prompt": "Review the queue", "tools_used": False}
        original_messages = deepcopy(self.owner.messages)
        original_transcript = deepcopy(self.owner.transcript)

        with patch.object(conversations, "monotonic", return_value=10.0):
            self.assertTrue(self.checkpoint())

        session_id = present(self.owner.session_record)["id"]
        saved = present(storage.load_session(self.project, session_id))
        baseline = deepcopy(saved)
        self.assertEqual(saved["messages"], original_messages)
        self.assertEqual(saved["active_turn"], self.owner.active_turn)
        self.assertEqual(saved, self.owner.saved_session_record)
        self.assertEqual(self.owner.messages, original_messages)
        self.assertEqual(self.owner.transcript, original_transcript)
        self.assertEqual(self.owner.last_session_checkpoint, 10.0)

        list_value(record_value(self.owner.messages[0]["metadata"])["nested"]).append("later")
        assert self.owner.transcript[-1]["role"] == "assistant"
        self.owner.transcript[-1]["content"] += " more"
        present(self.owner.session_record)["name"] = "Renamed in memory"
        present(self.owner.active_turn)["tools_used"] = True
        self.assertEqual(self.owner.saved_session_record, baseline)
        self.assertEqual(storage.load_session(self.project, session_id), baseline)

        with patch.object(conversations, "monotonic", return_value=11.0):
            self.assertTrue(self.checkpoint())

        saved = present(storage.load_session(self.project, session_id))
        self.assertEqual(saved["id"], session_id)
        self.assertEqual(saved["name"], "Renamed in memory")
        self.assertEqual(saved["messages"], self.owner.messages)
        self.assertEqual(saved["transcript"][-1]["content"], "Checking more")
        self.assertTrue(present(saved["active_turn"])["tools_used"])
        self.assertEqual(self.owner.saved_session_record, saved)
        self.assertEqual(self.owner.last_session_checkpoint, 11.0)

    def test_routine_checkpoints_coalesce_for_500ms_without_extending_the_deadline(self) -> None:
        self.owner.session_record = new_session(self.project, "Review the queue")
        self.owner.transcript = [{"role": "assistant", "content": "First", "streaming": True}]
        self.owner.active_turn = {"prompt": "Review the queue", "tools_used": False}
        with patch.object(conversations, "monotonic", return_value=0.0):
            self.assertTrue(self.checkpoint())
        path = storage.session_path(self.project, present(self.owner.session_record)["id"])
        previous = path.read_bytes()
        baseline = deepcopy(self.owner.saved_session_record)
        self.owner.transcript[0]["content"] = "Latest partial response"

        for now in (0.25, 0.499):
            with self.subTest(now=now):
                with patch.object(conversations, "monotonic", return_value=now):
                    with patch.object(conversations, "snapshot_session", wraps=conversations.snapshot_session) as builder:
                        self.assertFalse(self.checkpoint())
                        builder.assert_not_called()
                self.assertEqual(path.read_bytes(), previous)
                self.assertEqual(self.owner.saved_session_record, baseline)
                self.assertEqual(self.owner.last_session_checkpoint, 0.0)

        with patch.object(conversations, "monotonic", return_value=0.5):
            self.assertTrue(self.checkpoint())
        saved = present(storage.load_session(self.project, present(self.owner.session_record)["id"]))
        self.assertEqual(saved["transcript"][0]["content"], "Latest partial response")
        self.assertEqual(self.owner.last_session_checkpoint, 0.5)

    def test_forced_checkpoint_flushes_final_state_inside_the_500ms_window(self) -> None:
        self.owner.session_record = new_session(self.project, "Review the queue")
        self.owner.transcript = [{"role": "assistant", "content": "Partial", "streaming": True}]
        self.owner.active_turn = {"prompt": "Review the queue", "tools_used": False}
        with patch.object(conversations, "monotonic", return_value=10.0):
            self.assertTrue(self.checkpoint())

        self.owner.transcript[0].update(content="Finished response", streaming=False)
        self.owner.messages = [{"role": "assistant", "content": "Finished response"}]
        self.owner.active_turn = None
        with patch.object(conversations, "monotonic", return_value=10.1):
            self.assertTrue(self.checkpoint(force=True))

        saved = present(storage.load_session(self.project, present(self.owner.session_record)["id"]))
        self.assertEqual(saved["transcript"][0]["content"], "Finished response")
        assert "streaming" in saved["transcript"][0]
        self.assertFalse(saved["transcript"][0]["streaming"])
        self.assertEqual(saved["messages"], self.owner.messages)
        self.assertIsNone(saved["active_turn"])
        self.assertEqual(self.owner.last_session_checkpoint, 10.1)

    def start_saved_conversation(self) -> Path:
        self.owner.session_record = new_session(self.project, "Review the queue")
        self.owner.messages = [{"role": "user", "content": "Earlier request"}]
        self.owner.transcript = [{"role": "assistant", "content": "Earlier reply"}]
        self.owner.active_turn = {"prompt": "Review the queue", "tools_used": False}
        with patch.object(conversations, "monotonic", return_value=1.0):
            self.assertTrue(self.checkpoint(force=True))
        return storage.session_path(self.project, present(self.owner.session_record)["id"])

    def test_failed_save_preserves_checkpoint_suppresses_duplicate_notices_and_can_retry(self) -> None:
        path = self.start_saved_conversation()
        previous_bytes = path.read_bytes()
        previous_baseline = deepcopy(self.owner.saved_session_record)
        self.owner.transcript[0]["content"] = "Unsaved progress"
        current_messages = deepcopy(self.owner.messages)
        current_active = deepcopy(self.owner.active_turn)

        with patch.object(conversations, "save_session", side_effect=RuntimeError("Disk unavailable")):
            for now in (2.0, 3.0):
                with patch.object(conversations, "monotonic", return_value=now):
                    self.assertFalse(self.checkpoint(force=True))

        self.assertEqual(path.read_bytes(), previous_bytes)
        self.assertEqual(self.owner.saved_session_record, previous_baseline)
        self.assertEqual(self.owner.session_record, previous_baseline)
        self.assertEqual(self.owner.messages, current_messages)
        self.assertEqual(self.owner.active_turn, current_active)
        self.assertEqual(self.owner.transcript[0]["content"], "Unsaved progress")
        notices = [entry for entry in self.owner.transcript if entry["role"] == "notice"]
        self.assertEqual(len(notices), 1)
        self.assertIn("not saved", text_value(notices[0]["content"]).plain.lower())
        self.assertIn("Disk unavailable", text_value(notices[0]["content"]).plain)
        self.assertEqual(self.owner.session_save_error, text_value(notices[0]["content"]).plain)

        with patch.object(conversations, "monotonic", return_value=4.0):
            self.assertTrue(self.checkpoint(force=True))
        saved = present(storage.load_session(self.project, present(self.owner.session_record)["id"]))
        self.assertEqual(saved["transcript"][0]["content"], "Unsaved progress")
        self.assertEqual(self.owner.saved_session_record, saved)
        self.assertIsNone(self.owner.session_save_error)

    def test_conflict_leaves_other_writer_file_and_live_conversation_intact(self) -> None:
        path = self.start_saved_conversation()
        baseline = deepcopy(present(self.owner.saved_session_record))
        external = deepcopy(baseline)
        external["name"] = "Saved elsewhere"
        storage.save_session(self.project, external, expected_record=baseline)
        external_bytes = path.read_bytes()
        self.owner.transcript[0]["content"] = "Keep live progress"
        self.owner.queued_prompts.append("Next request")

        with patch.object(conversations, "monotonic", return_value=2.0):
            self.assertFalse(self.checkpoint(force=True))

        self.assertEqual(path.read_bytes(), external_bytes)
        self.assertEqual(self.owner.saved_session_record, baseline)
        self.assertEqual(self.owner.transcript[0]["content"], "Keep live progress")
        self.assertEqual(list(self.owner.queued_prompts), ["Next request"])
        self.assertIn("changed", present(self.owner.session_save_error).lower())


class SessionPromptCheckpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name) / "project"
        self.project.mkdir()
        self.destination = Path(temporary.name) / "session-data"
        self.enterContext(patch.object(storage, "SESSIONS_DIR", self.destination))
        self.enterContext(patch.object(app, "patch_stdout", return_value=nullcontext()))
        self.owner = app.VinApp()
        self.owner.project_dir = self.project
        self.owner.header = Markdown("Vin")
        self.owner.session = PromptSession[str](input=DummyInput(), output=DummyOutput())

    async def run_prompts(self, prompts: Sequence[str], reply: Callable[[str], Coroutine[object, object, None]]) -> str:
        receiver: asyncio.Task[None] | None = None
        result = ""
        fake = Mock(spec=Application)
        fake.is_done = False

        def start(coroutine: Coroutine[object, object, None]) -> asyncio.Task[None]:
            nonlocal receiver
            receiver = asyncio.create_task(coroutine)
            return receiver

        def exit_app(*, result: str) -> None:
            fake.is_done = True
            result_holder[0] = result

        async def run_async(*, pre_run: Callable[[], None]) -> str:
            pre_run()
            await asyncio.wait_for(present(receiver), timeout=2)
            return result_holder[0]

        result_holder = [result]
        fake.create_background_task = Mock(side_effect=start)
        fake.exit = Mock(side_effect=exit_app)
        fake.run_async = Mock(side_effect=run_async)
        application = cast(Application[str], fake)
        self.owner.app = application
        self.owner.session.app = application
        for prompt in prompts:
            self.owner.submitted.put_nowait(prompt)
        with patch.object(self.owner, "stream_reply", side_effect=reply):
            return await self.owner.chat_loop()

    async def no_reply(self, _text: str) -> None:
        raise AssertionError("A command must not start a model turn")

    async def test_settings_and_tasks_leave_nothing_in_the_transcript(self) -> None:
        self.owner.transcript.append({"role": "assistant", "content": "Earlier answer"})
        before = list(self.owner.transcript)
        with patch.object(self.owner, "change_settings", AsyncMock(return_value=None)) as settings, \
                patch.object(self.owner, "show_panel", AsyncMock()) as panel:
            _ = await self.run_prompts(["/settings", "/tasks", "/quit"], self.no_reply)

        settings.assert_awaited_once_with()
        panel.assert_awaited_once()
        shown = cast(tuple[object, ...], present(panel.await_args).args)
        self.assertEqual(str(shown[0]), "No subagents in this conversation.")
        self.assertEqual(self.owner.transcript, before)

    async def test_failed_settings_save_shows_only_the_error(self) -> None:
        failure = AsyncMock(side_effect=RuntimeError("Could not save settings."))
        with patch.object(self.owner, "change_settings", failure):
            _ = await self.run_prompts(["/settings", "/quit"], self.no_reply)

        entry, = self.owner.transcript
        self.assertEqual(entry["role"], "notice")
        self.assertEqual(str(entry["content"]), "Could not save settings.")
        assert isinstance(entry["content"], Text)
        self.assertEqual(entry["content"].style, "red")

    async def test_model_command_still_shows_in_the_transcript(self) -> None:
        with patch.object(self.owner, "change_model", AsyncMock(return_value="Model: OpenRouter · Coder")):
            _ = await self.run_prompts(["/model", "/quit"], self.no_reply)

        self.assertEqual([(entry["role"], str(entry["content"])) for entry in self.owner.transcript],
                         [("user", "/model"), ("notice", "Model: OpenRouter · Coder")])

    async def test_prompt_is_saved_before_reply_and_clear_starts_another_identity(self) -> None:
        observed: list[SessionRecord] = []

        async def reply(text: str) -> None:
            records = storage.list_sessions(self.project)
            self.assertTrue(records, "The prompt must be saved before the reply starts.")
            record = present(storage.load_session(self.project, present(self.owner.session_record)["id"]))
            self.assertEqual(record["active_turn"], {"prompt": text, "tools_used": False})
            self.assertEqual(record["transcript"][-1], {"role": "user", "content": text})
            self.assertEqual(record["messages"], self.owner.messages)
            observed.append(record)
            self.owner.messages.extend([
                {"role": "user", "content": text},
                {"role": "assistant", "content": "Reply"},
            ])
            self.owner.transcript.append({"role": "assistant", "content": "Reply"})
            self.owner.pending_reply = None

        result = await self.run_prompts(
            ["First request", "Follow-up", "/clear", "New conversation", "/quit"], reply
        )

        self.assertEqual(result, "/quit")
        self.assertEqual(len(observed), 3)
        self.assertEqual(observed[0]["id"], observed[1]["id"])
        self.assertNotEqual(observed[0]["id"], observed[2]["id"])
        self.assertEqual([record["name"] for record in observed],
                         ["First request", "First request", "New conversation"])
        self.assertEqual(observed[0]["messages"], [])
        self.assertEqual(len(observed[1]["messages"]), 2)
        self.assertEqual(observed[2]["messages"], [])
        self.assertEqual(len(storage.list_sessions(self.project)), 2)

    async def test_commands_alone_do_not_create_a_saved_conversation(self) -> None:
        self.owner.last_usage = {
            "input_tokens": 1200, "output_tokens": 100, "total_tokens": 1300,
        }

        async def unexpected_reply(text: str) -> None:
            self.fail(f"A command started a reply: {text}")

        self.assertEqual(await self.run_prompts(["/clear", "/quit"], unexpected_reply), "/quit")
        self.assertFalse(self.destination.exists())
        self.assertIsNone(self.owner.session_record)
        self.assertIsNone(self.owner.last_usage)


    async def test_resume_arguments_reach_lookup_and_preserve_full_title_before_followup(self) -> None:
        history: History = [{"role": "user", "content": "Previous request"},
                   {"role": "assistant", "content": "Previous answer"}]
        record = snapshot_session(
            new_session(self.project, "Saved conversation with spaces"), history,
            [{"role": "user", "content": "Previous request"},
             {"role": "assistant", "content": "Previous answer"}], active_turn=None,
        )
        storage.save_session(self.project, record)
        self.owner.session.default_buffer.text = "Unsent draft"
        draft = self.owner.session.default_buffer.document
        observed: list[str] = []

        async def reply(text: str) -> None:
            self.assertEqual(text, "Follow up", "Resume arguments must not become model prompts.")
            self.assertEqual(self.owner.messages, history)
            self.assertEqual(present(self.owner.session_record)["id"], record["id"])
            observed.append(text)
            self.owner.pending_reply = None

        with patch.object(self.owner, "choose_inline", side_effect=AssertionError("Exact lookup must not open a picker")):
            result = await self.run_prompts([
                f"/resume {record['name']}",
                f"/resume {record['id']}",
                f"/resume\t  {record['name']}  ",
                "Follow up", "/quit",
            ], reply)

        self.assertEqual(result, "/quit")
        self.assertEqual(observed, ["Follow up"])
        self.assertEqual(self.owner.session.default_buffer.document, draft)
        self.assertEqual(len(storage.list_sessions(self.project)), 1)


    async def test_rename_command_persists_title_and_can_resume_it_after_clear(self) -> None:
        history: History = [{"role": "user", "content": "Previous request"},
                   {"role": "assistant", "content": "Previous answer"}]
        record = snapshot_session(
            new_session(self.project, "Original title"), history,
            [{"role": "user", "content": "Previous request"},
             {"role": "assistant", "content": "Previous answer"}], active_turn=None,
        )
        storage.save_session(self.project, record)
        self.owner.session.default_buffer.text = "Unsent draft"
        draft = self.owner.session.default_buffer.document

        async def unexpected_reply(text: str) -> None:
            self.fail(f"A session command started a model reply: {text}")

        result = await self.run_prompts([
            f"/resume {record['id']}", "/rename\t  New   session title  ", "/quit",
        ], unexpected_reply)

        self.assertEqual(result, "/quit")
        saved = present(storage.load_session(self.project, record["id"]))
        self.assertEqual(saved["name"], "New session title")
        self.assertEqual(saved["messages"], history)
        self.assertTrue(any(str(entry["content"]) == "Renamed: New session title"
                            for entry in self.owner.transcript))

        async def followup(text: str) -> None:
            self.assertEqual(text, "Follow up")
            self.assertEqual(self.owner.messages, history)
            self.assertEqual(present(self.owner.session_record)["id"], record["id"])
            self.assertEqual(present(self.owner.session_record)["name"], "New session title")
            self.owner.pending_reply = None

        with patch.object(self.owner, "choose_inline", side_effect=AssertionError("An exact renamed title must not open a picker")):
            result = await self.run_prompts(
                ["/clear", "/resume New session title", "Follow up", "/quit"], followup,
            )
        self.assertEqual(result, "/quit")
        self.assertEqual(self.owner.session.default_buffer.document, draft)
        self.assertEqual([item["id"] for item in storage.list_sessions(self.project)], [record["id"]])


    async def test_compact_command_starts_a_manual_turn_without_a_prompt_or_session(self) -> None:
        calls: list[tuple[str, bool]] = []

        async def reply(text: str, *, compact_only: bool = False) -> None:
            calls.append((text, compact_only))
            self.assertIsNone(self.owner.active_turn)
            self.owner.pending_reply = None

        result = await self.run_prompts(["/compact", "/quit"], reply)

        self.assertEqual(result, "/quit")
        self.assertEqual(calls, [("", True)])
        self.assertEqual(self.owner.messages, [])
        self.assertEqual(self.owner.transcript, [])
        self.assertIsNone(self.owner.session_record)
        self.assertFalse(self.owner.queue_paused)
        self.assertEqual(storage.list_sessions(self.project), [])


class SessionReplyCheckpointTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name) / "project"
        self.project.mkdir()
        self.enterContext(patch.object(storage, "SESSIONS_DIR", Path(temporary.name) / "sessions"))
        # Finalization must force a save even within the initial checkpoint window.
        self.clock = self.enterContext(patch.object(conversations, "monotonic", return_value=100.0))
        self.enterContext(patch_app(monotonic=self.clock))
        self.prompt = "Review the queue"
        self.prepare_conversation()

    def prepare_conversation(self) -> None:
        self.owner = app.VinApp()
        self.request_thresholds: list[int | None] = []
        self.request_modes: list[bool] = []
        self.request_contexts: list[History] = []
        self.owner.project_dir = self.project
        buffer = Buffer()
        buffer.text = "next draft"
        buffer.cursor_position = 4
        self.owner.session = PromptSession[str](input=DummyInput(), output=DummyOutput())
        self.owner.session.default_buffer = buffer
        self.owner.session.app = cast(Application[str], Mock(spec=Application))
        self.owner.messages = [{"role": "user", "content": "Earlier question"},
                               {"role": "assistant", "content": "Earlier answer"}]
        self.previous = deepcopy(self.owner.messages)
        self.draft = buffer.document
        self.owner.transcript = [{"role": "user", "content": self.prompt}]
        self.owner.session_record = new_session(self.project, self.prompt)
        self.owner.active_turn = {"prompt": self.prompt, "tools_used": False}
        self.assertTrue(self.owner.checkpoint_session(force=True))
        self.session_id = present(self.owner.session_record)["id"]

    async def run_turn(self, emitted: Sequence[ReplyEvent], *, compact_only: bool = False) -> Literal["error", "rate_limit"] | None:
        def worker(credentials: Credentials | None, model: str | None, request: History, events: ReplyEvents, cancel_event: Event, *, compact_threshold: int | None = None, compact_only: bool = False, **_options: object) -> None:
            self.request_thresholds.append(compact_threshold)
            self.request_modes.append(compact_only)
            self.request_contexts.append(deepcopy(request))
            if any(kind == "tool_started" for kind, _ in emitted):
                events.tools_used.set()
            for event in emitted:
                events.put(event)

        with patch.object(turns_module, "stream_chatgpt_response", side_effect=worker):
            task = asyncio.create_task(self.owner.stream_reply(self.prompt, compact_only=compact_only))
            self.owner.pending_reply = task
            return await asyncio.wait_for(task, timeout=2)

    def saved(self) -> SessionRecord:
        return present(storage.load_session(self.project, self.session_id))

    async def test_the_turns_history_is_saved_after_each_tool_result(self) -> None:
        progress: History = [*self.previous, {"role": "user", "content": self.prompt},
                             {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
                             {"type": "function_call_output", "call_id": "c1", "output": "1: hello"}]
        saved_turns: list[object] = []
        real_save = conversations.save_session

        def spy(project_dir: object, record: SessionRecord, *args: object, **kwargs: object) -> object:
            saved_turns.append(deepcopy(record["active_turn"]))
            return real_save(project_dir, record, *args, **kwargs)  # pyright: ignore[reportArgumentType]

        reply: History = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
        with patch.object(conversations, "save_session", spy):
            _ = await self.run_turn([("tool_started", {"name": "read", "detail": "a"}),
                                     ("tool_finished", {"name": "read", "output": "1: hello"}),
                                     ("progress", progress), ("text", "Done"), ("complete", progress + reply)])
        self.assertIn({"prompt": self.prompt, "tools_used": True, "history": progress}, saved_turns,
                      "A crash after the tool result would keep it.")
        self.assertIsNone(self.saved()["active_turn"], "A normal end leaves nothing behind.")

    async def test_manual_mode_sends_only_existing_context_with_explicit_threshold(self) -> None:
        for window in (None, 500000):
            with self.subTest(window=window):
                self.prepare_conversation()
                model: ModelMetadata = {"slug": "chosen", "display_name": "Chosen", "provider": "chatgpt"}
                if window is not None:
                    model["context_window"] = window
                self.owner.models = [model]
                self.owner.selected_model = "chosen"
                before = deepcopy(self.owner.transcript)
                context: History = [{"role": "user", "content": SUMMARY_PREFIX + "Goal and remaining work."}]

                self.assertIsNone(await self.run_turn([("complete", context)], compact_only=True))

                self.assertEqual(self.request_contexts, [self.previous])
                self.assertEqual(self.request_modes, [True])
                self.assertEqual(self.request_thresholds, [None if window is None else 400000])
                self.assertEqual(self.saved()["messages"], context)
                self.assertEqual(self.owner.transcript[:len(before)], before)
                self.assertFalse(any(row["role"] == "assistant" for row in self.owner.transcript))
                self.assertFalse(any(isinstance(row["content"], str) and row["content"].startswith("Automatic compaction")
                                     for row in self.owner.transcript))

    async def test_manual_noop_preserves_context_and_session_without_fabricated_reply(self) -> None:
        self.assertIsNone(await self.run_turn([("complete", None)], compact_only=True))

        self.assertEqual(self.owner.messages, self.previous)
        self.assertEqual(self.saved()["messages"], self.previous)
        self.assertEqual(self.saved()["id"], self.session_id)
        self.assertEqual(sum(row["role"] == "notice" and row["content"] == "Nothing to compact yet."
                             for row in self.owner.transcript), 1)
        self.assertFalse(any(row["role"] == "assistant" for row in self.owner.transcript))

    async def test_empty_manual_context_skips_credentials_worker_and_session_creation(self) -> None:
        self.owner.messages = []
        self.owner.transcript = []
        self.owner.session_record = None
        self.owner.saved_session_record = None
        self.owner.active_turn = None
        refresh = AsyncMock(side_effect=AssertionError("Empty compaction must not access credentials"))

        with patch.object(self.owner, "prepare_request_credentials", refresh):
            self.assertIsNone(await self.run_turn([("complete", None)], compact_only=True))

        refresh.assert_not_awaited()
        self.assertEqual(self.request_contexts, [])
        self.assertEqual(self.owner.messages, [])
        self.assertIsNone(self.owner.session_record)
        self.assertIsNone(self.owner.pending_reply)
        self.assertTrue(any(row["role"] == "notice" and row["content"] == "No conversation context to compact."
                            for row in self.owner.transcript))

    async def test_manual_failure_preserves_context_without_success_or_noop_notice(self) -> None:
        self.assertEqual(await self.run_turn([("error", "Compaction failed.")], compact_only=True), "error")

        self.assertEqual(self.owner.messages, self.previous)
        self.assertEqual(self.saved()["messages"], self.previous)
        self.assertEqual(self.saved()["id"], self.session_id)
        self.assertEqual(self.request_modes, [True])
        self.assertFalse(any(row["role"] == "notice" and row["content"] in ("Conversation compacted.", "Nothing to compact yet.")
                             for row in self.owner.transcript))
        self.assertFalse(any(row["role"] == "assistant" for row in self.owner.transcript))

    async def test_cancelled_manual_turn_ignores_late_checkpoint_and_preserves_queue(self) -> None:
        entered, stopped = Event(), Event()
        self.owner.queued_prompts.append("Next request")
        context: History = [{"type": "compaction", "id": "cmp_late", "encrypted_content": "fake-late-context"}]

        def worker(credentials: Credentials | None, model: str | None, request: History, events: ReplyEvents, cancel_event: Event, *, compact_threshold: int | None = None, compact_only: bool = False, **_options: object) -> None:
            self.request_contexts.append(deepcopy(request))
            self.request_modes.append(compact_only)
            try:
                entered.set()
                cancel_event.wait(2)
                events.put(("complete", context))
            finally:
                stopped.set()

        with patch.object(turns_module, "stream_chatgpt_response", side_effect=worker):
            task = asyncio.create_task(self.owner.stream_reply(self.prompt, compact_only=True))
            self.owner.pending_reply = task
            try:
                async with asyncio.timeout(2):
                    while not entered.is_set():
                        await asyncio.sleep(0.001)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                async with asyncio.timeout(2):
                    while not stopped.is_set():
                        await asyncio.sleep(0.001)

        self.assertEqual(self.owner.messages, self.previous)
        self.assertEqual(self.saved()["messages"], self.previous)
        self.assertEqual(self.request_contexts, [self.previous])
        self.assertEqual(self.request_modes, [True])
        self.assertEqual(list(self.owner.queued_prompts), ["Next request"])
        self.assertEqual(self.owner.session.default_buffer.document, self.draft)
        self.assertIsNone(self.owner.pending_reply)
        self.assertFalse(any(row["role"] == "notice" and row["content"] == "Conversation compacted."
                             for row in self.owner.transcript))

    async def test_request_threshold_uses_only_selected_models_known_context_window(self) -> None:
        cases: list[tuple[list[ModelMetadata], int | None]] = [
            ([
                {"slug": "other", "display_name": "Other", "provider": "chatgpt", "context_window": 1000000},
                {"slug": "chosen", "display_name": "Chosen", "provider": "chatgpt", "context_window": 500000},
            ], 400000),
            ([{"slug": "chosen", "display_name": "Chosen", "provider": "chatgpt"}], None),
            ([{"slug": "other", "display_name": "Other", "provider": "chatgpt", "context_window": 500000}], None),
            ([], None),
        ]
        for models, expected in cases:
            with self.subTest(models=models):
                self.prepare_conversation()
                self.owner.models = models
                self.owner.selected_model = "chosen"
                self.assertIsNone(await self.run_turn([("text", "Done"), ("complete", None)]))
                self.assertEqual(self.request_thresholds, [expected])

    async def test_unknown_limit_warns_once_without_blocking_or_polluting_chat(self) -> None:
        notice = "Automatic compaction is off because this model's context limit is unknown."
        for window in (None, 500000):
            with self.subTest(window=window):
                self.prepare_conversation()
                model: ModelMetadata = {"slug": "chosen", "display_name": "Chosen", "provider": "chatgpt"}
                if window is not None:
                    model["context_window"] = window
                self.owner.models = [model]
                self.owner.selected_model = "chosen"

                for _ in range(2):
                    self.assertIsNone(await self.run_turn([("text", "Done"), ("complete", None)]))

                expected_count = 1 if window is None else 0
                self.assertEqual(sum(entry["role"] == "notice" and entry["content"] == notice
                                     for entry in self.owner.transcript), expected_count)
                self.assertEqual(self.request_thresholds, [None, None] if window is None else [400000, 400000])
                self.assertEqual(self.owner.messages, self.previous + [
                    {"role": "user", "content": self.prompt},
                    {"role": "assistant", "content": "Done"},
                ] * 2)
                self.assertEqual(sum(entry["role"] == "notice" and entry["content"] == notice
                                     for entry in self.saved()["transcript"]), expected_count)

    async def test_latest_response_usage_is_retained_without_changing_conversation(self) -> None:
        self.assertIsNone(self.owner.last_usage)
        first: TokenUsage = {
            "input_tokens": 1200, "output_tokens": 100, "total_tokens": 1300,
        }
        latest: TokenUsage = {
            "input_tokens": 1500, "output_tokens": 50, "total_tokens": 1550,
        }
        expected = latest.copy()
        context: History = self.previous + [
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": "Final response"},
        ]

        self.assertIsNone(await self.run_turn([
            ("usage", first),
            ("tool_started", {"name": "read", "detail": "README.md"}),
            ("tool_finished", "read"),
            ("usage", latest),
            ("text", "Final response"),
            ("complete", context),
        ]))

        self.assertEqual(self.owner.last_usage, expected)
        latest["input_tokens"] = 9999
        self.assertEqual(self.owner.last_usage, expected)
        self.assertEqual(self.owner.messages, context)
        saved = self.saved()
        self.assertEqual(saved["messages"], context)
        self.assertEqual(
            [entry["role"] for entry in saved["transcript"]],
            ["user", "tool", "assistant", "notice"],
        )

    async def test_new_compaction_saves_notice_full_transcript_and_same_session(self) -> None:
        self.owner.transcript.insert(0, {
            "role": "tool", "name": "edit", "status": "finished",
            "content": "Edited example.py", "diff": "-old\n+new\n",
        })
        previous_transcript = deepcopy(self.owner.transcript)
        context: History = [
            {"role": "user", "content": SUMMARY_PREFIX + "Goal and remaining work."},
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": "Final response"},
        ]

        self.assertIsNone(await self.run_turn([("text", "Final response"), ("complete", context)]))

        self.assertEqual(self.owner.transcript[:len(previous_transcript)], previous_transcript)
        self.assertEqual(self.owner.messages, context)
        saved = self.saved()
        self.assertEqual(saved["id"], self.session_id)
        self.assertEqual(saved["messages"], context)
        notices = [entry for entry in saved["transcript"]
                   if entry["role"] == "notice" and entry["content"] == "Conversation compacted."]
        self.assertEqual(len(notices), 1)

        await self.owner.resume_conversation(self.session_id)
        self.assertEqual(self.owner.messages, context)
        self.assertEqual(present(self.owner.session_record)["id"], self.session_id)
        self.assertEqual(self.owner.transcript[0].get("diff"), "-old\n+new\n")
        self.assertEqual(sum(entry["role"] == "notice" and entry["content"] == "Conversation compacted."
                             for entry in self.owner.transcript), 1)

    async def test_first_reply_of_a_fresh_conversation_is_not_a_compaction(self) -> None:
        self.owner.messages = []
        context: History = [
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": "Final response"},
        ]

        self.assertIsNone(await self.run_turn([("text", "Final response"), ("complete", context)]))

        self.assertFalse(any(entry["role"] == "notice" and entry["content"] == "Conversation compacted."
                             for entry in self.owner.transcript))

    async def test_existing_compaction_does_not_repeat_completion_notice(self) -> None:
        self.owner.messages = [
            {"role": "user", "content": SUMMARY_PREFIX + "Earlier work."},
            {"role": "assistant", "content": "Previous answer"},
        ]
        context: History = deepcopy(self.owner.messages) + [
            {"role": "user", "content": self.prompt},
            {"role": "assistant", "content": "Final response"},
        ]

        self.assertIsNone(await self.run_turn([("text", "Final response"), ("complete", context)]))

        self.assertFalse(any(entry["role"] == "notice" and entry["content"] == "Conversation compacted."
                             for entry in self.owner.transcript))
        self.assertEqual(self.saved()["messages"], context)

    async def test_completed_reply_persists_full_context_footer_and_idle_marker(self) -> None:
        context: History = self.previous + [
            {"role": "user", "content": self.prompt},
            {"type": "reasoning", "encrypted_content": "fake-reasoning"},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Final response"},
            ]},
        ]
        self.assertIsNone(await self.run_turn([("text", "Final response"), ("complete", context)]))

        saved = self.saved()
        self.assertIsNone(saved["active_turn"])
        self.assertIsNone(self.owner.active_turn)
        self.assertEqual(saved["messages"], context)
        assistant = next(entry for entry in saved["transcript"] if entry["role"] == "assistant")
        self.assertEqual(assistant["content"], "Final response")
        assert "streaming" in assistant
        self.assertFalse(assistant["streaming"])
        self.assertIn("Worked for", string_value(record_value(saved["transcript"][-1]["content"])["text"]))
        self.assertEqual(self.owner.saved_session_record, saved)
        self.assertIsNone(self.owner.pending_reply)
        self.assertEqual(self.owner.session.default_buffer.document, self.draft)

    async def test_error_and_rate_limit_persist_failed_tool_diff_and_caution_context(self) -> None:
        for kind in ("error", "rate_limit"):
            with self.subTest(kind=kind):
                self.prepare_conversation()
                diff = "--- f\n+++ f\n@@ -1 +1 @@\n-old\n+new\n"
                result = await self.run_turn([
                    ("tool_started", {"name": "edit", "detail": "example.py"}),
                    ("tool_diff", diff), ("text", "Partial response"),
                    (kind, "Provider unavailable"),
                ])
                self.assertEqual(result, kind)
                saved = self.saved()
                self.assertIsNone(saved["active_turn"])
                tool = next(entry for entry in saved["transcript"] if entry["role"] == "tool")
                self.assertEqual(tool.get("status"), "failed")
                self.assertEqual(tool.get("diff"), diff)
                self.assertEqual(saved["messages"][:-2], self.previous)
                self.assertEqual(saved["messages"][-2], {"role": "user", "content": self.prompt})
                self.assertIn("Changes may already exist", string_value(saved["messages"][-1]["content"]))
                self.assertIn("Failed after", string_value(record_value(saved["transcript"][-1]["content"])["text"]))
                self.assertEqual(self.owner.session.default_buffer.document, self.draft)

    async def test_cancelled_reply_saves_interruption_and_ignores_late_worker_events(self) -> None:
        stopped = Event()

        def worker(credentials: Credentials | None, model: str | None, request: History, events: ReplyEvents, cancel_event: Event, **_options: object) -> None:
            try:
                events.tools_used.set()
                events.put(("tool_started", {"name": "read", "detail": "example.py"}))
                events.put(("text", "Partial response"))
                cancel_event.wait(2)
                events.put(("text", "late result"))
                events.put(("complete", None))
            finally:
                stopped.set()

        with patch.object(turns_module, "stream_chatgpt_response", side_effect=worker):
            task = asyncio.create_task(self.owner.stream_reply(self.prompt))
            self.owner.pending_reply = task
            try:
                async with asyncio.timeout(2):
                    while not any(entry.get("content") == "Partial response"
                                  for entry in self.owner.transcript):
                        await asyncio.sleep(0.001)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                async with asyncio.timeout(2):
                    while not stopped.is_set():
                        await asyncio.sleep(0.001)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        saved = self.saved()
        self.assertIsNone(saved["active_turn"])
        tool = next(entry for entry in saved["transcript"] if entry["role"] == "tool")
        self.assertEqual(tool.get("status"), "interrupted")
        assistant = [entry["content"] for entry in saved["transcript"] if entry["role"] == "assistant"]
        self.assertEqual(assistant, ["Partial response"])
        self.assertIn("Changes may already exist", string_value(saved["messages"][-1]["content"]))
        self.assertIn("Interrupted after", string_value(record_value(saved["transcript"][-1]["content"])["text"]))
        self.assertEqual(self.owner.session.default_buffer.document, self.draft)


    async def start_controlled_turn(self) -> tuple[asyncio.Task[Literal["error", "rate_limit"] | None], ReplyEvents]:
        queues: SimpleQueue[ReplyEvents] = SimpleQueue()
        release, stopped = Event(), Event()

        def worker(credentials: Credentials | None, model: str | None, request: History, events: ReplyEvents, cancel_event: Event, **_options: object) -> None:
            try:
                queues.put(events)
                release.wait(3)
            finally:
                stopped.set()

        self.enterContext(patch.object(turns_module, "stream_chatgpt_response", side_effect=worker))
        task = asyncio.create_task(self.owner.stream_reply(self.prompt))
        self.owner.pending_reply = task

        async def cleanup() -> None:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self.wait_until(stopped.is_set)

        self.addAsyncCleanup(cleanup)
        await self.wait_until(lambda: not queues.empty())
        return task, queues.get()

    async def wait_until(self, predicate: Callable[[], bool]) -> None:
        async with asyncio.timeout(2):
            while not predicate():
                await asyncio.sleep(0.001)

    async def test_tool_start_diff_and_finish_are_saved_while_reply_is_active(self) -> None:
        task, events = await self.start_controlled_turn()
        events.tools_used.set()
        events.put(("tool_started", {"name": "edit", "detail": "example.py"}))
        await self.wait_until(lambda: self.owner.tool_status == ("edit", "running"))

        saved = self.saved()
        self.assertEqual(saved["active_turn"], {"prompt": self.prompt, "tools_used": True})
        self.assertEqual(saved["transcript"][-1].get("status"), "running")
        self.assertEqual(saved["messages"], self.previous)
        self.assertFalse(task.done())

        diff = "--- f\n+++ f\n@@ -1 +1 @@\n-old\n+new\n"
        events.put(("tool_diff", diff))
        await self.wait_until(lambda: self.owner.transcript[-1].get("diff") == diff)
        self.assertEqual(self.saved()["transcript"][-1].get("diff"), diff)

        events.put(("tool_finished", {"name": "edit", "detail": "example.py"}))
        await self.wait_until(lambda: self.owner.tool_status == ("edit", "finished"))
        saved = self.saved()
        self.assertEqual(saved["transcript"][-1].get("status"), "finished")
        self.assertEqual(saved["transcript"][-1].get("diff"), diff)
        self.assertTrue(present(saved["active_turn"])["tools_used"])
        self.assertFalse(task.done())
        self.assertEqual(self.owner.session.default_buffer.document, self.draft)

        events.put(("complete", None))
        await asyncio.wait_for(task, timeout=2)
        self.assertIsNone(self.saved()["active_turn"])


    def observe_idle_poll(self, events: ReplyEvents) -> asyncio.Event:
        idle = asyncio.Event()
        get_nowait = events.get_nowait

        def observed_get() -> ReplyEvent:
            try:
                return get_nowait()
            except Empty:
                idle.set()
                raise

        events.get_nowait = observed_get
        return idle

    async def test_paused_stream_flushes_buffered_text_once_at_the_deadline(self) -> None:
        task, events = await self.start_controlled_turn()
        idle = self.observe_idle_poll(events)
        self.clock.return_value = 100.1
        with patch.object(conversations, "save_session", wraps=conversations.save_session) as writer:
            events.put(("text", "A buffered burst"))
            await self.wait_until(lambda: present(self.owner.reply_entry)["content"] == "A buffered burst")
            writer.assert_not_called()

            self.clock.return_value = 100.5
            idle.clear()
            await asyncio.wait_for(idle.wait(), timeout=2)
            saved = self.saved()
            self.assertEqual(saved["transcript"][-1]["content"], "A buffered burst")
            self.assertIsNotNone(saved["active_turn"])
            self.assertEqual(writer.call_count, 1)
            self.assertFalse(task.done())

            for now in (101.0, 101.5):
                self.clock.return_value = now
                idle.clear()
                await asyncio.wait_for(idle.wait(), timeout=2)
                self.assertEqual(writer.call_count, 1, "Clean idle polls must not rewrite saved text.")

            events.put(("complete", None))
            await asyncio.wait_for(task, timeout=2)
            self.assertEqual(writer.call_count, 2)
            self.assertIsNone(self.saved()["active_turn"])
