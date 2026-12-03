"""/resume lists Claude Code and Codex sessions and imports one on pick (#16 step 4)."""

from collections.abc import Sequence
from compression import zstd
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
import unittest
from unittest.mock import AsyncMock, patch

from vin.agent import SUMMARY_PREFIX
from vin.sessions import foreign, storage
from vin.sessions.claude_code import claude_code_sessions, project_slug
from vin.sessions.codex import codex_sessions
from vin.sessions.records import new_session, validate_session
from vin.tui import conversations
from vin.tui.app import VinApp
from vin.types.sessions import ForeignSession


class SessionImportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.project = root / "project"
        self.project.mkdir()
        self.claude = root / "claude-projects"
        self.claude_folder = self.claude / project_slug(self.project)
        self.claude_folder.mkdir(parents=True)
        self.codex = root / ".codex"
        (self.codex / "archived_sessions").mkdir(parents=True)
        self.enterContext(patch.object(storage, "SESSIONS_DIR", root / "sessions"))
        self.enterContext(patch.object(foreign, "claude_code_sessions",
                                       partial(claude_code_sessions, projects=self.claude)))
        self.enterContext(patch.object(foreign, "codex_sessions", partial(codex_sessions, home=self.codex)))
        self.owner = VinApp()
        self.owner.project_dir = self.project
        self.owner.messages = [{"role": "user", "content": "current"}]
        self.shown: list[tuple[str, str]] = []
        self.pick = ""

        async def choose(_message: str, options: Sequence[tuple[str, str]], default: str | None = None) -> str:
            self.shown = list(options)
            return self.pick

        self.enterContext(patch.object(self.owner, "choose_inline", AsyncMock(side_effect=choose)))

    def claude_session(self, name: str = "cc1", records: Sequence[dict[str, object]] | None = None) -> Path:
        cwd = str(self.project)
        records = records if records is not None else [
            {"type": "user", "uuid": "a", "parentUuid": None, "cwd": cwd,
             "message": {"role": "user", "content": "fix the login bug"}},
            {"type": "assistant", "uuid": "b", "parentUuid": "a", "cwd": cwd,
             "message": {"role": "assistant", "content": [
                 {"type": "tool_use", "id": "t1", "name": "Skill", "input": {"skill": "x"}},
                 {"type": "text", "text": "Fixed it."}]}},
            {"type": "custom-title", "customTitle": "Login bug"},
        ]
        path = self.claude_folder / f"{name}.jsonl"
        _ = path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
        return path

    def codex_session(self, name: str = "cx1", data: bytes | None = None) -> Path:
        lines = [{"type": "session_meta", "payload": {"id": "t", "cwd": str(self.project), "source": "cli"}},
                 {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                       "content": [{"type": "input_text", "text": "add tests"}]}}]
        path = self.codex / "archived_sessions" / f"rollout-{name}.jsonl.zst"
        text = "\n".join(json.dumps(line) for line in lines) + "\n"
        _ = path.write_bytes(data if data is not None else zstd.compress(text.encode()))
        return path

    def saved(self) -> list[str]:
        return sorted(record["name"] for record in storage.list_sessions(self.project))

    async def test_the_picker_shows_vin_sessions_then_tagged_foreign_ones(self) -> None:
        mine = new_session(self.project, "My Vin chat")
        _ = storage.save_session(self.project, mine)
        _ = self.claude_session()
        _ = self.codex_session()
        self.pick = mine["id"]
        self.assertEqual(await self.owner.resume_conversation(), "Resumed: My Vin chat")
        self.assertEqual([value for value, _ in self.shown][0], mine["id"])
        labels = sorted(label for _, label in self.shown[1:])
        self.assertEqual(len(labels), 2)
        self.assertTrue(labels[0].startswith("Login bug · ") and labels[0].endswith(" · Claude Code"))
        self.assertTrue(labels[1].startswith("add tests · ") and labels[1].endswith(" · Codex"))

    async def test_picking_a_claude_code_session_imports_and_resumes_it(self) -> None:
        source = self.claude_session()
        before = source.read_bytes()
        self.pick = "claude_code:cc1"
        self.assertEqual(await self.owner.resume_conversation(), "Imported from Claude Code: Login bug")
        self.assertEqual(self.owner.messages, [
            {"role": "user", "content": "fix the login bug"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Fixed it."}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": 'Ran Skill({"skill": "x"}) in Claude Code: no result.'}]},
        ])
        self.assertEqual([(entry["role"], entry["content"]) for entry in self.owner.transcript], [
            ("user", "fix the login bug"), ("assistant", "Fixed it."),
            ("assistant", 'Ran Skill({"skill": "x"}) in Claude Code: no result.')])
        record = self.owner.session_record
        assert record is not None
        self.assertEqual(record.get("imported_from"), "claude_code:cc1")
        self.assertEqual(storage.load_session(self.project, record["id"]), record)
        self.assertEqual(source.read_bytes(), before, "The original is never touched.")

    async def test_an_imported_session_is_resumed_again_not_imported_twice(self) -> None:
        _ = self.claude_session()
        self.pick = "claude_code:cc1"
        _ = await self.owner.resume_conversation()
        first = self.owner.session_record
        assert first is not None
        self.pick = first["id"]
        self.assertEqual(await self.owner.resume_conversation(), "Resumed: Login bug")
        self.assertEqual([value for value, _ in self.shown], [first["id"]], "The original is no longer offered.")
        self.assertEqual(self.saved(), ["Login bug"])

    async def test_a_compressed_codex_session_imports(self) -> None:
        _ = self.codex_session()
        self.pick = "codex:rollout-cx1"
        self.assertEqual(await self.owner.resume_conversation(), "Imported from Codex: add tests")
        self.assertEqual(self.owner.messages, [{"role": "user", "content": "add tests"}])

    async def test_only_foreign_sessions_still_open_the_picker_and_none_at_all_says_so(self) -> None:
        self.pick = "claude_code:cc1"
        self.assertEqual(await self.owner.resume_conversation(), "No saved conversations for this project.")
        _ = self.claude_session()
        self.assertEqual(await self.owner.resume_conversation(), "Imported from Claude Code: Login bug")

    async def test_a_session_that_cannot_be_read_leaves_the_current_conversation(self) -> None:
        path = self.codex_session()
        self.pick = "codex:rollout-cx1"
        original = foreign.codex_sessions

        def list_then_corrupt(project_dir: Path) -> list[ForeignSession]:
            found = original(project_dir)
            _ = path.write_bytes(zstd.compress(b"x" * 100)[:12] + b"junk")
            return found

        with patch.object(foreign, "codex_sessions", list_then_corrupt):
            with self.assertRaisesRegex(RuntimeError, "^Could not read that session: "):
                _ = await self.owner.resume_conversation()
        self.assertEqual(self.owner.messages, [{"role": "user", "content": "current"}])
        self.assertEqual(self.saved(), [])

    async def test_a_session_deleted_after_listing_raises_a_file_error(self) -> None:
        path = self.claude_session()
        self.pick = "claude_code:cc1"
        original = foreign.claude_code_sessions

        def list_then_delete(project_dir: Path) -> list[ForeignSession]:
            found = original(project_dir)
            path.unlink()
            return found

        with patch.object(foreign, "claude_code_sessions", list_then_delete):
            with self.assertRaises(FileNotFoundError):
                _ = await self.owner.resume_conversation()
        self.assertEqual(self.saved(), [])

    async def test_a_session_with_nothing_to_import_is_refused(self) -> None:
        _ = self.claude_session(records=[
            {"type": "user", "uuid": "a", "parentUuid": None, "cwd": str(self.project), "isMeta": True,
             "message": {"role": "user", "content": "meta only"}},
            {"type": "custom-title", "customTitle": "Empty"}])
        self.pick = "claude_code:cc1"
        with self.assertRaisesRegex(RuntimeError, "^That session has nothing to import.$"):
            _ = await self.owner.resume_conversation()
        self.assertEqual(self.saved(), [])

    async def test_resume_by_name_never_scans_or_imports(self) -> None:
        _ = storage.save_session(self.project, new_session(self.project, "Named"))
        with patch.object(conversations, "foreign_sessions", side_effect=AssertionError("no scan")):
            self.assertEqual(await self.owner.resume_conversation("Named"), "Resumed: Named")
            with self.assertRaisesRegex(RuntimeError, "No saved conversation matches: Login bug"):
                _ = await self.owner.resume_conversation("Login bug")


class ImportHelpersTests(unittest.TestCase):
    def test_the_summary_is_kept_for_the_model_but_not_shown(self) -> None:
        rows = foreign._transcript([  # pyright: ignore[reportPrivateUsage]
            {"role": "user", "content": SUMMARY_PREFIX + "earlier"},
            {"role": "user", "content": "next"},
            {"type": "function_call", "call_id": "c", "name": "bash", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "out"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]},
        ])
        self.assertEqual(rows, [{"role": "user", "content": "next"}])

    def test_foreign_sessions_are_merged_newest_first(self) -> None:
        def session(source: str, updated: str) -> ForeignSession:
            return cast(ForeignSession, {"source": source, "id": updated, "path": "", "title": "t",
                                                 "updated_at": updated})

        with patch.object(foreign, "claude_code_sessions", return_value=[session("claude_code", "2026-01-02")]), \
                patch.object(foreign, "codex_sessions", return_value=[session("codex", "2026-01-03"),
                                                                       session("codex", "2026-01-01")]):
            self.assertEqual([item["updated_at"] for item in foreign.foreign_sessions(Path("."))],
                             ["2026-01-03", "2026-01-02", "2026-01-01"])

    def test_a_non_text_import_source_is_rejected(self) -> None:
        with TemporaryDirectory() as folder:
            record = new_session(folder, "x")
            validate_session(record, folder)
            record["imported_from"] = cast(str, 5)
            with self.assertRaisesRegex(ValueError, "^Invalid import source.$"):
                validate_session(record, folder)


if __name__ == "__main__":
    _ = unittest.main()
