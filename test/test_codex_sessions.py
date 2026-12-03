"""Listing and converting Codex CLI's saved sessions (#16 step 3)."""

from collections.abc import Mapping, Sequence
from compression import zstd
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vin.agent import SUMMARY_PREFIX
from vin.sessions.codex import COMPACTED, codex_history, codex_sessions
from vin.types.history import ProviderItem


def meta(cwd: str, thread: str = "t1", **extra: object) -> dict[str, object]:
    return {"type": "session_meta", "payload": {"id": thread, "cwd": cwd, "source": "vscode", **extra}}


def item(payload: Mapping[str, object]) -> dict[str, object]:
    return {"type": "response_item", "payload": payload}


def user(text: str) -> dict[str, object]:
    return item({"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]})


def said(text: str) -> dict[str, object]:
    return item({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})


def reply(text: str) -> ProviderItem:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


class CodexSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.project = root / "repo"
        self.project.mkdir()
        self.cwd = str(self.project)
        self.home = root / ".codex"
        self.live = self.home / "sessions" / "2026" / "10" / "13"
        self.live.mkdir(parents=True)
        self.archive = self.home / "archived_sessions"
        self.archive.mkdir()

    def write(self, name: str, records: Sequence[Mapping[str, object]], mtime: float = 1_700_000_000,
              archived: bool = False, extra: str = "") -> Path:
        text = "\n".join(json.dumps(record) for record in records) + "\n" + extra
        if archived:
            path = self.archive / f"rollout-{name}.jsonl.zst"
            _ = path.write_bytes(zstd.compress(text.encode()))
        else:
            path = self.live / f"rollout-{name}.jsonl"
            _ = path.write_text(text, encoding="utf-8")
        os.utime(path, (mtime, mtime))
        return path

    def sessions(self) -> list[tuple[str, str]]:
        return [(session["id"], session["title"]) for session in codex_sessions(self.project, self.home)]

    def test_live_and_archived_sessions_are_listed_newest_first(self) -> None:
        live = self.write("a", [meta(self.cwd), user("live prompt")], mtime=1_700_000_000)
        old = self.write("b", [meta(self.cwd, "t2"), user("archived prompt")], mtime=1_800_000_000, archived=True)
        found = codex_sessions(self.project, self.home)
        self.assertEqual(found, [
            {"source": "codex", "id": "rollout-b", "path": str(old), "title": "archived prompt",
             "updated_at": "2027-01-15T08:00:00+00:00"},
            {"source": "codex", "id": "rollout-a", "path": str(live), "title": "live prompt",
             "updated_at": "2023-11-14T22:13:20+00:00"},
        ])

    def test_the_index_title_beats_the_first_real_prompt(self) -> None:
        _ = self.write("a", [meta(self.cwd, "named"), user("<environment_context>x</environment_context>"),
                             user("# AGENTS.md instructions for repo"),
                             item({"type": "message", "role": "developer", "content": [
                                 {"type": "input_text", "text": "dev"}]}),
                             user("  first\n real  prompt ")])
        _ = self.write("b", [meta(self.cwd, "unnamed"), user("other")])
        index = [{"id": "named", "thread_name": "Old"}, {"id": "named", "thread_name": "My thread"},
                 {"id": "unnamed", "thread_name": "  "}, "junk"]
        _ = (self.home / "session_index.jsonl").write_text(
            "\n".join(json.dumps(line) for line in index) + "\n{broken\n", encoding="utf-8")
        self.assertEqual(sorted(self.sessions()), [("rollout-a", "My thread"), ("rollout-b", "other")])
        (self.home / "session_index.jsonl").unlink()
        self.assertEqual(sorted(self.sessions())[0], ("rollout-a", "first real prompt"))

    def test_other_folders_subagents_and_unreadable_files_are_left_out(self) -> None:
        _ = self.write("mine", [meta(self.cwd), user("mine")])
        _ = self.write("other", [meta("/elsewhere"), user("theirs")])
        _ = self.write("child", [meta(self.cwd, source={"subagent": {"parent": "t1"}}), user("child")])
        _ = self.write("no-meta", [user("no meta")])
        _ = self.write("no-prompt", [meta(self.cwd), said("hi")])
        _ = (self.archive / "rollout-bad.jsonl.zst").write_bytes(b"not zstd")
        _ = (self.archive / "rollout-cut.jsonl.zst").write_bytes(
            zstd.compress(json.dumps(meta(self.cwd)).encode() * 50)[:20])
        _ = (self.live / "rollout-empty.jsonl").write_text("", encoding="utf-8")
        _ = (self.live / "notes.jsonl").write_text(json.dumps(meta(self.cwd)), encoding="utf-8")
        self.assertEqual(self.sessions(), [("rollout-mine", "mine")])

    def test_a_missing_codex_folder_gives_an_empty_list(self) -> None:
        self.assertEqual(codex_sessions(self.project, self.home / "missing"), [])

    def test_only_the_start_of_a_file_is_scanned_for_a_prompt(self) -> None:
        _ = self.write("a", [meta(self.cwd), *[said("x")] * 500, user("too late")])
        self.assertEqual(self.sessions(), [])

    def test_history_keeps_prompts_replies_and_notes_for_every_call(self) -> None:
        path = self.write("a", [
            meta(self.cwd), user("<environment_context/>"), user("fix it"),
            item({"type": "reasoning", "encrypted_content": "secret"}),
            {"type": "event_msg", "payload": {"type": "agent_message", "message": "dup"}},
            said("On it."),
            item({"type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": "await exec_command('ls')"}),
            item({"type": "custom_tool_call_output", "call_id": "c1",
                  "output": [{"type": "input_text", "text": "a.py"}, {"type": "input_image", "image_url": "data:x"}]}),
            item({"type": "function_call", "call_id": "c2", "name": "wait", "arguments": '{"ms": 5}'}),
            item({"type": "function_call_output", "call_id": "c2", "output": "y" * 2000}),
            item({"type": "function_call_output", "call_id": "ghost", "output": "orphan"}),
            item({"type": "function_call", "call_id": "c3", "name": "spawn_agent", "arguments": "{}"}),
            item({"type": "message", "role": "user", "content": [
                {"type": "input_image", "image_url": "data:AAAA"}, {"type": "input_text", "text": "see this"}]}),
            said("Done."),
        ])
        self.assertEqual(codex_history(path), [
            {"role": "user", "content": "fix it"},
            reply("On it."),
            reply("Codex ran exec: await exec_command('ls') → a.py\n[image omitted]"),
            reply('Codex ran wait: {"ms": 5} → ' + "y" * 500),
            {"role": "user", "content": "[image omitted]\nsee this"},
            reply("Done."),
            reply("Codex ran spawn_agent: {} → no result."),
        ])

    def test_compaction_starts_from_the_prompts_codex_kept(self) -> None:
        path = self.write("a", [
            meta(self.cwd), user("old prompt"), said("old reply"),
            item({"type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": "x"}),
            {"type": "compacted", "payload": {"message": "", "replacement_history": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "first ask"}]},
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "rules"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<ctx/>"}]},
                {"type": "compaction", "encrypted_content": "opaque"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "second ask"}]}]}},
            user("next"),
        ], archived=True)
        self.assertEqual(codex_history(path), [
            {"role": "user", "content": SUMMARY_PREFIX + COMPACTED + "first ask\n\nsecond ask"},
            {"role": "user", "content": "next"},
        ])

    def test_bad_lines_are_skipped(self) -> None:
        path = self.write("a", [meta(self.cwd), user("hi")], extra="{broken\n[]\n" + json.dumps(item({})))
        self.assertEqual(codex_history(path), [{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    _ = unittest.main()
