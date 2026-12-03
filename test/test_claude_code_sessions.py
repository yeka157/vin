"""Listing Claude Code's saved sessions for the launch folder (#16 step 1)."""

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast
import unittest
from unittest.mock import patch

from vin.sessions import claude_code
from vin.agent import SUMMARY_PREFIX
from vin.sessions.claude_code import claude_code_history, claude_code_sessions, project_slug
from vin.types.history import History, ProviderItem
from vin.types.sessions import ForeignSession


def prompt(text: str, cwd: str, **extra: object) -> dict[str, object]:
    return {"type": "user", "cwd": cwd, "message": {"role": "user", "content": text}, **extra}


class ClaudeCodeSessionListTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.project = root / "my.project"
        self.project.mkdir()
        self.projects = root / "projects"
        self.folder = self.projects / project_slug(self.project)
        self.folder.mkdir(parents=True)
        self.cwd = str(self.project)

    def write(self, name: str, records: Sequence[Mapping[str, object]], mtime: float = 1_700_000_000,
              extra: str = "") -> Path:
        path = self.folder / f"{name}.jsonl"
        lines = [json.dumps(record) for record in records]
        _ = path.write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
        os.utime(path, (mtime, mtime))
        return path

    def sessions(self) -> list[ForeignSession]:
        return claude_code_sessions(self.project, self.projects)

    def test_the_slug_matches_claude_codes_folder_names(self) -> None:
        self.assertEqual(project_slug(Path("/Users/kevin/Repository/vin")), "-Users-kevin-Repository-vin")
        self.assertEqual(project_slug(self.project / "a_b.c d"), project_slug(self.project) + "-a-b-c-d")

    def test_sessions_are_listed_newest_first_with_id_path_title_and_date(self) -> None:
        old = self.write("aaa", [prompt("fix the login bug", self.cwd)], mtime=1_700_000_000)
        new = self.write("bbb", [prompt("add dark mode", self.cwd)], mtime=1_800_000_000)
        self.assertEqual(self.sessions(), [
            {"source": "claude_code", "id": "bbb", "path": str(new), "title": "add dark mode",
             "updated_at": "2027-01-15T08:00:00+00:00"},
            {"source": "claude_code", "id": "aaa", "path": str(old), "title": "fix the login bug",
             "updated_at": "2023-11-14T22:13:20+00:00"},
        ])

    def test_a_custom_title_beats_an_ai_title_which_beats_the_first_prompt(self) -> None:
        _ = self.write("a", [prompt("first prompt", self.cwd)])
        _ = self.write("b", [prompt("first prompt", self.cwd), {"type": "ai-title", "aiTitle": "Old AI"},
                             {"type": "ai-title", "aiTitle": "New AI"}])
        _ = self.write("c", [prompt("first prompt", self.cwd), {"type": "custom-title", "customTitle": "Mine"},
                             {"type": "ai-title", "aiTitle": "Later AI"}])
        titles = {session["id"]: session["title"] for session in self.sessions()}
        self.assertEqual(titles, {"a": "first prompt", "b": "New AI", "c": "Mine"})

    def test_meta_wrapped_and_summary_prompts_are_skipped_for_the_title(self) -> None:
        _ = self.write("a", [
            {"type": "summary", "summary": "x"},
            prompt("<command-name>/clear</command-name>", self.cwd),
            prompt("Caveat: local commands", self.cwd, isMeta=True),
            prompt("Summary of earlier work", self.cwd, isCompactSummary=True),
            {"type": "user", "cwd": self.cwd, "message": {"content": [
                {"type": "tool_result", "content": "ok"},
                {"type": "text", "text": "   "},
                {"type": "text", "text": "  real\n question  here "}]}},
        ])
        self.assertEqual(self.sessions()[0]["title"], "real question here", "Whitespace is collapsed.")

    def test_long_titles_are_cut_to_eighty_characters(self) -> None:
        _ = self.write("a", [prompt("word " * 40, self.cwd)])
        self.assertEqual(len(self.sessions()[0]["title"]), 80)

    def test_the_title_is_found_in_the_tail_of_a_large_file(self) -> None:
        filler = [{"type": "assistant", "cwd": self.cwd, "message": {"content": "x" * 1000}}] * 600
        records = [prompt("start", self.cwd), *filler, {"type": "custom-title", "customTitle": "Late title"}]
        path = self.write("big", records)
        self.assertGreater(path.stat().st_size, claude_code.TAIL_BYTES)
        with patch.object(claude_code, "TAIL_BYTES", 4096):
            self.assertEqual(self.sessions()[0]["title"], "Late title")

    def test_a_cut_first_line_in_the_tail_is_ignored(self) -> None:
        text = json.dumps({"type": "custom-title", "customTitle": "Half"})
        _ = self.write("a", [prompt("start", self.cwd), {"type": "pad", "p": "y" * 200}],
                       extra=text + "\n")
        size = (self.folder / "a.jsonl").stat().st_size
        with patch.object(claude_code, "TAIL_BYTES", size - 5):
            self.assertEqual(self.sessions()[0]["title"], "Half")
        with patch.object(claude_code, "TAIL_BYTES", len(text) - 3):
            self.assertEqual(self.sessions()[0]["title"], "start", "The cut record is not trusted.")

    def test_the_folder_inside_the_file_decides_when_two_paths_share_a_slug(self) -> None:
        twin = str(self.project).replace("my.project", "my-project")
        self.assertEqual(project_slug(Path(twin)), project_slug(self.project))
        _ = self.write("mine", [prompt("ours", self.cwd)])
        _ = self.write("theirs", [prompt("other repo", twin)])
        self.assertEqual([session["id"] for session in self.sessions()], ["mine"])

    def test_a_relative_or_symlinked_launch_path_still_matches(self) -> None:
        _ = self.write("a", [prompt("hi", self.cwd)])
        link = self.project.parent / "link"
        link.symlink_to(self.project)
        self.assertEqual(len(claude_code_sessions(link, self.projects)), 1)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.project.parent)
        self.assertEqual(len(claude_code_sessions(Path(self.project.name), self.projects)), 1)

    def test_bad_lines_empty_files_and_files_without_a_prompt_or_folder_are_handled(self) -> None:
        _ = self.write("good", [prompt("kept", self.cwd)], extra="{not json\n[1, 2]\n")
        (self.folder / "bad.jsonl").write_text("{broken\n\x00\x01garbage\n", encoding="utf-8")
        (self.folder / "empty.jsonl").write_text("", encoding="utf-8")
        _ = self.write("no-cwd", [{"type": "user", "message": {"content": "no folder"}}])
        _ = self.write("no-prompt", [{"type": "assistant", "cwd": self.cwd, "message": {"content": "hi"}}])
        (self.folder / "binary.jsonl").write_bytes(b"\xff\xfe" + json.dumps(prompt("caf\xe9", self.cwd)).encode())
        (self.folder / "notes.txt").write_text(json.dumps(prompt("not a session", self.cwd)), encoding="utf-8")
        (self.folder / "subdir").mkdir()
        self.assertEqual([session["id"] for session in self.sessions()], ["good"])

    def test_an_unreadable_file_is_skipped(self) -> None:
        _ = self.write("good", [prompt("kept", self.cwd)])
        locked = self.write("locked", [prompt("hidden", self.cwd)])
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o600)
        if os.access(locked, os.R_OK):
            self.skipTest("running as root")
        self.assertEqual([session["id"] for session in self.sessions()], ["good"])

    def test_no_folder_for_this_project_gives_an_empty_list(self) -> None:
        self.assertEqual(claude_code_sessions(self.project / "elsewhere", self.projects), [])
        self.assertEqual(claude_code_sessions(self.project, self.projects / "missing"), [])

    def test_only_the_start_of_a_file_is_read_for_the_prompt(self) -> None:
        filler = [{"type": "assistant", "cwd": self.cwd, "message": {"content": "x"}}] * claude_code.HEAD_LINES
        _ = self.write("a", [*filler, prompt("too late", self.cwd)])
        self.assertEqual(self.sessions(), [], "No prompt in the first lines and no title record.")

    def test_listing_never_writes_to_the_folder(self) -> None:
        _ = self.write("a", [prompt("hi", self.cwd)])
        before = {path.name: path.stat().st_mtime_ns for path in self.folder.iterdir()}
        _ = self.sessions()
        self.assertEqual({path.name: path.stat().st_mtime_ns for path in self.folder.iterdir()}, before)


class ClaudeCodeHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name).resolve() / "repo"
        self.project.mkdir()
        self.path = Path(temporary.name) / "s.jsonl"
        self.records: list[dict[str, object]] = []

    def add(self, kind: str, content: object, parent: str | None = "auto", **extra: object) -> str:
        uuid = f"u{len(self.records)}"
        if parent == "auto":
            parent = cast(str, self.records[-1]["uuid"]) if self.records else None
        self.records.append({"type": kind, "uuid": uuid, "parentUuid": parent, "cwd": str(self.project),
                             "message": {"role": kind, "content": content}, **extra})
        return uuid

    def use(self, call_id: str, name: str, args: dict[str, object]) -> str:
        return self.add("assistant", [{"type": "tool_use", "id": call_id, "name": name, "input": args}])

    def result(self, call_id: str, content: object) -> str:
        return self.add("user", [{"type": "tool_result", "tool_use_id": call_id, "content": content}])

    def history(self, extra: str = "") -> History:
        lines = [json.dumps(record) for record in self.records]
        _ = self.path.write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
        return claude_code_history(self.path, self.project)

    def test_prompts_replies_and_mapped_tools_become_vin_history(self) -> None:
        file = str(self.project / "src" / "a.py")
        _ = self.add("user", "fix the bug")
        _ = self.add("assistant", [{"type": "thinking", "thinking": "secret", "signature": "sig"},
                                   {"type": "text", "text": "Looking."}])
        _ = self.use("t1", "Read", {"file_path": file, "offset": 3, "limit": 9})
        _ = self.result("t1", "1: x = 1")
        _ = self.use("t2", "Edit", {"file_path": file, "old_string": "1", "new_string": "2", "replace_all": True})
        _ = self.result("t2", [{"type": "text", "text": "edited"}])
        _ = self.use("t3", "Bash", {"command": "make test", "timeout": 60000, "description": "run"})
        _ = self.result("t3", "ok")
        _ = self.use("t4", "Write", {"file_path": "/elsewhere/b.txt", "content": "hi"})
        _ = self.result("t4", "written")
        _ = self.use("t5", "WebFetch", {"url": "https://x.test", "prompt": "summarize"})
        _ = self.result("t5", "page")
        _ = self.use("t6", "WebSearch", {"query": "q", "allowed_domains": ["a"]})
        _ = self.result("t6", "hits")
        _ = self.use("t7", "Agent", {"description": "look", "prompt": "find x", "subagent_type": "Explore"})
        _ = self.result("t7", "found")
        _ = self.use("t8", "mcp__srv__do", {"a": 1})
        _ = self.result("t8", "done")
        _ = self.add("assistant", [{"type": "text", "text": "Fixed."}])

        def call(call_id: str, name: str, args: dict[str, object], output: str) -> list[ProviderItem]:
            return [{"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(args)},
                    {"type": "function_call_output", "call_id": call_id, "output": output}]

        self.assertEqual(self.history(), [
            {"role": "user", "content": "fix the bug"},
            reply("Looking."),
            *call("t1", "read", {"path": "src/a.py", "offset": 3, "limit": 9}, "1: x = 1"),
            *call("t2", "edit", {"path": "src/a.py", "old_text": "1", "new_text": "2"}, "edited"),
            *call("t3", "bash", {"command": "make test"}, "ok"),
            *call("t4", "write", {"path": "/elsewhere/b.txt", "content": "hi"}, "written"),
            *call("t5", "web_fetch", {"url": "https://x.test"}, "page"),
            *call("t6", "web_search", {"query": "q"}, "hits"),
            *call("t7", "task", {"description": "look", "prompt": "find x"}, "found"),
            *call("t8", "mcp__srv__do", {"a": 1}, "done"),
            reply("Fixed."),
        ])

    def test_an_unmapped_tool_becomes_a_note_with_its_result(self) -> None:
        _ = self.add("user", "ask me")
        _ = self.use("t1", "AskUserQuestion", {"question": "which?"})
        _ = self.result("t1", "x" * 2000)
        _ = self.use("t2", "Skill", {"skill": "tdd"})
        history = self.history()
        self.assertEqual(history[1:], [
            reply('Ran AskUserQuestion({"question": "which?"}) in Claude Code: ' + "x" * 500),
            reply('Ran Skill({"skill": "tdd"}) in Claude Code: no result.'),
        ])
        self.assertNotIn("function_call", json.dumps(history), "Vin is never shown a tool it lacks.")

    def test_a_call_without_a_result_is_closed_and_a_result_without_a_call_is_dropped(self) -> None:
        _ = self.add("user", "go")
        _ = self.result("ghost", "orphan output")
        _ = self.use("t1", "Bash", {"command": "sleep 100"})
        history = self.history()
        self.assertEqual(history[-1], {"type": "function_call_output", "call_id": "t1",
                                       "output": "Not run: the turn was interrupted."})
        self.assertNotIn("orphan output", json.dumps(history))

    def test_images_become_a_placeholder_and_long_results_are_cut(self) -> None:
        _ = self.add("user", [{"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                              {"type": "text", "text": "what is this?"}])
        _ = self.use("t1", "Read", {"file_path": str(self.project / "big.txt")})
        _ = self.result("t1", [{"type": "text", "text": "y" * 100_000}, {"type": "image", "source": {"type": "url"}},
                               {"type": "tool_reference", "tool_name": "x"}])
        history = self.history()
        self.assertEqual(history[0], {"role": "user", "content": "[image omitted]\nwhat is this?"})
        output = cast(str, history[-1]["output"])
        self.assertIn("characters omitted", output)
        self.assertTrue(output.endswith("[image omitted]"))
        self.assertNotIn("AAAA", json.dumps(history))

    def test_compaction_starts_from_the_summary(self) -> None:
        _ = self.add("user", "old prompt")
        _ = self.add("assistant", [{"type": "text", "text": "old reply"}])
        boundary = len(self.records)
        self.records.append({"type": "system", "subtype": "compact_boundary", "uuid": "b", "parentUuid": None})
        _ = self.add("user", "We fixed login.", parent="b", isCompactSummary=True)
        _ = self.add("user", "now tests")
        self.assertEqual(self.records[boundary]["uuid"], "b")
        self.assertEqual(self.history(), [
            {"role": "user", "content": SUMMARY_PREFIX + "We fixed login."},
            {"role": "user", "content": "now tests"},
        ])

    def test_only_the_branch_ending_at_the_last_message_is_kept(self) -> None:
        root = self.add("user", "start")
        _ = self.add("assistant", [{"type": "text", "text": "abandoned"}])
        _ = self.add("assistant", [{"type": "text", "text": "kept"}], parent=root)
        _ = self.add("assistant", [{"type": "text", "text": "subagent"}], isSidechain=True)
        self.records.append({"type": "custom-title", "customTitle": "t"})
        self.assertEqual(self.history(), [{"role": "user", "content": "start"}, reply("kept")])

    def test_meta_wrapped_and_error_records_are_dropped(self) -> None:
        _ = self.add("user", "<command-name>/model</command-name>")
        _ = self.add("user", "Caveat: ignore", isMeta=True)
        _ = self.add("user", [{"type": "text", "text": "<system-reminder>x</system-reminder>"}])
        _ = self.add("user", "real")
        _ = self.add("assistant", [{"type": "text", "text": "API Error: 500"}], isApiErrorMessage=True)
        _ = self.add("assistant", [{"type": "text", "text": "  "}, "junk", {"type": "tool_use", "id": 5}])
        self.assertEqual(self.history(), [{"role": "user", "content": "real"}])

    def test_bad_lines_loops_and_empty_files_do_not_crash(self) -> None:
        _ = self.add("user", "hi")
        self.records[0]["parentUuid"] = "u1"
        _ = self.add("assistant", [{"type": "text", "text": "hello"}])
        self.assertEqual(self.history(extra="{broken\n[]\n"), [{"role": "user", "content": "hi"}, reply("hello")])
        self.records.clear()
        self.assertEqual(self.history(), [])


def reply(text: str) -> ProviderItem:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


if __name__ == "__main__":
    _ = unittest.main()
