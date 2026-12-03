"""Listing Claude Code's saved sessions for the launch folder (#16 step 1)."""

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vin.sessions import claude_code
from vin.sessions.claude_code import claude_code_sessions, project_slug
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
        self.assertEqual(project_slug(self.project), str(self.project).replace("/", "-").replace(".", "-"))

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


if __name__ == "__main__":
    _ = unittest.main()
