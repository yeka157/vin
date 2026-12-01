"""The stdio MCP client (#22 step 1), run against test/fake_mcp_server.py."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from typing import cast
import unittest

from vin.mcp import McpError, McpServer, load_mcp_config, save_project_answer, saved_project_answer

FAKE_SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))


class McpServerTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.record = self.folder / "received.jsonl"
        self.log = self.folder / "logs" / "mcp" / "fake.log"

    def server(self, mode: str = "normal", command: str = sys.executable) -> McpServer:
        server = McpServer("fake", command, [FAKE_SERVER],
                           {"FAKE_MCP_MODE": mode, "FAKE_MCP_RECORD": str(self.record)}, self.log)
        self.addCleanup(server.stop)
        return server

    def received(self) -> list[dict[str, object]]:
        if not self.record.exists():
            return []
        return [cast(dict[str, object], json.loads(line)) for line in self.record.read_text().splitlines()]

    def test_start_shakes_hands_and_lists_every_page_of_tools(self) -> None:
        server = self.server()
        server.start(timeout=10)
        self.assertEqual([tool["name"] for tool in server.tools], ["echo", "picture", "fails", "slow"])
        echo, picture, fails, _ = server.tools
        self.assertEqual(echo["description"], "Echo text.")
        self.assertEqual(echo["input_schema"]["properties"], {"text": {"type": "string"}})
        self.assertEqual(picture["input_schema"], {"type": "object", "properties": {}})
        self.assertEqual(fails["description"], "", "A description that isn't text is dropped.")

        methods = [message.get("method") for message in self.received()]
        self.assertEqual(methods, ["initialize", "notifications/initialized", "tools/list", "tools/list"])
        initialize = self.received()[0]
        self.assertEqual(initialize.get("params"), {"protocolVersion": "2025-06-18", "capabilities": {},
                                                    "clientInfo": {"name": "vin", "version": "0.1"}})
        self.assertIn("fake server started", self.log.read_text(), "Server stderr goes to the log file.")

    def test_call_results_text_images_errors(self) -> None:
        server = self.server()
        server.start(timeout=10)
        self.assertEqual(server.call_tool("echo", {"text": "hi"}), "hi")
        self.assertEqual(server.call_tool("picture", {}), "Here it is:\n[image omitted]")
        self.assertEqual(server.call_tool("fails", {}), "Tool error: No such page.")
        with self.assertRaisesRegex(McpError, "^Unknown tool: boom$"):
            _ = server.call_tool("boom", {})
        self.assertEqual(server.call_tool("echo", {"text": "still here"}), "still here")

    def test_a_missing_command_says_so(self) -> None:
        with self.assertRaisesRegex(McpError, "^command not found: no-such-mcp-server$"):
            self.server(command="no-such-mcp-server").start(timeout=10)

    def test_a_server_that_never_answers_times_out(self) -> None:
        started = time.monotonic()
        with self.assertRaisesRegex(McpError, "^MCP initialize timed out after 1 seconds.$"):
            self.server("hang").start(timeout=1)
        self.assertLess(time.monotonic() - started, 5)

    def test_a_server_that_exits_at_once_is_not_running(self) -> None:
        with self.assertRaisesRegex(McpError, "^MCP server fake is not running.$"):
            self.server("exit").start(timeout=10)

    def test_a_crash_mid_call_says_the_server_is_not_running(self) -> None:
        server = self.server()
        server.start(timeout=10)
        with self.assertRaisesRegex(McpError, "^MCP server fake is not running.$"):
            _ = server.call_tool("crash", {})
        with self.assertRaisesRegex(McpError, "^MCP server fake is not running.$"):
            _ = server.call_tool("echo", {"text": "again"})
        server.stop()
        assert server.process is not None and server.process.stdin is not None and server.process.stdout is not None
        self.assertTrue(server.process.stdin.closed and server.process.stdout.closed,
                        "Stopping a server that already exited still closes its pipes.")

    def test_a_slow_call_times_out_with_the_tool_name(self) -> None:
        server = self.server()
        server.start(timeout=10)
        with self.assertRaisesRegex(McpError, "^MCP tool slow timed out after 1 seconds.$"):
            _ = server.call_tool("slow", {}, timeout=1)

    def test_ctrl_c_cancels_the_request_on_the_server(self) -> None:
        server = self.server()
        server.start(timeout=10)
        cancel = threading.Event()
        threading.Timer(0.2, cancel.set).start()
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "^Tool execution cancelled.$"):
            _ = server.call_tool("slow", {}, cancel=cancel, timeout=30)
        self.assertLess(time.monotonic() - started, 5)

        call = next(message for message in self.received() if message.get("method") == "tools/call")
        notes: list[dict[str, object]] = []
        for _ in range(100):
            notes = [message for message in self.received() if message.get("method") == "notifications/cancelled"]
            if notes:
                break
            time.sleep(0.02)
        self.assertEqual([note.get("params") for note in notes],
                         [{"requestId": call["id"], "reason": "Cancelled by the user."}])

    def test_stop_ends_the_server_and_its_children(self) -> None:
        server = self.server()
        server.start(timeout=10)
        child = int(server.call_tool("spawn", {}))
        server.stop()
        assert server.process is not None
        self.assertIsNotNone(server.process.poll())
        assert server.process.stdout is not None
        self.assertTrue(server.process.stdout.closed)
        for _ in range(100):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            self.fail("The server's child process is still running.")
        server.stop()  # stopping twice is harmless

    def test_stop_before_start_does_nothing(self) -> None:
        self.server().stop()


class McpConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.path = self.folder / "mcp.json"

    def write(self, data: object) -> None:
        _ = self.path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")

    def test_no_file_means_no_servers_and_no_problems(self) -> None:
        self.assertEqual(load_mcp_config(self.path), ({}, []))

    def test_a_broken_file_is_one_problem(self) -> None:
        self.write("{not json")
        self.assertEqual(load_mcp_config(self.path), ({}, [f"{self.path}: not valid JSON."]))
        self.write({"servers": {}})
        self.assertEqual(load_mcp_config(self.path), ({}, [f'{self.path}: expected {{"mcpServers": {{...}}}}.']))

    def test_valid_entries_load_and_bad_ones_are_named(self) -> None:
        self.write({"mcpServers": {
            "playwright": {"command": "npx", "args": ["@playwright/mcp@latest"], "env": {"DEBUG": "1"}},
            "plain": {"command": "server"},
            "bad name": {"command": "x"},
            "no-command": {"args": []},
            "bad-args": {"command": "x", "args": "--flag"},
            "bad-env": {"command": "x", "env": {"PORT": 8080}},
            "not-a-dict": "npx",
        }})
        servers, problems = load_mcp_config(self.path)
        self.assertEqual(servers, {
            "playwright": {"command": "npx", "args": ["@playwright/mcp@latest"], "env": {"DEBUG": "1"}},
            "plain": {"command": "server", "args": [], "env": {}},
        })
        needs = 'needs a "command" string, an "args" list of strings and an "env" of strings.'
        self.assertEqual(problems, [
            f"{self.path}: server name 'bad name' may only use letters, digits, - and _.",
            *[f"{self.path}: server {name} {needs}" for name in ("no-command", "bad-args", "bad-env", "not-a-dict")],
        ])

    def test_the_project_answer_is_remembered_until_the_file_changes(self) -> None:
        answers = self.folder / "answers" / "mcp_projects.json"
        self.write({"mcpServers": {}})
        self.assertIsNone(saved_project_answer(self.path, answers))
        save_project_answer(self.path, True, answers)
        self.assertTrue(saved_project_answer(self.path, answers))
        self.assertEqual(answers.stat().st_mode & 0o777, 0o600)

        self.write({"mcpServers": {"new": {"command": "x"}}})
        self.assertIsNone(saved_project_answer(self.path, answers), "A changed file asks again.")
        save_project_answer(self.path, False, answers)
        self.assertIs(saved_project_answer(self.path, answers), False)

        _ = answers.write_text("{broken", encoding="utf-8")
        self.assertIsNone(saved_project_answer(self.path, answers))
        save_project_answer(self.path, True, answers)
        self.assertTrue(saved_project_answer(self.path, answers))


if __name__ == "__main__":
    _ = unittest.main()
