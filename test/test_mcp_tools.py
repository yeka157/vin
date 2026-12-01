"""MCP tools offered to the model and run by the agent loop (#22 step 3)."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest

from vin.agent import execute_tool, tool_detail
from vin.mcp import McpServer, exposed_name, mcp_tools, set_mcp_servers
from vin.tools import response_tools
from vin.tui.tool_rows import start_tool

FAKE_SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))


class ExposedNameTests(unittest.TestCase):
    def test_names_are_prefixed_cleaned_and_cut_to_64_characters(self) -> None:
        self.assertEqual(exposed_name("playwright", "browser_navigate"), "mcp__playwright__browser_navigate")
        self.assertEqual(exposed_name("db", "run query.v2"), "mcp__db__run_query_v2")
        first, second = exposed_name("server", "a" * 80 + "1"), exposed_name("server", "a" * 80 + "2")
        self.assertEqual((len(first), len(second)), (64, 64))
        self.assertNotEqual(first, second, "Two cut names stay apart.")


class McpToolTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.fake = McpServer("fake", sys.executable, [FAKE_SERVER], {}, folder / "fake.log")
        self.addCleanup(self.fake.stop)
        self.fake.start(timeout=10)
        self.failed = McpServer("broken", "no-such-mcp-server", [], {}, folder / "broken.log")
        self.failed.error = "command not found: no-such-mcp-server"
        self.starting = McpServer("starting", sys.executable, [FAKE_SERVER], {}, folder / "starting.log")
        set_mcp_servers({"fake": self.fake, "broken": self.failed, "starting": self.starting})
        self.addCleanup(set_mcp_servers, {})
        self.events: list[tuple[str, object]] = []

    def send(self, kind: str, value: object) -> None:
        self.events.append((kind, value))

    def test_ready_servers_tools_are_offered_to_the_main_agent_and_subagents(self) -> None:
        for task in (True, False):
            with self.subTest(task=task):
                schemas = {schema["name"]: schema for schema in response_tools(task=task)}
                mcp_names = sorted(name for name in schemas if name.startswith("mcp__"))
                self.assertEqual(mcp_names, ["mcp__fake__echo", "mcp__fake__fails", "mcp__fake__picture",
                                             "mcp__fake__slow"])
                self.assertEqual(schemas["mcp__fake__echo"], {
                    "type": "function", "name": "mcp__fake__echo", "description": "Echo text.",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
                    "strict": False,
                })
                self.assertIn("read", schemas, "Built-in tools are still offered.")

    def test_no_servers_means_no_mcp_tools(self) -> None:
        set_mcp_servers({})
        self.assertEqual(mcp_tools(), {})
        self.assertFalse(any(schema["name"].startswith("mcp__") for schema in response_tools()))

    def test_a_call_returns_the_servers_text(self) -> None:
        self.assertEqual(execute_tool("mcp__fake__echo", json.dumps({"text": "hi"}), threading.Event(), self.send),
                         "hi")
        self.assertEqual(self.events, [("tool_finished", {"name": "mcp__fake__echo", "output": "hi"})])

    def test_an_error_result_is_a_failed_row(self) -> None:
        output = execute_tool("mcp__fake__fails", "{}", threading.Event(), self.send)
        self.assertEqual(output, "Tool error: No such page.")
        self.assertEqual(self.events, [("tool_failed", {"name": "mcp__fake__fails", "output": output})])

    def test_unknown_tools_and_bad_arguments_are_errors_for_the_model(self) -> None:
        cases = (
            ("mcp__fake__nope", "{}", "Error (McpError): MCP tool mcp__fake__nope is not available."),
            ("mcp__broken__echo", "{}", "Error (McpError): MCP tool mcp__broken__echo is not available."),
            ("mcp__fake__echo", "[1, 2]", "Error (ValueError): Tool arguments must be a JSON object."),
        )
        for name, arguments, message in cases:
            with self.subTest(name=name, arguments=arguments):
                self.assertEqual(execute_tool(name, arguments, threading.Event()), message)

    def test_empty_arguments_mean_no_arguments(self) -> None:
        self.assertEqual(execute_tool("mcp__fake__picture", "", threading.Event()),
                         "Here it is:\n[image omitted]")

    def test_ctrl_c_during_a_call_cancels_it(self) -> None:
        cancel = threading.Event()
        threading.Timer(0.2, cancel.set).start()
        with self.assertRaisesRegex(RuntimeError, "^Tool execution cancelled.$"):
            _ = execute_tool("mcp__fake__slow", "{}", cancel, self.send)
        self.assertEqual(self.events, [])

    def test_a_crashed_server_is_an_error_and_the_turn_goes_on(self) -> None:
        self.fake.stop()
        output = execute_tool("mcp__fake__echo", json.dumps({"text": "hi"}), threading.Event(), self.send)
        self.assertEqual(output, "Error (McpError): MCP server fake is not running.")
        self.assertEqual(self.events[-1][0], "tool_failed")


class McpRowTests(unittest.TestCase):
    def test_rows_name_the_server_and_tool_and_show_the_arguments(self) -> None:
        detail = tool_detail("mcp__playwright__browser_navigate", json.dumps({"url": "https://example.com"}))
        self.assertEqual(detail, '{"url": "https://example.com"}')
        row = start_tool("mcp__playwright__browser_navigate", detail, 100.0)
        self.assertEqual(row.get("label"), 'playwright browser_navigate {"url": "https://example.com"}')
        self.assertEqual(start_tool("read", "a.py", 100.0).get("label"), "read a.py")

    def test_long_or_multiline_arguments_are_cut_to_one_line(self) -> None:
        detail = tool_detail("mcp__db__query", json.dumps({"sql": "SELECT *\nFROM t\t" + "x" * 300}))
        self.assertEqual(len(detail), 120)
        self.assertTrue(detail.endswith("…"))
        self.assertNotIn("\n", detail)


if __name__ == "__main__":
    _ = unittest.main()
