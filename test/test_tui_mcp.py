"""Starting MCP servers when Vin opens and stopping them when it closes (#22 step 2)."""

import asyncio
from collections.abc import Coroutine
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from typing import cast
from unittest.mock import AsyncMock, Mock, patch

from rich.markdown import Markdown
from rich.text import Text

from vin import mcp
from vin.tui import mcp as tui_mcp
from vin.tui.constants import is_command
from vin.tui.menus import create_choice_menu
from vin.tui.app import VinApp

FAKE_SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))


def fake(mode: str = "normal") -> dict[str, object]:
    return {"command": sys.executable, "args": [FAKE_SERVER], "env": {"FAKE_MCP_MODE": mode}}


class StartMcpServersTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.config = self.folder / "config" / "mcp.json"
        self.answers = self.folder / "config" / "mcp_projects.json"
        self.project = self.folder / "project"
        self.project.mkdir()
        self.enterContext(patch.object(tui_mcp, "MCP_CONFIG_PATH", self.config))
        self.enterContext(patch.object(tui_mcp, "MCP_LOG_DIR", self.folder / "logs"))
        self.enterContext(patch.object(tui_mcp, "saved_project_answer", self.saved_answer))
        self.enterContext(patch.object(tui_mcp, "save_project_answer", self.save_answer))
        self.started: list[Coroutine[object, object, object]] = []
        self.owner = self.new_owner()

    def saved_answer(self, path: Path) -> bool | None:
        return mcp.saved_project_answer(path, self.answers)

    def save_answer(self, path: Path, start: bool) -> None:
        mcp.save_project_answer(path, start, self.answers)

    def new_owner(self) -> VinApp:
        owner = VinApp()
        owner.project_dir = self.project
        owner.app = Mock()
        owner.app.create_background_task = self.started.append
        owner.choose_inline = AsyncMock(return_value="yes")
        self.addCleanup(owner.stop_mcp_servers)
        return owner

    def write(self, path: Path, servers: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")

    async def launch(self, owner: VinApp) -> None:
        await owner.start_mcp_servers()
        _ = await asyncio.gather(*self.started)
        self.started.clear()

    def notices(self, owner: VinApp) -> list[str]:
        return [str(entry["content"]) for entry in owner.transcript if entry["role"] == "notice"]

    async def test_no_config_starts_nothing_and_says_nothing(self) -> None:
        await self.launch(self.owner)
        self.assertEqual((self.owner.mcp_servers, self.owner.transcript), ({}, []))

    async def test_global_servers_start_in_the_background_with_their_tools(self) -> None:
        self.write(self.config, {"fake": fake()})
        await self.owner.start_mcp_servers()
        self.assertEqual(len(self.started), 1, "Starting happens on a background task.")
        _ = await asyncio.gather(*self.started)
        server = self.owner.mcp_servers["fake"]
        self.assertEqual([tool["name"] for tool in server.tools], ["echo", "picture", "fails", "slow"])
        self.assertIsNone(server.error)
        self.assertTrue((self.folder / "logs" / "fake.log").exists())

    async def test_a_server_that_fails_keeps_its_reason_and_the_rest_start(self) -> None:
        self.write(self.config, {"missing": {"command": "no-such-mcp-server"}, "fake": fake()})
        await self.launch(self.owner)
        self.assertEqual(self.owner.mcp_servers["missing"].error, "command not found: no-such-mcp-server")
        self.assertTrue(self.owner.mcp_servers["fake"].tools)

    async def test_config_problems_are_red_notices(self) -> None:
        self.write(self.config, {"bad name": {"command": "x"}})
        await self.launch(self.owner)
        self.assertEqual(self.notices(self.owner),
                         [f"{self.config}: server name 'bad name' may only use letters, digits, - and _."])
        self.assertEqual(self.owner.mcp_servers, {})

    async def test_project_servers_ask_first_win_on_a_name_clash_and_the_answer_is_kept(self) -> None:
        self.write(self.config, {"fake": fake("hang"), "global-only": fake()})
        project = self.project / ".mcp.json"
        self.write(project, {"fake": fake()})
        await self.launch(self.owner)

        asked = self.owner.choose_inline
        assert isinstance(asked, AsyncMock)
        asked.assert_awaited_once_with(f"{project} wants to start MCP servers:\n  fake: {sys.executable} {FAKE_SERVER}",
                                       [("yes", "Start them"), ("no", "Don't start them")])
        self.assertEqual(sorted(self.owner.mcp_servers), ["fake", "global-only"])
        self.assertTrue(self.owner.mcp_servers["fake"].tools, "The project's entry replaced the hanging global one.")

        again = self.new_owner()
        await self.launch(again)
        again_asked = again.choose_inline
        assert isinstance(again_asked, AsyncMock)
        again_asked.assert_not_awaited()
        self.assertIn("fake", again.mcp_servers)

    async def test_no_keeps_project_servers_off_and_is_remembered(self) -> None:
        self.write(self.project / ".mcp.json", {"fake": fake()})
        self.owner.choose_inline = AsyncMock(return_value="no")
        await self.launch(self.owner)
        self.assertEqual(self.owner.mcp_servers, {})

        again = self.new_owner()
        await self.launch(again)
        again_asked = again.choose_inline
        assert isinstance(again_asked, AsyncMock)
        again_asked.assert_not_awaited()
        self.assertEqual(again.mcp_servers, {})

    async def test_esc_starts_nothing_and_asks_again_next_time(self) -> None:
        self.write(self.project / ".mcp.json", {"fake": fake()})
        self.owner.choose_inline = AsyncMock(side_effect=asyncio.CancelledError)
        await self.launch(self.owner)
        self.assertEqual(self.owner.mcp_servers, {})
        self.assertFalse(self.answers.exists())

    async def test_an_answer_that_cannot_be_saved_says_so_and_still_starts(self) -> None:
        self.write(self.project / ".mcp.json", {"fake": fake()})

        def fail(path: Path, start: bool) -> None:
            raise RuntimeError("Could not save sign-in data")

        with patch.object(tui_mcp, "save_project_answer", fail):
            await self.launch(self.owner)
        self.assertEqual(self.notices(self.owner),
                         [f"Could not save your answer for {self.project / '.mcp.json'}; Vin will ask again next time."])
        self.assertIn("fake", self.owner.mcp_servers)

    async def test_stopping_ends_every_server(self) -> None:
        self.write(self.config, {"one": fake(), "two": fake()})
        await self.launch(self.owner)
        self.owner.stop_mcp_servers()
        for server in self.owner.mcp_servers.values():
            assert server.process is not None
            self.assertIsNotNone(server.process.poll())


class McpStatusTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.owner = VinApp()

    def server(self, name: str) -> mcp.McpServer:
        server = mcp.McpServer(name, sys.executable, [FAKE_SERVER], {}, self.folder / f"{name}.log")
        self.addCleanup(server.stop)
        return server

    def test_no_servers_says_where_to_add_them(self) -> None:
        with patch.object(tui_mcp, "MCP_CONFIG_PATH", Path("/home/me/.config/vin/mcp.json")):
            status = self.owner.handle_command("/mcp")
        self.assertEqual(str(status),
                         "No MCP servers. Add them in /home/me/.config/vin/mcp.json or a project .mcp.json.")

    def test_each_server_shows_its_state(self) -> None:
        connected, exited = self.server("playwright"), self.server("crashy")
        connected.start(timeout=10)
        exited.start(timeout=10)
        exited.stop()
        failed, starting = self.server("github"), self.server("slow")
        failed.error = "command not found: github-mcp"
        self.owner.mcp_servers = {"playwright": connected, "github": failed, "slow": starting, "crashy": exited}

        status = self.owner.handle_command("/mcp")
        assert status is not None
        self.assertEqual(str(status).split("\n"), [
            "playwright  connected  4 tools",
            "github      failed     command not found: github-mcp",
            "slow        starting",
            "crashy      failed     the server exited",
        ])
        assert isinstance(status, Text)
        styles = {str(status)[span.start:span.end].split()[0]: str(span.style) for span in status.spans}
        self.assertEqual((styles["github"], styles["slow"], styles["crashy"]), ("red", "dim", "red"))

    def test_one_tool_is_singular(self) -> None:
        server = self.server("one")
        server.ready = True
        server.tools = [{"name": "echo", "description": "", "input_schema": {}}]
        self.owner.mcp_servers = {"one": server}
        self.assertEqual(str(self.owner.handle_command("/mcp")), "one  connected  1 tool")

    def test_mcp_is_a_command_in_help_and_completion(self) -> None:
        self.assertTrue(is_command("/mcp"))
        self.assertIn("`/mcp` - Show MCP servers and their tools", str(cast(Markdown, self.owner.handle_command("/help")).markup))


class ApprovalPromptTests(unittest.TestCase):
    def test_every_line_of_a_question_is_shown_with_its_options(self) -> None:
        from prompt_toolkit.layout import HSplit, Window
        from prompt_toolkit.layout.controls import FormattedTextControl

        message = "/p/.mcp.json wants to start MCP servers:\n  echo: python fake.py\n  web: npx server"
        _, container = create_choice_menu(message, [("yes", "Start them"), ("no", "Don't start them")])
        assert isinstance(container, HSplit)
        title = container.children[0]
        assert isinstance(title, Window) and isinstance(title.content, FormattedTextControl)
        content = title.content.create_content(80, 10)
        lines = ["".join(part[1] for part in content.get_line(row)) for row in range(content.line_count)]
        self.assertEqual(lines, [" /p/.mcp.json wants to start MCP servers:", "   echo: python fake.py", "   web: npx server"])
        self.assertEqual(title.preferred_height(80, 10).preferred, 3, "The whole question shows, not just its first line.")


class BuiltinBrowserTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.config = self.folder / "config" / "mcp.json"
        self.project = self.folder / "project"
        self.project.mkdir()
        self.enterContext(patch.object(tui_mcp, "MCP_CONFIG_PATH", self.config))
        self.enterContext(patch.object(tui_mcp, "MCP_LOG_DIR", self.folder / "logs"))
        # The real entry runs npx; the fake server stands in, and both modules must agree on it.
        browser: mcp.McpServerConfig = {"command": sys.executable, "args": [FAKE_SERVER, "--browser"], "env": {}}
        self.enterContext(patch.object(mcp, "browser_server_config", lambda: browser))
        self.enterContext(patch.object(tui_mcp, "browser_server_config", lambda: browser))
        self.started: list[Coroutine[object, object, object]] = []
        self.owner = VinApp()
        self.owner.project_dir = self.project
        self.owner.app = Mock()
        self.owner.app.create_background_task = self.started.append
        self.addCleanup(self.owner.stop_mcp_servers)
        self.addCleanup(mcp.set_mcp_servers, {})

    async def settle(self) -> None:
        _ = await asyncio.gather(*self.started)
        self.started.clear()

    def write(self, servers: dict[str, object]) -> None:
        self.config.parent.mkdir(parents=True, exist_ok=True)
        _ = self.config.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")

    async def test_browser_on_starts_the_builtin_server_at_launch(self) -> None:
        self.owner.settings = {**self.owner.settings, "browser": True}
        await self.owner.start_mcp_servers()
        await self.settle()
        browser = self.owner.mcp_servers["browser"]
        self.assertTrue(mcp.is_builtin_browser(browser))
        self.assertIn("mcp__browser__echo", mcp.mcp_tools())

    async def test_browser_off_starts_nothing(self) -> None:
        await self.owner.start_mcp_servers()
        await self.settle()
        self.assertEqual(self.owner.mcp_servers, {})

    async def test_your_own_browser_entry_wins_and_is_never_stopped_by_the_switch(self) -> None:
        self.write({"browser": {"command": sys.executable, "args": [FAKE_SERVER]}})
        self.owner.settings = {**self.owner.settings, "browser": True}
        await self.owner.start_mcp_servers()
        await self.settle()
        mine = self.owner.mcp_servers["browser"]
        self.assertFalse(mcp.is_builtin_browser(mine))
        self.owner.stop_browser()
        self.assertIs(self.owner.mcp_servers["browser"], mine)
        self.assertIsNone(mine.process.poll() if mine.process else 0)

    async def test_switching_on_and_off_starts_and_stops_it_right_away(self) -> None:
        await self.owner.start_mcp_servers()
        self.owner.start_browser()
        self.owner.start_browser()
        self.assertEqual(len(self.started), 1, "Turning it on twice starts one server.")
        await self.settle()
        browser = self.owner.mcp_servers["browser"]
        self.assertIn("mcp__browser__echo", mcp.mcp_tools())

        self.owner.stop_browser()
        self.assertNotIn("browser", self.owner.mcp_servers)
        self.assertEqual(mcp.mcp_tools(), {})
        assert browser.process is not None
        self.assertIsNotNone(browser.process.poll())
        self.owner.stop_browser()  # already off: nothing happens

    async def test_the_tool_list_reads_a_copy_so_toggling_mid_turn_is_safe(self) -> None:
        await self.owner.start_mcp_servers()
        self.owner.start_browser()
        await self.settle()
        self.assertIsNot(mcp._servers, self.owner.mcp_servers)  # pyright: ignore[reportPrivateUsage]


class BrowserConfigTests(unittest.TestCase):
    def test_the_builtin_entry_pins_playwright_and_keeps_its_files_in_vins_folder(self) -> None:
        config = mcp.browser_server_config()
        self.assertEqual(config["command"], "npx")
        self.assertEqual(config["args"], ["-y", "@playwright/mcp@0.0.86", "--browser", "chromium",
                                          "--user-data-dir", str(mcp.BROWSER_PROFILE),
                                          "--output-dir", str(mcp.BROWSER_OUTPUT)])
        self.assertEqual(config["env"], {"PLAYWRIGHT_BROWSERS_PATH": str(mcp.BROWSER_DIR)})
        browser_home = Path.home() / ".vin" / "browser"
        self.assertEqual({mcp.BROWSER_DIR.parent, mcp.BROWSER_PROFILE.parent, mcp.BROWSER_OUTPUT.parent}, {browser_home},
                         "Nothing goes into the project: page snapshots too live in Vin's folder.")


if __name__ == "__main__":
    _ = unittest.main()
