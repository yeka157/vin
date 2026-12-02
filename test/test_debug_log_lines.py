"""Debug log lines for tools, MCP and token refresh, and the planted-secret check (eng/03 step 3)."""

from datetime import datetime, timedelta, timezone
import json
import logging
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from vin.agent import execute_tool
from vin.auth import chatgpt
from vin.debug_log import setup_debug_log
from vin.mcp import McpServer, set_mcp_servers
from vin.tui import mcp as tui_mcp
from vin.types.auth import Credentials

FAKE_SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))
SECRET = "SECRET123"


class DebugLogLineTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.path = self.folder / "logs" / "debug.log"
        setup_debug_log({"VIN_DEBUG": "1"}, self.path)
        self.addCleanup(setup_debug_log, {})
        self.addCleanup(set_mcp_servers, {})

    def lines(self) -> list[str]:
        for handler in logging.getLogger("vin").handlers:
            handler.flush()
        return [line.split(" ", 2)[2] for line in self.path.read_text(encoding="utf-8").splitlines()]

    def server(self, name: str = "fake", command: str = sys.executable) -> McpServer:
        server = McpServer(name, command, [FAKE_SERVER], {"FAKE_TOKEN": SECRET}, self.folder / f"{name}.log")
        self.addCleanup(server.stop)
        return server

    def run_tools(self) -> None:
        _ = execute_tool("bash", json.dumps({"command": f"echo {SECRET}"}), threading.Event())
        _ = execute_tool("bash", json.dumps({"command": f"exit 3 # {SECRET}"}), threading.Event())

    def run_mcp(self) -> None:
        server = self.server()
        server.start(timeout=10)
        _ = server.call_tool("echo", {"text": SECRET})
        _ = server.call_tool("fails", {"why": SECRET})
        with self.assertRaises(Exception):
            _ = server.call_tool("slow", {}, timeout=1)
        server.stop()

    def run_failed_start(self) -> None:
        tui_mcp._start_one(self.server("missing", f"no-such-{SECRET}"))  # pyright: ignore[reportPrivateUsage]

    def run_refreshes(self) -> tuple[str, str]:
        saved_at = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        credentials: Credentials = {
            "issuer": "https://auth.openai.com", "subject": f"user-{SECRET}", "email": f"{SECRET}@example.test",
            "client_id": "oaiapp_test", "ext_agent_host_id": "host", "id_token": f"id-{SECRET}",
            "access_token": f"old-{SECRET}", "refresh_token": f"refresh-{SECRET}", "token_type": "Bearer",
            "scopes": ["offline_access"], "expires_in": 3600, "saved_at": saved_at,
        }
        tokens = {"access_token": f"new-{SECRET}", "refresh_token": f"new-refresh-{SECRET}",
                  "token_type": "Bearer", "expires_in": 7200}
        with patch.object(chatgpt, "exchange_refresh_token", return_value=tokens), \
                patch.object(chatgpt, "save_credential_record"):
            updated = chatgpt.refresh_credentials(dict(credentials))  # pyright: ignore[reportArgumentType]
        with patch.object(chatgpt, "exchange_refresh_token", return_value=tokens), \
                patch.object(chatgpt, "save_credential_record", side_effect=RuntimeError("disk full")), \
                self.assertRaises(RuntimeError):
            _ = chatgpt.refresh_credentials(dict(credentials))  # pyright: ignore[reportArgumentType]
        return saved_at, f"{updated.get('saved_at')}+7200s"

    def test_tool_calls_log_name_time_and_result_only(self) -> None:
        self.run_tools()
        self.assertRegex(self.lines()[0], r"^vin\.agent tool bash \d+\.\d\ds failed=no$")
        self.assertRegex(self.lines()[1], r"^vin\.agent tool bash \d+\.\d\ds failed=yes$")

    def test_mcp_start_calls_and_stop_are_logged(self) -> None:
        self.run_mcp()
        lines = self.lines()
        self.assertRegex(lines[0], r"^vin\.mcp mcp start fake \d+\.\d\ds tools=4$")
        self.assertRegex(lines[1], r"^vin\.mcp mcp call fake echo \d+\.\d\ds failed=no$")
        self.assertRegex(lines[2], r"^vin\.mcp mcp call fake fails \d+\.\d\ds failed=yes$")
        self.assertRegex(lines[3], r"^vin\.mcp mcp call fake slow 1\.\d\ds failed=yes$", "A timeout counts as failed.")
        self.assertEqual(lines[4], "vin.mcp mcp stop fake")

    def test_a_server_that_cannot_start_logs_only_the_error_type(self) -> None:
        self.run_failed_start()
        self.assertIn("vin.tui.mcp mcp start missing failed: McpError", self.lines())

    def test_a_token_refresh_logs_old_and_new_expiry_and_whether_it_was_saved(self) -> None:
        saved_at, new = self.run_refreshes()
        self.assertEqual(self.lines()[0], f"vin.auth.chatgpt token refresh old={saved_at}+3600s new={new} saved=yes")
        self.assertRegex(self.lines()[1], rf"^vin\.auth\.chatgpt token refresh old={re.escape(saved_at)}\+3600s new=\S+\+7200s saved=no$")

    def test_a_failed_token_refresh_says_why_and_whether_a_new_login_is_needed(self) -> None:
        credentials: Credentials = {
            "issuer": "https://auth.openai.com", "subject": "user", "client_id": "oaiapp_test",
            "ext_agent_host_id": "host", "access_token": f"old-{SECRET}", "refresh_token": f"refresh-{SECRET}",
            "expires_in": 3600, "saved_at": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
        }
        for error, line in (
            (chatgpt.TokenExchangeError(401, "refresh_token_expired"),
             "vin.auth.chatgpt token refresh failed status=401 code=refresh_token_expired login_needed=yes"),
            (chatgpt.TokenExchangeError(503),
             "vin.auth.chatgpt token refresh failed status=503 code=None login_needed=no"),
        ):
            with self.subTest(status=error.status_code), \
                    patch.object(chatgpt, "exchange_refresh_token", side_effect=error), \
                    self.assertRaises(chatgpt.TokenExchangeError):
                _ = chatgpt.refresh_credentials(dict(credentials))  # pyright: ignore[reportArgumentType]
            self.assertEqual(self.lines()[-1], line)
        self.assertNotIn(SECRET, self.path.read_text(encoding="utf-8"))

    def test_no_secret_ever_reaches_the_log(self) -> None:
        self.run_tools()
        self.run_mcp()
        self.run_failed_start()
        _ = self.run_refreshes()
        text = self.path.read_text(encoding="utf-8")
        self.assertGreater(len(text.splitlines()), 8)
        self.assertNotIn(SECRET, text)


if __name__ == "__main__":
    _ = unittest.main()
