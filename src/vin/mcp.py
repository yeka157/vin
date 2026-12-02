from collections.abc import Callable
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import queue
import re
import selectors
import shutil
import signal
import subprocess
import threading
import time
from typing import TextIO, cast

from vin.paths import BROWSER_HOME, LOG_DIR, VIN_HOME
from vin.auth.credentials import save_private_json
from vin.types.data import JSONValue, is_list, is_record, json_value
from vin.types.mcp import McpServerConfig, McpTool

STARTUP_TIMEOUT = 30
CALL_TIMEOUT = 120
PROTOCOL_VERSION = "2025-06-18"
MCP_CONFIG_PATH = VIN_HOME / "mcp.json"
MCP_ANSWERS_PATH = VIN_HOME / "mcp_projects.json"
MCP_LOG_DIR = LOG_DIR / "mcp"
SERVER_NAME = re.compile(r"[A-Za-z0-9_-]+")
MAX_TOOL_NAME = 64
BROWSER_VERSION = "0.0.86"
BROWSER_DIR = BROWSER_HOME / "browsers"
BROWSER_PROFILE = BROWSER_HOME / "profile"
BROWSER_OUTPUT = BROWSER_HOME / "output"

log = logging.getLogger(__name__)


class McpError(Exception):
    """Raised with the message the model sees."""


class McpServer:
    def __init__(
        self,
        name: str,
        command: str,
        args: list[str],
        env: dict[str, str],
        log_path: Path,
    ) -> None:
        self.name = name
        self.command = command
        self.args = args
        self.env = env
        self.log_path = log_path
        self.process: subprocess.Popen[str] | None = None
        self.tools: list[McpTool] = []
        self.error: str | None = None
        self._ids = itertools.count(1)
        self._pending: dict[int, queue.Queue[dict[str, object] | None]] = {}
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._stopped = False
        self.ready = False

    def start(self, timeout: float = STARTUP_TIMEOUT) -> None:
        started = time.monotonic()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as log_file:
            try:
                self.process = subprocess.Popen(
                    [self.command, *self.args],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log_file,
                    env={**os.environ, **self.env},
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except FileNotFoundError:
                raise McpError(f"command not found: {self.command}")
            if self._stopped:
                self.stop()
                raise McpError(f"MCP server {self.name} was stopped.")
            self._reader = threading.Thread(target=self._read_loop, daemon=True)
            self._reader.start()
            self.request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "vin", "version": "0.1"},
                },
                timeout,
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self.tools = self.list_tools(timeout)
            self.ready = True
        log.debug(
            "mcp start %s %.2fs tools=%d",
            self.name,
            time.monotonic() - started,
            len(self.tools),
        )

    def _send(self, message: dict[str, JSONValue]) -> None:
        if self.process is None or self.process.stdin is None:
            raise McpError(f"MCP server {self.name} is not running.")
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except OSError, ValueError:
            raise McpError(f"MCP server {self.name} is not running.")

    def _read_loop(self) -> None:
        if self.process is None or self.process.stdout is None:
            return
        stdout = cast(TextIO, self.process.stdout)
        for line in stdout:
            try:
                message = cast(object, json.loads(line))
            except ValueError:
                continue

            if not is_record(message):
                continue
            request_id = message.get("id")
            if not isinstance(request_id, int):
                continue
            with self._lock:
                replies = self._pending.get(request_id)
                if replies is not None:
                    replies.put(message)
        with self._lock:
            for replies in self._pending.values():
                replies.put(None)

    def request(
        self,
        method: str,
        params: dict[str, JSONValue],
        timeout: float,
        cancel: threading.Event | None = None,
    ) -> dict[str, object]:
        request_id = next(self._ids)
        replies: queue.Queue[dict[str, object] | None] = queue.Queue()
        with self._lock:
            self._pending[request_id] = replies

        try:
            self._send(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
            )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    try:
                        self._send(
                            {
                                "jsonrpc": "2.0",
                                "method": "notifications/cancelled",
                                "params": {
                                    "requestId": request_id,
                                    "reason": "Cancelled by the user.",
                                },
                            }
                        )
                    except McpError:
                        pass
                    raise RuntimeError("Tool execution cancelled.")
                try:
                    message = replies.get(timeout=0.05)
                except queue.Empty:
                    continue
                if message is None:
                    raise McpError(f"MCP server {self.name} is not running.")
                error = message.get("error")
                if is_record(error):
                    detail = error.get("message")
                    raise McpError(
                        detail if isinstance(detail, str) else "MCP request failed."
                    )
                result = message.get("result")
                return result if is_record(result) else {}
            raise McpError(f"MCP {method} timed out after {int(timeout)} seconds.")
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def list_tools(self, timeout: float) -> list[McpTool]:
        tools: list[McpTool] = []
        params: dict[str, JSONValue] = {}
        while True:
            result = self.request("tools/list", params, timeout)
            items = result.get("tools")
            for item in items if is_list(items) else []:
                name = item.get("name") if is_record(item) else None
                if not is_record(item) or not isinstance(name, str):
                    continue
                description = item.get("description")
                schema = item.get("inputSchema")
                input_schema = json_value(schema) if is_record(schema) else None
                tools.append(
                    {
                        "name": name,
                        "description": (
                            description if isinstance(description, str) else ""
                        ),
                        "input_schema": (
                            input_schema
                            if isinstance(input_schema, dict)
                            else {"type": "object", "properties": {}}
                        ),
                    }
                )
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str):
                return tools
            params = {"cursor": cursor}

    def call_tool(
        self,
        tool: str,
        arguments: dict[str, JSONValue],
        cancel: threading.Event | None = None,
        timeout: float = CALL_TIMEOUT,
    ) -> str:
        started = time.monotonic()
        failed = True
        try:
            try:
                result = self.request(
                    "tools/call",
                    {"name": tool, "arguments": arguments},
                    timeout,
                    cancel,
                )
            except McpError as error:
                if "timed out" in str(error):
                    raise McpError(
                        f"MCP tool {tool} timed out after {int(timeout)} seconds."
                    ) from None
                raise
            parts: list[str] = []
            content = result.get("content")
            for item in content if is_list(content) else []:
                if not is_record(item):
                    continue
                text = item.get("text")
                if item.get("type") == "text" and isinstance(text, str):
                    parts.append(text)
                elif item.get("type") == "image":
                    parts.append("[image omitted]")
            joined = "\n".join(parts)
            is_error = result.get("isError") is True
            failed = is_error
            text = f"Tool error: {joined}" if is_error else joined
            return text
        finally:
            log.debug(
                "mcp call %s %s %.2fs failed=%s",
                self.name,
                tool,
                time.monotonic() - started,
                "yes" if failed else "no",
            )

    def stop(self) -> None:
        self._stopped = True
        log.debug("mcp stop %s", self.name)
        if self.process is None:
            return
        try:
            if self.process.stdin is not None:
                self.process.stdin.close()
        except OSError:
            pass
        try:
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
        except ProcessLookupError:
            pass
        if self._reader is not None:
            self._reader.join(timeout=1)
        if self.process.stdout is not None:
            self.process.stdout.close()


def load_mcp_config(path: Path) -> tuple[dict[str, McpServerConfig], list[str]]:
    if not path.exists():
        return {}, []
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except OSError, ValueError:
        return {}, [f"{path}: not valid JSON."]
    entries = data.get("mcpServers") if is_record(data) else None
    if not is_record(entries):
        return {}, [f'{path}: expected {{"mcpServers": {{...}}}}.']
    servers: dict[str, McpServerConfig] = {}
    problems: list[str] = []
    for name, entry in entries.items():
        if not SERVER_NAME.fullmatch(name):
            problems.append(
                f"{path}: server name {name!r} may only use letters, digits, - and _."
            )
            continue

        command = entry.get("command") if is_record(entry) else None
        args = entry.get("args", []) if is_record(entry) else None
        env = entry.get("env", {}) if is_record(entry) else None

        valid_command = isinstance(command, str) and command != ""
        valid_args = is_list(args) and all(isinstance(item, str) for item in args)
        valid_env = is_record(env) and all(
            isinstance(value, str) for value in env.values()
        )
        if not (valid_command and valid_args and valid_env):
            problems.append(
                f'{path}: server {name} needs a "command" string, an "args" list of strings and an "env" of strings.'
            )
            continue
        if not isinstance(command, str) or not is_list(args) or not is_record(env):
            continue
        servers[name] = {
            "command": command,
            "args": [str(item) for item in args],
            "env": {key: str(value) for key, value in env.items()},
        }
    return servers, problems


def saved_project_answer(
    path: Path, answers_path: Path = MCP_ANSWERS_PATH
) -> bool | None:
    try:
        answers = cast(object, json.loads(answers_path.read_text(encoding="utf-8")))
    except OSError, ValueError:
        return None
    saved = answers.get(str(path.resolve())) if is_record(answers) else None
    if not is_record(saved) or saved.get("sha256") != _file_hash(path):
        return None
    start = saved.get("start")
    return start if isinstance(start, bool) else None


def save_project_answer(
    path: Path, start: bool, answers_path: Path = MCP_ANSWERS_PATH
) -> None:
    loaded: object = {}
    try:
        loaded = cast(object, json.loads(answers_path.read_text(encoding="utf-8")))
    except OSError, ValueError:
        pass
    answers: dict[str, object] = dict(loaded) if is_record(loaded) else {}
    answers[str(path.resolve())] = {"sha256": _file_hash(path), "start": start}
    _ = save_private_json(answers_path, answers)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_servers: dict[str, McpServer] = {}


def set_mcp_servers(servers: dict[str, McpServer]) -> None:
    global _servers
    _servers = servers


def exposed_name(server: str, tool: str) -> str:
    name = f"mcp__{server}__{re.sub(r'[^A-Za-z0-9_-]', '_', tool)}"
    if len(name) <= MAX_TOOL_NAME:
        return name
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{name[:MAX_TOOL_NAME - 9]}_{digest}"


def mcp_tools() -> dict[str, tuple[McpServer, McpTool]]:
    tools: dict[str, tuple[McpServer, McpTool]] = {}
    for server in _servers.values():
        if server.error is not None:
            continue
        for tool in server.tools:
            tools[exposed_name(server.name, tool["name"])] = (server, tool)
    return tools


def call_mcp_tool(name: str, arguments: str, cancel: threading.Event) -> str:
    found = mcp_tools().get(name)
    if found is None:
        raise McpError(f"MCP tool {name} is not available.")
    server, tool = found
    payload = cast(object, json.loads(arguments or "{}"))
    if not is_record(payload):
        raise ValueError("Tool arguments must be a JSON object.")
    values = json_value(payload)
    if not isinstance(values, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return server.call_tool(tool["name"], values, cancel)


def browser_server_config() -> McpServerConfig:
    return {
        "command": "npx",
        "args": [
            "-y",
            f"@playwright/mcp@{BROWSER_VERSION}",
            "--browser",
            "chromium",
            "--user-data-dir",
            str(BROWSER_PROFILE),
            "--output-dir",
            str(BROWSER_OUTPUT),
        ],
        "env": {"PLAYWRIGHT_BROWSERS_PATH": str(BROWSER_DIR)},
    }


def is_builtin_browser(server: McpServer) -> bool:
    return server.name == "browser" and server.args == browser_server_config()["args"]


def install_browser(progress: Callable[[str], None], cancel: threading.Event) -> bool:
    if shutil.which("npx") is None:
        raise RuntimeError(
            "The browser needs Node.js (npx). Install it from nodejs.org, then turn Browser on."
        )
    BROWSER_DIR.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            "npx",
            "-y",
            f"@playwright/mcp@{BROWSER_VERSION}",
            "install-browser",
            "chromium",
            "--no-shell",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(BROWSER_DIR)},
        start_new_session=True,
    )
    assert process.stdout is not None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    output = ""
    while True:
        if cancel.is_set():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            process.wait()
            selector.close()
            process.stdout.close()
            return False
        if not selector.select(timeout=0.1):
            continue
        chunk = os.read(process.stdout.fileno(), 4096)
        if not chunk:
            break
        output = (output + chunk.decode(errors="replace"))[-4000:]
        found = cast(
            list[tuple[str, str]], re.findall(r"(\d+)% of ([\d.]+ \w+)", output)
        )
        if found:
            percent, size = found[-1]
            progress(f"{percent}% of {size}")
    selector.close()
    process.stdout.close()
    if process.wait() != 0:
        last = [line for line in re.split(r"[\r\n]+", output) if line.strip()]
        raise RuntimeError(
            f"Could not install the browser: {last[-1].strip() if last else 'npx failed'}"
        )
    return True
