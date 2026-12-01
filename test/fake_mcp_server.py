"""A tiny stdio MCP server for the offline tests, driven by FAKE_MCP_MODE.

Modes: "normal" (default), "hang" (never answers), "exit" (exits at once).
Tools: echo, picture, fails, boom (JSON-RPC error), crash (exits mid-call),
slow (never answers; records the cancel notification), spawn (starts a child).
Everything the server receives is appended to FAKE_MCP_RECORD.
"""

import json
import os
import subprocess
import sys
from typing import cast

MODE = os.environ.get("FAKE_MCP_MODE", "normal")
RECORD = os.environ.get("FAKE_MCP_RECORD")


def send(message: dict[str, object]) -> None:
    _ = sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def record(line: str) -> None:
    if RECORD:
        with open(RECORD, "a", encoding="utf-8") as file:
            _ = file.write(line)


def reply(request_id: object, result: dict[str, object]) -> None:
    send({"jsonrpc": "2.0", "id": request_id, "result": result})


def main() -> None:
    if MODE == "exit":
        sys.exit(1)
    _ = sys.stderr.write("fake server started\n")
    sys.stderr.flush()
    for line in sys.stdin:
        record(line)
        message = cast(dict[str, object], json.loads(line))
        method = message.get("method")
        request_id = message.get("id")
        params = cast(dict[str, object], message.get("params") or {})
        if MODE == "hang" or request_id is None:
            continue
        if method == "initialize":
            _ = sys.stdout.write("not json at all\n")
            send({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
            reply(request_id, {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                               "serverInfo": {"name": "fake", "version": "1"}})
        elif method == "tools/list" and "cursor" not in params:
            reply(request_id, {"tools": [
                {"name": "echo", "description": "Echo text.",
                 "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
                {"name": "picture"},
                "not a tool",
            ], "nextCursor": "page-2"})
        elif method == "tools/list":
            reply(request_id, {"tools": [{"name": "fails", "description": 5}, {"name": "slow"}]})
        elif method == "tools/call":
            tool = params.get("name")
            arguments = cast(dict[str, object], params.get("arguments") or {})
            if tool == "echo":
                reply(request_id, {"content": [{"type": "text", "text": arguments.get("text", "")}]})
            elif tool == "picture":
                reply(request_id, {"content": [{"type": "text", "text": "Here it is:"},
                                               {"type": "image", "data": "AAAA", "mimeType": "image/png"},
                                               {"type": "audio"}, 7]})
            elif tool == "fails":
                reply(request_id, {"content": [{"type": "text", "text": "No such page."}], "isError": True})
            elif tool == "boom":
                send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32602, "message": "Unknown tool: boom"}})
            elif tool == "crash":
                sys.exit(3)
            elif tool == "spawn":
                child = subprocess.Popen(["sleep", "60"])
                reply(request_id, {"content": [{"type": "text", "text": str(child.pid)}]})


if __name__ == "__main__":
    main()
