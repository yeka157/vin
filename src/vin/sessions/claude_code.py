"""Read-only access to Claude Code's saved sessions in ~/.claude/projects."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import cast

from vin.agent import SUMMARY_PREFIX, close_open_calls
from vin.types.data import is_list, is_record
from vin.types.history import History, ProviderItem
from vin.types.sessions import ForeignSession

CLAUDE_PROJECTS = Path.home() / ".claude" / "projects"
HEAD_LINES = 500
TAIL_BYTES = 262_144
TITLE_CHARS = 80
NOTE_CHARS = 500
IMAGE = "[image omitted]"


def project_slug(project_dir: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", str(project_dir.resolve()))


def parse_record(line: str) -> dict[str, object] | None:
    try:
        value = cast(object, json.loads(line))
    except ValueError:
        return None
    return value if is_record(value) else None


def _prompt_text(record: dict[str, object]) -> str | None:
    if (
        record.get("type") != "user"
        or record.get("isMeta") is True
        or record.get("isCompactSummary") is True
    ):
        return None
    message = record.get("message")
    content = message.get("content") if is_record(message) else None
    texts = (
        [content]
        if isinstance(content, str)
        else (
            [
                part.get("text")
                for part in content
                if is_record(part) and part.get("type") == "text"
            ]
            if is_list(content)
            else []
        )
    )
    for text in texts:
        if isinstance(text, str) and text.strip() and not text.lstrip().startswith("<"):
            return text
    return None


def _head(path: Path) -> tuple[str | None, str | None]:
    cwd: str | None = None
    prompt: str | None = None
    with path.open(encoding="utf-8", errors="replace") as file:
        for count, line in enumerate(file):
            if count >= HEAD_LINES:
                break
            record = parse_record(line)
            if record is None:
                continue
            value = record.get("cwd")
            if cwd is None and isinstance(value, str):
                cwd = value
            if prompt is None:
                prompt = _prompt_text(record)
            if cwd is not None and prompt is not None:
                break
    return cwd, prompt


def _tail_title(path: Path) -> str | None:
    size = path.stat().st_size
    with path.open("rb") as file:
        _ = file.seek(max(0, size - TAIL_BYTES))
        data = file.read().decode("utf-8", errors="replace")
    lines = data.split("\n")
    if size > TAIL_BYTES:
        lines = lines[1:]
    custom: str | None = None
    ai: str | None = None
    for line in lines:
        record = parse_record(line)
        if record is None:
            continue
        if record.get("type") == "custom-title" and isinstance(
            record.get("customTitle"), str
        ):
            custom = cast(str, record["customTitle"])
        elif record.get("type") == "ai-title" and isinstance(
            record.get("aiTitle"), str
        ):
            ai = cast(str, record["aiTitle"])
    return custom or ai


def claude_code_sessions(
    project_dir: Path, projects: Path = CLAUDE_PROJECTS
) -> list[ForeignSession]:
    folder = projects / project_slug(project_dir)
    wanted = project_dir.resolve()
    sessions: list[ForeignSession] = []
    for path in sorted(folder.glob("*.jsonl")):
        try:
            cwd, prompt = _head(path)
            title = _tail_title(path) or prompt
            modified = path.stat().st_mtime
        except OSError:
            continue
        if cwd is None or Path(cwd).resolve() != wanted or not title:
            continue
        sessions.append(
            {
                "source": "claude_code",
                "id": path.stem,
                "path": str(path),
                "title": " ".join(title.split())[:TITLE_CHARS],
                "updated_at": datetime.fromtimestamp(
                    modified, timezone.utc
                ).isoformat(),
            }
        )
    return sorted(sessions, key=lambda session: session["updated_at"], reverse=True)


def _branch(path: Path) -> list[dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    last: str | None = None

    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            record = parse_record(line)
            if record is None:
                continue
            uuid = record.get("uuid")
            if not isinstance(uuid, str):
                continue
            records[uuid] = record
            if (
                record.get("type") in ("user", "assistant")
                and record.get("isSidechain") is not True
            ):
                last = uuid
    chain: list[dict[str, object]] = []
    seen: set[str] = set()
    while last is not None and last not in seen and last in records:
        seen.add(last)
        record = records[last]
        chain.append(record)
        parent = record.get("parentUuid")
        last = parent if isinstance(parent, str) else None

    return chain[::-1]


def _relative(value: object, project_dir: Path) -> str:
    text = value if isinstance(value, str) else ""
    path = Path(text)
    return (
        str(path.relative_to(project_dir)) if path.is_relative_to(project_dir) else text
    )


def _vin_call(
    name: str, args: dict[str, object], project_dir: Path
) -> tuple[str, dict[str, object]] | None:
    if name == "Bash":
        return "bash", {"command": args.get("command", "")}
    if name == "Read":
        return "read", {"path": _relative(args.get("file_path"), project_dir)} | {
            key: args[key]
            for key in ("offset", "limit")
            if isinstance(args.get(key), int)
        }
    if name == "Edit":
        return "edit", {
            "path": _relative(args.get("file_path"), project_dir),
            "old_text": args.get("old_string", ""),
            "new_text": args.get("new_string", ""),
        }
    if name == "Write":
        return "write", {
            "path": _relative(args.get("file_path"), project_dir),
            "content": args.get("content", ""),
        }
    if name == "WebFetch":
        return "web_fetch", {"url": args.get("url", "")}
    if name == "WebSearch":
        return "web_search", {"query": args.get("query", "")}
    if name in ("Agent", "Task"):
        return "task", {
            "description": args.get("description", ""),
            "prompt": args.get("prompt", ""),
        }
    if name.startswith("mcp__"):
        return name, args
    return None


def _text_parts(content: object) -> str:
    if isinstance(content, str):
        return content
    if not is_list(content):
        return ""
    parts = [
        part.get("text") if part.get("type") == "text" else IMAGE
        for part in content
        if is_record(part) and part.get("type") in ("text", "image")
    ]
    return "\n".join(part for part in parts if isinstance(part, str))


def assistant_text(text: str) -> ProviderItem:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


def claude_code_history(path: Path, project_dir: Path) -> History:
    from vin.tools import truncate_output

    project_dir = project_dir.resolve()
    history: History = []
    calls: set[str] = set()
    notes: dict[str, str] = {}
    for record in _branch(path):
        message = record.get("message")
        if (
            not is_record(message)
            or record.get("isMeta") is True
            or record.get("isApiErrorMessage") is True
        ):
            continue
        content = message.get("content")
        if record.get("isCompactSummary") is True:
            history = [
                {"role": "user", "content": SUMMARY_PREFIX + _text_parts(content)}
            ]
            calls.clear()
            notes.clear()
            continue
        if record.get("type") == "user":
            if isinstance(content, str):
                if content.strip() and not content.lstrip().startswith("<"):
                    history.append({"role": "user", "content": content})
                    continue
            parts = content if is_list(content) else []
            text = _text_parts(
                [
                    part
                    for part in parts
                    if is_record(part) and part.get("type") != "tool_result"
                ]
            )
            for part in parts:
                if not is_record(part) or part.get("type") != "tool_result":
                    continue
                call_id = part.get("tool_use_id")
                output = truncate_output(_text_parts(part.get("content")))
                if call_id in calls:
                    history.append(
                        {
                            "type": "function_call_output",
                            "call_id": cast(str, call_id),
                            "output": output,
                        }
                    )
                elif isinstance(call_id, str) and call_id in notes:
                    history.append(
                        assistant_text(f"{notes.pop(call_id)}: {output[:NOTE_CHARS]}")
                    )

            if text.strip() and not text.lstrip().startswith("<"):
                history.append({"role": "user", "content": text})

        elif record.get("type") == "assistant" and is_list(content):
            for part in content:
                if not is_record(part):
                    continue
                if (
                    part.get("type") == "text"
                    and isinstance(text := part.get("text"), str)
                    and text.strip()
                ):
                    history.append(assistant_text(text))
                elif part.get("type") == "tool_use":
                    call_id, name, args = (
                        part.get("id"),
                        part.get("name"),
                        part.get("input"),
                    )
                    if (
                        not isinstance(call_id, str)
                        or not isinstance(name, str)
                        or not is_record(args)
                    ):
                        continue
                    mapped = _vin_call(name, args, project_dir)
                    if mapped is None:
                        notes[call_id] = (
                            f"Ran {name}({json.dumps(args)[:NOTE_CHARS]}) in Claude Code"
                        )
                        continue
                    calls.add(call_id)
                    history.append(
                        {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": mapped[0],
                            "arguments": json.dumps(mapped[1]),
                        }
                    )

    history.extend(assistant_text(f"{note}: no result.") for note in notes.values())
    return close_open_calls(history)
