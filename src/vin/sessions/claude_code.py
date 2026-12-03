"""Read-only access to Claude Code's saved sessions in ~/.claude/projects."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import cast

from vin.types.data import is_list, is_record
from vin.types.sessions import ForeignSession

CLAUDE_PROJECTS = Path.home() / ".claude" / "projects"
HEAD_LINES = 500
TAIL_BYTES = 262_144
TITLE_CHARS = 80


def project_slug(project_dir: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", str(project_dir.resolve()))


def _record(line: str) -> dict[str, object] | None:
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
            record = _record(line)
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
        record = _record(line)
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
