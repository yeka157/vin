"""Read-only access to Codex CLI's saved sessions in ~/.codex."""

from collections.abc import Generator
from compression import zstd
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from vin.agent import SUMMARY_PREFIX
from vin.sessions.claude_code import (
    HEAD_LINES,
    IMAGE,
    NOTE_CHARS,
    TITLE_CHARS,
    assistant_text,
    parse_record,
)
from vin.types.data import is_list, is_record
from vin.types.history import History
from vin.types.sessions import ForeignSession

CODEX_HOME = Path.home() / ".codex"
INJECTED = ("<", "# AGENTS.md instructions")
COMPACTED = "Codex compacted the earlier conversation and its summary can't be read. The user's earlier prompts:\n\n"


@contextmanager
def _lines(path: Path) -> Generator[TextIO]:
    if path.suffix == ".zst":
        with zstd.open(path, "rt", encoding="utf-8", errors="replace") as file:
            yield file
    else:
        with path.open(encoding="utf-8", errors="replace") as file:
            yield file


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not is_list(content):
        return ""
    parts = [
        part.get("text") if part.get("type") in ("input_text", "output_text") else IMAGE
        for part in content
        if is_record(part)
        and part.get("type") in ("input_text", "output_text", "input_image")
    ]
    return "\n".join(part for part in parts if isinstance(part, str))


def _prompt(payload: dict[str, object]) -> str | None:
    if payload.get("type") != "message" or payload.get("role") != "user":
        return None
    text = _text(payload.get("content"))
    return text if text.strip() and not text.lstrip().startswith(INJECTED) else None


def _payload(line: str, kind: str) -> dict[str, object] | None:
    record = parse_record(line)
    payload = (
        record.get("payload")
        if record is not None and record.get("type") == kind
        else None
    )
    return payload if is_record(payload) else None


def _titles(home: Path) -> dict[str, str]:
    titles: dict[str, str] = {}
    try:
        with (home / "session_index.jsonl").open(
            encoding="utf-8", errors="replace"
        ) as file:
            for line in file:
                record = parse_record(line)
                if (
                    record is not None
                    and isinstance(thread := record.get("id"), str)
                    and isinstance(name := record.get("thread_name"), str)
                    and name.strip()
                ):
                    titles[thread] = name
    except OSError:
        pass
    return titles


def codex_sessions(project_dir: Path, home: Path = CODEX_HOME) -> list[ForeignSession]:
    wanted = project_dir.resolve()
    titles = _titles(home)
    files = sorted((home / "sessions").glob("*/*/*/rollout-*.jsonl")) + sorted(
        (home / "archived_sessions").glob("rollout-*.jsonl.zst")
    )
    sessions: list[ForeignSession] = []
    for path in files:
        try:
            with _lines(path) as file:
                meta = _payload(file.readline(), "session_meta")
                prompt = None
                for count, line in enumerate(file):
                    if prompt is not None or count >= HEAD_LINES:
                        break
                    payload = _payload(line, "response_item")
                    prompt = _prompt(payload) if payload is not None else None
            modified = path.stat().st_mtime
        except OSError, EOFError, zstd.ZstdError:
            continue
        if (
            meta is None
            or is_record(meta.get("source"))
            or not isinstance(cwd := meta.get("cwd"), str)
            or Path(cwd).resolve() != wanted
        ):
            continue
        thread = meta.get("id")
        title = (titles.get(thread) if isinstance(thread, str) else None) or prompt
        if not title:
            continue
        sessions.append(
            {
                "source": "codex",
                "id": path.name.split(".")[0],
                "path": str(path),
                "title": " ".join(title.split())[:TITLE_CHARS],
                "updated_at": datetime.fromtimestamp(
                    modified, timezone.utc
                ).isoformat(),
            }
        )
    return sorted(sessions, key=lambda session: session["updated_at"], reverse=True)


def codex_history(path: Path) -> History:
    from vin.tools import truncate_output

    history: History = []
    notes: dict[str, str] = {}
    with _lines(path) as file:
        for line in file:
            compacted = _payload(line, "compacted")
            if compacted is not None:
                kept = compacted.get("replacement_history")
                prompts = [
                    text
                    for item in (kept if is_list(kept) else [])
                    if is_record(item) and (text := _prompt(item))
                ]
                history = [
                    {
                        "role": "user",
                        "content": SUMMARY_PREFIX + COMPACTED + "\n\n".join(prompts),
                    }
                ]
                notes.clear()
                continue
            payload = _payload(line, "response_item")
            if payload is None:
                continue
            kind = payload.get("type")
            if (prompt := _prompt(payload)) is not None:
                history.append({"role": "user", "content": prompt})
            elif (
                kind == "message"
                and payload.get("role") == "assistant"
                and (text := _text(payload.get("content"))).strip()
            ):
                history.append(assistant_text(text))
            elif kind in ("function_call", "custom_tool_call") and isinstance(
                call_id := payload.get("call_id"), str
            ):
                name = payload.get("name")
                script = payload.get("arguments", payload.get("input"))
                notes[call_id] = (
                    f"Codex ran {name}: {script if isinstance(script, str) else ''}"[
                        :NOTE_CHARS
                    ]
                )
            elif (
                kind in ("function_call_output", "custom_tool_call_output")
                and isinstance(call_id := payload.get("call_id"), str)
                and call_id in notes
            ):
                output = truncate_output(_text(payload.get("output")))
                history.append(
                    assistant_text(f"{notes.pop(call_id)} → {output[:NOTE_CHARS]}")
                )
    history.extend(assistant_text(f"{note} → no result.") for note in notes.values())
    return history
