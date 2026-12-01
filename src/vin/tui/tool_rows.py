"""One look for every tool call row (#24): status mark · title · description, and its output.

The turn loop and subagents only update a ToolEntry through start_tool, end_tool and
interrupt_tool; the transcript draws it with row_text and output_text.
"""

import re
from typing import Literal

from rich.text import Text

from vin.tui.diff import parse_diff_rows
from vin.types.transcript import ToolEntry

KEEP_CHARS = 4_000
OPEN_LINES = 12
NESTED_ROWS = 3
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
MARKS = {
    "finished": ("✓", "dim"),
    "failed": ("✗", "red"),
    "interrupted": ("◌", "yellow"),
}
# ANSI escape sequences and control characters other than newline and tab.
CONTROL = re.compile(
    r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|[\x00-\x08\x0b-\x1f\x7f]"
)


def short_duration(seconds: float) -> str:
    if seconds < 10:
        return f"{seconds:.1f}s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m {rest}s"


def short_tokens(tokens: int) -> str:
    return f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens)


def keep_output(output: str) -> str:
    """Plain text, at most KEEP_CHARS: the head and the tail of a longer output."""
    text = CONTROL.sub("", output)
    if len(text) <= KEEP_CHARS:
        return text
    half = KEEP_CHARS // 2
    return f"{text[:half]}\n…\n{text[-half:]}"


def failure_reason(name: str, output: str) -> str:
    first = output.split("\n", 1)[0]
    if name == "bash":
        code = re.match(r"Exit code: (-?\d+)$", first)
        if code is not None:
            return f"exit {code.group(1)}"
    reason = re.sub(r"^Error(?: \([^)]*\))?: ", "", first).strip()
    return reason if len(reason) <= 60 else reason[:59] + "…"


def diff_stat(diff: str) -> str | None:
    rows = parse_diff_rows(diff)
    if rows is None:
        return None
    added = sum(1 for row in rows if row[1] == "+")
    removed = sum(1 for row in rows if row[1] == "-")
    return f"+{added} −{removed}"


def start_tool(name: str, detail: str, now: float) -> ToolEntry:
    shown = name.removeprefix("mcp__").replace("__", " ", 1)
    entry: ToolEntry = {
        "role": "tool",
        "name": name,
        "detail": detail,
        "label": f"{shown} {detail}" if detail else shown,
        "status": "running",
        "started_at": now,
        "content": "",
    }
    entry["content"] = row_text(entry)
    return entry


def end_tool(
    entry: ToolEntry,
    status: Literal["finished", "failed"],
    output: str | None,
    now: float,
) -> None:
    entry["status"] = status
    if "started_at" in entry:
        entry["duration"] = max(0.0, now - entry["started_at"])
    if output:
        entry["output"] = keep_output(output)
        if status == "failed":
            entry["summary"] = failure_reason(entry["name"], entry["output"])
    entry["content"] = row_text(entry)


def interrupt_tool(
    entry: ToolEntry, status: Literal["interrupted", "failed"], now: float
) -> None:
    entry["status"] = status
    if "started_at" in entry:
        entry["duration"] = max(0.0, now - entry["started_at"])
    entry["content"] = row_text(entry)


def row_text(
    entry: ToolEntry, now: float | None = None, width: int | None = None
) -> Text:
    """`✓ bash uv run pytest · exit 1 · 7.8s`; running rows show a spinner and the time so far.

    With a width, the title is cut with `…` so the row fits; the description is never cut.
    """
    status = entry["status"]
    if status == "running":
        frame = SPINNER[int((now or 0) * 10) % len(SPINNER)] if now is not None else "●"
        mark, mark_style = frame, "dim"
    else:
        mark, mark_style = MARKS[status]
    detail = entry.get("detail", "")
    title = Text(
        entry.get("label")
        or (f"{entry['name']} {detail}" if detail else entry["name"]),
        style="red" if status == "failed" else "dim",
    )
    description = Text()
    for text, style in _description(entry, now):
        description.append(" · ", style="dim")
        description.append(text, style=style)
    if width is not None:
        title.truncate(max(width - 2 - description.cell_len, 2), overflow="ellipsis")
    return Text.assemble((mark, mark_style), " ", title, description)


def _description(entry: ToolEntry, now: float | None) -> list[tuple[str, str]]:
    status = entry["status"]
    parts: list[tuple[str, str]] = []
    if entry.get("calls"):
        parts.append((entry.get("calls", ""), "dim"))
    if entry["name"] == "edit" and entry.get("diff"):
        stat = diff_stat(entry.get("diff", ""))
        if stat is not None:
            parts.append((stat, "dim"))
    if entry.get("summary"):
        parts.append((entry.get("summary", ""), "red"))
    if status == "interrupted":
        parts.append(("interrupted", "yellow"))
    if status == "running" and now is not None and "started_at" in entry:
        parts.append((short_duration(max(0.0, now - entry["started_at"])), "dim"))
    elif "duration" in entry:
        parts.append((short_duration(entry["duration"]), "dim"))
    return parts


def output_text(entry: ToolEntry) -> Text:
    """What an open row shows: OPEN_LINES of output (the end of a failure, else the start)."""
    lines = entry.get("output", "").rstrip("\n").split("\n")
    hidden = max(0, len(lines) - OPEN_LINES)
    shown = lines[-OPEN_LINES:] if entry["status"] == "failed" else lines[:OPEN_LINES]
    text = Text("\n".join(shown), style="dim")
    if hidden:
        note = (
            f"… {hidden} earlier lines"
            if entry["status"] == "failed"
            else f"… {hidden} more lines"
        )
        text = Text("\n").join(
            [Text(note, style="dim italic"), text]
            if entry["status"] == "failed"
            else [text, Text(note, style="dim italic")]
        )
    return text


def can_open(entry: ToolEntry) -> bool:
    return entry["status"] != "running" and bool(entry.get("output"))
