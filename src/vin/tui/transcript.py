"""Transcript message rendering, viewport scrolling, and mouse handling."""

from io import StringIO
from time import monotonic
import textwrap
from collections.abc import Callable, Mapping, Sequence
from types import NotImplementedType
from typing import Literal

from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import (
    ANSI,
    StyleAndTextTuples,
    split_lines,
    to_formatted_text,
)
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.utils import explode_text_fragments
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType
from prompt_toolkit.utils import get_cwidth
from rich.console import Console
from rich.markdown import Markdown, Heading
from rich.padding import Padding
from rich.text import Text

from vin.tui.diff import print_diff as print_tool_diff
from vin.tui.tool_rows import NESTED_ROWS, can_open, output_text, row_text
from vin.types.transcript import (
    GroupedEntry,
    GroupHeader,
    NoticeEntry,
    Subagent,
    ToolEntry,
    ToolGroup,
    TranscriptEntry,
)


class LeftHeading(Heading):
    LEVEL_ALIGN = {tag: "left" for tag in Heading.LEVEL_ALIGN}


class LeftMarkdown(Markdown):
    elements = {**Markdown.elements, "heading_open": LeftHeading}


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def print_user_message(console: Console, text: str) -> None:
    console.print(
        Padding(
            Text("› " + text),
            (0, 0),
            style="#ffffff on #393939",
            expand=True,
        )
    )
    console.print()


def print_assistant_message(
    console: Console,
    text: str,
    *,
    streaming: bool = False,
    intermediate: bool = False,
) -> None:
    content = Text(text) if streaming else LeftMarkdown(text, code_theme="ansi_dark")
    console.print(
        Padding(content, (0, 0, 0, 1)),
    )
    console.print()


def group_tool_entries(entries: Sequence[TranscriptEntry]) -> list[GroupedEntry]:
    result: list[GroupedEntry] = []
    current_group: ToolGroup | None = None
    for entry in entries:
        if entry["role"] == "tool":
            if current_group is None:
                current_group = {"role": "tool_group", "entries": []}
                result.append(current_group)
            current_group["entries"].append(entry)
        else:
            result.append(entry)
            current_group = None

    return result


def print_activity_entry(
    console: Console, entry: ToolEntry | NoticeEntry, now: float | None = None
) -> None:
    if entry["role"] != "tool":
        console.print(entry["content"], markup=False)
        console.print()
        return
    console.print(row_text(entry, now, console.width), markup=False)
    if entry.get("diff"):
        print_tool_diff(console, entry.get("diff", ""))
    elif entry.get("open") and can_open(entry):
        console.print(Padding(output_text(entry), (0, 0, 0, 2)), markup=False)


_RENDERED: dict[int, tuple[object, tuple[object, ...], list[StyleAndTextTuples]]] = {}


def _draw(width: int, height: int, draw: Callable[[Console], None]) -> str:
    buffer = StringIO()
    draw(
        Console(
            file=buffer,
            width=width,
            height=height,
            force_terminal=True,
            color_system="truecolor",
            no_color=False,
        )
    )
    return buffer.getvalue()


def _lines(text: str) -> list[StyleAndTextTuples]:
    lines: list[StyleAndTextTuples] = []
    for line in split_lines(to_formatted_text(ANSI(text))):
        merged: StyleAndTextTuples = []
        for fragment in line:
            style, piece = fragment[0], fragment[1]
            if merged and merged[-1][0] == style:
                merged[-1] = (style, merged[-1][1] + piece)
            else:
                merged.append((style, piece))
        lines.append(merged)
    if text.endswith("\n"):
        lines.pop()
    return lines


def _draw_entry(
    entry: Mapping[str, object],
    width: int,
    height: int,
    draw: Callable[[Console], None],
    seen: set[int],
    extra: tuple[object, ...] = (),
) -> list[StyleAndTextTuples]:
    key = (
        width,
        *extra,
        *sorted(
            (
                name,
                (
                    value
                    if isinstance(value, str | int | float | bool | None)
                    else id(value)
                ),
            )
            for name, value in entry.items()
        ),
    )
    seen.add(id(entry))
    cached = _RENDERED.get(id(entry))
    if cached is not None and cached[0] is entry and cached[1] == key:
        return cached[2]
    lines = _lines(_draw(width, height, draw))
    _RENDERED[id(entry)] = (entry, key, lines)
    return lines


def transcript_lines(
    entries: Sequence[TranscriptEntry],
    width: int,
    height: int,
    *,
    group_headers: list[GroupHeader] | None = None,
    subagents: Sequence[Subagent] = (),
) -> list[StyleAndTextTuples]:
    if group_headers is not None:
        group_headers.clear()
    parts: list[StyleAndTextTuples] = []
    seen: set[int] = set()

    def add(lines: list[StyleAndTextTuples]) -> None:
        parts.extend(lines)

    grouped_entries = group_tool_entries(entries)
    for index, entry in enumerate(grouped_entries):
        if entry["role"] == "user":
            content = entry["content"]
            add(
                _draw_entry(
                    entry,
                    width,
                    height,
                    lambda console: print_user_message(console, content),
                    seen,
                )
            )
        elif entry["role"] == "assistant":
            assistant = entry

            def draw_assistant(console: Console) -> None:
                print_assistant_message(
                    console,
                    assistant["content"],
                    streaming=assistant.get("streaming", False),
                    intermediate=assistant.get("intermediate", False),
                )

            if assistant.get("streaming", False):
                add(_lines(_draw(width, height, draw_assistant)))
            else:
                add(_draw_entry(assistant, width, height, draw_assistant, seen))
        elif entry["role"] == "tool_group":
            first_tool = entry["entries"][0]
            active = is_tool_group_active(grouped_entries, index)
            expanded = active or first_tool.get("expanded", False)

            if not active:
                summary = format_tool_group_summary(entry["entries"])
                arrow = "▾" if expanded else "▸"
                start_line = len(parts)
                add(
                    _lines(
                        _draw(
                            width,
                            height,
                            lambda console: console.print(
                                Text(f"{arrow} {summary}", style="dim")
                            ),
                        )
                    )
                )
                if group_headers is not None:
                    group_headers.append(
                        (start_line, len(parts), first_tool, "expanded")
                    )

            if expanded:
                now = monotonic()

                def add_row(tool: ToolEntry, indent: str) -> None:
                    running = tool["status"] == "running"
                    row_start = len(parts)
                    row_lines = _draw_entry(
                        tool,
                        max(width - len(indent), 1),
                        height,
                        lambda console, tool=tool: print_activity_entry(
                            console, tool, now if running else None
                        ),
                        seen,
                        # A running row redraws as its spinner and timer move.
                        (int(now * 10),) if running else (),
                    )
                    # Rows sit two columns in from the group header.
                    add([[("", indent), *line] for line in row_lines])
                    if group_headers is not None and tool.get("task_id"):
                        group_headers.append((row_start, len(parts), tool, "view"))
                    elif group_headers is not None and can_open(tool):
                        group_headers.append((row_start, len(parts), tool, "open"))

                for tool_entry in entry["entries"]:
                    add_row(tool_entry, "  ")
                    task = next(
                        (
                            item
                            for item in subagents
                            if item["id"] == tool_entry.get("task_id")
                            and item["status"] == "running"
                        ),
                        None,
                    )
                    if task is not None:
                        calls = [
                            item
                            for item in task["transcript"]
                            if item["role"] == "tool"
                        ]
                        hidden = len(calls) - NESTED_ROWS
                        if hidden > 0:
                            add(
                                [
                                    [("", "    "), *line]
                                    for line in _lines(
                                        _draw(
                                            max(width - 4, 1),
                                            height,
                                            lambda console: console.print(
                                                Text(
                                                    f"… {hidden} earlier call{'' if hidden == 1 else 's'}",
                                                    style="dim",
                                                )
                                            ),
                                        )
                                    )
                                ]
                            )
                        for call in calls[-NESTED_ROWS:]:
                            add_row(call, "    ")
            add([[]])
        else:
            activity = entry
            add(
                _draw_entry(
                    activity,
                    width,
                    height,
                    lambda console: print_activity_entry(console, activity),
                    seen,
                )
            )

    for stale in _RENDERED.keys() - seen:
        del _RENDERED[stale]
    return parts


def render_transcript(
    entries: Sequence[TranscriptEntry],
    width: int,
    height: int,
) -> StyleAndTextTuples:
    fragments: StyleAndTextTuples = []
    for line in transcript_lines(entries, width, height):
        fragments.extend(line)
        fragments.append(("", "\n"))
    return fragments


# A cell in the whole transcript: (line, column).
type Position = tuple[int, int]


def cells_between(
    line: StyleAndTextTuples, start: int, end: int | None
) -> list[tuple[bool, str, str]]:
    """Each character as (selected, style, text), selected when its column is in [start, end)."""
    cells: list[tuple[bool, str, str]] = []
    column = 0
    for fragment in explode_text_fragments(line):
        style, text = fragment[0], fragment[1]
        cells.append((column >= start and (end is None or column < end), style, text))
        column += get_cwidth(text)
    return cells


class TranscriptControl(UIControl):
    def __init__(
        self,
        get_entries: Callable[[], Sequence[TranscriptEntry]],
        on_copy: Callable[[str], None] | None = None,
        get_subagents: Callable[[], Sequence[Subagent]] = lambda: (),
        on_view: Callable[[str], None] | None = None,
    ) -> None:
        self.get_entries = get_entries
        self.on_copy = on_copy
        self.top_line: int | None = None
        self.line_count = 1
        self.viewport_height = 1
        self.group_headers: list[GroupHeader] = []
        self.visible_start = 0
        self.lines: list[StyleAndTextTuples] = []
        self.width = 0
        # Mouse selection: where the drag started and where it is now.
        self.anchor: Position | None = None
        self.focus: Position | None = None
        self.dragging = False
        self.get_subagents = get_subagents
        self.on_view = on_view
        self.focused_row: (
            tuple[ToolEntry, Literal["expanded", "open", "view"]] | None
        ) = None

    def activate(
        self, target: ToolEntry, flag: Literal["expanded", "open", "view"]
    ) -> None:
        if flag == "view":
            if self.on_view is not None:
                self.on_view(target.get("task_id", ""))
        else:
            target[flag] = not target.get(flag, False)
            self.top_line = self.visible_start

    def focused_index(self) -> int | None:
        if self.focused_row is None:
            return None
        else:
            return next(
                (
                    i
                    for i, (_, _, target, flag) in enumerate(self.group_headers)
                    if target is self.focused_row[0] and flag == self.focused_row[1]
                ),
                None,
            )

    def focus_newest(self) -> None:
        if self.group_headers:
            self.focused_row = (self.group_headers[-1][2], self.group_headers[-1][3])

    def move_focus(self, step: int) -> None:
        index = self.focused_index()
        if index is None:
            return
        _, _, target, flag = self.group_headers[
            min(max(index + step, 0), len(self.group_headers) - 1)
        ]
        self.focused_row = (target, flag)

    def selection(self) -> tuple[Position, Position] | None:
        if self.anchor is None or self.focus is None or self.anchor == self.focus:
            return None
        return (
            (self.anchor, self.focus)
            if self.anchor <= self.focus
            else (self.focus, self.anchor)
        )

    def selected_columns(self, line: int) -> tuple[int, int | None] | None:
        """The selected column range [start, end) on one line, or None."""
        selected = self.selection()
        if selected is None:
            return None
        (first, start), (last, end) = selected
        if not first <= line <= last:
            return None
        return (start if line == first else 0, end + 1 if line == last else None)

    def selected_text(self) -> str:
        selected = self.selection()
        if selected is None:
            return ""
        (first, start), (last, _) = selected
        rows: list[str] = []
        for number in range(first, min(last, len(self.lines) - 1) + 1):
            columns = self.selected_columns(number)
            assert columns is not None
            cells = cells_between(self.lines[number], *columns)
            rows.append("".join(text for inside, _, text in cells if inside).rstrip())
        # Drop the transcript's left margin from whole lines, keeping indentation inside them.
        whole = rows if start == 0 else rows[1:]
        kept = rows[: len(rows) - len(whole)]
        return (
            "\n".join([*kept, *textwrap.dedent("\n".join(whole)).split("\n")])
            if whole
            else "\n".join(rows)
        )

    def clear_selection(self) -> None:
        self.anchor = self.focus = None
        self.dragging = False

    def position(self, mouse_event: MouseEvent) -> Position:
        return (self.visible_start + mouse_event.position.y, mouse_event.position.x)

    def scroll(self, lines: int) -> None:
        last_top_line = max(0, self.line_count - self.viewport_height)
        current_top_line = last_top_line if self.top_line is None else self.top_line
        new_top_line = max(0, min(last_top_line, current_top_line + lines))
        self.top_line = None if new_top_line == last_top_line else new_top_line

    def scroll_to_bottom(self) -> None:
        self.top_line = None

    def mouse_handler(self, mouse_event: MouseEvent) -> NotImplementedType | None:
        kind = mouse_event.event_type
        left = mouse_event.button == MouseButton.LEFT
        if kind == MouseEventType.SCROLL_UP:
            self.scroll(-3)
        elif kind == MouseEventType.SCROLL_DOWN:
            self.scroll(3)
        elif kind == MouseEventType.MOUSE_DOWN and left:
            self.anchor = self.focus = self.position(mouse_event)
            self.dragging = True
        elif kind == MouseEventType.MOUSE_MOVE and left and self.dragging:
            # Dragging on the first or last row scrolls, so a selection can grow past the screen.
            if mouse_event.position.y <= 0:
                self.scroll(-1)
            elif mouse_event.position.y >= self.viewport_height - 1:
                self.scroll(1)
            self.focus = self.position(mouse_event)
        elif kind == MouseEventType.MOUSE_UP and left:
            if self.dragging:
                self.focus = self.position(mouse_event)
                self.dragging = False
                if self.selection() is not None:
                    text = self.selected_text()
                    if text and self.on_copy is not None:
                        self.on_copy(text)
                    return None
            self.clear_selection()
            line = self.visible_start + mouse_event.position.y

            for start, end, target, flag in self.group_headers:
                if start <= line < end:
                    self.activate(target, flag)
                    return None

            return NotImplemented
        else:
            return NotImplemented
        return None

    def create_content(self, width: int, height: int | None) -> UIContent:
        lines = transcript_lines(
            self.get_entries(),
            max(1, width),
            max(1, height or 1),
            group_headers=self.group_headers,
            subagents=self.get_subagents(),
        ) + [[]]
        if width != self.width:
            # Lines rewrap at a new width, so old positions no longer point at the same text.
            self.clear_selection()
            self.width = width
        self.lines = lines
        self.line_count = len(lines)
        self.viewport_height = max(1, height or 1)
        self.scroll(0)
        index = self.focused_index()
        if index is None:
            self.focused_row = None
        focused_line = self.group_headers[index][0] if index is not None else None
        if focused_line is not None:
            top = (
                self.top_line
                if self.top_line is not None
                else max(0, self.line_count - self.viewport_height)
            )
            if focused_line < top:
                self.top_line = focused_line
            elif focused_line >= top + self.viewport_height:
                self.top_line = focused_line - self.viewport_height + 1
        start = self.top_line
        if start is None:
            start = max(0, self.line_count - self.viewport_height)

        self.visible_start = start
        visible_count = min(self.viewport_height, self.line_count - start)

        def get_line(line_number: int) -> StyleAndTextTuples:
            line = start + line_number
            if line == focused_line:
                return [
                    (fragment[0] + " reverse", fragment[1]) for fragment in lines[line]
                ]
            columns = self.selected_columns(line)
            if columns is None:
                return lines[line]
            return [
                (f"{style} reverse" if inside else style, text)
                for inside, style, text in cells_between(lines[line], *columns)
            ]

        return UIContent(
            get_line=get_line,
            line_count=visible_count,
            cursor_position=Point(x=0, y=max(0, visible_count - 1)),
            show_cursor=False,
        )


def format_tool_group_summary(entries: Sequence[ToolEntry]) -> str:
    counts = {
        "running": 0,
        "finished": 0,
        "failed": 0,
        "interrupted": 0,
    }

    for entry in entries:
        status = entry["status"]
        counts[status] += 1
    total = len(entries)
    label = "tool call" if total == 1 else "tool calls"
    parts = [f"{total} {label}"]

    for status, count in counts.items():
        if count > 0:
            parts.append(f"{count} {status}")

    return " · ".join(parts)


def is_tool_group_active(grouped_entries: Sequence[GroupedEntry], index: int) -> bool:
    next = index + 1
    if next >= len(grouped_entries):
        return False

    next_entry = grouped_entries[next]

    return next_entry["role"] == "notice" and next_entry.get("transient", False)
