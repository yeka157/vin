from typing import cast
from vin.types.data import Pathish
from vin.types.history import History
from vin.types.sessions import SessionRecord
from vin.types.transcript import TranscriptEntry

from copy import deepcopy

from rich.text import Text
from vin.sessions.records import validate_session
from vin.sessions.transcript import decode_transcript


def restore_session(record: SessionRecord, project_dir: Pathish) -> tuple[History, list[TranscriptEntry]]:
    validate_session(record, project_dir)

    messages = deepcopy(record["messages"])
    transcript = cast(list[TranscriptEntry], decode_transcript(deepcopy(record["transcript"])))

    if record["active_turn"] is not None:
        if record["active_turn"]["tools_used"]:
            saved = record['active_turn'].get('history')
            if saved:
                from vin.agent import close_open_calls
                messages = close_open_calls(deepcopy(saved))
                messages.append({"role": "assistant", "content": "Turn interrupted after tool use. Changes may already exist; read relevant files before retrying."})
            else:
                messages.extend(
                    [
                        {
                            "role": "user",
                            "content": record["active_turn"]["prompt"],
                        },
                        {
                            "role": "assistant",
                            "content": (
                                "Turn interrupted after tool use. "
                                "Changes may already exist; read relevant "
                                "files before retrying."
                            ),
                        },
                    ]
                )
        for entry in reversed(transcript):
            if entry["role"] == "user":
                break

            if entry["role"] == "assistant" and entry.get("streaming", False):
                entry["streaming"] = False
            elif entry["role"] == "tool" and entry["status"] == "running":
                entry["status"] = "interrupted"
                label = entry.get("label")
                if not label:
                    label = f"{entry['name']} {entry.get('detail', '')}".strip()
                entry["content"] = Text(f"● {label} · interrupted", style="yellow")
        transcript.append(
            {
                "role": "notice",
                "content": Text("Previous turn was interrupted.", style="yellow"),
            }
        )

    return messages, transcript
