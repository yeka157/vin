"""Sessions from other coding agents: listing them and importing one as a Vin session."""

from compression import zstd
from pathlib import Path

from vin.agent import SUMMARY_PREFIX
from vin.sessions.claude_code import claude_code_history, claude_code_sessions
from vin.sessions.codex import codex_history, codex_sessions
from vin.sessions.records import new_session
from vin.sessions.storage import save_session
from vin.sessions.transcript import encode_transcript
from vin.types.data import is_list, is_record
from vin.types.history import History
from vin.types.sessions import ForeignSession, SessionRecord
from vin.types.transcript import TranscriptEntry

SOURCE_NAMES = {"claude_code": "Claude Code", "codex": "Codex"}


def import_key(session: ForeignSession) -> str:
    return f"{session['source']}:{session['id']}"


def foreign_sessions(project_dir: Path) -> list[ForeignSession]:
    return sorted(
        claude_code_sessions(project_dir) + codex_sessions(project_dir),
        key=lambda session: session["updated_at"],
        reverse=True,
    )


def _transcript(history: History) -> list[TranscriptEntry]:
    entries: list[TranscriptEntry] = []
    for item in history:
        content = item.get("content")
        if (
            item.get("role") == "user"
            and isinstance(content, str)
            and not content.startswith(SUMMARY_PREFIX)
        ):
            entries.append({"role": "user", "content": content})
        elif item.get("type") == "message" and is_list(content):
            texts = [part.get("text") for part in content if is_record(part)]
            text = "".join(text for text in texts if isinstance(text, str))
            if text:
                entries.append({"role": "assistant", "content": text})

    return entries


def import_session(project_dir: Path, session: ForeignSession) -> SessionRecord:
    path = Path(session["path"])
    try:
        history = (
            claude_code_history(path, project_dir)
            if session["source"] == "claude_code"
            else codex_history(path)
        )
    except (EOFError, zstd.ZstdError) as error:
        raise RuntimeError(f"Could not read that session: {error}") from None

    if not history:
        raise RuntimeError("That session has nothing to import.")
    record = new_session(project_dir, session["title"])
    record["messages"] = history
    record["transcript"] = encode_transcript(_transcript(history))
    record["imported_from"] = import_key(session)
    _ = save_session(project_dir, record)
    return record
