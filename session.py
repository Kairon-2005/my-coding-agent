"""
Session persistence: write the conversation history out as a jsonl file, and support scanning
and restoring past sessions.
"""
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_core import to_jsonable_python

# The root directory for all session records
STORAGE_ROOT = Path.home() / ".my-claude-code" / "projects"


def sanitize_path(path: str) -> str:
    """
    Encode a project's absolute path into a valid directory name: every non-alphanumeric
    character becomes a -
    """
    return re.sub(r"[^a-zA-Z0-9]", "-", path)


def project_dir() -> Path:
    """
    The session storage directory for the current project (working directory).
    """
    return STORAGE_ROOT / sanitize_path(str(Path.cwd()))


def new_session_id() -> str:
    return str(uuid.uuid4())


def session_file(session_id: str) -> Path:
    return project_dir() / f"{session_id}.jsonl"


def append_messages(session_id: str, messages) -> None:
    """
    Append this turn's new messages to the end of the session file, one per line.
    """
    path = session_file(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for msg in messages:
            f.write(json.dumps(to_jsonable_python(msg), ensure_ascii=False) + "\n")


def rewrite_messages(session_id: str, messages) -> None:
    """
    Rewrite the session file wholesale from the in-memory conversation history; used to persist
    a truncated conversation after /rewind.
    A full rewrite treats memory as the source of truth, rather than relying on the on-disk line
    count matching the in-memory entries one for one.
    """
    path = session_file(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for msg in messages:
            f.write(json.dumps(to_jsonable_python(msg), ensure_ascii=False) + "\n")


def archive_session(session_id: str) -> Path:
    """
    Archive before compaction rewrites the session file: copy the current session file into the
    compact-history/ subdirectory and return the archive path.
    The archive preserves the complete pre-compaction transcript, which the model can go back
    and read when the summary is not enough.
    It lives in a subdirectory to stay out of list_sessions()'s *.jsonl scan, so archives never
    show up in the /resume list.
    """
    archive_dir = project_dir() / "compact-history"
    archive_dir.mkdir(parents=True, exist_ok=True)
    path = archive_dir / f"{session_id}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    shutil.copy2(session_file(session_id), path)
    return path


def load_history(session_id: str) -> list:
    """
    Read the whole session file, turning each JSON line back into the SDK's message objects.
    """
    lines = session_file(session_id).read_text(encoding="utf-8").splitlines()
    return ModelMessagesTypeAdapter.validate_python(
        [json.loads(line) for line in lines]
    )


def first_prompt(path: Path) -> str:
    """
    Find the first genuine user input from the start of the file, to use as this session's
    summary.
    Recalled memories, @ references and job notifications may come before it, so skip
    system-reminder / task-notification / monitor-event content and read a few more lines when
    necessary.
    """
    with open(path, encoding="utf-8") as f:
        for _ in range(20):
            line = f.readline()
            if not line:
                break
            msg = json.loads(line)
            for part in msg.get("parts", []):
                if part.get("part_kind") != "user-prompt":
                    continue
                content = str(part.get("content", ""))
                if content.startswith(("<system-reminder>", "<task-notification>", "<monitor-event>")):
                    continue
                return content
    return "(empty session)"


def list_sessions() -> list:
    """
    Scan every session file of the current project and return a list of
    (session_id, modification time, first user input), newest first.
    """
    if not project_dir().exists():
        return []
    files = sorted(
        project_dir().glob("*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [
        (p.stem, datetime.fromtimestamp(p.stat().st_mtime), first_prompt(p))
        for p in files
    ]
