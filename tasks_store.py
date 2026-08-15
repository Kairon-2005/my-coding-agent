"""
Task persistence layer: each task is a standalone JSON file under
~/.my-claude-code/tasks/<session_id>/<id>.json.
A .highwatermark file guards "the largest id ever allocated", so deleted ids are never reused.

All state is read into memory once in __init__; mutations write to disk and update memory
together, and list()/get() never touch the disk again.
The TUI panel calls list() on every spinner tick (~100ms), which without caching would mean
hitting the disk every frame.

Single-process use: mutations take no file lock, so two processes modifying the same
session_id's directory would race.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterator, Literal


# Only these 3 statuses are ever persisted; 'deleted' is a pseudo-status signal on update that
# triggers a deletion and is never written to a file
TaskStatus = Literal["pending", "in_progress", "completed"]


@dataclass
class Task:
    id: str
    subject: str
    description: str
    active_form: str | None = None
    status: TaskStatus = "pending"
    blocks: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)


_HIGHWATERMARK = ".highwatermark"


def _data_root() -> Path:
    return Path.home() / ".my-claude-code"


class TasksStore:
    """
    File-based task storage isolated per session_id. It exposes create / list / get / update /
    delete; every mutation writes through to disk, so a later /resume can restore past tasks.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.dir = _data_root() / "tasks" / session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        # __init__ loads every task on disk into the _tasks cache at once; list/get/update/delete
        # then work from memory and write through to disk
        self._tasks: dict[str, Task] = {}
        for path in self._json_paths():
            try:
                task = Task(**json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, TypeError):
                continue
            self._tasks[task.id] = task
        # Likewise, the highwatermark is read once and create/delete maintain the integer in
        # memory
        self._highwatermark = self._read_highwatermark()

    # ---------- Public API ----------

    def create(self, subject: str, description: str, active_form: str | None = None) -> str:
        # id = max(all current ids, the historical maximum) + 1, so a deleted id is never reused
        current_max = max((int(tid) for tid in self._tasks), default=0)
        next_id = max(current_max, self._highwatermark) + 1
        task = Task(
            id=str(next_id),
            subject=subject,
            description=description,
            active_form=active_form,
        )
        self._tasks[task.id] = task
        self._write(task)
        return task.id

    def list(self) -> list[Task]:
        # Returned in ascending numeric id order, so the UI panel and the task_list tool output
        # agree; served from the in-memory dict without touching the disk
        return sorted(self._tasks.values(), key=lambda t: int(t.id))

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def update(self, task_id: str, **fields) -> Task:
        # add_blocks / add_blocked_by have append semantics and are handled separately; the rest
        # of the fields are overwritten in one go with dataclasses.replace, which gives type
        # checking for free
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"task #{task_id} not found")
        add_blocks = fields.pop("add_blocks", None)
        add_blocked_by = fields.pop("add_blocked_by", None)
        new_blocks = list(dict.fromkeys(task.blocks + list(add_blocks))) if add_blocks else task.blocks
        new_blocked_by = list(dict.fromkeys(task.blocked_by + list(add_blocked_by))) if add_blocked_by else task.blocked_by
        updated = replace(task, **fields, blocks=new_blocks, blocked_by=new_blocked_by)
        self._tasks[task_id] = updated
        self._write(updated)
        return updated

    def delete(self, task_id: str) -> None:
        if task_id not in self._tasks:
            raise KeyError(f"task #{task_id} not found")
        # Before deleting, raise the highwatermark to the current maximum id so the next create
        # does not hand out an id that has already been used
        current_max = max((int(tid) for tid in self._tasks), default=0)
        if current_max > self._highwatermark:
            self._highwatermark = current_max
            self._write_highwatermark(self._highwatermark)
        del self._tasks[task_id]
        self._task_path(task_id).unlink()

    # ---------- Internal helpers ----------

    def _json_paths(self) -> Iterator[Path]:
        # Factored out for __init__ to reuse; only picks *.json, filtering out hidden files like
        # .highwatermark
        for path in self.dir.iterdir():
            if path.suffix == ".json" and not path.name.startswith("."):
                yield path

    def _task_path(self, task_id: str) -> Path:
        return self.dir / f"{task_id}.json"

    def _highwatermark_path(self) -> Path:
        return self.dir / _HIGHWATERMARK

    def _read_highwatermark(self) -> int:
        path = self._highwatermark_path()
        if not path.exists():
            return 0
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return 0

    def _write_highwatermark(self, value: int) -> None:
        self._highwatermark_path().write_text(str(value), encoding="utf-8")

    def _write(self, task: Task) -> None:
        self._task_path(task.id).write_text(
            json.dumps(asdict(task), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
