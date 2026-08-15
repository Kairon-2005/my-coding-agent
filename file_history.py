"""
File checkpoints: record a checkpoint for the tracked files on every user input, so /rewind can
take both the code and the conversation back to some point in the past.

There are two recording moments: track_edit runs the first time a tool touches a file and backs
its pre-change content up as v1; make_checkpoint runs on every user input and stores a new
version of each tracked file whose content has changed.

When rewinding to a checkpoint: files recorded in that checkpoint are restored to the
corresponding version; tracked files not recorded in it are rewound to their v1 (the state
before they were first touched); a v1 of None means "did not exist at the time", so rewinding
deletes it.

The backup files live in file-history/<session_id>/ next to the session file, and checkpoint
metadata is persisted in checkpoints.json, so past checkpoints still work after /resume
restores a session. Files changed by run_command are not in tracking scope.
"""
import difflib
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import session


@dataclass
class Checkpoint:
    """
    A checkpoint, created before the user's input enters the conversation history.
    """
    # The length of the conversation history at checkpoint time; rewinding the conversation is
    # truncating to this index
    history_index: int
    # The user's input verbatim, put back into the input box after a rewind; truncated only when
    # listed
    prompt: str
    timestamp: float
    # path -> the version number of that file at checkpoint time
    backups: dict = field(default_factory=dict)


@dataclass
class FileChange:
    """
    A change to one file: the path, what happened, and the line counts added and removed.
    """
    path: str
    # In a rewind plan: restore (restore to the target version) / delete (the target version
    # does not exist, so delete). In per-turn change statistics: create / edit / delete
    action: str
    insertions: int
    deletions: int


def _count_diff(current, target) -> tuple:
    """
    Count the lines added and removed by rewinding from current back to target.
    """
    cur = (current or b"").decode("utf-8", "replace").splitlines()
    tgt = (target or b"").decode("utf-8", "replace").splitlines()
    insertions = deletions = 0
    matcher = difflib.SequenceMatcher(None, cur, tgt, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            deletions += i2 - i1
        if tag in ("replace", "insert"):
            insertions += j2 - j1
    return insertions, deletions


class FileHistory:
    """
    Session-level file checkpoint storage: version backups on disk, the checkpoint list in
    checkpoints.json.
    """

    def __init__(self, session_id: str):
        self.dir = session.project_dir() / "file-history" / session_id
        # The checkpoint list, oldest first
        self.checkpoints: list[Checkpoint] = []
        # path -> the list of backup filenames per version; index i corresponds to version i+1.
        # None means the file did not exist at that version
        self.versions: dict[str, list] = {}
        self._load()

    # -- Recording --

    def track_edit(self, path: str) -> None:
        """
        Called before a tool writes a file: the first time this file is touched, back its
        pre-change content up as v1.
        """
        path = os.path.abspath(path)
        if path in self.versions:
            return
        self.versions[path] = [self._backup(path, 1)]
        self._save()

    def make_checkpoint(self, history_index: int, prompt: str) -> None:
        """
        Create a checkpoint on user input: store a new version of each tracked file whose
        content has changed.
        A checkpoint is recorded even when there are no tracked files, because rewinding the
        conversation needs it.
        """
        backups = {}
        for path, names in self.versions.items():
            latest = len(names)
            if self._current(path) != self._read_version(path, latest):
                names.append(self._backup(path, latest + 1))
            backups[path] = len(names)
        self.checkpoints.append(
            Checkpoint(history_index, prompt, time.time(), backups)
        )
        self._save()

    # -- Rewinding --

    def diff_stats(self, cp: Checkpoint) -> list:
        """
        A read-only execution plan for the rewind: one FileChange per file that would be
        touched; files whose content is unchanged do not make the list.
        This is the cumulative difference between the current on-disk state and the checkpoint.
        """
        plan = []
        for path in self.versions:
            target = self._content_at(cp, path)
            current = self._current(path)
            if target == current:
                continue
            action = "delete" if target is None else "restore"
            insertions, deletions = _count_diff(current, target)
            plan.append(FileChange(path, action, insertions, deletions))
        return plan

    def turn_stats(self, cp: Checkpoint) -> list:
        """
        The file changes produced by the conversation turn this checkpoint opened: compared
        against the next checkpoint, or against the current on-disk state for the most recent
        checkpoint.
        """
        index = self.checkpoints.index(cp)
        nxt = self.checkpoints[index + 1] if index + 1 < len(self.checkpoints) else None
        changes = []
        for path in self.versions:
            before = self._content_at(cp, path)
            after = self._content_at(nxt, path) if nxt else self._current(path)
            if before == after:
                continue
            if before is None:
                action = "create"
            elif after is None:
                action = "delete"
            else:
                action = "edit"
            insertions, deletions = _count_diff(before, after)
            changes.append(FileChange(path, action, insertions, deletions))
        return changes

    def rewind_files(self, cp: Checkpoint) -> list:
        """
        Apply the execution plan to disk and return the list of FileChanges actually carried out.
        """
        plan = self.diff_stats(cp)
        for change in plan:
            if change.action == "delete":
                os.remove(change.path)
            else:
                # copy2 brings the file permissions back from the backup as well
                version = self._target_version(cp, change.path)
                name = self.versions[change.path][version - 1]
                shutil.copy2(self.dir / name, change.path)
        return plan

    def drop_from(self, cp: Checkpoint) -> None:
        """
        After the conversation is rewound, every checkpoint from this one onward points at
        messages that no longer exist, so discard the lot.
        """
        self.checkpoints = self.checkpoints[: self.checkpoints.index(cp)]
        self._save()

    # -- Internal helpers --

    def _target_version(self, cp: Checkpoint, path: str) -> int:
        # The checkpoint has no record of this file, meaning it was first modified after the
        # checkpoint, so rewind to v1
        return cp.backups.get(path, 1)

    def _content_at(self, cp: Checkpoint, path: str):
        # A file's content at checkpoint time; None means it did not exist then
        return self._read_version(path, self._target_version(cp, path))

    def _backup(self, path: str, version: int):
        """
        Copy the file's current content into the backup directory and return the backup
        filename; returns None when the file does not exist.
        """
        if not os.path.exists(path):
            return None
        digest = hashlib.sha256(path.encode()).hexdigest()[:16]
        name = f"{digest}@v{version}"
        self.dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, self.dir / name)
        return name

    def _read_version(self, path: str, version: int):
        # Read the content of one backed-up version; always bytes, so non-text files work too
        name = self.versions[path][version - 1]
        return None if name is None else (self.dir / name).read_bytes()

    def _current(self, path: str):
        try:
            return Path(path).read_bytes()
        except FileNotFoundError:
            return None

    # -- Persistence --

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        data = {
            "checkpoints": [asdict(s) for s in self.checkpoints],
            "versions": self.versions,
        }
        (self.dir / "checkpoints.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _load(self) -> None:
        # When resuming a session, rebuild the checkpoints from checkpoints.json; a new session
        # has no such file and starts from scratch
        path = self.dir / "checkpoints.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.checkpoints = [Checkpoint(**s) for s in data["checkpoints"]]
        self.versions = data["versions"]
