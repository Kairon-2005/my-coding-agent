"""
readFileState: session-level state shared by read_file / edit_file / write_file.
Each session holds its own instance, injected into the tools as a dependency; /new and
/resume swap in a brand new one.
For every file it records whether it has been read, what was read, and the mtime at the
moment of reading.
"""
import os


class ReadFileState:
    """
    Holds the read state for one session. edit_file and write_file both consult it before
    touching a file: no edits to a file that was never read, and no edits to a file that
    someone else changed after it was read.
    """

    def __init__(self):
        # absolute path -> {"content": what was read, "timestamp": mtime at read time,
        # "offset"/"limit": the range that was read}
        self._state: dict = {}

    def record(self, path: str, content: str, offset: int | None = None, limit: int | None = None) -> None:
        """
        Register a file: store the content just read, the file's mtime right now, and the
        range that was read (offset/limit).
        read_file passes a non-None offset; edit_file / write_file do not (leaving None),
        marking the entry as a whole-file registration that dedup skips. That is how the
        two sources are told apart.
        """
        self._state[os.path.abspath(path)] = {
            "content": content,
            "timestamp": os.path.getmtime(path),
            "offset": offset,
            "limit": limit,
        }

    def get(self, path: str):
        """
        Look up a file's registration; returns None if it was never read.
        """
        return self._state.get(os.path.abspath(path))

    def paths(self) -> list[str]:
        """
        Every registered absolute path, in first-read order.
        """
        return list(self._state)

    def stale_paths(self) -> list[str]:
        """
        Return the absolute paths of files whose on-disk mtime is newer than the recorded
        read time — that is, files modified by something outside this process after being
        read.
        The model's own edit_file / write_file refresh the timestamp via record(), so its
        own changes never show up here.
        """
        stale = []
        for path, record in self._state.items():
            # The file may have been deleted; if getmtime raises, skip it rather than
            # treating it as modified
            try:
                if os.path.getmtime(path) > record["timestamp"]:
                    stale.append(path)
            except OSError:
                continue
        return stale
