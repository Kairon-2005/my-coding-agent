"""
File tools: read_file / edit_file / write_file, plus the shared read_and_register helper.

read_file registers the file in the session's readFileState once it is read; edit_file and
write_file check that registration before modifying a file. Neither an unread file nor a file
changed since it was read gets through, which stops "editing from hallucination" and
"clobbering someone else's changes" at the root.

readFileState is injected as a dependency through RunContext, so each session has its own
independent copy.
"""
import os

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry

from ..deps import AgentDeps
from ..file_state import ReadFileState

# How many lines to read at most when no limit is given; anything beyond is truncated with a
# hint telling the model to continue with offset
DEFAULT_MAX_LINES = 2000


def _with_line_numbers(content: str, start_line: int = 1) -> str:
    """
    Prefix every line with its line number, in a format similar to cat -n: right-aligned
    number + a tab + the original line.
    The model locates code by line number, which is what lets edit_file's old_string line up.
    start_line is the number of the first line; when reading a slice it equals offset, so the
    numbers match the file.
    """
    lines = content.splitlines()
    if not lines:
        return "(empty file)"
    # Compute the alignment width from the largest line number in this slice (when reading a
    # slice the numbering starts at start_line, not necessarily at 1)
    width = len(str(start_line + len(lines) - 1))
    return "\n".join(f"{i:>{width}}\t{line}" for i, line in enumerate(lines, start_line))


def read_and_register(state: ReadFileState, path: str, offset: int = 1, limit: int | None = None) -> str:
    """
    Read a file, slice it by offset/limit, register it in readFileState, and return the
    numbered content.
    Both the read_file tool and @ reference injection call this, so a file pulled in via @
    looks exactly like a file the model read itself as far as readFileState is concerned.
    """
    # 1. Read the whole file
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # 2. Slice by offset/limit: with no limit, take at most DEFAULT_MAX_LINES lines
    all_lines = content.splitlines()
    total = len(all_lines)
    start = offset - 1
    if start >= total and total > 0:
        return f"Warning: the file only has {total} lines but offset is {offset}, so there is nothing to read"
    end = start + limit if limit is not None else start + DEFAULT_MAX_LINES
    selected = all_lines[start:end]
    selected_content = "\n".join(selected)
    truncated = limit is None and end < total

    # 3. Register in the session's readFileState: store the raw sliced content (without line
    # numbers) and the current mtime
    state.record(path, selected_content, offset=offset, limit=limit)

    # 4. What goes back to the model is the numbered version; if it was truncated, append a
    # hint
    result = _with_line_numbers(selected_content, start_line=offset)
    if truncated:
        result += f"\n\n(The file has {total} lines in total; {total - end} lines are not shown. Continue reading with offset={end + 1})"
    return result


def read_file(ctx: RunContext[AgentDeps], path: str, offset: int = 1, limit: int | None = None) -> str:
    """
    Read a file's contents, with line numbers in the output (similar to cat -n).
    For large files use offset and limit to read in slices rather than all at once.
    When you later edit with edit_file, do not include the line-number prefix in old_string or
    new_string.

    Args:
        path: absolute path of the file to read
        offset: which line to start from, 1-based (default 1 = start of file)
        limit: how many lines to read; if omitted, reads at most DEFAULT_MAX_LINES lines
    """
    # 1. Dedup: an entry exists in readFileState, came from read_file (offset is not None),
    # covers the same range, and the mtime is unchanged -> skip
    state = ctx.deps.read_file_state
    record = state.get(path)
    if record is not None and record.get("offset") is not None:
        if record["offset"] == offset and record["limit"] == limit:
            try:
                if os.path.getmtime(path) <= record["timestamp"]:
                    return "The file has not changed; refer to the result of the previous read_file instead of reading it again"
            except FileNotFoundError:
                pass

    # 2. Reading and registering both go through read_and_register; exceptions are converted
    # into ModelRetry here so the model gets the feedback
    try:
        return read_and_register(state, path, offset, limit)
    except FileNotFoundError:
        raise ModelRetry(f"The file {path} does not exist; check the path or pick another file")
    except PermissionError:
        raise ModelRetry(f"No permission to read {path}; pick a readable file instead")
    except IsADirectoryError:
        raise ModelRetry(f"{path} is a directory; specify a file inside it")
    except UnicodeDecodeError:
        return f"Error: {path} is not a text file and cannot be read"


def edit_file(ctx: RunContext[AgentDeps], path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """
    Replace an exact string in a file, sending only the changed fragment to save tokens.
    You must read the file with read_file before editing, or this errors out.
    Prefer edit_file over write_file when modifying an existing file.
    old_string must match uniquely in the file; when it matches in several places, add context
    to make it unique, or pass replace_all=true to replace them all.
    Do not include read_file's line-number prefix in old_string or new_string.

    Args:
        path: path of the file to edit
        old_string: the original fragment to replace; must match the file character for
            character (without line-number prefixes)
        new_string: the replacement content
        replace_all: whether to replace every match; by default only the single unique match
            is replaced
    """
    # 1. No-op: nothing would change, so reject it outright
    if old_string == new_string:
        raise ModelRetry("old_string and new_string are identical, so this edit would change nothing")

    # 2. Read before write: no registration in readFileState means the model wants to edit
    # something it never read, so send it back to read first
    state = ctx.deps.read_file_state
    record = state.get(path)
    if record is None:
        raise ModelRetry(f"You have not read {path} yet; read it with read_file first and edit based on its real content")

    # 3. mtime guard against clobbering: the file changed after it was read, so editing from
    # the old content would overwrite someone else's changes — send it back to re-read
    try:
        current_mtime = os.path.getmtime(path)
    except FileNotFoundError:
        raise ModelRetry(f"{path} no longer exists and cannot be edited")
    if current_mtime > record["timestamp"]:
        raise ModelRetry(f"{path} was modified after you read it; read_file again to get the latest content before editing")

    # 4. Uniqueness check: count occurrences of old_string in the content snapshot taken at
    # read time. Zero means there is nothing to change; more than one without replace_all
    # makes it ambiguous which one to change
    snapshot = record["content"]
    count = snapshot.count(old_string)
    if count == 0:
        raise ModelRetry("old_string was not found in the file; check the original against the read_file output")
    if count > 1 and not replace_all:
        raise ModelRetry(
            f"old_string appears {count} times in the file; add context to make it unique, or pass replace_all=true to replace them all"
        )

    # 5. All checks passed, so re-read the latest content from disk before replacing: the
    # permission approval sits between validation and the write, and the file may change while
    # it is pending, so the write is based on the latest content on disk
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # 6. A plain string replacement. The red/green diff in the terminal is only a display; what
    # actually gets written is the complete post-replacement content
    if replace_all:
        updated = content.replace(old_string, new_string)
    else:
        updated = content.replace(old_string, new_string, 1)

    # 7. Before writing, back the pre-change content up into the file checkpoint so /rewind has
    # something to restore
    if ctx.deps.file_history:
        ctx.deps.file_history.track_edit(path)

    # 8. Write the whole thing back to disk, then refresh the registration with the new content
    # and new mtime
    with open(path, "w", encoding="utf-8") as f:
        f.write(updated)
    state.record(path, updated)
    return f"Edited {path} ({count if replace_all else 1} replacement(s))"


def write_file(ctx: RunContext[AgentDeps], path: str, content: str) -> str:
    """
    Write content to a file wholesale; an existing file is overwritten.
    You must have read an existing file with read_file before overwriting it, or this errors
    out.
    Prefer edit_file for modifying an existing file (sending only the changed fragment saves
    tokens); use write_file only to create a new file or rewrite one wholesale.
    """
    # Overwriting an existing file follows the same read-before-write constraint as edit_file,
    # to avoid wholesale-overwriting content that was never read
    state = ctx.deps.read_file_state
    if os.path.exists(path):
        record = state.get(path)
        if record is None:
            raise ModelRetry(f"{path} already exists; read it with read_file before overwriting so you do not delete content by accident")
        if os.path.getmtime(path) > record["timestamp"]:
            raise ModelRetry(f"{path} was modified after you read it; read_file again before overwriting")
    # Before writing, back the pre-change state up into the file checkpoint
    if ctx.deps.file_history:
        ctx.deps.file_history.track_edit(path)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    except FileNotFoundError:
        raise ModelRetry(f"The directory does not exist, so {path} could not be written; pick a directory that exists")
    except PermissionError:
        raise ModelRetry(f"No permission to write {path}; pick a writable path instead")
    except OSError as e:
        return f"Error: failed to write {path} ({e})"
    # Newly written content is registered in readFileState too, so a follow-up edit does not
    # require another read
    state.record(path, content)
    return f"Wrote {path}"
