"""
@ file references: parse the @path entries out of the user's input, read each one, and disguise
it as a read_file tool call slipped into the conversation history, so the model believes it has
already read the file. The read-before-write check then passes and it can edit immediately.
"""
import os
import re
import subprocess
import uuid

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)

from agent.file_state import ReadFileState
from agent.tools import read_and_register

# Match @ references: the @ must be preceded by the start of the line or whitespace, so an
# email address like foo@bar.com is not mistaken for a reference.
# After the @ comes a run of characters common in paths (letters, digits, underscore, dot,
# slash, backslash, hyphen, tilde); it stops at a space or CJK punctuation so the rest of the
# sentence is not swallowed.
# Only the simplest @path form is supported: no quoted paths, line ranges, @agent, etc.
AT_MENTION_RE = re.compile(r"(?:^|\s)@([\w./~\\\-]+)")


def extract_at_mentions(text: str) -> list[str]:
    """
    Pull every @path out of the user's input, deduplicated and in order of appearance.
    """
    seen = []
    for match in AT_MENTION_RE.finditer(text):
        path = match.group(1)
        if path not in seen:
            seen.append(path)
    return seen


def build_mention_messages(paths: list[str], state: ReadFileState) -> list:
    """
    Read every @-referenced file and forge a matching read_file tool_call + tool_return pair for
    it, returning the list of messages to slip into the history.
    read_and_register registers the file in readFileState along the way, exactly as a real
    read_file call would, so a later edit_file is not blocked.
    """
    messages = []
    for path in paths:
        abs_path = os.path.abspath(os.path.expanduser(path))
        # Skip paths that do not exist and directories, to keep things simple
        if not os.path.isfile(abs_path):
            continue
        try:
            numbered = read_and_register(state, abs_path)
        except (OSError, UnicodeDecodeError):
            continue

        # The tool_call and tool_return must be paired by the same id for the model to recognise
        # them as one complete call
        call_id = "mention_" + uuid.uuid4().hex[:8]
        # An assistant message pretending the model itself made the read_file call
        messages.append(
            ModelResponse(
                parts=[ToolCallPart(tool_name="read_file", args={"path": abs_path}, tool_call_id=call_id)]
            )
        )
        # A tool return message whose content is the numbered file body, identical to what an
        # actual read_file run would return
        messages.append(
            ModelRequest(
                parts=[ToolReturnPart(tool_name="read_file", content=numbered, tool_call_id=call_id)]
            )
        )
    return messages


# Common noise directories skipped while walking: dependencies, caches and build output, which
# are pointless as file candidates.
# There is no .gitignore to lean on while walking, so a fixed blocklist skips these common
# deps/cache/build directories
IGNORED_DIRS = {"__pycache__", "node_modules", "venv", "dist", "build", "target"}


def list_candidate_files() -> list[str]:
    """
    The candidate file list for @ completion. Prefers git ls-files (fast, and automatically
    skips .gitignored files); falls back to walking the directory outside a git repo.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files"], capture_output=True, text=True, timeout=2
        )
        tracked = result.stdout.splitlines() if result.returncode == 0 else []
        # Use the tracked files if we got any; an empty list (not a git repo, or nothing added
        # yet) falls back to walking the directory
        if tracked:
            return tracked
    except (OSError, subprocess.SubprocessError):
        pass

    # Fall back to walking the current directory, skipping hidden directories (.git, .venv and
    # the like) and the noise directories on the blocklist
    files = []
    for root, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in IGNORED_DIRS]
        for name in names:
            files.append(os.path.relpath(os.path.join(root, name)))
    return files
