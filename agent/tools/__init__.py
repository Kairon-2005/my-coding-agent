"""
Tools subpackage, split by responsibility: file (read/write files) / shell (run commands and
background jobs) / monitor (watch a command and turn its output into an event stream) /
tasks (task list management) / ask_user (ask the user a question).

External code only needs:
- TOOLS: the list of tools registered with the Agent
- read_and_register: reused by mentions.py to disguise an @ reference as a read_file call and
  slip it into the conversation history
"""
from pydantic_ai import Tool

# Import shell explicitly to trigger the module-level permissions.register_self_check side
# effect: run_command's dangerous-pattern self check has to be mounted at import time, or
# dangerous commands would sail straight through in default mode
from . import shell as _shell  # noqa: F401
from .agents import run_agent
from .ask_user import ask_user_question
from .file import read_and_register, read_file, edit_file, write_file
from .monitor import monitor
from .shell import job_kill, run_command
from .tasks import task_create, task_get, task_list, task_update

# edit_file and write_file are marked sequential=True: multiple file-modifying calls in the
# same turn must run serially, otherwise they would write concurrently from the same stale
# snapshot and overwrite each other (exactly the concurrency problem readFileState + mtime
# exists to prevent).
# task_update is marked sequential=True too: repeatedly modifying the same task within one
# turn would concurrently overwrite from the same stale snapshot (the store has no locking)
TOOLS = [
    read_file,
    Tool(edit_file, sequential=True),
    Tool(write_file, sequential=True),
    run_command,
    monitor,
    job_kill,
    run_agent,
    task_create,
    task_list,
    task_get,
    Tool(task_update, sequential=True),
    ask_user_question,
]

__all__ = ["TOOLS", "read_and_register"]
