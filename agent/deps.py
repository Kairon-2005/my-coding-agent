"""
Composite agent dependencies: the agent now needs both ReadFileState (for the file tools)
and TasksStore (for the task tools), so they are bundled into one object and injected
together through RunContext.
"""
from dataclasses import dataclass

from background_jobs import Job, JobRegistry
from file_history import FileHistory
from tasks_store import TasksStore

from .file_state import ReadFileState


@dataclass
class AgentDeps:
    read_file_state: ReadFileState
    # The background memory agent's fork only mounts the file tools and does not need
    # a TasksStore, so None is allowed
    tasks_store: TasksStore | None
    # File checkpoints; the file-writing tools use it to back up content before a change.
    # Defaults to None so memory files written by the background fork stay out of rewind scope
    file_history: FileHistory | None = None
    # Background job registry, used by the shell tool's background mode and by job_kill;
    # not mounted on the background memory fork
    job_registry: JobRegistry | None = None
    # Only set on sub agent runs: points at that agent's own job, used to identify the
    # requester when an approval request bubbles up to the user
    subagent_job: Job | None = None
