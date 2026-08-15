"""
Task tools: task_create / task_list / task_get / task_update. All four operate on the
underlying file-based TasksStore through ctx.deps.tasks_store.

The model uses them to break a multi-step job into pending tasks, flip the one it is working
on to in_progress, and flip it to completed when done.
"""
from dataclasses import asdict
from typing import Literal

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry

from ..deps import AgentDeps

# The tool layer accepts 4 status literals: the first 3 are really persisted, while 'deleted'
# is a pseudo-status signal that routes to store.delete() and removes the file
TaskUpdateStatus = Literal["pending", "in_progress", "completed", "deleted"]

# task_list returns only these fields, which is enough to pick the next task; description is
# left out so the list does not flush long text back into the prompt over and over
_SUMMARY_FIELDS = ("id", "subject", "status", "blocked_by")


def task_create(
    ctx: RunContext[AgentDeps],
    subject: str,
    description: str,
    active_form: str | None = None,
) -> dict:
    """
    Create a structured task in the task list. Use it proactively for complex jobs of more than
    3 steps, when the user hands you a list of to-dos, or when you want to track progress and
    show the user you are being thorough. Do not create tasks for one-step trifles or plain
    conversation — they only get in the way.

    A new task defaults to status='pending'. Flip one to 'in_progress' with task_update before
    you start it, and to 'completed' as soon as it is done.

    Args:
        subject: a short imperative title (e.g. "Fix the login bug")
        description: what this task actually involves
        active_form: the present-continuous phrase shown in the status line while it is
            in_progress (e.g. "Fixing the login bug"); if omitted, the subject is shown
    """
    store = ctx.deps.tasks_store
    task_id = store.create(subject=subject, description=description, active_form=active_form)
    return {"id": task_id, "subject": subject}


def task_list(ctx: RunContext[AgentDeps]) -> list[dict]:
    """
    List a compact summary of every task. Use it to see what is still to do, what is in
    progress, and what is finished — typically once after finishing a task, to pick the next
    one.

    Prefer working through them in ascending id order; earlier tasks often set up the context
    for later ones.
    """
    return [{k: asdict(t)[k] for k in _SUMMARY_FIELDS} for t in ctx.deps.tasks_store.list()]


def task_get(ctx: RunContext[AgentDeps], task_id: str) -> dict:
    """
    Retrieve one task in full: subject / description / status / blocks / blocked_by. Call it
    before starting a task to get the complete description, or to work out the dependencies.

    Args:
        task_id: id of the task to look up
    """
    task = ctx.deps.tasks_store.get(task_id)
    if task is None:
        raise ModelRetry(f"task #{task_id} does not exist; call task_list to see the current tasks")
    return asdict(task)


def task_update(
    ctx: RunContext[AgentDeps],
    task_id: str,
    status: TaskUpdateStatus | None = None,
    subject: str | None = None,
    description: str | None = None,
    active_form: str | None = None,
    add_blocks: list[str] | None = None,
    add_blocked_by: list[str] | None = None,
) -> dict:
    """
    Update the fields of an existing task. The most common use is flipping status to
    'in_progress' before starting and to 'completed' the moment you finish — do not leave a
    finished task sitting in in_progress.

    Passing status='deleted' removes the task outright (the JSON file is deleted; no record
    with status='deleted' is left behind). Use it for tasks created in error, or no longer
    needed.

    Do not flip to 'completed' while the implementation is unfinished, tests are still failing,
    or you hit an unresolved error — leave it in 'in_progress' and tell the user what you are
    stuck on.

    Args:
        task_id: id of the task to update
        status: 'pending' / 'in_progress' / 'completed' / 'deleted'; 'deleted' triggers a
            deletion and is never stored
        subject: a new title; omit it if it does not need to change
        description: a new description
        active_form: a new present-continuous phrase
        add_blocks: which tasks are blocked on this one (appended, not replaced)
        add_blocked_by: which tasks must finish before this one (appended, not replaced)
    """
    store = ctx.deps.tasks_store
    task = store.get(task_id)
    if task is None:
        raise ModelRetry(f"task #{task_id} does not exist; call task_list to see the current tasks")

    # 'deleted' is a pseudo-status signal: on a match, delete the file outright, which makes
    # changes to any of the other fields meaningless
    if status == "deleted":
        store.delete(task_id)
        return {"success": True, "task_id": task_id, "deleted": True}

    # Collect the fields that really are being changed (None means "not passed = not changed"),
    # then hand them to store.update to persist
    candidates = {
        "status": status,
        "subject": subject,
        "description": description,
        "active_form": active_form,
        "add_blocks": add_blocks,
        "add_blocked_by": add_blocked_by,
    }
    fields = {k: v for k, v in candidates.items() if v is not None}

    if not fields:
        raise ModelRetry("task_update was called without any fields to change; pass at least one of status / subject / description / active_form / add_blocks / add_blocked_by")

    updated = store.update(task_id, **fields)
    return {
        "success": True,
        "task_id": task_id,
        "updated_fields": list(fields.keys()),
        "task": asdict(updated),
    }
