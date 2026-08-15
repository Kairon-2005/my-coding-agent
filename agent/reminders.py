"""
Building the body of system-reminder messages. The actual injection happens in the hook in
agent/hooks.py.
"""
from rich.markup import escape

from background_jobs import JobRegistry
from tasks_store import TasksStore
from ui.render import console

from .file_state import ReadFileState


def _wrap(lines: list[str]) -> str:
    # Every reminder body is wrapped in <system-reminder>...</system-reminder>; keeping it in
    # one place avoids repeating the tags all over
    return f"<system-reminder>\n{chr(10).join(lines)}\n</system-reminder>"


def build_reminder_text(state: ReadFileState) -> str | None:
    """
    Assemble the reminder body from the current session state; returns None when there is
    nothing worth mentioning.
    """
    stale = state.stale_paths()
    if not stale:
        return None
    lines = [
        "The following files were modified externally after you read them. The copies in your "
        "context may be out of date — read them again with read_file before editing:",
    ]
    lines += [f"- {path}" for path in stale]
    return _wrap(lines)


def build_task_reminder_text(store: TasksStore) -> str:
    """
    Assemble the task reminder body: a gentle nudge plus the current task list. The list is
    read straight from the store, so this reminder doubles as a way to push on-disk state back
    into the prompt without the model having to call task_list.

    The opening sentence is also what hooks.py scans the history for to recognise "the last
    message was already a reminder", so keep it stable.
    """
    tasks = store.list()
    lines = [
        "The task tools have not been used recently. If the work you are doing is a good fit "
        "for tracking progress with tasks, consider creating tasks with task_create and "
        "maintaining their status with task_update (flip to in_progress when you start, to "
        "completed when you finish); if the list has stale tasks, feel free to clean them up. "
        "Only use these tools if they are relevant to the current work. This is just a "
        "friendly reminder — ignore it if it does not apply.",
    ]
    if tasks:
        lines.append("")
        lines.append("Existing tasks:")
        lines.append("")
        for t in tasks:
            lines.append(f"#{t.id}. [{t.status}] {t.subject}")
    return _wrap(lines)


def build_job_reminder_text(registry: JobRegistry | None) -> str | None:
    """
    Turn background jobs that have finished but not yet been announced into
    <task-notification> messages; returns None when nothing new has completed.
    """
    if registry is None:
        return None
    jobs = registry.pop_unnotified()
    if not jobs:
        return None
    blocks = []
    for job in jobs:
        # Notify the model, and print a completion line for the user at the same time
        color = "green" if job.status == "completed" else "red"
        console.print(f"[{color}]●[/] {escape(job.summary())}\n")
        summary = f"{job.summary()}; you can read the output file with read_file"
        # Agent-kind jobs fill in result (the final report), so attach it to the notification
        # directly and spare the main agent a trip through the log
        result = f"<result>{job.result}</result>\n" if job.result else ""
        blocks.append(
            "<task-notification>\n"
            f"<task-id>{job.id}</task-id>\n"
            f"<task-type>{job.kind}</task-type>\n"
            f"<output-file>{job.log_path}</output-file>\n"
            f"<status>{job.status}</status>\n"
            f"<summary>{summary}</summary>\n"
            f"{result}"
            "</task-notification>"
        )
    return "\n\n".join(blocks)


def build_monitor_event_text(registry: JobRegistry | None) -> str | None:
    """
    Turn the event lines each monitor has accumulated since last time into <monitor-event>
    notifications; returns None when there are no new events.
    """
    if registry is None:
        return None
    popped = registry.pop_events()
    if not popped:
        return None
    blocks = []
    for job, events, dropped in popped:
        notice = f"monitor \"{escape(job.description)}\": {len(events)} new event(s)"
        if dropped:
            notice += f" ({dropped} more omitted)"
        console.print(f"[cyan]●[/] {notice}\n")
        omitted = f"<dropped>{dropped} more events were omitted because output arrived too fast. Re-attach with a more precise filter if you need them.</dropped>\n" if dropped else ""
        blocks.append(
            "<monitor-event>\n"
            f"<task-id>{job.id}</task-id>\n"
            f"<description>{job.description}</description>\n"
            f"<events>\n{chr(10).join(events)}\n</events>\n"
            f"{omitted}"
            "</monitor-event>"
        )
    return "\n\n".join(blocks)


def build_job_notifications(registry: JobRegistry | None) -> str | None:
    """
    The job registry's single notification exit: finished jobs plus monitor events. Both
    delivery channels ask only this function.
    """
    parts = [build_job_reminder_text(registry), build_monitor_event_text(registry)]
    return "\n\n".join(p for p in parts if p) or None
