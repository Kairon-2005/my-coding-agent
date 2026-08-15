"""
The monitor tool: watch a long-running command and turn every line it prints into an event
pushed into the conversation.
"""
from pydantic_ai import RunContext

import permissions

from ..deps import AgentDeps
from .shell import run_command_self_check


async def monitor(
    ctx: RunContext[AgentDeps],
    command: str,
    description: str,
    timeout: int = 300,
    persistent: bool = False,
) -> str:
    """
    Start a background monitor: every line the command writes to stdout is pushed to you as a
    <monitor-event> notification. Carry on with what you were doing after starting it — do not
    poll, and do not sleep waiting for events.

    Choose based on how many notifications you need. If you only want one ("tell me when the
    build finishes"), use run_command with run_in_background=True and a command that exits once
    the condition is met, e.g. `until grep -q "Ready" dev.log; do sleep 1; done`. Use monitor
    only when you want a notification every time something happens, e.g.
    `tail -f app.log | grep --line-buffered "ERROR"`, or a `while true` loop polling a remote
    status.

    How to write the command: every stage of a pipeline must flush line by line, or matched
    lines get stuck in a buffer and never come out — grep needs --line-buffered. A pipe only
    carries stdout, so the command's stderr would bypass every filter stage and become an event
    unfiltered; write it as `cmd 2>&1 | grep ...` so stderr goes through the filter too.

    Silence is not success: a filter that only matches normal output stays just as quiet when
    the process crashes, and that looks exactly like "still running". Cover the failure
    signatures too — write `grep -E --line-buffered "step=|Traceback|Error|FAILED"`, not just
    `grep --line-buffered "step="`.

    Every event costs context, and a monitor that floods gets stopped automatically, so filter
    down to only the lines you would actually act on.

    Args:
        command: the shell command to monitor; every line it writes to stdout is one event
        description: what you are monitoring, a few words is enough; it appears in every
            notification
        timeout: how many seconds until this monitor is stopped
        persistent: let it run for the whole session, ignoring timeout
    """
    registry = ctx.deps.job_registry
    job = await registry.spawn_monitor(command, description, None if persistent else timeout)
    return (
        f"Monitor started, job id: {job.id}\n"
        f"Output log: {job.log_path} (read the full output with read_file at any time)\n"
        "Every line of output is delivered to you as a <monitor-event> notification, so do not "
        "sit and wait for it; you can stop it at any time with job_kill."
    )


# Reuse run_command's dangerous-command self check; both tools name the parameter command
permissions.register_self_check("monitor", run_command_self_check)
