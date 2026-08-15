"""
Shell tools: run_command with background support, plus job_kill; commands matching dangerous
patterns are forced through approval by a self check.
"""
import asyncio
import re
import time

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry

import permissions

from ..deps import AgentDeps

FOREGROUND_TIMEOUT = 10


async def run_command(
    ctx: RunContext[AgentDeps], command: str, run_in_background: bool = False
) -> str:
    """
    Run a shell command. Runs in the foreground by default and returns the output directly.

    Use run_in_background=True for long-lived or slow commands (dev servers, long test suites),
    and only when you do not need the result immediately: the call returns a job id right away
    (you do not need to append & to the command), and you will get a <task-notification> when
    the job ends, so do not poll for it. In the meantime you can read its log file with
    read_file at any point to see the output so far.

    Args:
        command: the shell command to run
        run_in_background: run it as a background job instead of waiting for it to finish
    """
    registry = ctx.deps.job_registry
    # Foreground commands are started through the registry too, so the user can move one to the
    # background with ctrl+b at any time
    job = await registry.spawn_shell(command, background=run_in_background)
    if run_in_background:
        return _background_notice(job, f"Started in the background, job id: {job.id}")

    start = time.monotonic()
    try:
        while job.status == "running" and not job.background:
            if time.monotonic() - start > FOREGROUND_TIMEOUT:
                registry.kill(job.id)
                return f"[Error] The command timed out ({FOREGROUND_TIMEOUT}s); re-run long-lived or slow commands with run_in_background=True"
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        # When the user presses esc to interrupt the turn, kill the foreground command too so
        # no orphaned process is left behind
        registry.kill(job.id)
        raise

    if job.background:
        return _background_notice(job, f"The user moved this command to the background; it continues as job {job.id}")

    output = job.log_path.read_text(errors="replace")
    if job.returncode != 0:
        output += f"\n[Error] exit code {job.returncode}"
    return output or "(no output)"


def _background_notice(job, lead: str) -> str:
    # The shared trailer for both "started in the background" and "moved to background with
    # ctrl+b"
    return (
        f"{lead}\n"
        f"Output log: {job.log_path} (readable with read_file at any time)\n"
        "You will get a <task-notification> when it finishes; do not sit and wait for it."
    )


def job_kill(ctx: RunContext[AgentDeps], job_id: str) -> str:
    """
    Terminate a running background job (its whole process tree is terminated).

    Args:
        job_id: id of the job to terminate (e.g. "b3k9f02qx")
    """
    registry = ctx.deps.job_registry
    job = registry.get(job_id)
    if job is None:
        raise ModelRetry(f"job {job_id} does not exist")
    if not registry.kill(job_id):
        return f"job {job_id} has already finished ({job.status}); nothing to terminate"
    return f"job {job_id} terminated"


# Dangerous command patterns: deleting files, privilege escalation, writing straight to disk
DANGEROUS_PATTERNS = [
    r"\brm\b",
    r"\bsudo\b",
    r"\bdd\b",
    r"\bmkfs\w*\b",
]


def run_command_self_check(args: dict):
    """
    run_command's permission self check: scan the command string and require approval when it
    matches a dangerous pattern.
    """
    command = args.get("command", "")
    if any(re.search(pattern, command) for pattern in DANGEROUS_PATTERNS):
        return "ask"
    # No dangerous pattern matched; let the generic rules decide
    return None


# Mount the self check on the permission module's registry
permissions.register_self_check("run_command", run_command_self_check)
