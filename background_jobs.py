"""
Background execution layer: run shell commands as background jobs, persist their output to log
files, and track completion status for notifications.
"""
from __future__ import annotations

import asyncio
import os
import random
import signal
import string
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

JOBS_ROOT = Path.home() / ".my-claude-code" / "jobs"

# Rate limits for monitor events: lines over the window budget, or arriving when the queue is
# already full, are only counted and not pushed; once enough have been dropped the monitor
# stops itself
EVENT_WINDOW = 10.0
MAX_EVENTS_PER_WINDOW = 20
MAX_PENDING_EVENTS = 200
MAX_DROPPED_EVENTS = 100
MAX_EVENT_CHARS = 500

_ID_ALPHABET = string.digits + string.ascii_lowercase


def _new_job_id(prefix: str) -> str:
    # A random id rather than an incrementing counter: resuming a session after restarting the
    # process cannot collide or overwrite old logs. The prefix marks the job kind
    # (b=shell, a=agent, m=monitor)
    return prefix + "".join(random.choices(_ID_ALPHABET, k=8))


JobStatus = Literal["running", "completed", "failed", "killed"]
JobKind = Literal["shell", "agent", "monitor"]

_STATUS_TEXT = {
    "completed": "succeeded",
    "failed": "failed",
    "killed": "was terminated",
}


@dataclass
class Job:
    id: str
    kind: JobKind
    description: str
    # The job's log output is stored in a file
    log_path: Path
    status: JobStatus = "running"
    returncode: int | None = None
    notified: bool = False
    # False marks a foreground job: its result comes back with the tool result and no completion
    # notification is sent; pressing ctrl+b flips it to True
    background: bool = True
    # Termination callback injected by whoever created the job
    kill_func: Callable[[], None] | None = None
    # The final report of an agent-kind job; unused for shell jobs (their output is all in the
    # log file)
    result: str | None = None
    # Event lines a monitor-kind job has accumulated but not yet pushed. dropped_events is the
    # dropped count to report with the next notification, while dropped_total only ever grows
    # and drives the circuit breaker
    pending_events: list[str] = field(default_factory=list)
    dropped_events: int = 0
    dropped_total: int = 0
    window_start: float = 0.0
    window_count: int = 0

    def summary(self) -> str:
        """
        A one-line description of how this job ended, for the notification.
        """
        detail = _STATUS_TEXT[self.status]
        if self.returncode is not None:
            detail += f", exit code {self.returncode}"
        noun = "sub agent" if self.kind == "agent" else "background command"
        return f'The {noun} "{self.description}" {detail}'

    def push_event(self, line: str) -> None:
        """
        Put one event line into the pending queue, subject to rate limiting: lines over the
        window budget, or arriving when the queue is already full, only bump the dropped count.
        """
        now = time.monotonic()
        if now - self.window_start >= EVENT_WINDOW:
            self.window_start = now
            self.window_count = 0
        self.window_count += 1
        if self.window_count > MAX_EVENTS_PER_WINDOW or len(self.pending_events) >= MAX_PENDING_EVENTS:
            self.dropped_events += 1
            self.dropped_total += 1
            return
        self.pending_events.append(line[:MAX_EVENT_CHARS])


class JobRegistry:
    """
    A session-level job registry: create / look up / terminate background jobs, and hand the
    jobs that have finished but not yet been announced to whoever does the notifying.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._jobs: dict[str, Job] = {}
        self._jobs_dir = JOBS_ROOT / session_id
        # Hold references to the watchers so they are not cancelled early by garbage collection
        self._watchers: set = set()

    async def spawn_shell(self, command: str, background: bool = True) -> Job:
        job_id = _new_job_id("b")
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._jobs_dir / f"{job_id}.log"
        log_file = open(log_path, "wb")
        proc = await asyncio.create_subprocess_shell(
            command, stdout=log_file, stderr=subprocess.STDOUT, **_process_group_kwargs()
        )
        pid = proc.pid
        job = Job(
            id=job_id,
            kind="shell",
            description=command,
            log_path=log_path,
            background=background,
            kill_func=lambda: _kill_process_tree(pid),
        )
        self._jobs[job_id] = job
        watcher = asyncio.create_task(self._watch(job, proc, log_file))
        self._watchers.add(watcher)
        watcher.add_done_callback(self._watchers.discard)
        return job

    async def _watch(self, job: Job, proc: asyncio.subprocess.Process, log_file) -> None:
        returncode = await proc.wait()
        log_file.close()
        if job.status == "killed":
            return
        job.returncode = returncode
        job.status = "completed" if returncode == 0 else "failed"

    async def spawn_agent(self, description: str, run) -> Job:
        """
        The sibling of spawn_shell, creating an agent-kind job (always run in the background):
        run is an async function that takes the Job, does the work, and fills in job.result.
        """
        job_id = _new_job_id("a")
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._jobs_dir / f"{job_id}.log"
        log_path.touch()
        job = Job(id=job_id, kind="agent", description=description, log_path=log_path)
        task = asyncio.create_task(run(job))
        # Terminating a shell job kills a process tree; terminating an agent job cancels a
        # coroutine
        job.kill_func = task.cancel
        self._jobs[job_id] = job
        watcher = asyncio.create_task(self._watch_agent(job, task))
        self._watchers.add(watcher)
        watcher.add_done_callback(self._watchers.discard)
        return job

    async def _watch_agent(self, job: Job, task: asyncio.Task) -> None:
        try:
            await task
        except asyncio.CancelledError:
            return
        except Exception as e:
            job.result = f"The sub agent failed: {type(e).__name__}: {e}"
            status = "failed"
        else:
            status = "completed"
        if job.status == "running":
            job.status = status

    async def spawn_monitor(self, command: str, description: str, timeout: float | None) -> Job:
        """
        The third sibling: run a command as a monitor-kind job where every line of stdout
        becomes an event; passing None for timeout lets it run until it is stopped.
        """
        job_id = _new_job_id("m")
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._jobs_dir / f"{job_id}.log"
        # The key difference from spawn_shell: the output cannot go straight to a file, it has
        # to go through a PIPE so it can be read line by line and turned into events.
        # limit raises the per-line ceiling so an occasional very long log line does not make
        # the reader coroutine raise
        proc = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=subprocess.STDOUT,
            limit=1024 * 1024, **_process_group_kwargs()
        )
        pid = proc.pid
        job = Job(
            id=job_id,
            kind="monitor",
            description=description,
            log_path=log_path,
            kill_func=lambda: _kill_process_tree(pid),
        )
        self._jobs[job_id] = job
        watcher = asyncio.create_task(self._pump_monitor(job, proc, timeout))
        self._watchers.add(watcher)
        watcher.add_done_callback(self._watchers.discard)
        return job

    async def _pump_monitor(
        self, job: Job, proc: asyncio.subprocess.Process, timeout: float | None
    ) -> None:
        timer = asyncio.create_task(self._monitor_timeout(job, timeout)) if timeout else None
        # Line buffered, so the model sees whatever output already exists whenever it calls
        # read_file
        log_file = open(job.log_path, "w", encoding="utf-8", buffering=1)
        try:
            # Every line is both written to the log for the record and queued as an event
            # waiting to be pushed to the model
            async for raw in proc.stdout:
                line = raw.decode(errors="replace").rstrip()
                log_file.write(line + "\n")
                if not line:
                    continue
                job.push_event(line)
                if job.dropped_total >= MAX_DROPPED_EVENTS:
                    self._stop_monitor(job, "monitor stopped: too much output, re-attach with a more precise filter")
                    break
            returncode = await proc.wait()
            if job.status == "killed":
                return
            job.returncode = returncode
            job.status = "completed" if returncode == 0 else "failed"
            # The termination message goes through the event channel too; marking it as already
            # notified stops it going out again as a job completion notification
            job.notified = True
            job.pending_events.append(f"[monitor stopped: the monitored command exited on its own, exit code {returncode}]")
        finally:
            log_file.close()
            if timer:
                timer.cancel()

    async def _monitor_timeout(self, job: Job, timeout: float) -> None:
        await asyncio.sleep(timeout)
        if job.status == "running":
            self._stop_monitor(job, f"monitor stopped: hit the {int(timeout)} second timeout; re-attach if you still need to monitor")

    def _stop_monitor(self, job: Job, note: str) -> None:
        # The stop notice bypasses rate limiting and goes straight into the queue, so it is not
        # swallowed by our own limiter right when output is flooding
        job.pending_events.append(f"[{note}]")
        self.kill(job.id)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return list(self._jobs.values())

    def running(self, background: bool | None = None) -> list[Job]:
        """
        Jobs that are still running; pass background to filter down to foreground commands
        (False) or background jobs (True).
        """
        return [
            j for j in self._jobs.values()
            if j.status == "running" and (background is None or j.background is background)
        ]

    def move_to_background(self) -> None:
        """
        Turn every still-running foreground command into a background job (bound to the user's
        ctrl+b).
        """
        for job in self.running(background=False):
            job.background = True

    def kill(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status != "running":
            return False
        # Set killed + notified before actually terminating, so the watcher cannot flip it back
        # to completed and send another notification
        job.status = "killed"
        job.notified = True
        if job.kill_func:
            job.kill_func()
        return True

    def pop_unnotified(self) -> list[Job]:
        done = [j for j in self._jobs.values() if j.background and j.status != "running" and not j.notified]
        for job in done:
            job.notified = True
        return done

    def pop_events(self) -> list[tuple[Job, list[str], int]]:
        """
        Take the events each monitor job has accumulated and clear them; taking them clears
        them, so the two notification channels never push the same line twice.
        """
        out = []
        for job in self._jobs.values():
            if not job.pending_events and not job.dropped_events:
                continue
            out.append((job, job.pending_events, job.dropped_events))
            job.pending_events = []
            job.dropped_events = 0
        return out

    def shutdown(self) -> int:
        """
        Terminate every still-running job (no process should outlive the session) and return how
        many were terminated.
        """
        running = self.running()
        for job in running:
            self.kill(job.id)
        return len(running)


def _process_group_kwargs() -> dict:
    # Start a separate process group, which is what makes it possible to terminate descendant
    # processes along with the parent
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _kill_process_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
