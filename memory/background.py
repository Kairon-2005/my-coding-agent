"""
The background memory agent: after every conversation turn, fork the conversation to extract
memories worth saving, and periodically consolidate the memory files.

Both jobs share the same forked agent: the same model and instructions as the main agent, but
only the file tools are mounted, and writes are gated to the memory directory.
"""
import asyncio
import time
from pathlib import Path

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import Hooks
from pydantic_ai.usage import UsageLimits

import session
from agent.core import INSTRUCTIONS, model
from agent.deps import AgentDeps
from agent.file_state import ReadFileState
from agent.tools.file import edit_file, read_file, write_file
from ui.render import print_step

from . import store

# The maximum number of model requests one background run may make, to stop it spinning away
MAX_FORK_REQUESTS = 10

# The two gates on automatic consolidation: at least this many hours since the last one, and at
# least this many sessions touched in the meantime
DREAM_MIN_HOURS = 24
DREAM_MIN_SESSIONS = 5

fork_hooks = Hooks()


@fork_hooks.on.tool_execute
async def _memory_write_gate(ctx, *, call, tool_def, args, handler):
    """
    The background agent must not touch the user's project: reads are allowed, writes only inside
    the memory directory, and everything else is refused.
    It runs silently in the background with no approval dialog to fall back on, so refusal is the
    only possible answer.
    """
    if call.tool_name == "read_file":
        return await handler(args)
    if call.tool_name in ("write_file", "edit_file") and store.is_memory_path(str(args.get("path", ""))):
        return await handler(args)
    return f"The background memory agent may only write files inside the memory directory, so this {call.tool_name} call was refused."


# The fork agent: the same instructions as the main agent (including the memory system
# conventions), with only the three file tools mounted
fork_agent = Agent(
    model,
    instructions=INSTRUCTIONS,
    tools=[read_file, Tool(edit_file, sequential=True), Tool(write_file, sequential=True)],
    deps_type=AgentDeps,
    capabilities=[fork_hooks],
)


def _fork_deps() -> AgentDeps:
    # The fork is a one-shot run with a brand new readFileState; the task tools are not mounted,
    # so tasks_store is left empty
    return AgentDeps(read_file_state=ReadFileState(), tasks_store=None)


def _manifest_section() -> str:
    """
    Pre-inject the existing memory manifest into the prompt, sparing the fork a turn spent
    listing the directory itself.
    """
    headers = store.scan_memory_files()
    if not headers:
        return ""
    return (
        "\n## Existing memory files\n\n"
        + store.format_manifest(headers)
        + "\n\nCheck this manifest before writing — update an existing file rather than creating a duplicate."
    )


def _written_memory_files(messages) -> list[str]:
    """
    Collect the names of the memory files written during one run (the MEMORY.md index does not
    count), for the completion notice.
    """
    written = []
    for message in messages:
        for part in message.parts:
            if getattr(part, "part_kind", "") != "tool-call":
                continue
            if part.tool_name not in ("write_file", "edit_file"):
                continue
            path = str(part.args_as_dict().get("path", ""))
            if store.is_memory_path(path):
                name = Path(path).name
                if name != "MEMORY.md" and name not in written:
                    written.append(name)
    return written


# ---------- Extraction: after each turn, check for anything that went unrecorded ----------

_EXTRACT_PROMPT = """You are now the memory extraction subagent. Analyze the conversation above and update your persistent memory with what it contains.

You may only use content that appears in the conversation to update your memory. Do not spend any turn investigating further — do not read source code to confirm whether some pattern exists, and do not run commands.
Your number of turns is limited. edit_file requires a read_file on the same file first, so the efficient strategy is: read every file you might update in parallel on the first turn, then write in parallel on the second, rather than interleaving reads and writes and burning turns.
Follow the memory system conventions in the system prompt for what to record, what not to, and how to save it. If there is nothing worth saving, just reply "nothing to save" — do not save for the sake of saving.
{manifest}"""


async def _extract(history: list) -> None:
    """
    Fork the conversation so the agent can extract memories, then echo which memory files were
    written.
    """
    result = await fork_agent.run(
        _EXTRACT_PROMPT.format(manifest=_manifest_section()),
        message_history=history,
        deps=_fork_deps(),
        usage_limits=UsageLimits(request_limit=MAX_FORK_REQUESTS),
    )
    written = _written_memory_files(result.new_messages())
    if written:
        print_step("[cyan]✦ memory[/]", f"[cyan dim]Background extraction saved memories: {', '.join(written)}[/]")


# ---------- dream: periodic memory consolidation ----------

_DREAM_PROMPT = """# Dream: memory consolidation

Time for a dream — a review pass over your memory files, settling what you have accumulated recently into durable, well-organized memories so future sessions can get up to speed quickly.

Memory directory: {memory_dir}
The directory already exists, so just write to it; do not mkdir.

---

## Phase one: inventory

- Read MEMORY.md to understand the current index
- Against the manifest below, skim the memory files that may overlap or be out of date — you are going to improve them, not write duplicates of them

The existing memory files:
{manifest}

## Phase two: gather

Find the signals worth acting on:
- Memories on the same topic scattered across several files
- Memories that contradict each other
- Memories that conflict with current facts and are clearly out of date

## Phase three: consolidate

For every topic worth keeping, write or update a memory file. The key points:
- Merge new signals into the existing topic file rather than creating a near-duplicate; several memories on one topic that differ only in situation also belong in one file, listed as separate entries (for example, three conventions about commit messages merge into a single "commit conventions" memory)
- Convert relative dates like "yesterday" or "next week" into absolute dates, so they still read correctly later
- Delete facts that have been disproven — when a current observation overturns an old memory, fix it at the source
- Empty out superseded files with write_file (an empty file no longer takes part in recall)

## Phase four: prune

Update MEMORY.md, keeping it within 200 lines and 25KB. It is an index, not a dumping ground for content — one line each, under 150 characters: `- [Title](filename.md) — one-line hook`. Never write memory content into it directly.
- Delete lines pointing at memories that are out of date, emptied, or superseded
- An index line over 200 characters means the content is in the wrong place: shorten the line and move the details into the memory file
- Add pointer lines for important new memories
- When two files contradict each other, fix the one that is wrong

---

Finish with a short summary of what you merged, updated and pruned. If the memory was already compact and nothing changed, just say so.
"""


def _lock_path() -> Path:
    return store.memory_dir() / ".consolidate-lock"


def _dream_due(current_session_id: str) -> bool:
    """
    Check the gates on automatic consolidation; the lock file's mtime is when the last one ran.
    """
    lock = _lock_path()
    last = lock.stat().st_mtime if lock.exists() else 0.0
    if time.time() - last < DREAM_MIN_HOURS * 3600:
        return False
    if not session.project_dir().exists():
        return False
    # Count the session files touched since the last consolidation, excluding the current session
    # — it is still in progress
    touched = [
        p for p in session.project_dir().glob("*.jsonl")
        if p.stem != current_session_id and p.stat().st_mtime > last
    ]
    return len(touched) >= DREAM_MIN_SESSIONS


async def dream(history: list, *, force: bool = False, session_id: str = "") -> None:
    """
    The consolidation entry point: automatic triggering must clear the gates, while the /dream
    command uses force to run it immediately.
    """
    if not force and not _dream_due(session_id):
        return
    headers = store.scan_memory_files()
    if not headers:
        if force:
            print_step("[cyan]✦ memory[/]", "[cyan dim]No memories yet, nothing to consolidate[/]")
        return
    # The same fork agent does the work; only the new task passed to run() changes, to the dream
    # consolidation instructions
    result = await fork_agent.run(
        _DREAM_PROMPT.format(memory_dir=store.memory_dir(), manifest=store.format_manifest(headers)),
        message_history=history,
        deps=_fork_deps(),
        usage_limits=UsageLimits(request_limit=MAX_FORK_REQUESTS),
    )
    # Touch the lock file, recording the time of this consolidation in its mtime
    _lock_path().touch()
    print_step("[cyan]✦ memory[/]", f"[cyan dim]{result.output}[/]")


# ---------- Background scheduling after each turn ----------

# Hold references to the background tasks so they are not cancelled early by garbage collection
_background_tasks: set = set()


def schedule(state, new_messages) -> None:
    """
    Fire-and-forget after each turn: extract this turn's memories first, then check whether it is
    time to consolidate. The user can keep talking without being blocked.
    """
    # Skip this turn if the previous turn's background task has not finished: two extractions
    # reading the same manifest concurrently would write duplicate memories
    if any(not t.done() for t in _background_tasks):
        return
    task = asyncio.create_task(
        _run_background(list(state.history), list(new_messages), state.session_id)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def drain(timeout: float = 60) -> None:
    """
    Called before exit: give in-flight background memory tasks up to timeout seconds to wrap up,
    so an extraction is not killed halfway through a write.
    """
    tasks = [t for t in _background_tasks if not t.done()]
    if not tasks:
        return
    print_step("[dim]◇ memory[/]", "[dim]Waiting for background memory tasks to finish (Ctrl+C to force quit)...[/]")
    await asyncio.wait(tasks, timeout=timeout)


async def _run_background(history: list, new_messages: list, session_id: str) -> None:
    try:
        # If the main conversation already wrote memories this turn, do not extract again
        if not store.has_memory_writes(new_messages):
            await _extract(history)
        await dream(history, session_id=session_id)
    except Exception as e:
        # A background failure must not disturb the main flow; one line of notice is enough
        print_step("[yellow]⚠ memory[/]", f"[yellow]Background memory task failed: {type(e).__name__}: {e}[/]")
