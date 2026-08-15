"""
Agent instantiation: wires model / instructions / tools / hooks together, plus dynamic
instructions that inject environment info, AGENTS.md and the memory index.
"""
import os
import platform
from datetime import date

from pydantic_ai import Agent

import subagents
from memory import store
from memory.instructions import MEMORY_INSTRUCTIONS

from .deps import AgentDeps
from .hooks import hooks
from .model import model
from .tools import TOOLS

# The static instructions are pulled out into a constant so the background memory agent can
# reuse them directly, guaranteeing both sides see the same set of conventions
INSTRUCTIONS = (
    "You are a coding assistant. You can read and write files and run commands to help the "
    "user with programming tasks.\n"
    "You must read a file with read_file before modifying it. "
    "For local changes prefer edit_file (send only the changed fragment, saving tokens); use "
    "write_file only to create a new file or rewrite one wholesale.\n"
    "Workflow: understand the requirement, write the code, then run it to verify. "
    "If there are errors, fix them and re-run until you have confirmed it works.\n"
    "Run long-lived or slow commands (dev servers, long test suites) with run_command's "
    "run_in_background=True — only when you do not need the result immediately, and you do "
    "not need to append & to the command. "
    "You will receive a <task-notification> once a background job finishes, so do not poll "
    "for it; meanwhile you can read its log file with read_file to see the output so far, or "
    "end it early with job_kill.\n"
    "A background job notifies you once, when it ends; a monitor notifies you every time an "
    "event occurs while it runs — use it when you want to know about every single occurrence "
    "of something. Its events arrive on their own schedule, so even if one shows up while you "
    "are waiting on the user, it is not the user's reply.\n"
    "Delegate work to a sub agent with run_agent when you want the conclusion and not the "
    "process: exploratory code searches, self-contained subtasks, or a code review where you "
    "want a second opinion. "
    "A sub agent starts from a blank context, so the prompt must carry all the background the "
    "task needs; only you can see its report, so you have to relay it to the user. "
    "Sub agents always run in the background: after dispatching one do not poll for it — the "
    "completion notification carries the report, and if you have nothing else to do just end "
    "the turn. Independent tasks can be dispatched to several sub agents at once. Do not "
    "dispatch a sub agent for a simple task that one or two tool calls would settle.\n"
    "When you take on a task that needs more than 3 steps, or several tool calls to finish, "
    "first break it down with task_create into pending tasks, flip the one you are about to "
    "start to in_progress with task_update, and flip it to completed as soon as it is done. "
    "For trivial requests (1-2 steps, pure conversation, a simple lookup) do not create tasks "
    "— they only get in the way. Do not leave a finished task sitting in in_progress.\n"
    "If the user's request is ambiguous, has several reasonable implementations, or you are "
    "unsure of the direction, ask the user a multiple-choice question with the "
    "ask_user_question tool instead of deciding unilaterally.\n"
    "<system-reminder>...</system-reminder> tags may appear in the conversation. They contain "
    "hints injected automatically by the system — treat them as system messages, not as part "
    "of the user message or tool result they are attached to."
) + MEMORY_INSTRUCTIONS

agent = Agent(
    model,
    instructions=INSTRUCTIONS,
    tools=TOOLS,
    # Declare AgentDeps as the dependency type; it holds both readFileState and tasksStore
    # and is injected into the tools on every run
    deps_type=AgentDeps,
    capabilities=[hooks],
)


# Dynamic instructions: re-evaluated on every model request, injecting environment info and
# the project-level AGENTS.md.
# Like the static instructions above they never enter the conversation history, but they do
# carry the latest values on every request — so they stay invisible to the user and never
# pollute the history
@agent.instructions
def project_context() -> str:
    cwd = os.getcwd()
    parts = [
        "Here is some information about the environment:",
        f"- Working directory: {cwd}",
        f"- Operating system: {platform.system()}",
        f"- Today's date: {date.today().isoformat()}",
    ]

    # Read AGENTS.md from the project root (project instructions); if present, attach the
    # whole thing so the model follows the project's conventions
    agents_md = os.path.join(cwd, "AGENTS.md")
    if os.path.isfile(agents_md):
        try:
            content = open(agents_md, encoding="utf-8").read()
        except OSError:
            content = ""
        if content.strip():
            parts.append("")
            parts.append("Here is the project's AGENTS.md — follow the conventions in it:")
            parts.append(content)

    # Inject the list of available sub agent types: custom agents are loaded from disk at
    # startup, and dynamic injection keeps the roster out of a hardcoded tool description
    parts.append("")
    parts.append("Agent types available to run_agent:")
    parts.append(subagents.format_agent_listing())

    # Inject the memory index: MEMORY.md is injected in full every turn so the model always
    # knows which topics it has memories about.
    # The advantage of dynamic instructions is getting the latest value every turn — a memory
    # written this turn shows up in the index on the next one
    index = store.read_index()
    if index:
        parts.append("")
        parts.append(f"Here is your memory index MEMORY.md (located at {store.index_path()}, kept across sessions). To get the full content of a memory, read the corresponding file in the memory directory with read_file:")
        parts.append(index)

    return "\n".join(parts)
