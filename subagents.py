"""
Sub agent module: agent type definitions (built-in + custom), sub-agent-specific hooks, and the
executor that runs a sub agent inside an agent-kind job.

A sub agent is simply a second Agent instance: a fresh context (no message_history is passed),
its own system prompt, and a trimmed tool set — the tool set has no run_agent, so it cannot
nest any further.
"""
import asyncio
import dataclasses
import os
import platform
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.usage import UsageLimits
from pydantic_graph import End

import classifier
import permissions
from agent.deps import AgentDeps
from agent.file_state import ReadFileState
from agent.hooks import _handle_tool_error, _retry_on_error
from agent.model import model
from agent.reminders import build_job_reminder_text
from agent.tools.file import edit_file, read_file, write_file
from agent.tools.shell import run_command
from background_jobs import Job, JobRegistry
from memory.store import parse_frontmatter

# The maximum number of model requests a single sub agent may make, to stop it spinning away
MAX_SUBAGENT_REQUESTS = 40


# ---------- Sub-agent-specific hooks ----------

sub_hooks = Hooks()


@sub_hooks.on.tool_execute
async def _check_sub_permission(ctx, *, call, tool_def, args, handler):
    """
    The sub agent's permission gate. Calls the rules allow run as usual; in auto mode the
    classifier reviews them first; calls that need manual approval cannot open a dialog directly
    (the sub agent runs in the background), so the request is queued and bubbled up to the user
    while the sub agent suspends waiting for an answer.
    """
    if permissions.compute_decision(call.tool_name, args) == "allow":
        return await handler(args)
    # The classifier in auto mode is an unattended approver by design, so sub agents use it just
    # the same; if the classifier itself errors, fall through to manual approval below
    if permissions.state.mode == permissions.AUTO:
        verdict = await classifier.classify(ctx.messages, call.tool_name, args)
        if not verdict.get("error"):
            if not verdict["should_block"]:
                return await handler(args)
            return (
                f"A safety check blocked this {call.tool_name} call, so it did not run. Reason: "
                f"{verdict['reason']}. Do not try to work around the block — find another way to "
                "complete the task, or note in your final report that this step was not done."
            )
    choice = await _request_user_approval(ctx.deps.subagent_job, call.tool_name, args)
    if choice == "always":
        # Record it in the session allowlist, shared with the main agent's "don't ask again"
        permissions.state.session_allowed.add(call.tool_name)
    if choice in ("once", "always"):
        return await handler(args)
    return (
        f"The user denied this {call.tool_name} call. "
        "Find a way to complete the task that does not need approval, or note in your final "
        "report that this step was not done."
    )


@dataclass
class PendingApproval:
    """
    An approval request bubbled up from a sub agent, waiting for the user's answer.
    """
    job: Job
    tool_name: str
    args: dict
    # The answer is written back through the future, which resumes the suspended sub agent
    future: asyncio.Future


PENDING_APPROVALS: list[PendingApproval] = []


async def _request_user_approval(job: Job, tool_name: str, args: dict) -> str:
    fut = asyncio.get_running_loop().create_future()
    PENDING_APPROVALS.append(PendingApproval(job, tool_name, args, fut))
    return await fut


def pop_pending_approval() -> PendingApproval | None:
    """
    Take the next approval request that is still valid; requests whose job is no longer running
    are discarded.
    """
    while PENDING_APPROVALS:
        req = PENDING_APPROVALS.pop(0)
        if req.job.status == "running" and not req.future.done():
            return req
    return None


# Network retries and the tool exception fallback are the same as the main agent's, so the main
# hooks' functions are reused directly
sub_hooks.on.model_request(_retry_on_error)
sub_hooks.on.tool_execute_error(_handle_tool_error)


@sub_hooks.on.before_model_request
async def _sub_job_notifications(ctx, request_context):
    """
    A sub agent can put slow commands into the background too, and their completion
    notifications ride along on its next model request the same way.
    """
    text = build_job_reminder_text(ctx.deps.job_registry)
    if text is None:
        return request_context
    messages = list(request_context.messages)
    messages.append(ModelRequest(parts=[UserPromptPart(content=text)]))
    return dataclasses.replace(request_context, messages=messages)


# ---------- Agent type definitions ----------

# Every tool available to sub agents; run_agent, ask_user_question, task_*, job_kill and monitor
# are all excluded
_TOOL_FUNCS = {
    "read_file": read_file,
    "edit_file": edit_file,
    "write_file": write_file,
    "run_command": run_command,
}


def _build_tools(tool_names: list[str]) -> list:
    # Each Agent instance gets a fresh set of Tool wrappers; the file-modifying tools keep the
    # sequential=True serialization constraint
    return [
        Tool(_TOOL_FUNCS[name], sequential=True) if name in ("edit_file", "write_file") else _TOOL_FUNCS[name]
        for name in tool_names
    ]


@dataclass
class AgentType:
    name: str
    # The "when to use this type" text for the main agent, injected into its dynamic instructions
    description: str
    tool_names: list[str]
    # The sub agent's system prompt, which replaces the main agent's entirely rather than being
    # appended to it
    instructions: str
    # "built-in", or the path to the custom agent's definition file
    source: str
    # The corresponding Agent instance, assembled during _register
    agent: Agent = field(init=False, repr=False)


def _sub_env_context() -> str:
    # A sub agent's environment info: only the working directory / system / date and the
    # project's AGENTS.md; no memory index and no task guidance
    cwd = os.getcwd()
    parts = [
        "Here is some information about the environment:",
        f"- Working directory: {cwd}",
        f"- Operating system: {platform.system()}",
        f"- Today's date: {date.today().isoformat()}",
    ]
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
    return "\n".join(parts)


_TYPES: dict[str, AgentType] = {}


def _register(atype: AgentType) -> None:
    atype.agent = Agent(
        model,
        instructions=[atype.instructions, _sub_env_context],
        tools=_build_tools(atype.tool_names),
        deps_type=AgentDeps,
        capabilities=[sub_hooks],
    )
    _TYPES[atype.name] = atype


EXPLORE_INSTRUCTIONS = (
    "You are a read-only code investigation agent. Search and read code in the project to "
    "answer the question you were given.\n"
    "Making any modification is strictly forbidden: do not create or change files, and use "
    "run_command only for inspection and search (ls, grep, find, cat and the like) — never for "
    "commands with side effects.\n"
    "When the investigation is done, output a concise report: the conclusion first, with the key "
    "file paths as supporting evidence. The caller can only see the report you output at the "
    "end, not the intermediate steps, so the report has to be self-contained."
)

GENERAL_INSTRUCTIONS = (
    "You are a sub agent dispatched by the main agent. Complete the task you were given "
    "independently; you can read and write files and run commands.\n"
    "You must read a file with read_file before modifying it. For local changes prefer "
    "edit_file; use write_file only to create a new file or rewrite one wholesale.\n"
    "Nobody is available to answer questions, so when you are unsure, take the most reasonable "
    "approach and explain the trade-off in your report.\n"
    "When you finish, output a concise final report: what you did, which files you changed, and "
    "the key findings. The caller can only see this report, not the intermediate steps."
)

_register(AgentType(
    name="explore",
    description="Read-only code investigation agent: searches and reads code to answer questions like \"where is X\" and \"how is Y implemented\", without modifying anything",
    tool_names=["read_file", "run_command"],
    instructions=EXPLORE_INSTRUCTIONS,
    source="built-in",
))

_register(AgentType(
    name="general",
    description="General-purpose agent that can read and write files and run commands; suits multi-step self-contained subtasks such as writing tests or fixing an isolated bug",
    tool_names=list(_TOOL_FUNCS),
    instructions=GENERAL_INSTRUCTIONS,
    source="built-in",
))


# ---------- Loading custom agents ----------

def load_agent_types() -> list[AgentType]:
    """
    Load custom agent definitions from .claude/agents/*.md in the working directory (the
    directory and format match Claude Code's, so existing custom agents work as they are):
    the frontmatter supplies name / description / tools, and the markdown body is the system
    prompt.
    """
    loaded = []
    agents_dir = Path.cwd() / ".claude" / "agents"
    if not agents_dir.is_dir():
        return loaded
    for path in sorted(agents_dir.glob("*.md")):
        fields = parse_frontmatter(path)
        # A .md file without frontmatter is not treated as an agent definition (it may just be
        # documentation in the directory) and is skipped silently
        if not fields:
            continue
        name = fields.get("name", "")
        description = fields.get("description", "")
        if not name or not description:
            raise RuntimeError(f"The frontmatter of custom agent {path} is missing the required name or description field")
        if name in _TYPES:
            raise RuntimeError(f'The name "{name}" of custom agent {path} clashes with an existing agent type')
        body = _read_body(path)
        if not body:
            raise RuntimeError(f"The body of custom agent {path} is empty; the body is this agent's system prompt")
        atype = AgentType(
            name=name,
            description=description,
            tool_names=_parse_tools_field(fields.get("tools"), path),
            instructions=body,
            source=str(path),
        )
        _register(atype)
        loaded.append(atype)
    return loaded


def _read_body(path: Path) -> str:
    # Strip the frontmatter from the top; what remains is the system prompt
    text = path.read_text(encoding="utf-8")
    if text.startswith("---"):
        pieces = text.split("---", 2)
        if len(pieces) == 3:
            return pieces[2].strip()
    return text.strip()


def _parse_tools_field(value: str | None, path: Path) -> list[str]:
    # The full-width comma is normalized too, so a definition written with a CJK input method
    # still parses
    names = [n.strip() for n in (value or "").replace("，", ",").split(",") if n.strip()]
    # A missing or empty tools field means the full set; when written, it is a comma-separated
    # allowlist that trims the set
    if not names:
        return list(_TOOL_FUNCS)
    unknown = [n for n in names if n not in _TOOL_FUNCS]
    if unknown:
        raise RuntimeError(
            f"The tools field of custom agent {path} contains unknown tools: {', '.join(unknown)}; available tools: {', '.join(_TOOL_FUNCS)}"
        )
    return names


def get_agent_type(name: str) -> AgentType | None:
    return _TYPES.get(name)


def list_agent_types() -> list[AgentType]:
    return list(_TYPES.values())


def format_agent_listing() -> str:
    """
    One line per agent type, injected into the main agent's dynamic instructions.
    """
    return "\n".join(
        f"- {atype.name}: {atype.description} (available tools: {', '.join(atype.tool_names)})"
        for atype in _TYPES.values()
    )


# ---------- Executor ----------

async def run_subagent(atype: AgentType, prompt: str, job: Job, parent_deps: AgentDeps) -> None:
    """
    Run a sub agent inside an agent-kind job: a fresh context, the process written live into the
    job's log file, and the final report stored in job.result.
    """
    # The sub agent carries its own job registry, so processes it starts are cleaned up with its
    # lifetime, and its logs nest under the main session's jobs directory
    sub_registry = JobRegistry(session_id=f"{parent_deps.job_registry.session_id}/{job.id}")
    # Derived from the main session's deps: an isolated read-file state and its own job
    # registry, with every other field inherited as-is
    # (file_history is among the inherited ones, so files a sub agent changes can be rewound too)
    deps = dataclasses.replace(
        parent_deps,
        read_file_state=ReadFileState(),
        tasks_store=None,
        job_registry=sub_registry,
        subagent_job=job,
    )
    log = open(job.log_path, "a", encoding="utf-8")
    log.write(f"=== sub agent {job.id} ({atype.name}) ===\nprompt: {prompt}\n\n")
    log.flush()
    try:
        async with atype.agent.iter(
            prompt, deps=deps,
            usage_limits=UsageLimits(request_limit=MAX_SUBAGENT_REQUESTS),
        ) as run:
            node = run.next_node
            while not isinstance(node, End):
                node = await run.next(node)
                if Agent.is_call_tools_node(node):
                    for part in node.model_response.parts:
                        _log_part(log, part)
                elif Agent.is_model_request_node(node):
                    for part in node.request.parts:
                        if part.part_kind in ("tool-return", "retry-prompt"):
                            _log_part(log, part)
        job.result = run.result.output or "(the sub agent produced no report)"
        log.write(f"=== Final report ===\n{job.result}\n")
    finally:
        if job.status == "killed":
            log.write("=== Terminated ===\n")
        log.close()
        sub_registry.shutdown()


def _squash(text, limit: int) -> str:
    # Slice before collapsing whitespace: tool output can be several MB, and it is not worth a
    # full split/join just to keep 500 characters
    text = " ".join(str(text)[: limit * 4].split())
    return text if len(text) <= limit else text[:limit] + "..."


def _format_part(part) -> str | None:
    kind = part.part_kind
    if kind == "text":
        return f"● {part.content}"
    if kind == "thinking":
        return f"✻ {part.content}"
    if kind == "tool-call":
        return f"⏺ {part.tool_name}({_squash(part.args, 200)})"
    if kind == "tool-return":
        return f"✔ {part.tool_name} -> {_squash(part.content, 500)}"
    if kind == "retry-prompt":
        return f"✘ {part.tool_name}: {_squash(part.content, 200)}"
    return None


def _log_part(log, part) -> None:
    line = _format_part(part)
    if line is None:
        return
    log.write(line + "\n\n")
    log.flush()
