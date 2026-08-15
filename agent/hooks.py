"""
Hooks mounted on the Agent:
1. Recording API call metadata (used by the /api-detail command)
2. Reminder injection (before every model request, append stale-file reminders, task
   reminders and background job notifications to messages)
3. Automatic retry when an API request fails (wrap_model_request)
4. Fallback handling for exceptions raised during tool execution (on_tool_execute_error)
"""
import asyncio
import dataclasses
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelHTTPError, ModelAPIError
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, UserPromptPart

import classifier
import permissions
from ui.render import console, print_step, print_system_text

from .deps import AgentDeps
from .reminders import build_job_notifications, build_reminder_text, build_task_reminder_text


MAX_RETRIES = 3

# Thresholds that trigger a task_reminder
# At least this many turns must have passed since the last task_create / task_update call
TASK_REMINDER_TURNS_SINCE_WRITE = 6
# At least this many turns must have passed since the last task_reminder, to avoid spamming
TASK_REMINDER_TURNS_BETWEEN = 4

# Which tools count as a "task management action" — calling them resets the since_write count
_TASK_MANAGEMENT_TOOLS = {"task_create", "task_update"}


@dataclass
class ApiCall:
    """
    Metadata for a single model API call. before_model_request creates it and fills in the
    first half; after_model_request fills in the rest.
    """
    # Request side
    model: str
    messages_count: int
    # The last part of the last message sent to the model on this call
    last_part: Any
    tools: list
    # Response side (filled in by the after hook)
    finish_reason: str = ""
    parts_kinds: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


# The main loop clears this before every agent.iter()
api_call_log: list[ApiCall] = []

hooks = Hooks()


# ---------- API call recording ----------

@hooks.on.before_model_request
async def _record_request(ctx, request_context):
    """
    Create an ApiCall record before every model call.
    """
    msgs = list(request_context.messages)
    last_part = msgs[-1].parts[-1] if msgs and msgs[-1].parts else None
    try:
        tool_names = [t.name for t in request_context.model_request_parameters.function_tools]
    except AttributeError:
        tool_names = []
    api_call_log.append(ApiCall(
        model=request_context.model.model_name,
        messages_count=len(msgs),
        last_part=last_part,
        tools=tool_names,
    ))
    return request_context


@hooks.on.after_model_request
async def _record_response(ctx, *, request_context, response):
    """
    Fill in the response fields of the ApiCall created above once the model call returns.
    """
    if api_call_log:
        call = api_call_log[-1]
        call.finish_reason = str(response.finish_reason) if response.finish_reason else "unknown"
        call.parts_kinds = [p.part_kind for p in response.parts]
        call.input_tokens = response.usage.input_tokens
        call.output_tokens = response.usage.output_tokens
    return response


# ---------- system-reminder injection ----------

def _scan_task_turn_counters(messages) -> tuple[int, int]:
    """
    One reverse scan of the history that computes both (turns since the last task management
    tool, turns since the last task_reminder). Bail out as soon as both are known, so a long
    history is not scanned twice.
    """
    since_mgmt = 0
    since_reminder = 0
    found_mgmt = False
    found_reminder = False
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            if not found_mgmt:
                for part in msg.parts:
                    if isinstance(part, ToolCallPart) and part.tool_name in _TASK_MANAGEMENT_TOOLS:
                        found_mgmt = True
                        break
                if not found_mgmt:
                    since_mgmt += 1
            if not found_reminder:
                since_reminder += 1
        elif isinstance(msg, ModelRequest) and not found_reminder:
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str) and _REMINDER_SENTINELS["task"] in part.content:
                    found_reminder = True
                    break
        if found_mgmt and found_reminder:
            break
    return since_mgmt, since_reminder


def _build_file_reminder(ctx, messages) -> str | None:
    # Single-pass readFileState change detection; looks only at state, not at messages
    return build_reminder_text(ctx.deps.read_file_state)


def _build_task_reminder(ctx, messages) -> str | None:
    # The task reminder only fires once both thresholds are cleared: quiet for long enough,
    # and long enough since the previous reminder
    since_mgmt, since_reminder = _scan_task_turn_counters(messages)
    if since_mgmt < TASK_REMINDER_TURNS_SINCE_WRITE:
        return None
    if since_reminder < TASK_REMINDER_TURNS_BETWEEN:
        return None
    return build_task_reminder_text(ctx.deps.tasks_store)


def _build_job_reminder(ctx, messages) -> str | None:
    # Background jobs that finished mid-turn, and events a monitor piled up in the meantime,
    # both ride along on the next model request
    return build_job_notifications(ctx.deps.job_registry)


# Reminder builders registered to fire on before_model_request: each is a (sentinel, builder)
# pair, where the sentinel is only used for the reverse scan (reused by the task reminder)
_REMINDER_SENTINELS = {
    # The task reminder's marker is simply the sentence its builder always opens with, rather
    # than a separately embedded marker
    "task": "The task tools have not been used recently",
}
_REMINDER_BUILDERS = (_build_file_reminder, _build_task_reminder, _build_job_reminder)


@hooks.on.before_model_request
async def _inject_reminders(ctx, request_context):
    """
    Run each registered reminder builder in turn: whatever returns non-None gets appended to
    request_context.messages. Currently three of them: the stale-file reminder (looks at
    readFileState), the task reminder (looks at turn counts + tasks_store), and job
    notifications, covering both completions and monitor events (looks at job_registry).
    Adding another reminder only takes one more builder, not another copy of the hook
    scaffolding.
    """
    messages = list(request_context.messages)
    appended = []
    for builder in _REMINDER_BUILDERS:
        text = builder(ctx, messages + appended)
        if text is None:
            continue
        appended.append(ModelRequest(parts=[UserPromptPart(content=text)]))
        print_system_text(text)
    if not appended:
        return request_context
    return dataclasses.replace(request_context, messages=messages + appended)


# ---------- API request retries ----------

@hooks.on.model_request
async def _retry_on_error(ctx, *, request_context, handler):
    """
    Wrap the model request and retry with exponential backoff on retryable errors.

    Retries happen inside the wrapper, so the conversation history and the before/after hooks
    are unaffected.
    """
    for attempt in range(MAX_RETRIES + 1):
        try:
            return await handler(request_context)
        except ModelHTTPError as e:
            if e.status_code < 500:
                raise
            if attempt >= MAX_RETRIES:
                console.print(f"[bold red]✗ HTTP {e.status_code}, still failing after {MAX_RETRIES} retries[/]")
                raise
            wait = 2 ** attempt
            console.print(
                f"[bold yellow]⟳ HTTP {e.status_code}, retrying in {wait}s "
                f"({attempt + 1}/{MAX_RETRIES})...[/]"
            )
            await asyncio.sleep(wait)
        except ModelAPIError as e:
            if attempt >= MAX_RETRIES:
                console.print(
                    f"[bold red]✗ Network connection failed, still unreachable after {MAX_RETRIES} retries[/]"
                )
                raise
            wait = 2 ** attempt
            console.print(
                f"[bold yellow]⟳ Network connection failed, retrying in {wait}s "
                f"({attempt + 1}/{MAX_RETRIES})...[/]"
            )
            await asyncio.sleep(wait)


# ---------- Tool call permission checks ----------

@hooks.on.tool_execute
async def _check_permission(ctx, *, call, tool_def, args, handler):
    """
    The permission gate in front of tool execution. "allow" calls the handler and really runs
    the tool; "ask" pops up the approval list; "deny" feeds the reason back as the tool result
    so the model can correct itself.
    In auto mode, "ask" does not open a dialog directly — the LLM classifier decides first.
    """
    decision = permissions.compute_decision(call.tool_name, args)
    if decision == "allow":
        # Cleared: handler(args) is the step that actually runs the tool
        return await handler(args)

    # decision == "ask" and we are in auto mode: let the classifier decide for the user
    if permissions.state.mode == permissions.AUTO:
        # Format the review the same way as thinking and tool_call — icon + label on their own
        # line, content wrapped below — and use blue so the user can see the classifier working
        print_step("[blue]◆ auto_check[/]", f"[blue dim]Asking the LLM to review {call.tool_name}...[/]")
        verdict = await classifier.classify(ctx.messages, call.tool_name, args)

        if verdict.get("error"):
            # The classifier itself failed; fall back to the manual approval dialog below.
            # A failed review must never mean the call is allowed through
            print_step("[yellow]⚠ auto_check[/]", f"[yellow]{verdict['reason']}[/]")
        elif not verdict["should_block"]:
            # The classifier judged it safe: run it, and print the reason so the user can audit
            # at any time; the ✔ label marks it as allowed
            print_step("[blue]✔ auto_check[/]", f"[blue dim]Allowed: {verdict['reason']}[/]")
            return await handler(args)
        else:
            # The classifier judged it dangerous: feed it back to the model like a manual
            # denial, with the reason attached; the ✘ label marks it as blocked
            print_step("[red]✘ auto_check[/]", f"[red]Blocked: {verdict['reason']}[/]")
            return (
                f"A safety check blocked this {call.tool_name} call, so it did not run. Reason: "
                f"{verdict['reason']}. Do not try to work around the block — stop and explain "
                "the situation to the user, and let them decide what to do next."
            )

    # An "ask" in default / acceptEdits mode, or the fallback when the classifier errored in
    # auto mode: show the approval prompt and let the user decide
    choice = await permissions.prompt_approval(call.tool_name, args)
    if choice == "once":
        return await handler(args)
    if choice == "always":
        # Record it in the session allowlist; this tool will not be asked about again this
        # session
        permissions.state.session_allowed.add(call.tool_name)
        return await handler(args)

    # Denied: do not run the tool. Feed the reason back to the model so it stops and waits for
    # the user rather than deciding on its own to route around it
    return (
        f"The user denied the {call.tool_name} call, so it did not run. Stop what you are "
        "doing and wait for the user to tell you what to do next."
    )


# ---------- Tool execution error fallback ----------

@hooks.on.tool_execute_error
async def _handle_tool_error(ctx, *, call, tool_def, args, error):
    """
    When a tool function raises an uncaught exception, do not let the process crash. Return
    the error message as the tool result so the model can correct itself.
    """
    console.print(f"[bold red]✗ Tool {call.tool_name} failed: {error}[/]")
    return f"Tool execution failed: {type(error).__name__}: {error}"
