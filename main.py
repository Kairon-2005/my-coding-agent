import asyncio

from pydantic_ai import Agent
from pydantic_graph import End

import compact
import mcp_servers
import permissions
import session
import subagents
from agent import agent, MODEL_NAME, api_call_log
from agent.deps import AgentDeps
from agent.reminders import build_job_notifications
from background_jobs import JobRegistry
from file_history import FileHistory
from memory import background, recall, store
from tasks_store import TasksStore
from ui.commands import (
    COMMANDS,
    SessionState,
    console,
    print_part,
    print_welcome_banner,
)
from ui.input_ui import Repl
from mentions import build_mention_messages, extract_at_mentions


async def handle_command(user_input, state):
    """
    Handle input starting with /.
    Returns 'pass': not a command, hand it to the Agent;
    returns 'continue': the command was handled, move on to the next round;
    returns 'break': the command asked to exit the program.
    """
    if not user_input.startswith("/"):
        return "pass"
    cmd_name, _, args = user_input[1:].partition(" ")
    command = COMMANDS.get(cmd_name)
    if command is None:
        console.print(f"Unknown command: /{cmd_name}. Type /help to see the available commands\n")
        return "continue"
    # Commands that declare they take arguments (such as /compact) get the whole text after the
    # command name
    if command.takes_args:
        result = command.handler(state, args.strip())
    else:
        result = command.handler(state)
    # A few commands (such as /resume) pop up an interactive list and are async, so they need
    # awaiting
    if asyncio.iscoroutine(result):
        result = await result
    return "continue" if result else "break"


def apply_result(state, result):
    """
    After one Agent turn finishes, sync the result back into SessionState.
    """
    state.history = result.all_messages()
    usage = result.usage()
    state.input_tokens += usage.input_tokens
    state.output_tokens += usage.output_tokens
    state.last_api_calls = list(api_call_log)
    # Append this turn's new messages to the session file
    session.append_messages(state.session_id, result.new_messages())


def inject_at_mentions(user_input, state):
    """
    Parse the @path entries in the user's input and slip each referenced file into the
    conversation history disguised as a read_file call, before the Agent starts running.
    """
    paths = extract_at_mentions(user_input)
    if not paths:
        return
    mention_messages = build_mention_messages(paths, state.read_file_state)
    if not mention_messages:
        return
    # Slip them into the history: on its next turn the model sees these "file read" records and
    # believes it read them itself
    state.history += mention_messages
    # Persist them, so /resume restores the referenced file contents along with the session
    session.append_messages(state.session_id, mention_messages)
    # Echo which files were injected in the terminal too, so the user can see the @ reference
    # really took effect
    for msg in mention_messages:
        for part in msg.parts:
            print_part(part)


async def run_agent_loop(user_input, state):
    """
    Unfold agent.run_sync(): drive the Agent loop node by node, printing every step live.
    """
    api_call_log.clear()

    # deps bundles this session's readFileState, tasksStore, file checkpoints and job registry
    # into an AgentDeps injected into the tool layer, where tools reach them via ctx.deps.*
    deps = AgentDeps(
        read_file_state=state.read_file_state,
        tasks_store=state.tasks_store,
        file_history=state.file_history,
        job_registry=state.job_registry,
    )
    async with agent.iter(
        user_input, message_history=state.history, deps=deps,
        toolsets=mcp_servers.active_toolsets(),
    ) as run:
        node = run.next_node

        while not isinstance(node, End):
            node = await run.next(node)

            if Agent.is_call_tools_node(node):
                for part in node.model_response.parts:
                    print_part(part)

            elif Agent.is_model_request_node(node):
                for part in node.request.parts:
                    if part.part_kind in ("tool-return", "retry-prompt"):
                        print_part(part)

    apply_result(state, run.result)
    # Hand the result back to the caller: background memory extraction uses this turn's new
    # messages to decide whether it needs to run
    return run.result


async def main():
    session_id = session.new_session_id()
    # Create the memory directory at startup; the system prompt promises "the directory already
    # exists", so the model does not have to waste a turn confirming it
    store.ensure_memory_dir()
    # This session's TasksStore is persisted under ~/.my-claude-code/tasks/<session_id>/, so it
    # is isolated per session
    tasks_store = TasksStore(session_id=session_id)
    state = SessionState(
        model_name=MODEL_NAME,
        session_id=session_id,
        tasks_store=tasks_store,
        file_history=FileHistory(session_id=session_id),
        job_registry=JobRegistry(session_id=session_id),
    )
    print_welcome_banner("my-claude-code")

    # Load the custom agent definitions from .claude/agents/ in the working directory
    custom_agents = subagents.load_agent_types()
    if custom_agents:
        names = ", ".join(a.name for a in custom_agents)
        console.print(f"[dim]Loaded {len(custom_agents)} custom agent(s): {names}[/]\n")

    # A spinner shows connection progress; otherwise the user would think a cold start fetching
    # packages had hung
    with console.status("Connecting to MCP servers..."):
        mcp_summary = await mcp_servers.startup()
    if mcp_summary:
        console.print(mcp_summary + "\n")

    # The persistent input area: the input box stays for the whole session. The task panel pulls
    # its data through state.tasks_store, so switching sessions with /new or /resume needs no
    # rewiring
    repl = Repl(state)

    async def on_submit(user_input):
        # Every line submitted with Enter comes through here
        # Handle / commands first
        action = await handle_command(user_input, state)
        if action == "break":
            # The command asked to exit, so end the persistent input area
            repl.exit()
            return
        if action == "continue":
            return

        # Check the context watermark before sending the request; past the threshold, compact
        # automatically first
        await compact.auto_compact_if_needed(state)

        # Create a checkpoint: @ references and memory recall have not been injected yet, so
        # len(history) is a clean rewind index
        state.file_history.make_checkpoint(len(state.history), user_input)

        # Parse @ references and slip the referenced files into the history as read_file calls
        inject_at_mentions(user_input, state)

        # The core Agent loop: working... appears when the request starts and is hidden by the
        # Repl once it ends or is interrupted; pressing ESC / Ctrl+C mid-flight interrupts it
        repl.start_working()
        # Recall relevant memories into the history, so the model handles this turn with the
        # experience it has built up
        await recall.inject_memories(user_input, state)
        result = await run_agent_loop(user_input, state)
        # After the turn, extract memories in the background, and check whether it is time for a
        # periodic consolidation while we are there
        background.schedule(state, result.new_messages())

    async def on_system(text):
        # A system-triggered turn (a background job completion notification): skip the
        # checkpoint, @ parsing and memory recall, and run the Agent directly
        await compact.auto_compact_if_needed(state)
        repl.start_working()
        result = await run_agent_loop(text, state)
        background.schedule(state, result.new_messages())

    async def watch_jobs():
        # Idle wake-up: while the REPL is idle, a finished job or a new monitor event is
        # submitted as a system turn, and the model reports it in its own words
        try:
            while True:
                await asyncio.sleep(1)
                if not repl.is_idle:
                    continue
                text = build_job_notifications(state.job_registry)
                if text:
                    repl.submit_system(text)
        except asyncio.CancelledError:
            pass

    async def watch_approvals():
        # Approval requests bubbled up from sub agents: while the main UI is idle, show the
        # approval picker and write the answer back to the suspended sub agent
        try:
            while True:
                await asyncio.sleep(0.5)
                if not repl.is_idle:
                    continue
                req = subagents.pop_pending_approval()
                if req is None:
                    continue
                choice = await permissions.prompt_approval(
                    req.tool_name, req.args,
                    requester=f'The sub agent "{req.job.description}" (job {req.job.id}) requests: ',
                )
                if not req.future.done():
                    req.future.set_result(choice)
        except asyncio.CancelledError:
            pass

    job_watcher = asyncio.ensure_future(watch_jobs())
    approval_watcher = asyncio.ensure_future(watch_approvals())
    try:
        await repl.run(on_submit, on_system)
    finally:
        job_watcher.cancel()
        approval_watcher.cancel()

    # Give the background memory tasks time to wrap up before exiting; killing an extraction
    # halfway through a write would leave a half-finished memory
    await background.drain()
    # Background jobs are real processes: terminate them outright without waiting, so none of
    # them outlives this session
    killed = state.job_registry.shutdown()
    if killed:
        console.print(f"[dim]Terminated {killed} still-running background job(s) on exit[/]")
    await mcp_servers.shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, EOFError):
        pass
