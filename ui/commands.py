import difflib
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

import questionary
from prompt_toolkit.application import Application, in_terminal
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from rich.markdown import Heading, Markdown
from rich.markup import escape
from rich.padding import Padding

import compact
import mcp_servers
import permissions
import session
import subagents
from agent import ReadFileState
from background_jobs import JobRegistry
from file_history import FileHistory
from memory import background, store
from tasks_store import TasksStore
from .render import console, print_step, print_welcome_banner


class LeftAlignedHeading(Heading):
    """
    rich renders Markdown headings centred by default, which looks misaligned in a wide
    terminal; override it to left-align.
    """
    def __rich_console__(self, console, options):
        text = self.text
        text.justify = "left"
        yield text


# Globally replace Markdown's heading rendering element
Markdown.elements["heading_open"] = LeftAlignedHeading


@dataclass
class SessionState:
    """
    Session state shared across commands; the main loop passes it to every command handler.
    """
    history: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model_name: str = ""
    # The current session ID, which decides which jsonl file the conversation history is written
    # to
    session_id: str = ""
    # Records of every model API call triggered by the most recent user input
    last_api_calls: list = field(default_factory=list)
    # This session's readFileState, injected into the file tools; a new instance is swapped in
    # when switching sessions
    read_file_state: ReadFileState = field(default_factory=ReadFileState)
    # This session's TasksStore, injected into the task tools; it is persisted under
    # ~/.my-claude-code/tasks/<session_id>/, so main has to construct and pass it explicitly
    tasks_store: TasksStore | None = None
    # The memory filenames already recalled and injected this session, so the same memory is not
    # injected twice
    surfaced_memories: set = field(default_factory=set)
    # This session's file checkpoints, which /rewind uses to rewind files and the conversation;
    # constructed and passed in by main
    file_history: FileHistory | None = None
    # This session's background job registry, injected into the shell tool; constructed and
    # passed in by main
    job_registry: JobRegistry | None = None
    # The original prompt to put back into the input box after /rewind rewinds the conversation;
    # the Repl consumes it once the command finishes
    pending_input: str = ""
    # The number of consecutive automatic compaction failures; retrying stops at the limit
    compact_failures: int = 0


@dataclass
class Command:
    name: str
    description: str
    # A handler returning False means the main loop should exit
    handler: Callable[..., bool]
    # Whether it takes the argument string following the command name (like /compact's extra
    # instructions)
    takes_args: bool = False


def _truncate(text, limit: int = 120) -> str:
    """
    Truncate and escape; used for potentially long content such as tool arguments, return values
    and user input.
    """
    text = str(text).strip()
    text = text if len(text) <= limit else text[:limit] + "..."
    return escape(text)


def _full(text) -> str:
    """
    Show in full, escaping but not truncating; used for thinking and assistant text, which the
    user cares about.
    """
    return escape(str(text).strip())


def _format_part_line(part) -> Optional[str]:
    """
    Format a single part of a message as a string with Rich markup.
    Layout: the icon + role label on their own line, with the content wrapped onto the next line
    rather than separated by a "|".
    """
    # Content lines are indented 2 spaces to line up with the role name after the icon (which
    # takes 2 columns: the icon plus a space)
    kind = part.part_kind
    if kind == "user-prompt":
        return f"[cyan]❯ user[/]\n  {_truncate(part.content)}"
    if kind == "thinking":
        # The whole thinking block is dim to lower its visual weight; it is not truncated, so the
        # reasoning is preserved in full
        return f"[dim]✻ thinking[/]\n  [dim]{_full(part.content)}[/]"
    if kind == "text":
        content = (part.content or "").strip()
        if not content:
            return None
        # The assistant's final answer is what the user cares about most, so show it in full
        return f"[green]● assistant[/]\n  {_full(content)}"
    if kind == "tool-call":
        # Commands and paths routinely run to hundreds of characters, so arguments are truncated
        # at a more generous 500
        return f"[yellow]⏺ tool_call[/]\n  [yellow dim]{part.tool_name}({_truncate(part.args, 500)})[/]"
    if kind == "tool-return":
        # A successful tool return, labelled with ✔
        return f"[magenta]✔ tool_return[/]\n  [magenta dim]{part.tool_name} -> {_truncate(part.content)}[/]"
    if kind == "retry-prompt":
        # After a tool raises ModelRetry, the SDK generates a retry-prompt feeding the error back
        # to the model; the ✘ label marks the call as failed
        return f"[yellow]✘ tool_retry[/]\n  [yellow dim]{part.tool_name} -> {_truncate(part.content)}[/]"
    return None


def print_assistant_markdown(content: str) -> None:
    """
    The model's replies are naturally Markdown, so render the whole block rather than printing
    the raw text.
    """
    console.print("[green]● assistant[/]")
    # Markdown is a block-level render object and cannot follow an inline prefix, so it starts on
    # its own line, indented 2 spaces to line up with the role name
    console.print(Padding(Markdown(content), (0, 0, 0, 2)))


# The maximum number of lines shown in a read / write content preview; the rest collapses into
# "… +N lines"
_PREVIEW_MAX_LINES = 8


def _preview_numbered(content: str) -> Optional[str]:
    """
    Add green line numbers to content and truncate it into a preview; used to display what
    write_file is writing.
    """
    lines = content.splitlines()
    if not lines:
        return None
    width = len(str(len(lines)))
    shown = lines[:_PREVIEW_MAX_LINES]
    out = [f"  [green]{i:>{width}}[/] {escape(ln)}" for i, ln in enumerate(shown, 1)]
    if len(lines) > _PREVIEW_MAX_LINES:
        out.append(f"  [dim]… +{len(lines) - _PREVIEW_MAX_LINES} lines[/]")
    return "\n".join(out)


def _preview_diff(old: str, new: str) -> str:
    """
    Use difflib to render old -> new as a red/green diff: removed lines red, added lines green,
    unchanged lines dim.
    """
    out = []
    for line in difflib.ndiff(old.splitlines(), new.splitlines()):
        tag, body = line[:2], escape(line[2:])
        if tag == "- ":
            out.append(f"  [red]- {body}[/]")
        elif tag == "+ ":
            out.append(f"  [green]+ {body}[/]")
        elif tag == "  ":
            out.append(f"  [dim]  {body}[/]")
        # "? " lines are difflib's character-level hints, skipped and not displayed
    return "\n".join(out)


def _print_file_op(part) -> bool:
    """
    Rich display for the file tools: a red/green diff for edit, a numbered write preview for
    write, and numbered read output for read. Returns True when it has handled the part.
    """
    # This special-cases on tool name rather than building a registry the way permissions does:
    # the display logic depends on rich, and letting the tool layer register a renderer would
    # make the agent layer depend backwards on the UI layer, which is not worth it
    kind = part.part_kind
    if kind == "tool-call" and part.tool_name in ("edit_file", "write_file"):
        args = part.args_as_dict()
        path = escape(str(args.get("path", "")))
        # The label line and the "tool name(path)" content line are formatted identically for
        # edit and write, so they are printed together; only the preview below differs
        console.print("[yellow]⏺ tool_call[/]")
        console.print(Padding(f"[yellow dim]{part.tool_name}({path})[/]", (0, 0, 0, 2)))
        if part.tool_name == "edit_file":
            console.print(_preview_diff(args.get("old_string", ""), args.get("new_string", "")))
        else:
            block = _preview_numbered(args.get("content", ""))
            if block:
                console.print(block)
        return True
    if kind == "tool-return" and part.tool_name == "read_file":
        # read_file's return is already numbered content, so preview it truncated by line
        console.print("[magenta]✔ tool_return[/]")
        console.print(Padding("[magenta dim]read_file[/]", (0, 0, 0, 2)))
        lines = str(part.content).splitlines()
        for ln in lines[:_PREVIEW_MAX_LINES]:
            console.print(f"  [dim]{escape(ln)}[/]")
        if len(lines) > _PREVIEW_MAX_LINES:
            console.print(f"  [dim]… +{len(lines) - _PREVIEW_MAX_LINES} lines[/]")
        return True
    return False


def print_part(part) -> None:
    """
    Render a single message part: assistant text goes through Markdown, file operations get the
    rich display, and every other part is a single line of text.
    """
    if part.part_kind == "text":
        content = (part.content or "").strip()
        if content:
            print_assistant_markdown(content)
            # A blank line after each role block, so blocks are not crammed together
            console.print()
        return
    # The file tools (read / edit / write) get their own rich display
    if _print_file_op(part):
        console.print()
        return
    line = _format_part_line(part)
    if line:
        label, _, body = line.partition("\n")
        # body looks like "  [markup]…"; strip the literal 2 leading spaces and let print_step
        # indent it with Padding (so wrapped continuation lines stay indented too)
        print_step(label, body[2:])


def print_agent_steps(new_messages) -> None:
    """
    Called from the main loop: display the intermediate steps the Agent added this turn
    (thinking, text, tool calls, tool returns).
    """
    for msg in new_messages:
        for part in msg.parts:
            # Do not re-display what the user just typed in the main loop
            if part.part_kind == "user-prompt":
                continue
            print_part(part)


def cmd_exit(state: SessionState) -> bool:
    console.print("Goodbye 👋")
    return False


def cmd_help(state: SessionState) -> bool:
    console.print("Available commands:")
    for cmd in COMMANDS.values():
        console.print(f"  /{cmd.name:<10} {cmd.description}")
    console.print()
    return True


def _swap_job_registry(state: SessionState) -> JobRegistry:
    """
    Terminate the old session's still-running jobs (they are real processes tied to the session)
    and swap in a fresh registry.
    """
    killed = state.job_registry.shutdown()
    if killed:
        console.print(f"[dim]Terminated {killed} still-running background job(s)[/]")
    return JobRegistry(session_id=state.session_id)


def cmd_new(state: SessionState) -> bool:
    """
    Start a new session: clear the history, token counters and API call records, and switch to a
    new session ID.
    """
    state.history.clear()
    state.input_tokens = 0
    state.output_tokens = 0
    state.last_api_calls.clear()
    state.compact_failures = 0
    state.session_id = session.new_session_id()
    # The permission allowlist is session-level; "don't ask again this session" should not carry
    # into a new session
    permissions.state.session_allowed.clear()
    # readFileState is session-level too: a new session starts blank and does not inherit the
    # files the old one read
    state.read_file_state = ReadFileState()
    # The TasksStore is persisted per session (~/.my-claude-code/tasks/<session_id>/), so
    # switching sessions swaps in a new one; the task panel picks up the new store on its next
    # redraw
    state.tasks_store = TasksStore(session_id=state.session_id)
    # The recall dedup set is session-level, so old memories can be recalled again in a new
    # session
    state.surfaced_memories = set()
    # File checkpoints are isolated per session too, so a new session starts recording from zero
    state.file_history = FileHistory(session_id=state.session_id)
    # Background jobs do not cross sessions: terminate the old ones and swap in a new registry
    state.job_registry = _swap_job_registry(state)
    console.print("Started a new session\n")
    return True


def _one_line(text, limit: int = 50) -> str:
    """
    Collapse whitespace onto one line and truncate; plain text for prompt_toolkit, with no Rich
    escaping.
    """
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def _summary_line(mtime, prompt: str) -> str:
    """
    Assemble one line of display text for the session list: the modification time + a summary of
    the first user input.
    """
    return f"{mtime:%m-%d %H:%M}  {_one_line(prompt)}"


def _recount_tokens(state: SessionState) -> None:
    """
    Recompute the session's token usage from the conversation history; every model reply carries
    its usage.
    Called wherever the history is replaced wholesale (/resume restoring a session, /rewind
    truncating it).
    """
    state.input_tokens = sum(
        m.usage.input_tokens for m in state.history if m.kind == "response"
    )
    state.output_tokens = sum(
        m.usage.output_tokens for m in state.history if m.kind == "response"
    )


async def cmd_resume(state: SessionState) -> bool:
    """
    List the current project's past sessions and restore the conversation history of the one
    picked.
    It runs on the REPL's event loop, hence async: in_terminal hands the terminal to questionary
    and restores the input box afterwards.
    """
    sessions = session.list_sessions()
    if not sessions:
        console.print("(This project has no past sessions yet)\n")
        return True

    choices = [
        questionary.Choice(title=_summary_line(mtime, prompt), value=sid)
        for sid, mtime, prompt in sessions
    ]
    async with in_terminal():
        selected = await questionary.select(
            "Pick a session to restore (up/down to move, Enter to confirm):", choices=choices
        ).ask_async()
    # The user pressed Ctrl+C to cancel the selection
    if selected is None:
        return True

    # Restore the conversation history and switch the session ID to the old session, so later
    # messages keep being appended to the same file
    state.history = session.load_history(selected)
    state.session_id = selected
    # The permission allowlist is session-level, so clear it after switching sessions
    permissions.state.session_allowed.clear()
    # readFileState is session-level too, so swap in a new instance after switching. The restored
    # history does contain traces of reads, but files may have changed after the process exited
    # and the mtimes are no longer trustworthy, so it is safer to make the first edit after a
    # restore read the file again
    state.read_file_state = ReadFileState()
    # The TasksStore points at the current session_id's directory, so restoring picks the old
    # task list straight back up (each task is a separate JSON already on disk)
    state.tasks_store = TasksStore(session_id=state.session_id)
    # The recall dedup set starts empty again: a memory already injected in the restored history
    # may be recalled once more, which is harmless
    state.surfaced_memories = set()
    # File checkpoints are restored with the session: the constructor loads that session's
    # persisted checkpoints.json, so the old checkpoints work straight away
    state.file_history = FileHistory(session_id=state.session_id)
    # Background jobs do not cross sessions: terminate the old ones, and the restored session
    # starts from an empty registry
    state.job_registry = _swap_job_registry(state)

    # Add the restored session's token usage back into the totals
    _recount_tokens(state)
    # The most recent turn's API call records are only valid within the process and cannot be
    # restored, so clear them
    state.last_api_calls.clear()
    state.compact_failures = 0

    # Replay the restored conversation onto the screen
    console.print(f"\nRestored session {selected[:8]}, {len(state.history)} message(s):\n")
    for msg in state.history:
        for part in msg.parts:
            # Replay and live output share the same part rendering logic
            print_part(part)
    console.print()
    return True


# The rewind picker's colours: the current item highlighted blue, descriptions and the footer
# muted, added/removed line counts green/red
_PICKER_STYLE = Style.from_dict({
    "question": "bold",
    "label-current": "#3b82f6 bold",
    "label": "",
    "desc": "#6b7280",
    "plus": "#10b981",
    "minus": "#ef4444",
    "footer": "#6b7280",
})


class _ListPicker:
    """
    A hand-drawn single-select picker where each option can carry one muted description line,
    visually aligned with the permission approval picker.
    """

    def __init__(self, question: str, options: list, header: list | None = None):
        # options is a list of (value, label, desc); desc is a list of FormattedText fragments,
        # or None for no description line
        self.question = question
        self.options = options
        # header is a list of FormattedText fragments rendered between the question and the
        # options
        self.header = header
        self.cursor = 0
        # The selected item's value; stays None when cancelled with Esc / Ctrl+C
        self.result = None
        self.app = self._build_app()

    def _render_question(self):
        return FormattedText([("class:question", self.question)])

    def _render_header(self):
        return FormattedText(self.header)

    def _render_options(self):
        lines: list[tuple[str, str]] = []
        for i, (_value, label, desc) in enumerate(self.options):
            is_cursor = (i == self.cursor)
            pointer = "❯" if is_cursor else " "
            cls_label = "class:label-current" if is_cursor else "class:label"
            lines.append((cls_label, f" {pointer}  {i + 1}. {label}"))
            lines.append(("", "\n"))
            if desc:
                # Indent the description line to line up with the label text
                lines.append(("", "       "))
                lines.extend(desc)
                lines.append(("", "\n"))
        return FormattedText(lines)

    def _render_footer(self):
        return FormattedText([("class:footer", "  ↑↓ to move · Enter to confirm · Esc to cancel")])

    def _move(self, delta: int):
        self.cursor = (self.cursor + delta) % len(self.options)

    def _build_app(self) -> Application:
        kb = KeyBindings()

        @kb.add("up")
        @kb.add("k")
        def _(event):
            self._move(-1)

        @kb.add("down")
        @kb.add("j")
        def _(event):
            self._move(1)

        @kb.add("enter")
        def _(event):
            self.result = self.options[self.cursor][0]
            self.app.exit()

        @kb.add("escape")
        @kb.add("c-c")
        def _(event):
            self.app.exit()

        windows = [
            Window(FormattedTextControl(self._render_question), height=1, always_hide_cursor=True),
            Window(FormattedTextControl(self._render_options), dont_extend_height=True, always_hide_cursor=True),
            Window(FormattedTextControl(self._render_footer), height=1, always_hide_cursor=True),
        ]
        if self.header:
            windows.insert(1, Window(
                FormattedTextControl(self._render_header),
                dont_extend_height=True, always_hide_cursor=True,
            ))
        layout = Layout(HSplit(windows))
        return Application(
            layout=layout,
            key_bindings=kb,
            style=_PICKER_STYLE,
            full_screen=False,
            mouse_support=False,
            # Erase the whole picker once a choice is made, leaving no options behind in the
            # scrollback
            erase_when_done=True,
        )

    async def run(self):
        await self.app.run_async()
        return self.result


def _age_text(timestamp: float) -> str:
    """
    Turn a timestamp into a relative time like "14 minutes ago".
    """
    seconds = max(0, time.time() - timestamp)
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} minutes ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} hours ago"
    return f"{int(seconds // 86400)} days ago"


def _changes_headline(changes) -> tuple:
    """
    Squash a FileChange list into (name, insertions, deletions): a single file shows the
    filename, several files show the count.
    """
    plus = sum(c.insertions for c in changes)
    minus = sum(c.deletions for c in changes)
    if len(changes) == 1:
        name = os.path.basename(changes[0].path)
    else:
        name = f"{len(changes)} files"
    return name, plus, minus


def _changes_fragments(changes) -> list:
    """
    Render a FileChange list into the picker's description fragments: "main.py +12 -3" or "no
    code changes".
    """
    if not changes:
        return [("class:desc", "no code changes")]
    name, plus, minus = _changes_headline(changes)
    return [
        ("class:desc", f"{name} "),
        ("class:plus", f"+{plus}"),
        ("class:minus", f" -{minus}"),
    ]


async def cmd_rewind(state: SessionState) -> bool:
    """
    Rewind to a past checkpoint: pick the checkpoint first, then choose whether to rewind the
    conversation, the code, or both.
    """
    fh = state.file_history
    if fh is None or not fh.checkpoints:
        console.print("(No checkpoints to rewind to yet; one is created automatically with every message)\n")
        return True

    # Checkpoints are listed newest first, each annotated with how much that turn changed
    cps = list(reversed(fh.checkpoints))
    options = [
        (i, _one_line(s.prompt), _changes_fragments(fh.turn_stats(s)))
        for i, s in enumerate(cps)
    ]
    async with in_terminal():
        picked = await _ListPicker("Rewind to before which message:", options).run()
    if picked is None:
        return True
    cp = cps[picked]
    # The confirmation shows the cumulative cost: every change that would be undone to get from
    # the current state back to the checkpoint
    plan = fh.diff_stats(cp)

    # The confirmation text is rendered by the picker as the second-level menu's header
    header = [
        ("", "\n"),
        ("class:desc", f"  │ {_one_line(cp.prompt, 100)}\n"),
        ("class:desc", f"  │ ({_age_text(cp.timestamp)})\n"),
        ("", "\n"),
    ]
    if plan:
        name, plus, minus = _changes_headline(plan)
        header += [
            ("", "The code will be restored by "),
            ("class:plus", f"+{plus}"),
            ("class:minus", f" -{minus}"),
            ("", f" ({name})\n"),
        ]
    else:
        header.append(("class:desc", "No code changes\n"))
    header.append(("class:desc", "⚠ Files changed manually or via run_command are not affected by the rewind\n\n"))

    channel_options = [
        ("both", "Rewind both the conversation and the code", None),
        ("conversation", "Rewind the conversation only", None),
        ("code", "Rewind the code only", None),
        (None, "Cancel", None),
    ]
    async with in_terminal():
        channel = await _ListPicker("This will rewind to just before you sent that message:", channel_options, header=header).run()
    if channel is None:
        return True

    # Rewind the files before the conversation; the order matters, because rewinding the
    # conversation discards this checkpoint along with everything after it
    if channel in ("both", "code"):
        fh.rewind_files(cp)
    if channel in ("both", "conversation"):
        # Truncate the in-memory history and rewrite the session file wholesale
        state.history = state.history[: cp.history_index]
        session.rewrite_messages(state.session_id, state.history)
        # The checkpoints for the truncated conversation are meaningless now, so discard them
        fh.drop_from(cp)
        # Put the rewound input back in the box so the user can tweak it and resend
        state.pending_input = cp.prompt
        # Recount tokens from the remaining history, clear the in-process API call records, and
        # allow memories to be recalled again
        _recount_tokens(state)
        state.last_api_calls.clear()
        state.surfaced_memories = set()
        state.compact_failures = 0
    # Whichever channel was rewound, the content and mtimes registered in readFileState are stale
    # and must be cleared, or the read-before-write gate would let through an edit based on the
    # old content
    state.read_file_state = ReadFileState()

    console.print(f"Rewound to the checkpoint at {datetime.fromtimestamp(cp.timestamp):%H:%M}\n")
    return True


async def cmd_compact(state: SessionState, args: str = "") -> bool:
    """
    Compact the context manually, optionally with extra instructions, e.g.
    /compact focus on the file changes.
    """
    try:
        await compact.run_compact(state, custom_instructions=args)
    except Exception as e:
        console.print(f"[red]Compaction failed: {type(e).__name__}: {e}[/]\n")
    return True


def cmd_status(state: SessionState) -> bool:
    console.print(f"Model:              {state.model_name}")
    console.print(f"Permission mode:    {permissions.state.mode}")
    console.print(f"Messages in history: {len(state.history)}")
    used = compact.context_tokens(state.history)
    threshold = compact.compact_threshold()
    if used:
        console.print(f"Context in use (estimated): {used:,} / {threshold:,} tokens ({used * 100 // threshold}%)")
    else:
        console.print(f"Context in use (estimated): no data yet (auto-compaction threshold {threshold:,} tokens)")
    console.print(f"Total input tokens:  {state.input_tokens}")
    console.print(f"Total output tokens: {state.output_tokens}\n")
    return True


def cmd_mcp(state: SessionState) -> bool:
    """
    Show the connection status and tool list of every configured MCP server.
    """
    if not mcp_servers.RECORDS:
        console.print(f"No MCP servers configured. Add them in .mcp.json in the project root, or in {mcp_servers.USER_CONFIG}.\n")
        return True
    for record in mcp_servers.RECORDS:
        console.print(f"[bold]{record.server.id}[/]  [dim]{escape(record.transport)}[/]")
        if record.status == "connected":
            console.print(f"  [green]Connected[/], {len(record.tool_names)} tools")
            for name in record.tool_names:
                console.print(f"    - {name}")
        else:
            console.print(f"  [red]Connection failed[/]: {escape(record.error)}")
        console.print()
    return True


def cmd_memory(state: SessionState) -> bool:
    """
    Show the memory directory, every memory file and the MEMORY.md index.
    """
    console.print(f"Memory directory: {store.memory_dir()}\n")
    headers = store.scan_memory_files()
    if not headers:
        console.print("(No memories yet; they accumulate as you talk)\n")
        return True
    for h in headers:
        age = store.age_text(store.age_days(h.mtime))
        console.print(escape(f"  [{h.type or '?'}] {h.filename} ({age})"))
        console.print(f"      [dim]{escape(h.description)}[/]")
    console.print()
    index = store.read_index()
    if index:
        console.print("MEMORY.md index:")
        console.print(Padding(Markdown(index), (0, 0, 0, 2)))
        console.print()
    return True


async def cmd_dream(state: SessionState) -> bool:
    """
    Trigger memory consolidation manually, skipping the automatic gates so the effect is visible
    immediately.
    """
    console.print("Consolidating memories, this may take a moment...\n")
    try:
        await background.dream(list(state.history), force=True, session_id=state.session_id)
    except Exception as e:
        console.print(f"[red]Consolidation failed: {type(e).__name__}: {e}[/]\n")
    console.print()
    return True


def cmd_api_detail(state: SessionState) -> bool:
    """
    Show the metadata of every model API call triggered by the most recent user input.
    """
    if not state.last_api_calls:
        console.print("(No model calls recorded yet; send a message first)\n")
        return True

    console.print(f"The most recent turn made {len(state.last_api_calls)} model API call(s)\n")

    for i, call in enumerate(state.last_api_calls, 1):
        console.print(f"[bold]Call #{i}[/]")
        console.print(f"  Request:")
        console.print(f"    model:        {call.model}")
        console.print(f"    messages:     {call.messages_count}")
        if call.last_part is not None:
            preview = _format_part_line(call.last_part)
            if preview:
                console.print(f"    last_message: {preview}")
        console.print(f"    tools:        {', '.join(call.tools)}")
        console.print(f"  Response:")
        console.print(f"    finish_reason: {call.finish_reason}")
        console.print(f"    parts:         {', '.join(call.parts_kinds)}")
        console.print(f"    usage:         input={call.input_tokens}, output={call.output_tokens}")
        console.print()
    return True


def cmd_agents(state: SessionState) -> bool:
    """
    List the agent types available to run_agent.
    """
    for atype in subagents.list_agent_types():
        source = "built-in" if atype.source == "built-in" else f"custom: {atype.source}"
        console.print(f"  [bold]{atype.name}[/] [bright_black]({source})[/]")
        console.print(f"      {escape(atype.description)}")
        console.print(f"      [bright_black]Tools: {', '.join(atype.tool_names)}[/]")
    console.print()
    return True


def cmd_jobs(state: SessionState) -> bool:
    """
    List this session's background jobs and their status.
    """
    jobs = [job for job in state.job_registry.list() if job.background]
    if not jobs:
        console.print("(This session has no background jobs yet)\n")
        return True
    for job in jobs:
        console.print(f"  {job.id} {escape(f'[{job.status}]')} {escape(job.description)}")
        console.print(f"      Log: {job.log_path}")
    console.print()
    return True


COMMANDS = {
    "new": Command("new", "Start a new session", cmd_new),
    "resume": Command("resume", "Restore a past session", cmd_resume),
    "rewind": Command("rewind", "Rewind to an earlier checkpoint", cmd_rewind),
    "compact": Command("compact", "Compact the context (extra instructions optional)", cmd_compact, takes_args=True),
    "status": Command("status", "Show the current session status", cmd_status),
    "jobs": Command("jobs", "List background jobs", cmd_jobs),
    "agents": Command("agents", "List the available sub agent types", cmd_agents),
    "mcp": Command("mcp", "Show MCP server status and tools", cmd_mcp),
    "memory": Command("memory", "Show long-term memory", cmd_memory),
    "dream": Command("dream", "Consolidate long-term memory now", cmd_dream),
    "api-detail": Command("api-detail", "Show details of the most recent model API calls", cmd_api_detail),
    "help": Command("help", "Show the available commands", cmd_help),
    "exit": Command("exit", "Exit the program", cmd_exit),
}
