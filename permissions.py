"""
Permission control: before a tool runs, decide whether to allow, ask, or deny based on the
current permission mode.
"""
from dataclasses import dataclass, field

from prompt_toolkit.application import Application, in_terminal
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style

from memory import store


# Four permission modes
# default: writing files and running commands need authorization; read-only operations are
# allowed automatically
DEFAULT = "default"
# acceptEdits: reading and writing files are allowed automatically; other tools still need
# authorization
ACCEPT_EDITS = "acceptEdits"
# auto: calls that would normally prompt are judged by the LLM classifier — allowed if safe,
# blocked if dangerous
AUTO = "auto"
# bypass: everything is allowed, with no further prompting
BYPASS = "bypass"

# The order the permission modes cycle through on Shift+Tab. auto sits between acceptEdits and
# bypass: less hassle than the former, safer than the latter
MODES = [DEFAULT, ACCEPT_EDITS, AUTO, BYPASS]

# Read-only tools, allowed automatically in every mode (reading changes nothing, so there is no
# risk in allowing it).
# The task_* tools only touch the private data directory under ~/.my-claude-code/tasks/ and
# affect neither the user's project directory nor system state, so they are allowed like
# read-only tools without an approval prompt.
# The ask_user_question tool is by definition asking the user, so running it through approval
# would be a prompt about a prompt; it is allowed like read_file.
# job_kill only terminates background jobs the agent started itself, and starting the process
# was already approved, so terminating it is a de-escalation and is allowed outright.
# run_agent itself changes nothing; permission is pushed down to each of the sub agent's tool
# calls, so dispatching an agent needs no approval.
READONLY_TOOLS = {"read_file", "ask_user_question", "task_create", "task_list", "task_get", "task_update", "job_kill", "run_agent"}
# File-editing tools, allowed automatically in acceptEdits mode
EDIT_TOOLS = {"write_file", "edit_file"}

# The tool self-check registry: the generic permission rules only know the tool name, but
# whether a call is dangerous often depends on the arguments, and only the tool itself really
# understands what its arguments mean
TOOL_SELF_CHECKS = {}


def register_self_check(tool_name: str, check) -> None:
    """
    Tool modules call this to mount their own self check; a self check takes args and returns
    "ask" to require approval, or None to defer to the generic rules.
    """
    TOOL_SELF_CHECKS[tool_name] = check


@dataclass
class PermissionState:
    """
    Process-level permission state: the current mode, plus this session's allowlist.
    The permission mode is process-level: it survives /new and /resume, is not written into the
    jsonl, and only returns to default when the program restarts.
    The allowlist is session-level: switching sessions with /new or /resume clears it.
    """
    # The current permission mode
    mode: str = DEFAULT
    # Tools the user chose "don't ask again" for this session, which are then allowed outright
    session_allowed: set = field(default_factory=set)


state = PermissionState()


def compute_decision(tool_name: str, args: dict) -> str:
    """
    A pure rule-based decision: return "allow" or "ask" for the given tool call under the
    current mode.
    """
    # bypass mode: allow everything, without even consulting the tool self checks (the user
    # chose this mode deliberately and owns the consequences)
    if state.mode == BYPASS:
        return "allow"
    # Tool self check: a call the self check wants approved cannot be overridden by the session
    # allowlist
    check = TOOL_SELF_CHECKS.get(tool_name)
    if check and check(args) == "ask":
        return "ask"
    # Tools the user chose "don't ask again" for this session: allow
    if tool_name in state.session_allowed:
        return "allow"
    # Read-only tools: allowed automatically in every mode
    if tool_name in READONLY_TOOLS:
        return "allow"
    # Writes to the memory directory are allowed automatically: that is the agent's own data
    # directory, it touches neither the user's project nor system state, and prompting there
    # would only interrupt the automatic accumulation of memories
    if tool_name in EDIT_TOOLS and store.is_memory_path(str(args.get("path", ""))):
        return "allow"
    # acceptEdits and auto modes: file edits are allowed, while commands and other tools still
    # go through the checks below.
    # This line exists in auto mode as a fast path — file edits can be decided by the existing
    # rules, which is not worth spending an extra classifier request on
    if state.mode in (ACCEPT_EDITS, AUTO) and tool_name in EDIT_TOOLS:
        return "allow"
    # default mode, or nothing matched any allow rule: ask the user
    return "ask"


def cycle_mode() -> str:
    """
    Cycle through default -> acceptEdits -> auto -> bypass -> default.
    """
    index = MODES.index(state.mode)
    state.mode = MODES[(index + 1) % len(MODES)]
    return state.mode


# Arguments that may hold an entire file's contents; the preview keeps only the beginning.
# Commands, paths and similar arguments are shown in full
BULKY_ARGS = {"content", "old_string", "new_string"}


def _format_call(tool_name: str, args: dict) -> str:
    """
    Render a tool call as an approval preview, e.g. run_command(command=npm test).
    """
    def show(key, value):
        text = " ".join(str(value).split())
        if key in BULKY_ARGS and len(text) > 60:
            return text[:60] + "..."
        return text

    inner = ", ".join(f"{key}={show(key, value)}" for key, value in args.items())
    return f"{tool_name}({inner})"


_STYLE = Style.from_dict({
    "question": "bold",
    "label-current": "#3b82f6 bold",
    "label": "",
    "footer": "#6b7280",
})


class _ApprovalPicker:
    """
    A hand-drawn single-select approval picker, visually aligned with the ask_user_question
    picker.
    """

    def __init__(self, question: str, options: list[tuple[str, str]]):
        # options is a list of (value, label)
        self.question = question
        self.options = options
        self.cursor = 0
        # The selected item's value; stays None when cancelled, which is how run() returns deny
        self.result = None
        self.app = self._build_app()

    def _render_question(self):
        return FormattedText([("class:question", self.question)])

    def _render_options(self):
        lines: list[tuple[str, str]] = []
        for i, (_value, label) in enumerate(self.options):
            is_cursor = (i == self.cursor)
            pointer = "❯" if is_cursor else " "
            cls_label = "class:label-current" if is_cursor else "class:label"
            lines.append((cls_label, f" {pointer}  {i + 1}. {label}"))
            lines.append(("", "\n"))
        return FormattedText(lines)

    def _render_footer(self):
        return FormattedText([("class:footer", "  ↑↓ to move · Enter to confirm · Esc to cancel")])

    def _move(self, delta: int):
        self.cursor = (self.cursor + delta) % len(self.options)

    def _build_app(self) -> Application:
        kb = KeyBindings()

        # Stacked decorators bind one callback to several keys (multiple arguments to kb.add
        # mean "key sequence", not "any of these")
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

        # always_hide_cursor hides the terminal cursor, which would otherwise sit in the top
        # left corner covering the first character of the question
        layout = Layout(HSplit([
            Window(FormattedTextControl(self._render_question), wrap_lines=True, dont_extend_height=True, always_hide_cursor=True),
            Window(FormattedTextControl(self._render_options), dont_extend_height=True, always_hide_cursor=True),
            Window(FormattedTextControl(self._render_footer), height=1, always_hide_cursor=True),
        ]))
        return Application(
            layout=layout,
            key_bindings=kb,
            style=_STYLE,
            full_screen=False,
            mouse_support=False,
            # Erase the whole picker once a choice is made, leaving no options behind in the
            # scrollback
            erase_when_done=True,
        )

    async def run(self) -> str:
        await self.app.run_async()
        return self.result if self.result is not None else "deny"


async def prompt_approval(tool_name: str, args: dict, requester: str = "") -> str:
    """
    Show the approval picker before a tool runs and return "once" / "always" / "deny". When the
    request comes from a sub agent, requester prefixes the question to identify it.
    """
    options = [
        ("once", "Allow"),
        ("always", f"Allow, and don't ask again about {tool_name} this session"),
        ("deny", "Deny"),
    ]
    async with in_terminal():
        question = f"{requester}Allow {_format_call(tool_name, args)} to run?"
        choice = await _ApprovalPicker(question, options).run()
    return choice
