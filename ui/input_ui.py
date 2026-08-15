import asyncio
import re
import time
from html import escape as html_escape

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout.containers import ConditionalContainer, Float, FloatContainer, HSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.layout import Layout
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.patch_stdout import patch_stdout
from rich.markup import escape

import permissions
from mentions import list_candidate_files
from .render import console, print_system_text

# The persistent input area: the input box stays on the bottom of the screen for the whole
# session. Agent output is printed above it via patch_stdout, and pressing ESC / Ctrl+C during a
# request interrupts it immediately.

# The spinner animation frames for the working indicator
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

# The render template for each row of the task panel, keyed by task.status; {s} is the escaped
# subject
_TASK_ROW_TEMPLATES = {
    "completed": "  <ansigreen>✔</ansigreen> <s><ansibrightblack>{s}</ansibrightblack></s>",
    "in_progress": "  <ansiyellow>▶</ansiyellow> <b>{s}</b>",
    "pending": "  <ansibrightblack>☐ {s}</ansibrightblack>",
}


class AtFileCompleter(Completer):
    """
    @ reference completion: while the user is typing an @token, list the matching files as
    dropdown candidates.
    """
    def get_completions(self, document, complete_event):
        # Look only at the text before the cursor, matching the @token currently being typed
        # (the non-whitespace run between the @ and the cursor)
        match = re.search(r"@(\S*)$", document.text_before_cursor)
        if match is None:
            return
        token = match.group(1).lower()
        for path in list_candidate_files():
            # Simple substring fuzzy matching: a hit is the token appearing anywhere in the path,
            # case-insensitively
            if token in path.lower():
                # start_position is the negative token length, so selecting a candidate replaces
                # the part already typed with the full path
                yield Completion(path, start_position=-len(match.group(1)))


class Repl:
    # The persistent input area; main injects an on_submit callback to handle each line of input

    def __init__(self, state):
        self.state = state
        # on_submit is injected by main and handles one line of input (a command, or something
        # for the Agent)
        self._on_submit = None
        # on_system is also injected by main and handles system-triggered turns (such as
        # background job completion notifications)
        self._on_system = None
        # The background task currently handling input, which ESC / Ctrl+C cancels; None means
        # idle
        self._task = None
        # Whether a model request is in flight, which controls whether the working... indicator
        # above is shown
        self.working = False
        self._work_start = 0.0
        self._frame = 0
        # Attach the @ file completer to the input buffer; complete_while_typing makes candidates
        # appear as you type, without pressing Tab
        self._buffer = Buffer(
            multiline=False,
            history=InMemoryHistory(),
            completer=AtFileCompleter(),
            complete_while_typing=True,
        )
        self.app = self._build_app()

    def _prompt_prefix(self, line_number, wrap_count):
        return HTML("<ansicyan>❯ </ansicyan>")

    def _task_lines(self):
        # This is called on every spinner tick (~100ms); the store serves list() from memory, so
        # redrawing this often is not painful
        tasks = self.state.tasks_store.list()
        if not tasks:
            return HTML("")
        rows = [_TASK_ROW_TEMPLATES[t.status].format(s=html_escape(t.subject)) for t in tasks]
        return HTML("\n".join(rows))

    def _working_line(self):
        # The line above the input box: the spinner frame, elapsed time and the interrupt hint,
        # shown only during a request; a ctrl+b hint is appended when a foreground command is
        # running
        frame = _SPINNER[self._frame % len(_SPINNER)]
        elapsed = int(time.monotonic() - self._work_start)
        hint = ""
        if self.state.job_registry.running(background=False):
            hint = " · ctrl+b to background"
        return HTML(f"<ansigreen>{frame}</ansigreen> <b>Working…</b><ansibrightblack> ({elapsed}s elapsed · esc to interrupt{hint})</ansibrightblack>")

    def _mode_line(self):
        # The line below the input box: the current permission mode and the switch hint, with a
        # count per kind appended when background jobs are running
        mode = permissions.state.mode
        line = f"  <ansimagenta><b>▶▶ {mode}</b></ansimagenta><ansibrightblack> (Shift+Tab to switch)</ansibrightblack>"
        running = self.state.job_registry.running(background=True)
        for kind in ("shell", "agent", "monitor"):
            count = sum(1 for job in running if job.kind == kind)
            if count:
                line += f"<ansibrightblack> · </ansibrightblack><ansicyan>{count} {kind}</ansicyan>"
        return HTML(line)

    def _divider(self):
        # A horizontal divider line
        return Window(height=1, char="─", style="fg:ansibrightblack")

    def _build_app(self):
        # Top to bottom: the working indicator (shown only during a request), the task panel
        # (shown only when there are tasks), a divider, the input line, a divider, the mode line
        body = HSplit(
            [
                # The working indicator sits at the very top with the task panel right beneath
                # it, the whole group hugging the divider above the input box
                ConditionalContainer(
                    Window(FormattedTextControl(self._working_line), height=1),
                    filter=Condition(lambda: self.working),
                ),
                # The task panel sizes itself to its content; when the list is empty the
                # ConditionalContainer collapses to 0 rows and takes no space, so no manual
                # toggling is needed
                ConditionalContainer(
                    Window(
                        FormattedTextControl(self._task_lines),
                        height=Dimension(min=0),
                        dont_extend_height=True,
                    ),
                    filter=Condition(lambda: len(self.state.tasks_store.list()) > 0),
                ),
                self._divider(),
                # The input line takes only the height of its content, expanding as it wraps
                Window(
                    BufferControl(buffer=self._buffer),
                    get_line_prefix=self._prompt_prefix,
                    height=Dimension(min=1),
                    wrap_lines=True,
                    dont_extend_height=True,
                ),
                self._divider(),
                Window(FormattedTextControl(self._mode_line), height=1),
            ]
        )
        # A FloatContainer holds the input area, with a completion menu floating on top that
        # appears at the cursor position
        layout = Layout(
            FloatContainer(
                content=body,
                floats=[
                    Float(
                        xcursor=True,
                        ycursor=True,
                        content=CompletionsMenu(max_height=8, scroll_offset=1),
                    ),
                ],
            )
        )
        return Application(layout=layout, key_bindings=self._build_key_bindings())

    def _build_key_bindings(self):
        kb = KeyBindings()

        @kb.add("enter")
        def _(event):
            self._on_enter()

        @kb.add("c-c")
        def _(event):
            # During a request, interrupt the current Agent loop; when idle, exit the program
            if self._task is not None:
                self._task.cancel()
            else:
                event.app.exit()

        @kb.add("escape")
        def _(event):
            # During a request, interrupt; when idle, clear the input line
            if self._task is not None:
                self._task.cancel()
            else:
                self._buffer.reset()

        @kb.add("c-d")
        def _(event):
            # Exit when idle and the input is empty
            if self._task is None and not self._buffer.text:
                event.app.exit()

        @kb.add("s-tab")
        def _(event):
            # Cycle through the permission modes
            permissions.cycle_mode()

        @kb.add("c-b")
        def _(event):
            # Move commands currently running in the foreground to the background; the tool call
            # returns immediately with a job id
            self.state.job_registry.move_to_background()

        return kb

    def _on_enter(self):
        # If the completion menu is open with a highlighted item, Enter accepts the completion
        # instead of submitting
        if self._buffer.complete_state and self._buffer.complete_state.current_completion:
            self._buffer.apply_completion(self._buffer.complete_state.current_completion)
            return
        # No new submissions during a request (the input box stays, Enter just does not start
        # another turn)
        if self._task is not None:
            return
        text = self._buffer.text.strip()
        if not text:
            self._buffer.reset()
            return
        # Store it in the input history and clear the input line
        self._buffer.history.append_string(text)
        self._buffer.reset()
        # Echo the line into the scrollback above for the record (the input box is persistent, so
        # without echoing, the line would vanish on submit)
        self._echo_input(text)
        # Hand the processing to a background task, so handling Enter returns immediately and the
        # input box keeps rendering and stays interruptible
        self._task = self.app.create_background_task(self._process(text))

    def _echo_input(self, text):
        # Echo the line just submitted: ❯ text between two dividers, matching the look of the
        # input box
        rule = "─" * console.width
        console.print(f"[bright_black]{rule}[/]")
        console.print(f"[cyan]❯[/] {escape(text)}")
        console.print(f"[bright_black]{rule}[/]")
        console.print()

    async def _process(self, text, handler=None):
        # The background task: hand off to the matching callback (on_submit for user input by
        # default), catching interruptions and exceptions in one place
        handler = handler or self._on_submit
        try:
            await handler(text)
        except asyncio.CancelledError:
            console.print("\n[bold yellow]Interrupted[/]\n")
        except Exception as e:
            console.print(f"\n[bold red]✗ {type(e).__name__}: {e}[/]\n")
        finally:
            self._task = None
            self.working = False
            # After /rewind rewinds the conversation, put the original input back in the box so
            # the user can tweak it and resend
            if self.state.pending_input:
                self._buffer.text = self.state.pending_input
                self._buffer.cursor_position = len(self.state.pending_input)
                self.state.pending_input = ""
            self.app.invalidate()

    def start_working(self):
        # Enter the in-request state, showing working... above; _process's finally clears it once
        # the request ends or is interrupted
        self.working = True
        self._work_start = time.monotonic()
        self.app.invalidate()

    @property
    def is_idle(self):
        return self._task is None

    def submit_system(self, text) -> None:
        """
        Submit a system-triggered turn (such as a background job completion notification); the
        caller confirms is_idle first.
        """
        print_system_text(text)
        self._task = self.app.create_background_task(self._process(text, self._on_system))

    def exit(self):
        # End the persistent input area (used by the /exit command)
        self.app.exit()

    async def run(self, on_submit, on_system):
        # Run the REPL until the user exits; on_submit handles user input, on_system handles
        # system-triggered turns
        self._on_submit = on_submit
        self._on_system = on_system
        # The heartbeat for the spinner animation: redraw periodically during a request
        ticker = asyncio.ensure_future(self._tick())
        try:
            # patch_stdout makes the Agent's rich output print above the input box instead of
            # trampling it
            with patch_stdout(raw=True):
                await self.app.run_async()
        finally:
            ticker.cancel()

    async def _tick(self):
        try:
            while True:
                await asyncio.sleep(0.1)
                if self.working:
                    self._frame += 1
                    self.app.invalidate()
        except asyncio.CancelledError:
            pass
