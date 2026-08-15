"""
Shared terminal rendering primitives, reused by commands / permissions / hooks, depending only
on rich.
They were pulled out here to break the circular dependency between commands and
permissions/hooks, so callers can import them straight at the top of the file.
"""
from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.text import Text


# A shared Console instance, which handles ANSI colours across platforms automatically (old
# Windows terminals display correctly too).
# highlight=False turns off Rich's automatic number/string highlighting, leaving only the markup
# we add by hand in effect.
console = Console(highlight=False)


def print_step(label: str, content: str = "") -> None:
    """
    Print one intermediate-step block: the label on its own line, the content indented 2 spaces
    with Padding (so wrapped continuation lines stay indented too), and a blank line at the end.
    """
    console.print(label)
    if content:
        console.print(Padding(content, (0, 0, 0, 2)))
    console.print()


def print_system_text(text: str) -> None:
    """
    Echo a piece of system-injected text (a reminder or a job notification) in a consistent dim
    style.
    """
    print_step("[dim]◇ system[/]", f"[dim]{text[:200]}[/]")


def print_welcome_banner(title: str) -> None:
    """
    Print the startup welcome banner: the title inside a coloured rich.Panel, with a /help hint.
    """
    body = Text.assemble(
        ("✻ ", "bright_magenta"),
        (f"Welcome to {title}\n\n", "bold"),
        ("  /help ", "cyan"),
        ("for available commands", "dim"),
    )
    console.print(Panel(body, border_style="bright_blue", padding=(0, 1), width=48))
    console.print()
