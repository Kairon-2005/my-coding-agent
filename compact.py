"""
Context compaction: one LLM call summarizes the whole conversation into a structured summary,
then a much smaller new history is rebuilt from that summary plus the recently read files.
The manual /compact command and automatic compaction share this flow; only the trigger differs.
"""
import os
import re

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, UserPromptPart
from rich.markdown import Markdown
from rich.padding import Padding

import session
from agent.core import model
from agent.file_state import ReadFileState
from mentions import build_mention_messages
from ui.render import console

# The model's context window size
CONTEXT_WINDOW = 131_072
# Space reserved for the summary output of the compaction call
COMPACT_OUTPUT_RESERVE = 20_000
# An extra safety margin kept below the watermark
AUTO_COMPACT_BUFFER = 10_000
# After this many consecutive automatic compaction failures, stop trying for this session
MAX_COMPACT_FAILURES = 3
# Restoring recently read files after compaction: how many at most, and the total character
# budget
RESTORE_MAX_FILES = 5
RESTORE_MAX_CHARS = 30_000


COMPACT_PROMPT = (
    "IMPORTANT: output plain text only, and do not call any tools.\n\n"
    "- Do not use read_file, edit_file, write_file, run_command or any other tool.\n"
    "- The conversation above already contains everything you need.\n"
    "- Tool calls will be rejected and will waste your only turn — you will not be able to "
    "complete the task.\n"
    "- Your entire reply must be plain text: first an <analysis> block, then a <summary> "
    "block.\n\n"
    "Your task is to write a detailed summary of the conversation so far, focusing on the "
    "user's explicit requests and what you have already done. The summary must retain enough "
    "technical detail that the work can continue seamlessly from it.\n"
    "This compaction instruction is not itself part of the conversation being summarized — do "
    "not mention or quote it in any section, do not count it as a user message, and do not "
    "describe writing the summary as the current work.\n\n"
    "Before writing the formal summary, draft your thinking inside an <analysis> tag: walk "
    "through the conversation in order and check off the user's requests, how you handled them, "
    "the key decisions, filenames and code fragments, and the errors and how they were fixed.\n\n"
    "Then output the formal summary inside a <summary> tag, with the following sections:\n\n"
    "1. Primary requests and intent: record all of the user's explicit requests and intent in "
    "detail\n"
    "2. Key technical concepts: list the important technical concepts, frameworks and "
    "approaches involved\n"
    "3. Files and code: list the specific files and code sections that were viewed, modified or "
    "created, with the key code fragments\n"
    "4. Errors and fixes: list the errors encountered and how they were fixed, paying "
    "particular attention to feedback where the user asked you to do something differently\n"
    "5. All user messages: list every user message verbatim (excluding tool results and this "
    "compaction instruction) without paraphrasing — they are the key to understanding user "
    "feedback and shifts in intent\n"
    "6. Current work and next step: describe precisely what was being done right before the "
    "summary and what comes immediately next, quoting the most recent exchanges verbatim so "
    "nothing drifts when work resumes\n\n"
    "Once more: do not call any tools. Output plain text only — an <analysis> block first, then "
    "a <summary> block."
)


SUMMARY_WRAPPER = (
    "This session continues from a conversation that was compacted because the context filled "
    "up. Here is the summary of that earlier conversation:\n\n"
    "{summary}\n\n"
    "If the summary is missing a detail you need (a specific code fragment, the exact error "
    "text, etc.), you can read the full pre-compaction transcript with read_file: {transcript}\n"
    "Continue working from this summary. Do not recap it to the user — just pick up where the "
    "conversation left off."
)


# A compaction-only agent: no tools are registered, so the model cannot call one even if it
# wants to
summarizer = Agent(model)


def compact_threshold() -> int:
    """
    The watermark that triggers automatic compaction: the window ceiling minus the reserved
    summary output, minus a further safety margin.
    """
    return CONTEXT_WINDOW - COMPACT_OUTPUT_RESERVE - AUTO_COMPACT_BUFFER


def context_tokens(history) -> int:
    """
    Estimate the current context usage from the usage of the most recent model reply: input
    covers everything sent on that turn, plus what it generated.
    """
    for msg in reversed(history):
        if msg.kind == "response" and msg.usage.input_tokens:
            return msg.usage.input_tokens + msg.usage.output_tokens
    return 0


def extract_summary(text: str) -> str:
    """
    First strip the <analysis> draft out wholesale, then take the contents of the <summary>
    block.
    The order matters: the draft may literally mention the <summary> tag, which would throw the
    match off.
    """
    text = re.sub(r"<analysis>.*?</analysis>", "", text, flags=re.DOTALL)
    match = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL)
    text = match.group(1) if match else text
    # Clean up any leftover tag text in the body
    return re.sub(r"</?(analysis|summary)>", "", text).strip()


def build_summary_message(summary: str, transcript_path) -> ModelRequest:
    """
    Wrap the summary in a user message, which becomes the single starting point of the new
    history.
    """
    content = SUMMARY_WRAPPER.format(summary=summary, transcript=transcript_path)
    return ModelRequest(parts=[UserPromptPart(content=content)])


def restore_file_messages(old_state: ReadFileState, new_state: ReadFileState) -> list:
    """
    Re-inject the recently read files: their contents cannot be reconstructed from the summary,
    so the program keeps them itself, subject to a budget cap.
    """
    picked, used = [], 0
    for path in reversed(old_state.paths()):
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        if len(picked) >= RESTORE_MAX_FILES or used + size > RESTORE_MAX_CHARS:
            break
        picked.append(path)
        used += size
    # Restore them in their original read order
    picked.reverse()
    # The same mechanism as @ references: disguise them as read_file calls slipped into the
    # history, registering them in the new readFileState along the way
    return build_mention_messages(picked, new_state)


async def run_compact(state, custom_instructions: str = "") -> None:
    """
    The full compaction flow: one LLM call summarizes the entire history, then the summary plus
    the restored files replace the history wholesale.
    """
    if not state.history:
        console.print("(This session has no conversation yet; nothing to compact)\n")
        return

    prompt = COMPACT_PROMPT
    extra = custom_instructions.strip()
    if extra:
        prompt += "\n\nAdditional requirements:\n" + extra

    console.print("Compacting context, this may take a moment...\n")
    result = await summarizer.run(prompt, message_history=state.history)
    summary = extract_summary(result.output)

    # The cost of the compaction call itself also counts toward the session total
    usage = result.usage()
    state.input_tokens += usage.input_tokens
    state.output_tokens += usage.output_tokens

    # Archive the full transcript before rewriting the session file, so the model can go back
    # and read details the summary could not preserve
    transcript_path = session.archive_session(state.session_id)

    # Swap in a new readFileState: the old registrations expire along with the old history, and
    # the restored files get registered again
    old_state = state.read_file_state
    state.read_file_state = ReadFileState()
    restored = restore_file_messages(old_state, state.read_file_state)
    state.history = [build_summary_message(summary, transcript_path)] + restored
    # Rewrite the session file wholesale with the new history
    session.rewrite_messages(state.session_id, state.history)

    # The old checkpoints' history_index values point at messages that have been compacted
    # away, so discard them all
    fh = state.file_history
    if fh is not None and fh.checkpoints:
        fh.drop_from(fh.checkpoints[0])
    # Memories already surfaced disappear with the old history, so allow them to be recalled
    # again; the in-process API call log is cleared too
    state.surfaced_memories = set()
    state.last_api_calls.clear()

    # The compaction call's input_tokens is exactly the pre-compaction context size
    console.print(f"[magenta]✻ Compaction complete: context was {usage.input_tokens:,} tokens, rebuilt as one summary + {len(restored) // 2} recently read file(s)[/]")
    console.print(f"[dim]The full transcript has been archived at: {transcript_path}[/]")
    console.print(Padding(Markdown(summary), (0, 0, 0, 2)), style="dim")
    console.print()


async def auto_compact_if_needed(state) -> None:
    """
    Called before every request: compact automatically once the context crosses the watermark.
    A failure only prints a warning rather than blocking, and after several consecutive failures
    it stops retrying.
    """
    if state.compact_failures >= MAX_COMPACT_FAILURES:
        return
    used = context_tokens(state.history)
    threshold = compact_threshold()
    if used < threshold:
        return
    console.print(f"[yellow]Context is approaching the limit ({used:,} / {threshold:,} tokens), compacting automatically[/]\n")
    try:
        await run_compact(state)
        state.compact_failures = 0
    except Exception as e:
        state.compact_failures += 1
        console.print(f"[yellow]Automatic compaction failed ({type(e).__name__}: {e}), continuing the conversation[/]\n")
        if state.compact_failures >= MAX_COMPACT_FAILURES:
            console.print("[yellow]Automatic compaction has failed several times in a row; it will not be attempted again this session[/]\n")
