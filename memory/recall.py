"""
Memory recall: before a user message enters the Agent loop, make a separate LLM request to pick
the relevant memories out of the manifest, wrap them in system-reminder messages, and slip them
into the conversation history.
"""
import json
import os

from openai import AsyncOpenAI
from pydantic_ai.messages import ModelRequest, UserPromptPart

import session
from ui.render import print_step

from . import store

# Like the classifier, this request is made separately from the main conversation, outside the
# agent framework
_client = AsyncOpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url="https://api.deepseek.com",
)

RECALL_MODEL = "deepseek-v4-flash"

# How many memories to recall at most per turn
MAX_RECALL = 5
# Very short input (like "go on" or "ok") is usually a continuation and not worth a recall
# request
MIN_INPUT_CHARS = 4

SYSTEM_PROMPT = """You are selecting memories for a coding agent, to help it handle the user's latest input. The user message gives you that input, plus a manifest of the available memories (one memory file per line, with its type, date and description).

Return a list of the memory filenames that are clearly useful for handling this input (at most 5). Only pick memories you can tell will help from the filename and description alone.
- If you are unsure whether a memory is useful, leave it out. Be selective.
- If nothing in the manifest is clearly useful, just return an empty list.

Output JSON only: {"selected_memories": ["filename", ...]}
"""


async def _select(user_input: str, headers: list) -> list[str]:
    """
    Make one separate LLM request to pick the relevant filenames. Fail-open principle: recall is
    a bonus, so on error just treat this turn as having no relevant memories.
    """
    manifest = store.format_manifest(headers)
    try:
        response = await _client.chat.completions.create(
            model=RECALL_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Latest input: {user_input}\n\nMemory manifest:\n{manifest}"},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        selected = json.loads(response.choices[0].message.content).get("selected_memories") or []
    except Exception:
        return []
    # The model may invent filenames, so filter down to the ones that really exist in the
    # manifest
    valid = {h.filename for h in headers}
    return [name for name in selected if isinstance(name, str) and name in valid][:MAX_RECALL]


def _build_reminder(header) -> str:
    """
    Wrap one memory file into a system-reminder body: the relative save time (replaced by a
    freshness warning when older than a day) + the file path + the content.
    """
    content = header.path.read_text(encoding="utf-8")
    content = store.truncate_content(
        content, store.MAX_MEMORY_LINES, store.MAX_MEMORY_BYTES,
        f"This memory was truncated; read the full file with read_file: {header.path}",
    )
    days = store.age_days(header.mtime)
    if days <= 1:
        head = f"Memory (saved {store.age_text(days)}): {header.path}:"
    else:
        # For an older memory, lead with the freshness warning instead, reminding the model to
        # verify before using it
        head = f"{store.staleness_text(days)}\n\nMemory: {header.path}:"
    return f"<system-reminder>\n{head}\n\n{content}\n</system-reminder>"


async def inject_memories(user_input: str, state) -> None:
    """
    The recall entry point triggered by every user message: pick the memories, wrap them into
    messages, slip them into the history and persist them. A memory already injected this session
    is not injected again.
    """
    if len(user_input.strip()) < MIN_INPUT_CHARS:
        return
    headers = [
        h for h in store.scan_memory_files()
        if h.filename not in state.surfaced_memories
    ]
    if not headers:
        return
    selected = await _select(user_input, headers)
    if not selected:
        return

    by_name = {h.filename: h for h in headers}
    injected = []
    for filename in selected:
        header = by_name[filename]
        try:
            text = _build_reminder(header)
        except OSError:
            continue
        injected.append(ModelRequest(parts=[UserPromptPart(content=text)]))
        state.surfaced_memories.add(filename)
        # Echo which memory was recalled in the terminal, so the user can see recall really
        # happened
        print_step("[dim]◇ memory[/]", f"[dim]Recalled memory: {filename} ({store.age_text(store.age_days(header.mtime))})[/]")
    if not injected:
        return

    # Like @ references, slip them into the history and persist them, so a /resume also restores
    # the memories that were recalled
    state.history += injected
    session.append_messages(state.session_id, injected)
