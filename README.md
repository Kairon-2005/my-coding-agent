# my-claude-code

A terminal coding agent, built from scratch in Python on top of [pydantic-ai](https://ai.pydantic.dev/).

It is a study of how an agentic coding tool actually works underneath — not a wrapper around a
chat API, but the whole machine: a tool-calling loop, a permission system, persistent sessions,
context compaction, file checkpoints, background jobs, sub agents, MCP, and a long-term memory
that survives across sessions.

```
✻ Welcome to my-claude-code

  /help for available commands
```

---

## Contents

- [Quick start](#quick-start)
- [How a turn works](#how-a-turn-works)
- [Tools](#tools)
- [Permission modes](#permission-modes)
- [Slash commands](#slash-commands)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [@ file references](#-file-references)
- [Context compaction](#context-compaction)
- [Checkpoints and rewind](#checkpoints-and-rewind)
- [Background jobs and monitors](#background-jobs-and-monitors)
- [Sub agents](#sub-agents)
- [Long-term memory](#long-term-memory)
- [MCP servers](#mcp-servers)
- [Project instructions (AGENTS.md)](#project-instructions-agentsmd)
- [Where things are stored](#where-things-are-stored)
- [Architecture](#architecture)
- [Design notes](#design-notes)

---

## Quick start

Requires Python 3.10 or newer — `X | None` unions are evaluated at runtime in dataclass field
annotations. Developed against 3.14.

```bash
pip install -r requirements.txt
```

The model is DeepSeek (`deepseek-v4-flash`), configured in `agent/model.py`. Set your key:

```bash
export API_KEY=sk-your-key-here
```

Then run it from the directory you want to work in:

```bash
python main.py
```

The working directory matters: it decides which project the sessions, memories and checkpoints
belong to, and it is where `AGENTS.md`, `.mcp.json` and `.claude/agents/` are read from.

To point at a different provider, change `MODEL_NAME` and the provider in `agent/model.py`. The
side-channel LLM calls (the permission classifier in `classifier.py` and memory recall in
`memory/recall.py`) each construct their own `AsyncOpenAI` client, so their `base_url` and model
constants need changing too.

---

## How a turn works

Every line you submit runs through the same pipeline in `main.py`:

```
input
  ├─ /command?  ──────────────────────► handled by ui/commands.py, turn ends
  │
  ├─ auto-compact if the context is near the limit
  ├─ create a file checkpoint (for /rewind)
  ├─ parse @path references, inject them as fake read_file calls
  ├─ recall relevant memories, inject them as <system-reminder>
  │
  ├─ agent.iter() ── the tool-calling loop, printed live node by node
  │     │
  │     ├─ before_model_request ─► inject reminders (stale files, tasks, job notifications)
  │     ├─ model_request ────────► retry with exponential backoff on 5xx / network errors
  │     ├─ tool_execute ─────────► permission gate: allow / classifier / approval prompt
  │     └─ tool_execute_error ───► return the error to the model instead of crashing
  │
  ├─ persist the new messages to the session jsonl
  └─ schedule background memory extraction (fire-and-forget)
```

The loop is driven manually rather than through `agent.run()`, so each node can be printed as it
happens — you see thinking, tool calls, diffs and tool returns stream past in real time instead
of waiting for a final answer.

The input box is persistent: it stays pinned to the bottom of the terminal for the whole session
while agent output scrolls above it (via `patch_stdout`), so you can watch a long turn and
interrupt it at any point.

---

## Tools

| Tool | What it does |
| --- | --- |
| `read_file` | Read a file with `cat -n` style line numbers; supports `offset` / `limit` slicing, capped at 2000 lines |
| `edit_file` | Exact string replacement; requires a unique match or `replace_all` |
| `write_file` | Write a file wholesale; used for new files or full rewrites |
| `run_command` | Run a shell command, foreground (10s timeout) or as a background job |
| `monitor` | Watch a long-running command and turn each line of output into an event |
| `job_kill` | Terminate a background job and its whole process tree |
| `run_agent` | Delegate a task to a sub agent in a fresh isolated context |
| `task_create` / `task_list` / `task_get` / `task_update` | Structured task tracking, rendered live in a panel above the input box |
| `ask_user_question` | Put 1–4 multiple-choice questions to the user through a TUI picker |

Plus every tool exposed by connected [MCP servers](#mcp-servers), namespaced as
`mcp__<server>__<tool>`.

### Read before write

`edit_file` and `write_file` both refuse to touch a file that has not been read first. This is
enforced by `ReadFileState` (`agent/file_state.py`), a per-session record of every file read,
what was read, and the mtime at that moment. Two guards fall out of it:

- **Never edit from hallucination.** No registration means no edit — the model is sent back to
  `read_file` first.
- **Never clobber a concurrent change.** If the on-disk mtime is newer than the recorded read
  time, the file changed underneath the model, and it is sent back to re-read.

The model's own writes call `record()` and refresh the timestamp, so its own edits never trip the
guard. Files changed externally are surfaced proactively: before each model request, a
`<system-reminder>` lists any tracked file that has gone stale.

`edit_file` and `write_file` are registered with `sequential=True`, so several file writes in one
turn run serially instead of racing from the same stale snapshot.

---

## Permission modes

Cycle through modes with **Shift+Tab**. The current mode is shown under the input box.

| Mode | Behaviour |
| --- | --- |
| `default` | Read-only operations run automatically; writes and commands need approval |
| `acceptEdits` | File edits also run automatically; commands still need approval |
| `auto` | Calls that would prompt are judged by an LLM classifier — allowed if safe, blocked if dangerous |
| `bypass` | Everything runs, no prompting |

The mode is process-level and survives `/new` and `/resume`; the "don't ask again" allowlist is
session-level and is cleared when you switch sessions.

### Tool self checks

Generic rules only know the tool name, but whether a call is dangerous usually depends on its
arguments. Tools can register a self check with `permissions.register_self_check`. `run_command`
and `monitor` use one to force approval on `rm`, `sudo`, `dd` and `mkfs*`, and a self check
cannot be overridden by the session allowlist.

### The auto-mode classifier

In `auto` mode, a call that would normally prompt goes to a side-channel LLM
(`classifier.py`) that returns `{"should_block", "reason"}`. Two properties matter:

**It is fail-closed.** If the API errors or the response will not parse, the verdict is *block*,
and the caller falls back to a manual approval prompt. "Could not decide" never means "allowed".

**It is hardened against prompt injection.** The conversation is projected into a transcript
containing *only* the user's own words and the tool calls the agent made — model-written text and
all tool output are discarded, because malicious content enters the history through tool output
and may already have led the model astray. Every line is serialized with `json.dumps`, so content
inside arguments is escaped into a string and cannot forge a `{"user": ...}` line. The classifier
is told explicitly that only `{"user": ...}` lines count as authorization.

---

## Slash commands

| Command | Description |
| --- | --- |
| `/new` | Start a new session |
| `/resume` | Pick a past session from an interactive list and restore it |
| `/rewind` | Rewind the conversation, the code, or both to an earlier checkpoint |
| `/compact [instructions]` | Compact the context now, optionally with extra instructions |
| `/status` | Model, permission mode, message count, context usage, cumulative tokens |
| `/jobs` | List this session's background jobs and their log paths |
| `/agents` | List the available sub agent types |
| `/mcp` | MCP server connection status and their tools |
| `/memory` | The memory directory, every memory file, and the MEMORY.md index |
| `/dream` | Run memory consolidation immediately, skipping the automatic gates |
| `/api-detail` | Full metadata for every model API call in the last turn |
| `/help` | List the commands |
| `/exit` | Quit |

`/api-detail` is the introspection tool: for each call it shows the model, message count, the last
message sent, the tool schema names, the finish reason, the response part kinds, and token usage.
It is the fastest way to see what the agent actually put on the wire.

---

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Enter` | Submit (or accept the highlighted completion) |
| `Esc` | Interrupt the running turn; clear the input line when idle |
| `Ctrl+C` | Interrupt the running turn; quit when idle |
| `Ctrl+D` | Quit when idle and the input is empty |
| `Shift+Tab` | Cycle the permission mode |
| `Ctrl+B` | Move the running foreground command to the background |

`Ctrl+B` is worth knowing: if a command turns out to be slower than expected, you do not have to
kill it. It becomes a background job, the tool call returns immediately with a job id, and you get
a notification when it finishes.

---

## @ file references

Type `@` in the input box and a fuzzy-matching file completion menu appears, backed by
`git ls-files` where available and a filtered directory walk otherwise.

A referenced file is not pasted into your message. It is read and injected into the conversation
history as a forged `read_file` tool call + tool return pair, and registered in `ReadFileState`
exactly as a real read would be. The model sees a file it "already read", and the
read-before-write gate lets it edit immediately.

```
❯ explain the retry logic in @agent/hooks.py
```

---

## Context compaction

The context window is treated as 131,072 tokens. Once usage crosses
`131072 − 20000 (summary output reserve) − 10000 (safety margin) = 101,072` tokens, compaction
runs automatically before the next request. `/compact` does the same thing on demand.

Compaction makes one LLM call, with a summarizer agent that has **no tools registered** so the
model cannot call one even if it tries. The prompt asks for an `<analysis>` scratchpad followed by
a structured `<summary>` covering: primary requests and intent, key technical concepts, files and
code, errors and fixes, *every user message verbatim*, and the current work plus the next step.

The new history is then rebuilt as:

1. The summary, wrapped as a single user message.
2. The most recently read files, re-injected through the same mechanism as `@` references —
   capped at 5 files and 30,000 characters. File contents cannot be reconstructed from a summary,
   so the program preserves them itself.

Before the session file is rewritten, the full pre-compaction transcript is archived to
`compact-history/`, and its path is given to the model so it can go back and read details the
summary could not hold. Consecutive failures are counted, and after 3 the session stops trying.

---

## Checkpoints and rewind

A checkpoint is recorded before every message you send. `/rewind` lets you pick one and choose
what to undo: the conversation, the code, or both.

Two recording moments (`file_history.py`):

- `track_edit` runs the first time a tool touches a file, backing up its pre-change content as
  `v1`.
- `make_checkpoint` runs on each user input, storing a new version of every tracked file whose
  content has changed.

The picker shows what each turn changed (`main.py +12 -3`), and the confirmation screen shows the
cumulative cost of rewinding from the current state. A file whose `v1` is `None` did not exist at
the time, so rewinding deletes it.

Checkpoint metadata is persisted to `checkpoints.json`, so checkpoints still work after `/resume`.
Files changed by a sub agent are covered, because sub agents inherit the parent's `FileHistory`.
Files changed by `run_command` are **not** tracked — the confirmation screen says so.

---

## Background jobs and monitors

Three kinds of job share one registry (`background_jobs.py`), distinguished by an id prefix:
`b` for shell, `a` for agent, `m` for monitor.

**Background commands** (`run_command(run_in_background=True)`) return a job id immediately, write
their output to a log file the model can read at any time, and deliver a `<task-notification>`
when they end. Each job runs in its own process group, so terminating one kills the whole tree.

**Monitors** are for the other shape of problem: not "tell me when this finishes" but "tell me
every time this happens". Each line the command writes to stdout becomes a `<monitor-event>`.
Because that is easy to abuse, monitors are rate limited — at most 20 events per 10-second window,
a 200-event pending queue, and a monitor that has dropped 100 events stops itself and says so.

Notifications reach the model through two channels: piggybacking on the next model request while a
turn is in flight, and an idle watcher that submits them as a system turn when the REPL is
otherwise idle, so the agent volunteers the result rather than waiting to be asked.

No job outlives its session. Switching sessions or exiting terminates everything still running.

---

## Sub agents

`run_agent` delegates a task to a second Agent instance with a fresh context, its own system
prompt, and a trimmed tool set. The sub agent's tool set contains no `run_agent`, so nesting is
structurally impossible.

Two types are built in:

- **`explore`** — read-only investigation (`read_file`, `run_command`). Answers "where is X" and
  "how is Y implemented" without changing anything.
- **`general`** — full read/write plus commands, for self-contained multi-step subtasks.

Sub agents always run in the background as agent-kind jobs. Their whole trace is written live to a
log file, and the final report comes back in the `<result>` field of the completion notification.
Only the main agent sees that report, so it has to relay the important parts to you.

Permission handling is the interesting part. A sub agent runs in the background and cannot open a
dialog, so a call needing manual approval is queued as a `PendingApproval` and suspended on a
future. The main loop's idle watcher picks it up, shows the approval prompt labelled with which
sub agent is asking, and writes the answer back through the future to resume it.

### Custom agents

Drop a markdown file in `.claude/agents/` in your working directory — the same location and format
Claude Code uses, so existing custom agents work as they are:

```markdown
---
name: reviewer
description: Reviews a diff for correctness bugs and reports findings, without making changes
tools: read_file, run_command
---

You are a code reviewer. Read the changes and report correctness problems only...
```

The frontmatter supplies `name`, `description` and an optional `tools` allowlist (omit it for the
full set); the markdown body becomes the system prompt. They are loaded at startup and injected
into the main agent's instructions, so it knows what each one is for.

---

## Long-term memory

Memory is a directory of markdown files, one memory per file, with `MEMORY.md` as a flat index.
It persists across sessions and is isolated per project.

### Types

| Type | What it holds |
| --- | --- |
| `user` | Who the user is — role, goals, preferences, background knowledge |
| `feedback` | Corrections to how the agent works, and endorsements of non-obvious approaches |
| `project` | What the project is doing, why, who owns it, on what timeline |
| `reference` | Where external resources live and what they are for |

`feedback` and `project` entries carry a **Why:** and a **How to apply:** line. Recording the
reason is what lets the agent judge edge cases instead of applying a rule rigidly.

The instructions are equally specific about what *not* to record: code style, architecture, file
paths, git history, debugging conclusions, and transient task state. All of those are better
recovered by reading the repo than by trusting a stale note — and the exclusions hold even when
you ask for them directly.

### Three moving parts

**Injection.** `MEMORY.md` goes into the context in full on every turn, through dynamic
instructions — so a memory written this turn is in the index on the next one. It is capped at 200
lines / 25KB, with a warning appended if it overflows.

**Recall.** Before each turn, a side-channel LLM call picks at most 5 relevant memories from the
manifest (filename, type, date, description) and injects them as `<system-reminder>` messages.
This one is *fail-open*: recall is a bonus, so an error just means no memories this turn. Memories
older than a day are prefixed with a staleness warning.

**Extraction and consolidation.** After each turn, a forked agent runs in the background to extract
anything worth saving. The fork shares the main agent's instructions but mounts only the file
tools, and a hook gates every write to the memory directory — it cannot touch your project.
Periodically (24h since the last one, and 5+ sessions touched) it also runs a `dream`: a four-phase
pass that inventories, gathers, merges duplicate and contradictory memories, and prunes the index.
`/dream` forces it immediately.

### Verification

The instructions are explicit that a memory naming a function, file or config option is only
claiming *it existed when the memory was written*. Before acting on one, the agent is told to check
the file still exists or search for the symbol — and when a recalled memory conflicts with what it
observes now, the observation wins and the stale memory gets fixed or deleted.

---

## MCP servers

Servers are configured in two places, with the project level winning on a name clash:

- `.mcp.json` in the project root
- `~/.my-claude-code/mcp.json` for user-level servers

```json
{
  "mcpServers": {
    "context7": {
      "url": "https://mcp.context7.com/mcp"
    }
  }
}
```

Servers connect concurrently at startup with a 30-second timeout (enough for `uvx`/`npx` to fetch
a package on first run). A server that fails to connect is recorded and skipped — it never blocks
startup or the other servers. Their tools are namespaced `mcp__<server>__<tool>`. For stdio
servers, subprocess stderr is redirected to `~/.my-claude-code/mcp-logs/` so it cannot corrupt the
terminal UI. Check status with `/mcp`.

MCP connections are process-level and are not re-established when you switch sessions.

---

## Project instructions (AGENTS.md)

If `AGENTS.md` exists in the working directory, it is injected in full into the system prompt on
every request, for both the main agent and sub agents. Use it for project conventions — build
commands, testing rules, style constraints.

It goes through dynamic instructions rather than the conversation history, so it never appears in
the transcript, never gets compacted away, and always reflects the current file on disk.

---

## Where things are stored

Everything lives under `~/.my-claude-code/`. Project-scoped data is keyed by the working
directory's absolute path with non-alphanumeric characters replaced by `-`.

```
~/.my-claude-code/
├── projects/<sanitized-cwd>/
│   ├── <session-id>.jsonl          conversation history, one message per line
│   ├── compact-history/            full transcripts archived before compaction
│   ├── file-history/<session-id>/  file version backups + checkpoints.json
│   └── memory/
│       ├── MEMORY.md               the index, injected every turn
│       └── *.md                    one memory per file
├── tasks/<session-id>/
│   ├── <id>.json                   one task per file
│   └── .highwatermark              guards against reusing a deleted id
├── jobs/<session-id>/<job-id>.log  background job and sub agent output
├── mcp-logs/<server>.log           MCP subprocess stderr
└── mcp.json                        user-level MCP configuration
```

---

## Architecture

```
main.py                  the turn pipeline and REPL wiring; idle watchers for jobs and approvals

agent/
├── core.py              Agent assembly; static + dynamic instructions
├── model.py             model and provider configuration
├── deps.py              AgentDeps — the dependency bundle injected into every tool
├── file_state.py        ReadFileState — the read-before-write ledger
├── hooks.py             API logging, reminder injection, retries, the permission gate
├── reminders.py         <system-reminder> and notification bodies
└── tools/
    ├── file.py          read_file / edit_file / write_file
    ├── shell.py         run_command / job_kill + the dangerous-pattern self check
    ├── monitor.py       monitor
    ├── agents.py        run_agent
    ├── tasks.py         task_create / task_list / task_get / task_update
    └── ask_user.py      ask_user_question + its hand-drawn TUI picker

memory/
├── instructions.py      the memory system's system prompt
├── store.py             file storage, frontmatter parsing, the index, truncation
├── recall.py            per-turn relevance selection and injection
└── background.py        the forked extraction agent and dream consolidation

ui/
├── render.py            shared rich primitives (the dependency floor)
├── commands.py          SessionState, slash commands, part rendering, diffs
└── input_ui.py          the persistent input area, task panel, @ completion

permissions.py           modes, rules, self-check registry, the approval picker
classifier.py            the auto-mode safety classifier
compact.py               context compaction
session.py               jsonl persistence, listing, archiving
file_history.py          checkpoints and rewind
background_jobs.py       the job registry: shell / agent / monitor
subagents.py             agent types, sub agent hooks, the executor
tasks_store.py           file-backed task storage
mentions.py              @ reference parsing and injection
mcp_servers.py           MCP configuration and connection management
```

Both `ui/__init__.py` and `memory/__init__.py` deliberately re-export nothing. `ui.render` and
`memory.store` are the lowest-level modules, depended on by non-UI and non-memory code
(`permissions`, `agent.hooks`, `agent.core`), and re-exporting the higher-level siblings from the
package `__init__` would form circular imports through them.

---

## Design notes

A few decisions that are load-bearing and not obvious from the file list.

**Dynamic instructions instead of history.** Environment info, `AGENTS.md`, the sub agent roster
and the memory index are all re-evaluated on every model request. They stay out of the
conversation history entirely, which means they never get compacted away, never go stale, and
never show up in the transcript.

**Failure direction is chosen per subsystem.** The permission classifier is fail-*closed* — an
error becomes a block plus a manual prompt, because a wrong allow can be irreversible. Memory
recall is fail-*open* — an error just means no memories this turn, because recall is an
enhancement and blocking the turn would be worse than missing a note. The two are opposite on
purpose.

**Reminders are pluggable.** `before_model_request` runs a list of builder functions and appends
whatever returns non-`None`. Adding a new kind of reminder means writing one more builder, not
copying the hook scaffolding. The task reminder recognises its own previous injections by scanning
for the sentence its builder always opens with, rather than embedding a separate marker — one
reverse scan of the history computes both turn counters and exits early once both are known.

**Tool results are the error channel.** A tool that raises does not crash the process: the
`tool_execute_error` hook returns the exception to the model as the tool result. Validation
failures raise `ModelRetry` with a message explaining what to do instead. Denied permissions come
back as text telling the model to stop and wait rather than route around the refusal. The model is
expected to correct itself from tool output, so almost every failure is phrased as feedback.

**Task ids are never reused.** A `.highwatermark` file records the largest id ever allocated, so
deleting task #3 does not let a later task claim that number and inherit its references.

**The task store is memory-backed.** The TUI panel calls `list()` on every spinner tick (~100ms),
which without caching would mean hitting the disk ten times a second. All state is read once in
`__init__`; mutations update memory and write through to disk.

---

## License

MIT — see [LICENSE](LICENSE).

