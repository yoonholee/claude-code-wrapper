# claude-code-wrapper

Hyper-minimal wrapper around `claude -p` that runs Claude Code from a clean slate (no custom settings, plugins, MCP, or skills). Gives you structured metadata (tool calls, files touched, tokens, cost) and granular control over what Claude is and isn't allowed to do. Zero dependencies, uses your Pro/Max subscription.

## Install

Python 3.10+ stdlib only. Requires [Claude Code CLI](https://code.claude.com/) authenticated (`claude /login`).

## Quick start

```python
from claude_wrapper import run

result = run("What files are in this directory?", name="list-files")
result.show()  # compact summary: tool calls, text, file stats, tokens, cost
```

No tools:

```python
r = run("What is 2+2?", allowed_tools=[], name="arithmetic")
```

Read-only:

```python
from claude_wrapper import TOOLS_READ, run
r = run("Count functions in main.py", allowed_tools=TOOLS_READ, name="count-fns")
```

With specific skills loaded (slash commands don't work in `-p` mode):

```python
run("Summarize files", skills=["summarize-files"], name="summarize")
```

Run the built-in smoke tests:

```bash
python claude_wrapper.py
```

## Defaults

- **Model**: sonnet
- **Tools**: `Read, Glob, Grep, Edit, Write, Bash` (use `TOOLS_ALL` to add Agent, WebSearch, WebFetch)
- **MCP/skills/plugins**: all disabled
- **ANTHROPIC_API_KEY**: stripped from env (forces subscription auth)
- **File paths**: relative to `cwd`
- **Logs**: `CLAUDE_WRAPPER_LOG_DIR` env var, or `logs/`

## Log structure

Each `run()` creates a directory:

```
logs/20260302_193259_what-is-2-2/
  meta.json        # prompt, model, tokens, cost, file stats
  response.md      # text output
  events.jsonl     # raw stream events
  tools/
    001_Read.txt   # human-readable, line-number prefixes stripped
    002_Edit.txt
```

`meta.json` tracks file stats:

```json
{
  "files_read": {"main.py": {"reads": 2, "lines": 150}},
  "files_written": {"main.py": {"lines_written": 12}}
}
```

## `SessionResult` fields

| Field | Type |
|---|---|
| `text` | str |
| `tool_calls` | list[ToolCall] |
| `files_read` | dict (path -> reads, lines) |
| `files_written` | dict (path -> lines_written) |
| `token_usage` | dict |
| `cost_usd` | float |
| `duration_seconds` | float |
| `model`, `session_id`, `exit_code` | str, str, int |
| `command`, `cwd`, `stderr` | list, str, str |
| `skill` | list[dict] or None |

## Tests

```bash
python -m pytest tests.py -v
```
