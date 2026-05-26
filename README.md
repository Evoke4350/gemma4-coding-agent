# coding-agent

[![CI](https://github.com/Evoke4350/gemma4-coding-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Evoke4350/gemma4-coding-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)

A small coding agent that talks to an [Anthropic Messages API](https://docs.anthropic.com/en/api/messages)
endpoint and uses tools to read/write files, list directories, and run shell
commands. It runs an **agentic loop**: it calls the model, executes any tools the
model requests, feeds the results back, and repeats until the model returns a
final text answer.

Built with **only the Python 3 standard library** — no `anthropic` SDK, no
`requests`, no `httpx`. HTTP is done with `urllib`, JSON with `json`, and shell
commands with `subprocess`.

## Requirements

- Python 3.8+ (developed and tested on 3.13). No packages to install.
- An Anthropic-compatible Messages API endpoint. The default target is a local
  server at `http://127.0.0.1:1234` (e.g. LM Studio), which usually needs no API key.

## Configuration

Everything is configured through environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_BASE_URL` | `http://127.0.0.1:1234` | Base URL of the endpoint. `/v1/messages` is appended automatically. |
| `ANTHROPIC_API_KEY` | *(unset)* | Sent as the `x-api-key` header. Omitted entirely when unset/blank — fine for local servers. |
| `ANTHROPIC_MODEL` | `local-model` | Model id. Set this to whatever your endpoint expects. |
| `ANTHROPIC_MAX_TOKENS` | `4096` | `max_tokens` for each request. |
| `ANTHROPIC_TIMEOUT` | `120` | Per-request HTTP timeout in seconds. Raise it for slow local models. |

Requests always send `content-type: application/json` and
`anthropic-version: 2023-06-01`.

## Installing (optional)

There's nothing to install to use it — run it straight from a clone (see below).
If you'd like the `coding-agent` command on your PATH, install the package:

```bash
python3 -m pip install .          # or: pip install git+https://github.com/Evoke4350/gemma4-coding-agent.git
coding-agent "list the files here"
```

## Running it

From a clone of the repo (so the package is importable), no install needed:

```bash
# Interactive REPL
python3 -m coding_agent

# One-shot: pass the request as arguments, get the answer, exit
python3 -m coding_agent "list the Python files in this directory and summarize them"
```

Point it at a specific endpoint/model:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:1234 \
ANTHROPIC_MODEL=local-model \
python3 -m coding_agent "create hello.py that prints hi, then run it"
```

In the REPL, type a request and press Enter. Exit with `exit`, `quit`, or Ctrl-D.
While the agent works, each tool call is shown as a `→ tool(args)` line; tool
errors are shown as `✗ tool error: ...`.

### Example session

```
$ python3 -m coding_agent
coding-agent | endpoint: http://127.0.0.1:1234/v1/messages | model: local-model | no API key
Type a request. Use 'exit', 'quit', or Ctrl-D to leave.

you> create notes.txt containing "hello world" and read it back
  → write_file(path=notes.txt, content=hello world)
  → read_file(path=notes.txt)
I created notes.txt with the text 'hello world' and confirmed it reads back as: hello world
you> exit
```

## Tools

The agent exposes four tools to the model (schemas live in `coding_agent/tools.py`):

| Tool | Arguments | Behavior |
|---|---|---|
| `read_file` | `path` | Returns the file's text contents. |
| `write_file` | `path`, `content` | Creates/overwrites the file; makes parent directories as needed. |
| `list_dir` | `path` | Lists entries one per line; subdirectories are suffixed with `/`. |
| `run_command` | `command` | Runs the command in a shell; returns exit code, stdout, and stderr. |

Tool failures never crash the loop: each failure is returned to the model as a
`tool_result` with `is_error: true` so the model can recover. A non-zero exit
code from `run_command` is reported in the output text (not treated as a tool
error), since failing commands are often expected. Command output is truncated
at ~30k characters to protect the context window.

> **Note on safety:** `run_command` executes arbitrary shell commands and the
> file tools write to disk with the agent process's permissions. Run it in a
> directory and environment you're comfortable giving the model access to.

## How it works

```
your request
   └─> Agent.run()  ──>  AnthropicClient.create_message()  ──>  POST /v1/messages
          ▲                                                          │
          │                                                          ▼
   final text answer  <──  (no tool_use blocks)            model response
          ▲                                                          │
          │                                                          ▼
   append tool_result  <──  execute_tool()  <──  tool_use blocks in response
```

Each loop iteration:
1. Send the full conversation (plus tool schemas and a system prompt).
2. Append the model's response to the conversation.
3. If it contains `tool_use` blocks, execute each one, append the matching
   `tool_result` blocks as a user message, and loop.
4. Otherwise, return the text — that's the final answer.

A hard cap (50 iterations by default) prevents runaway loops. The conversation
persists on the `Agent` instance, so the REPL keeps context across turns.

## Project layout

```
coding_agent/
  config.py     Config dataclass + env parsing; builds the messages URL.
  client.py     AnthropicClient: payload/request building and the urllib call,
                with HTTP/network/JSON errors wrapped in AnthropicAPIError.
  tools.py      The four tools, the execute_tool dispatcher, and JSON schemas.
  agent.py      The agentic loop (tool_use -> tool_result -> repeat).
  cli.py        REPL, one-shot mode, and tool-activity formatting.
  __main__.py   `python -m coding_agent` entry point.
tests/          unittest suite (see below).
```

## Tests

The suite uses only `unittest` from the standard library and runs without a live
server. The transport is injectable, so request building and error handling are
tested with fakes; the tools are tested against real temp files; and a separate
integration test spins up a stdlib HTTP server on an ephemeral port to exercise
the entire stack (Agent → client → `urllib` → socket → back).

```bash
python3 -m unittest discover -s tests
# or verbosely:
python3 -m unittest discover -s tests -v
```

## Design notes

- **No third-party code.** HTTP via `urllib.request`/`urllib.error`, JSON via
  `json`, shell via `subprocess`. Streaming is intentionally not used — the
  non-streaming path is simpler and sufficient.
- **Robust HTTP handling.** Non-200 responses, connection failures, timeouts,
  and undecodable bodies all raise a single `AnthropicAPIError` with a clear
  message; the CLI catches it and keeps the REPL alive.
- **Testable seams.** `Config.from_env` takes a mapping, `AnthropicClient` takes
  an opener, `Agent` takes a client/executor/event handler, and the REPL takes
  its input/output functions — so every layer is unit-testable in isolation.

## Contributing

Contributions are welcome. The project is intentionally tiny and dependency-free;
please keep it standard-library only and test-first. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup and guidelines.

## License

Released under the [MIT License](LICENSE). © 2026 Evoke4350.
