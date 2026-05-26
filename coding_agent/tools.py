"""Tool definitions and execution.

Each tool is a plain function that returns a string on success and raises on
failure. ``execute_tool`` is the single dispatch point used by the agent loop:
it turns any failure into ``(message, is_error=True)`` so a bad tool call never
crashes the conversation.

``TOOL_SCHEMAS`` is the JSON-schema list passed to the Messages API ``tools``
parameter.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, Tuple

DEFAULT_COMMAND_TIMEOUT = 120.0

# Cap how much command output we feed back into the conversation so a noisy
# command (e.g. a huge log) can't blow up the context window.
MAX_OUTPUT_CHARS = 30_000


def _expand(path: str) -> str:
    return os.path.expanduser(path)


def read_file(path: str) -> str:
    """Return the full text contents of ``path``."""
    with open(_expand(path), "r", encoding="utf-8") as f:
        return f.read()


def write_file(path: str, content: str) -> str:
    """Create or overwrite ``path`` with ``content``, making parent dirs as needed."""
    full = _expand(path)
    parent = os.path.dirname(full)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} bytes to {path}"


def list_dir(path: str) -> str:
    """List the entries of a directory, one per line, with ``/`` on subdirectories."""
    full = _expand(path)
    if not os.path.exists(full):
        raise FileNotFoundError(f"No such directory: {path}")
    if not os.path.isdir(full):
        raise NotADirectoryError(f"Not a directory: {path}")

    entries = []
    for name in sorted(os.listdir(full)):
        marker = "/" if os.path.isdir(os.path.join(full, name)) else ""
        entries.append(f"{name}{marker}")

    if not entries:
        return "(empty directory)"
    return "\n".join(entries)


def run_command(command: str, timeout: float = DEFAULT_COMMAND_TIMEOUT) -> str:
    """Run ``command`` in a shell and return a report with stdout, stderr and exit code.

    A non-zero exit code is reported in the text, not raised — the model often
    runs commands expecting them to fail. Only an inability to run the command
    (e.g. a timeout) raises.
    """
    completed = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

    stdout = _truncate(completed.stdout)
    stderr = _truncate(completed.stderr)

    parts = [f"Exit code: {completed.returncode}"]
    parts.append(f"--- stdout ---\n{stdout}" if stdout else "--- stdout ---\n(empty)")
    parts.append(f"--- stderr ---\n{stderr}" if stderr else "--- stderr ---\n(empty)")
    return "\n".join(parts)


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    omitted = len(text) - MAX_OUTPUT_CHARS
    return text[:MAX_OUTPUT_CHARS] + f"\n... [truncated {omitted} characters]"


def execute_tool(name: str, tool_input: Dict[str, Any]) -> Tuple[str, bool]:
    """Dispatch a tool call by name. Returns ``(output, is_error)``.

    Never raises: every failure is converted into an error string so the agent
    loop can hand it back to the model as a ``tool_result``.
    """
    try:
        if name == "read_file":
            return read_file(tool_input["path"]), False
        if name == "write_file":
            return write_file(tool_input["path"], tool_input["content"]), False
        if name == "list_dir":
            return list_dir(tool_input["path"]), False
        if name == "run_command":
            return run_command(tool_input["command"]), False
        return f"Unknown tool: {name!r}", True
    except KeyError as exc:
        return f"Missing required parameter: {exc.args[0]!r} for tool {name!r}", True
    except subprocess.TimeoutExpired as exc:
        return f"Command timed out after {exc.timeout}s", True
    except Exception as exc:  # noqa: BLE001 - surface any tool error to the model
        return f"{type(exc).__name__}: {exc}", True


TOOL_SCHEMAS = [
    {
        "name": "read_file",
        "description": "Read and return the full text contents of a file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read (absolute or relative to the working directory).",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": (
            "Create a new file or overwrite an existing one with the given content. "
            "Parent directories are created automatically."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_dir",
        "description": "List the entries of a directory. Subdirectories are suffixed with '/'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the directory to list.",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "run_command",
        "description": (
            "Run a shell command and capture its stdout, stderr and exit code. "
            "Use for building, running tests, searching, or any shell task."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                }
            },
            "required": ["command"],
        },
    },
]
