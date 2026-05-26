"""Interactive REPL and one-shot command-line entry point.

The pieces that hold logic — ``format_tool_event`` and ``run_repl`` — take their
I/O as parameters so they can be tested without real stdin/stdout. ``main`` just
wires them to ``input``/``print`` and the real config.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Optional

from .agent import Agent, AgentError
from .client import AnthropicAPIError, AnthropicClient
from .config import Config

PROMPT = "you> "
EXIT_WORDS = {"exit", "quit"}
_INPUT_PREVIEW_LEN = 80


def _summarize_input(tool_input: Dict[str, Any]) -> str:
    """Render a tool's input compactly for a one-line activity log."""
    parts = []
    for key, value in tool_input.items():
        text = str(value).replace("\n", " ")
        if len(text) > _INPUT_PREVIEW_LEN:
            text = text[:_INPUT_PREVIEW_LEN] + "..."
        parts.append(f"{key}={text}")
    return ", ".join(parts)


def format_tool_event(kind: str, info: Dict[str, Any]) -> Optional[str]:
    """Turn an agent event into a console line, or None if it should stay silent."""
    if kind == "tool_use":
        return f"  → {info.get('name')}({_summarize_input(info.get('input', {}))})"
    if kind == "tool_result" and info.get("is_error"):
        output = info.get("output") or ""
        first_line = output.splitlines()[0] if output else ""
        return f"  ✗ {info.get('name')} error: {first_line}"
    return None


def run_repl(
    agent: Any,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    prompt: str = PROMPT,
) -> None:
    """Read user lines and run the agent on each until exit/quit/EOF."""
    while True:
        try:
            line = input_fn(prompt)
        except EOFError:
            output_fn("")  # leave the cursor on a fresh line
            return
        except KeyboardInterrupt:
            output_fn("\n(^C - type 'exit' to quit)")
            continue

        line = line.strip()
        if not line:
            continue
        if line.lower() in EXIT_WORDS:
            return

        try:
            reply = agent.run(line)
        except (AnthropicAPIError, AgentError) as exc:
            output_fn(f"[error] {exc}")
            continue
        except KeyboardInterrupt:
            output_fn("\n(interrupted)")
            continue

        if reply:
            output_fn(reply)


def build_agent(config: Optional[Config] = None) -> Agent:
    """Construct an Agent wired to the real HTTP client and console event output."""
    config = config or Config.from_env()
    client = AnthropicClient(config)

    def on_event(kind: str, **info: Any) -> None:
        line = format_tool_event(kind, info)
        if line:
            print(line)

    return Agent(client, on_event=on_event)


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    config = Config.from_env()
    agent = build_agent(config)

    auth = "with API key" if config.api_key else "no API key"
    banner = (
        f"coding-agent | endpoint: {config.messages_url} | "
        f"model: {config.model} | {auth}"
    )

    # One-shot mode: any command-line arguments are treated as a single prompt.
    if argv:
        prompt = " ".join(argv)
        try:
            reply = agent.run(prompt)
        except (AnthropicAPIError, AgentError) as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 1
        if reply:
            print(reply)
        return 0

    print(banner)
    print("Type a request. Use 'exit', 'quit', or Ctrl-D to leave.\n")
    run_repl(agent)
    return 0
