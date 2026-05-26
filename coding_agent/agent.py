"""The agentic loop.

``Agent.run`` sends the conversation to the Messages API and, whenever the model
returns ``tool_use`` blocks, executes the tools, appends ``tool_result`` blocks,
and calls the API again — until the model replies with plain text.

The conversation lives on the instance, so a REPL can call ``run`` repeatedly and
keep context between turns.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from .tools import TOOL_SCHEMAS, execute_tool

DEFAULT_SYSTEM_PROMPT = (
    "You are a coding agent operating in a developer's working directory. "
    "You can read and write files, list directories, and run shell commands "
    "via the provided tools. Work step by step: inspect the project before "
    "changing it, prefer small verifiable steps, and run commands to confirm "
    "your work. When you use a tool, wait for its result before continuing. "
    "Give concise final answers describing what you did."
)

# Hard cap so a misbehaving model can't loop forever.
DEFAULT_MAX_ITERATIONS = 50

# An event sink: on_event(kind, **info). Defaults to a no-op.
EventHandler = Callable[..., None]
ToolExecutor = Callable[[str, Dict[str, Any]], Tuple[str, bool]]


class AgentError(Exception):
    """Raised when the agent cannot complete a turn (e.g. iteration cap hit)."""


def _noop(*_args: Any, **_kwargs: Any) -> None:
    pass


class Agent:
    def __init__(
        self,
        client: Any,
        tool_schemas: Optional[List[Dict[str, Any]]] = None,
        tool_executor: ToolExecutor = execute_tool,
        system: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        on_event: Optional[EventHandler] = None,
    ):
        self._client = client
        self._tools = TOOL_SCHEMAS if tool_schemas is None else tool_schemas
        self._execute = tool_executor
        self._system = system
        self._max_iterations = max_iterations
        self._on_event = on_event or _noop
        self.messages: List[Dict[str, Any]] = []

    def run(self, user_message: str) -> str:
        """Process one user message to completion, returning the final text reply."""
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(self._max_iterations):
            response = self._client.create_message(
                self.messages, tools=self._tools, system=self._system
            )
            content_blocks = response.get("content", []) or []
            self.messages.append({"role": "assistant", "content": content_blocks})

            self._emit_text(content_blocks)

            tool_use_blocks = [b for b in content_blocks if b.get("type") == "tool_use"]
            if not tool_use_blocks:
                # No tools requested: this is the final answer.
                return self._extract_text(content_blocks)

            tool_results = [self._run_one_tool(block) for block in tool_use_blocks]
            self.messages.append({"role": "user", "content": tool_results})

        raise AgentError(
            f"Stopped after {self._max_iterations} tool iterations without a final answer."
        )

    def _run_one_tool(self, block: Dict[str, Any]) -> Dict[str, Any]:
        name = block.get("name", "")
        tool_input = block.get("input", {}) or {}

        self._on_event("tool_use", name=name, input=tool_input)
        output, is_error = self._execute(name, tool_input)
        self._on_event("tool_result", name=name, output=output, is_error=is_error)

        result: Dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": block.get("id"),
            "content": output,
        }
        if is_error:
            result["is_error"] = True
        return result

    def _emit_text(self, content_blocks: List[Dict[str, Any]]) -> None:
        for block in content_blocks:
            if block.get("type") == "text" and block.get("text"):
                self._on_event("text", text=block["text"])

    @staticmethod
    def _extract_text(content_blocks: List[Dict[str, Any]]) -> str:
        texts = [
            block.get("text", "")
            for block in content_blocks
            if block.get("type") == "text"
        ]
        return "\n".join(t for t in texts if t)
