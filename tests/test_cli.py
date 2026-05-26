import unittest

from coding_agent.agent import AgentError
from coding_agent.cli import format_tool_event, run_repl
from coding_agent.client import AnthropicAPIError


def scripted_input(lines):
    """An input function that returns queued lines, then raises EOFError (Ctrl-D)."""
    it = iter(lines)

    def _input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    return _input


class FakeAgent:
    def __init__(self, replies=None, error=None):
        self.calls = []
        self._replies = list(replies or [])
        self._error = error

    def run(self, message):
        self.calls.append(message)
        if self._error is not None:
            raise self._error
        return self._replies.pop(0) if self._replies else "ok"


class FormatToolEventTest(unittest.TestCase):
    def test_tool_use_shows_name_and_argument(self):
        line = format_tool_event("tool_use", {"name": "run_command", "input": {"command": "ls -la"}})

        self.assertIsNotNone(line)
        self.assertIn("run_command", line)
        self.assertIn("ls -la", line)

    def test_tool_result_error_shows_error(self):
        line = format_tool_event(
            "tool_result", {"name": "read_file", "output": "FileNotFoundError: nope", "is_error": True}
        )

        self.assertIsNotNone(line)
        self.assertIn("read_file", line)
        self.assertIn("nope", line)

    def test_successful_tool_result_is_silent(self):
        self.assertIsNone(format_tool_event("tool_result", {"name": "read_file", "output": "x", "is_error": False}))

    def test_text_event_is_silent(self):
        self.assertIsNone(format_tool_event("text", {"text": "hello"}))


class RunReplTest(unittest.TestCase):
    def test_prints_agent_reply(self):
        agent = FakeAgent(replies=["the result"])
        out = []

        run_repl(agent, input_fn=scripted_input(["do a thing", "exit"]), output_fn=out.append)

        self.assertEqual(agent.calls, ["do a thing"])
        self.assertTrue(any("the result" in line for line in out))

    def test_exit_command_stops_without_calling_agent(self):
        agent = FakeAgent()
        run_repl(agent, input_fn=scripted_input(["exit"]), output_fn=lambda *_: None)
        self.assertEqual(agent.calls, [])

    def test_quit_command_stops(self):
        agent = FakeAgent()
        run_repl(agent, input_fn=scripted_input(["quit"]), output_fn=lambda *_: None)
        self.assertEqual(agent.calls, [])

    def test_ctrl_d_stops(self):
        agent = FakeAgent()
        run_repl(agent, input_fn=scripted_input([]), output_fn=lambda *_: None)
        self.assertEqual(agent.calls, [])

    def test_blank_lines_are_skipped(self):
        agent = FakeAgent()
        run_repl(agent, input_fn=scripted_input(["", "   ", "exit"]), output_fn=lambda *_: None)
        self.assertEqual(agent.calls, [])

    def test_api_error_is_caught_and_loop_continues(self):
        agent = FakeAgent(error=AnthropicAPIError("connection refused"))
        out = []

        run_repl(agent, input_fn=scripted_input(["do x", "exit"]), output_fn=out.append)

        self.assertEqual(agent.calls, ["do x"])
        self.assertTrue(any("connection refused" in line for line in out))

    def test_agent_error_is_caught_and_loop_continues(self):
        agent = FakeAgent(error=AgentError("too many iterations"))
        out = []

        run_repl(agent, input_fn=scripted_input(["do x", "exit"]), output_fn=out.append)

        self.assertTrue(any("too many iterations" in line for line in out))


if __name__ == "__main__":
    unittest.main()
