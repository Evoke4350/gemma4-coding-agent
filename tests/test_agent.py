import unittest

from coding_agent.agent import Agent, AgentError


def text_response(text, stop_reason="end_turn"):
    return {"stop_reason": stop_reason, "content": [{"type": "text", "text": text}]}


def tool_use_response(blocks):
    return {
        "stop_reason": "tool_use",
        "content": [
            {"type": "tool_use", "id": b[0], "name": b[1], "input": b[2]} for b in blocks
        ],
    }


class FakeClient:
    """Returns queued responses in order and records each call's arguments."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create_message(self, messages, tools=None, system=None):
        # Snapshot messages so later mutation doesn't affect the record.
        self.calls.append({"messages": list(messages), "tools": tools, "system": system})
        return self._responses.pop(0)


class LoopingClient:
    """Always asks for another tool call - used to test the iteration cap."""

    def create_message(self, messages, tools=None, system=None):
        return tool_use_response([("id", "read_file", {"path": "x"})])


def recording_executor(output="OUTPUT", is_error=False):
    calls = []

    def execute(name, tool_input):
        calls.append((name, tool_input))
        return output, is_error

    execute.calls = calls
    return execute


class SingleTurnTest(unittest.TestCase):
    def test_returns_text_when_no_tools_used(self):
        client = FakeClient([text_response("the answer is 42")])
        agent = Agent(client, tool_executor=recording_executor())

        result = agent.run("what is the answer?")

        self.assertEqual(result, "the answer is 42")

    def test_does_not_execute_tools_when_none_requested(self):
        execute = recording_executor()
        agent = Agent(FakeClient([text_response("hi")]), tool_executor=execute)

        agent.run("hello")

        self.assertEqual(execute.calls, [])

    def test_passes_tools_and_system_to_client(self):
        client = FakeClient([text_response("ok")])
        agent = Agent(
            client,
            tool_schemas=[{"name": "read_file"}],
            system="you are helpful",
            tool_executor=recording_executor(),
        )

        agent.run("hi")

        self.assertEqual(client.calls[0]["tools"], [{"name": "read_file"}])
        self.assertEqual(client.calls[0]["system"], "you are helpful")


class ToolLoopTest(unittest.TestCase):
    def test_executes_tool_then_returns_final_text(self):
        client = FakeClient(
            [
                tool_use_response([("tu_1", "read_file", {"path": "a.txt"})]),
                text_response("done reading"),
            ]
        )
        execute = recording_executor(output="file contents")
        agent = Agent(client, tool_executor=execute)

        result = agent.run("read a.txt")

        self.assertEqual(result, "done reading")
        self.assertEqual(execute.calls, [("read_file", {"path": "a.txt"})])

    def test_conversation_records_tool_result_message(self):
        client = FakeClient(
            [
                tool_use_response([("tu_1", "read_file", {"path": "a.txt"})]),
                text_response("done"),
            ]
        )
        agent = Agent(client, tool_executor=recording_executor(output="contents"))

        agent.run("read a.txt")

        # user -> assistant(tool_use) -> user(tool_result) -> assistant(text)
        self.assertEqual(len(agent.messages), 4)
        tool_result_msg = agent.messages[2]
        self.assertEqual(tool_result_msg["role"], "user")
        block = tool_result_msg["content"][0]
        self.assertEqual(block["type"], "tool_result")
        self.assertEqual(block["tool_use_id"], "tu_1")
        self.assertEqual(block["content"], "contents")
        self.assertNotIn("is_error", block)

    def test_tool_error_sets_is_error_flag(self):
        client = FakeClient(
            [
                tool_use_response([("tu_1", "read_file", {"path": "missing"})]),
                text_response("could not read"),
            ]
        )
        agent = Agent(client, tool_executor=recording_executor(output="boom", is_error=True))

        agent.run("read missing")

        block = agent.messages[2]["content"][0]
        self.assertTrue(block["is_error"])
        self.assertEqual(block["content"], "boom")

    def test_handles_multiple_tool_calls_in_one_turn(self):
        client = FakeClient(
            [
                tool_use_response(
                    [
                        ("tu_1", "read_file", {"path": "a"}),
                        ("tu_2", "read_file", {"path": "b"}),
                    ]
                ),
                text_response("read both"),
            ]
        )
        execute = recording_executor()
        agent = Agent(client, tool_executor=execute)

        agent.run("read a and b")

        result_blocks = agent.messages[2]["content"]
        self.assertEqual(len(result_blocks), 2)
        self.assertEqual([b["tool_use_id"] for b in result_blocks], ["tu_1", "tu_2"])
        self.assertEqual(len(execute.calls), 2)


class ConversationStateTest(unittest.TestCase):
    def test_context_persists_across_runs(self):
        client = FakeClient([text_response("first reply"), text_response("second reply")])
        agent = Agent(client, tool_executor=recording_executor())

        agent.run("first message")
        agent.run("second message")

        # The second API call should carry the entire prior conversation.
        second_call_messages = client.calls[1]["messages"]
        self.assertEqual(second_call_messages[0]["content"], "first message")
        self.assertEqual(len(agent.messages), 4)


class SafetyTest(unittest.TestCase):
    def test_raises_when_iteration_cap_exceeded(self):
        agent = Agent(
            LoopingClient(),
            tool_executor=recording_executor(),
            max_iterations=3,
        )

        with self.assertRaises(AgentError):
            agent.run("loop forever")


class EventTest(unittest.TestCase):
    def test_emits_tool_use_events(self):
        events = []
        client = FakeClient(
            [
                tool_use_response([("tu_1", "run_command", {"command": "ls"})]),
                text_response("done"),
            ]
        )
        agent = Agent(
            client,
            tool_executor=recording_executor(),
            on_event=lambda kind, **info: events.append((kind, info)),
        )

        agent.run("list files")

        kinds = [kind for kind, _ in events]
        self.assertIn("tool_use", kinds)


if __name__ == "__main__":
    unittest.main()
