"""End-to-end test of the real stack (Agent -> AnthropicClient -> urllib -> socket).

A tiny stdlib HTTP server stands in for the local Anthropic-compatible endpoint.
It returns a tool_use turn, then a final text turn once it sees the tool_result,
exercising the full agentic loop over a genuine HTTP connection.
"""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from coding_agent.agent import Agent
from coding_agent.client import AnthropicClient
from coding_agent.config import Config


def make_handler(received_headers):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received_headers.append({k.lower(): v for k, v in self.headers.items()})
            length = int(self.headers.get("content-length", 0))
            body = json.loads(self.rfile.read(length))

            last = body["messages"][-1]
            content = last.get("content")
            saw_tool_result = isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            )

            if saw_tool_result:
                resp = {
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "All done."}],
                }
            else:
                resp = {
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_1",
                            "name": "run_command",
                            "input": {"command": "echo integration-ok"},
                        }
                    ],
                }

            data = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):  # keep the test output quiet
            pass

    return Handler


class HttpLoopTest(unittest.TestCase):
    def setUp(self):
        self.received_headers = []
        self.server = HTTPServer(("127.0.0.1", 0), make_handler(self.received_headers))
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _agent(self, api_key=None):
        config = Config(base_url=f"http://127.0.0.1:{self.port}", api_key=api_key)
        return Agent(AnthropicClient(config))

    def test_full_loop_runs_tool_and_returns_final_text(self):
        agent = self._agent()

        reply = agent.run("please run something")

        self.assertEqual(reply, "All done.")
        # user -> assistant(tool_use) -> user(tool_result) -> assistant(text)
        self.assertEqual(len(agent.messages), 4)
        tool_result = agent.messages[2]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertIn("integration-ok", tool_result["content"])

    def test_standard_headers_are_sent(self):
        self._agent().run("hi")

        first = self.received_headers[0]
        self.assertEqual(first["content-type"], "application/json")
        self.assertEqual(first["anthropic-version"], "2023-06-01")
        self.assertNotIn("x-api-key", first)

    def test_api_key_header_sent_when_configured(self):
        self._agent(api_key="sk-local").run("hi")

        self.assertEqual(self.received_headers[0]["x-api-key"], "sk-local")


if __name__ == "__main__":
    unittest.main()
