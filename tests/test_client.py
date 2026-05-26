import io
import json
import unittest
import urllib.error

from coding_agent.client import AnthropicAPIError, AnthropicClient
from coding_agent.config import ANTHROPIC_VERSION, Config


def headers_lower(req):
    """Case-insensitive view of a urllib Request's headers."""
    return {k.lower(): v for k, v in req.header_items()}


class FakeResponse:
    """Minimal stand-in for an http.client.HTTPResponse usable as a context manager."""

    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_opener(response=None, exc=None, record=None):
    """Build a fake opener callable. Returns ``response`` or raises ``exc``."""

    def opener(req, timeout=None):
        if record is not None:
            record["req"] = req
            record["timeout"] = timeout
        if exc is not None:
            raise exc
        return response

    return opener


class BuildPayloadTest(unittest.TestCase):
    def setUp(self):
        self.client = AnthropicClient(Config(model="m", max_tokens=99))

    def test_payload_has_model_max_tokens_and_messages(self):
        msgs = [{"role": "user", "content": "hi"}]
        payload = self.client.build_payload(msgs)

        self.assertEqual(payload["model"], "m")
        self.assertEqual(payload["max_tokens"], 99)
        self.assertEqual(payload["messages"], msgs)

    def test_payload_includes_tools_when_provided(self):
        payload = self.client.build_payload([], tools=[{"name": "x"}])
        self.assertEqual(payload["tools"], [{"name": "x"}])

    def test_payload_omits_tools_when_absent(self):
        payload = self.client.build_payload([])
        self.assertNotIn("tools", payload)

    def test_payload_includes_system_when_provided(self):
        payload = self.client.build_payload([], system="be helpful")
        self.assertEqual(payload["system"], "be helpful")

    def test_payload_omits_system_when_absent(self):
        payload = self.client.build_payload([])
        self.assertNotIn("system", payload)


class BuildRequestTest(unittest.TestCase):
    def test_targets_messages_url_with_post(self):
        client = AnthropicClient(Config(base_url="http://h:1234"))
        req = client.build_request({"a": 1})

        self.assertEqual(req.full_url, "http://h:1234/v1/messages")
        self.assertEqual(req.get_method(), "POST")

    def test_sets_standard_headers(self):
        client = AnthropicClient(Config())
        headers = headers_lower(client.build_request({}))

        self.assertEqual(headers["content-type"], "application/json")
        self.assertEqual(headers["anthropic-version"], ANTHROPIC_VERSION)

    def test_includes_api_key_header_when_set(self):
        client = AnthropicClient(Config(api_key="sk-123"))
        headers = headers_lower(client.build_request({}))

        self.assertEqual(headers["x-api-key"], "sk-123")

    def test_omits_api_key_header_when_absent(self):
        client = AnthropicClient(Config(api_key=None))
        headers = headers_lower(client.build_request({}))

        self.assertNotIn("x-api-key", headers)

    def test_body_is_json_encoded_payload(self):
        client = AnthropicClient(Config())
        req = client.build_request({"hello": "world"})

        self.assertEqual(json.loads(req.data.decode("utf-8")), {"hello": "world"})


class CreateMessageTest(unittest.TestCase):
    def test_returns_parsed_response_on_success(self):
        body = json.dumps({"stop_reason": "end_turn", "content": []}).encode()
        client = AnthropicClient(Config(), opener=make_opener(FakeResponse(body)))

        result = client.create_message([{"role": "user", "content": "hi"}])

        self.assertEqual(result["stop_reason"], "end_turn")

    def test_passes_configured_timeout_to_opener(self):
        record = {}
        body = json.dumps({}).encode()
        client = AnthropicClient(
            Config(timeout=42.0), opener=make_opener(FakeResponse(body), record=record)
        )

        client.create_message([])

        self.assertEqual(record["timeout"], 42.0)

    def test_http_error_becomes_api_error_with_status(self):
        err = urllib.error.HTTPError(
            "http://x/v1/messages",
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"error": {"message": "invalid model"}}'),
        )
        client = AnthropicClient(Config(), opener=make_opener(exc=err))

        with self.assertRaises(AnthropicAPIError) as ctx:
            client.create_message([])

        message = str(ctx.exception)
        self.assertIn("400", message)
        self.assertIn("invalid model", message)

    def test_connection_error_becomes_api_error(self):
        err = urllib.error.URLError("Connection refused")
        client = AnthropicClient(Config(), opener=make_opener(exc=err))

        with self.assertRaises(AnthropicAPIError) as ctx:
            client.create_message([])

        self.assertIn("Connection refused", str(ctx.exception))

    def test_invalid_json_body_becomes_api_error(self):
        client = AnthropicClient(Config(), opener=make_opener(FakeResponse(b"not json")))

        with self.assertRaises(AnthropicAPIError):
            client.create_message([])


if __name__ == "__main__":
    unittest.main()
