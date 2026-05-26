"""HTTP client for the Anthropic Messages API, built on ``urllib`` only.

The transport (the ``opener``) is injectable so request construction and error
handling can be unit-tested without a live server.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from .config import ANTHROPIC_VERSION, Config


class AnthropicAPIError(Exception):
    """Raised for any failure talking to the Messages API (HTTP, network, or decode)."""


# An opener is anything callable like urllib.request.urlopen:
#   opener(request, timeout=...) -> response (a context manager with .read()).
Opener = Callable[..., Any]


class AnthropicClient:
    def __init__(self, config: Config, opener: Optional[Opener] = None):
        self._config = config
        self._opener = opener or urllib.request.urlopen

    def build_payload(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        system: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self._config.model,
            "max_tokens": self._config.max_tokens,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
        if system:
            payload["system"] = system
        return payload

    def build_request(self, payload: Dict[str, Any]) -> urllib.request.Request:
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "content-type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
        }
        # The local endpoint may need no auth; only send the key if we have one.
        if self._config.api_key:
            headers["x-api-key"] = self._config.api_key

        return urllib.request.Request(
            self._config.messages_url,
            data=data,
            headers=headers,
            method="POST",
        )

    def create_message(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        system: Optional[str] = None,
    ) -> Dict[str, Any]:
        """POST to /v1/messages and return the parsed response dict."""
        request = self.build_request(self.build_payload(messages, tools, system))

        try:
            with self._opener(request, timeout=self._config.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise AnthropicAPIError(self._format_http_error(exc)) from exc
        except urllib.error.URLError as exc:
            raise AnthropicAPIError(
                f"Could not reach {self._config.messages_url}: {exc.reason}. "
                f"Is the server running and ANTHROPIC_BASE_URL correct?"
            ) from exc
        except TimeoutError as exc:
            raise AnthropicAPIError(
                f"Request to {self._config.messages_url} timed out "
                f"after {self._config.timeout}s"
            ) from exc

        try:
            return json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AnthropicAPIError(
                f"Could not decode JSON response from {self._config.messages_url}: {exc}"
            ) from exc

    def _format_http_error(self, exc: urllib.error.HTTPError) -> str:
        try:
            body = exc.read().decode("utf-8")
        except Exception:  # noqa: BLE001 - best-effort body read
            body = ""

        detail = body
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                detail = parsed["error"].get("message", body)
        except (json.JSONDecodeError, ValueError):
            pass

        reason = getattr(exc, "reason", "") or ""
        suffix = f": {detail}" if detail else ""
        return f"API request failed with HTTP {exc.code} ({reason}){suffix}"
