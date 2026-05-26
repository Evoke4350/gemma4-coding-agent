"""Runtime configuration, sourced from environment variables.

Everything is configurable so the agent can point at a local Anthropic-compatible
endpoint (the default ``http://127.0.0.1:1234`` matches LM Studio's port) without
code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

# Defaults are chosen for a local, no-auth Anthropic-compatible server. Override
# any of them with the matching ``ANTHROPIC_*`` environment variable.
DEFAULT_BASE_URL = "http://127.0.0.1:1234"
# The local endpoint decides which model id is valid. "local-model" is a common
# accept-anything placeholder; set ANTHROPIC_MODEL to whatever your server expects.
DEFAULT_MODEL = "local-model"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT = 120.0

MESSAGES_PATH = "/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


@dataclass(frozen=True)
class Config:
    """Immutable settings for talking to the Messages API."""

    base_url: str = DEFAULT_BASE_URL
    api_key: Optional[str] = None
    model: str = DEFAULT_MODEL
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "Config":
        """Build a Config from a mapping (defaults to ``os.environ``)."""
        env = os.environ if environ is None else environ

        base_url = env.get("ANTHROPIC_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

        raw_key = env.get("ANTHROPIC_API_KEY")
        api_key = raw_key.strip() if raw_key and raw_key.strip() else None

        model = env.get("ANTHROPIC_MODEL", DEFAULT_MODEL)

        max_tokens = _parse_int(env.get("ANTHROPIC_MAX_TOKENS"), DEFAULT_MAX_TOKENS, "ANTHROPIC_MAX_TOKENS")
        timeout = _parse_float(env.get("ANTHROPIC_TIMEOUT"), DEFAULT_TIMEOUT, "ANTHROPIC_TIMEOUT")

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    @property
    def messages_url(self) -> str:
        """Full URL of the Messages endpoint."""
        return f"{self.base_url}{MESSAGES_PATH}"


def _parse_int(raw: Optional[str], default: int, name: str) -> int:
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_float(raw: Optional[str], default: float, name: str) -> float:
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
