import unittest

from coding_agent.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    Config,
)


class ConfigFromEnvTest(unittest.TestCase):
    def test_uses_defaults_when_env_empty(self):
        cfg = Config.from_env({})

        self.assertEqual(cfg.base_url, DEFAULT_BASE_URL)
        self.assertIsNone(cfg.api_key)
        self.assertEqual(cfg.model, DEFAULT_MODEL)
        self.assertEqual(cfg.max_tokens, DEFAULT_MAX_TOKENS)
        self.assertEqual(cfg.timeout, DEFAULT_TIMEOUT)

    def test_reads_values_from_env(self):
        cfg = Config.from_env(
            {
                "ANTHROPIC_BASE_URL": "http://localhost:9999",
                "ANTHROPIC_API_KEY": "sk-test",
                "ANTHROPIC_MODEL": "my-local-model",
                "ANTHROPIC_MAX_TOKENS": "256",
                "ANTHROPIC_TIMEOUT": "30",
            }
        )

        self.assertEqual(cfg.base_url, "http://localhost:9999")
        self.assertEqual(cfg.api_key, "sk-test")
        self.assertEqual(cfg.model, "my-local-model")
        self.assertEqual(cfg.max_tokens, 256)
        self.assertEqual(cfg.timeout, 30.0)

    def test_strips_trailing_slash_from_base_url(self):
        cfg = Config.from_env({"ANTHROPIC_BASE_URL": "http://127.0.0.1:1234/"})

        self.assertEqual(cfg.base_url, "http://127.0.0.1:1234")

    def test_messages_url_joins_endpoint_path(self):
        cfg = Config.from_env({"ANTHROPIC_BASE_URL": "http://127.0.0.1:1234"})

        self.assertEqual(cfg.messages_url, "http://127.0.0.1:1234/v1/messages")

    def test_blank_api_key_is_treated_as_absent(self):
        cfg = Config.from_env({"ANTHROPIC_API_KEY": "   "})

        self.assertIsNone(cfg.api_key)

    def test_invalid_max_tokens_raises_value_error(self):
        with self.assertRaises(ValueError):
            Config.from_env({"ANTHROPIC_MAX_TOKENS": "not-a-number"})


if __name__ == "__main__":
    unittest.main()
