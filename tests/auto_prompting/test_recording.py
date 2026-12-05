"""Invalid model output must remain inspectable without adding model calls."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aprompt.models import LLMResult, Message
from aprompt.recording import RecordingClient
from aprompt.llm import OpenAIResponsesClient, StopRequested


class RecordingTests(unittest.TestCase):
    def test_explicit_transport_settings_preserve_model_and_reasoning(self):
        with patch("openai.OpenAI") as sdk:
            client = OpenAIResponsesClient(model="gpt-6.1-sol", reasoning_effort="high",
                                           request_timeout_seconds=600, api_max_retries=0)
            sdk.assert_called_once_with(timeout=600, max_retries=0)
            self.assertEqual(client.model, "gpt-6.1-sol")
            self.assertEqual(client.reasoning, {"effort": "high"})

    def test_legacy_transport_defaults_are_not_changed(self):
        with patch("openai.OpenAI") as sdk:
            OpenAIResponsesClient(model="fixture")
            sdk.assert_called_once_with()

    def test_graceful_stop_prevents_api_dispatch(self):
        with TemporaryDirectory() as directory:
            marker = Path(directory) / "STOP"
            marker.write_text("stop", encoding="utf-8")
            with patch.dict("os.environ", {"APROMPT_STOP_FILE": str(marker)}), patch("openai.OpenAI") as sdk:
                client = OpenAIResponsesClient(model="fixture")
                with self.assertRaises(StopRequested):
                    client.generate([Message("user", "fixture")])
                sdk.return_value.responses.create.assert_not_called()

    def test_unparseable_response_is_retained_and_returned_unchanged(self):
        response = LLMResult("not valid YAML: [", provider="fixture", model="fixture-model")
        class Client:
            calls = 0
            def generate(self, messages, *, tools=None):
                self.calls += 1
                return response
        with TemporaryDirectory() as tmp:
            inner = Client()
            wrapper = RecordingClient(inner, Path(tmp) / "trace")
            self.assertIs(wrapper.generate([Message("user", "fixture")]), response)
            self.assertEqual(inner.calls, 1)
            record = json.loads((wrapper.directory / "00001_response.json").read_text())
            self.assertEqual(record["text"], response.text)

    def test_failed_transport_does_not_record_exception_secrets(self):
        class Client:
            def generate(self, messages, *, tools=None):
                raise ValueError("sensitive credential must not enter the trace")
        with TemporaryDirectory() as tmp:
            wrapper = RecordingClient(Client(), Path(tmp) / "trace")
            with self.assertRaises(ValueError):
                wrapper.generate([Message("user", "fixture")])
            text = (wrapper.directory / "00001_transport_failure.json").read_text()
            self.assertNotIn("sensitive credential", text)
            self.assertEqual(json.loads(text)["error_type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
