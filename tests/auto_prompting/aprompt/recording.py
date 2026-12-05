"""Optional transport-level traces, including responses rejected by parsers."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from .llm import LLMClient


class RecordingClient(LLMClient):
    def __init__(self, client, directory):
        self.client = client
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.count = 0

    def _write(self, name, value):
        with (self.directory / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")

    def generate(self, messages, *, tools=None):
        self.count += 1
        stem = f"{self.count:05d}"
        self._write(stem + "_request.json", {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "messages": [message.to_dict() for message in messages], "tools": tools,
            "model": getattr(self.client, "model", None),
            "reasoning": getattr(self.client, "reasoning", None),
            "max_output_tokens": getattr(self.client, "max_output_tokens", None),
        })
        started = perf_counter()
        try:
            result = self.client.generate(messages, tools=tools)
        except Exception as error:
            # Do not serialize exception strings or headers that could contain
            # credentials. The concrete response text is retained on success.
            self._write(stem + "_transport_failure.json", {
                "error_type": type(error).__name__,
                "status_code": getattr(error, "status_code", None),
                "elapsed_seconds": perf_counter() - started,
            })
            raise
        usage = getattr(result.raw, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="json")
        if usage is not None and not isinstance(usage, (dict, list, str, int, float, bool)):
            usage = None
        self._write(stem + "_response.json", {
            "text": result.text, "provider": result.provider, "model": result.model,
            "elapsed_seconds": perf_counter() - started, "usage": usage,
            "response_status": getattr(result.raw, "status", None),
            "response_id": getattr(result.raw, "id", None),
        })
        return result
