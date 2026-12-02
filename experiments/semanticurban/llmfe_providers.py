"""Optional Responses provider. Import/construction performs no API request.

Selection is explicit in llmfe_run; the default provider remains prewritten
files. SDK creation is deferred until an approved live call actually executes.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, sleep


NATIVE_INSTRUCTION = (
    "You are a helpful assistant tasked with discovering new features/ dropping less important feaures for the given prediction task. "
    "Complete the 'modify_features' function below, considering the physical meaning and relationships of inputs.\n\n"
)


class ProviderFailure(RuntimeError):
    """A deliberately sanitized failure suitable for experiment logs."""


def usage_record(usage):
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    if isinstance(usage, dict):
        return usage
    result = {name:getattr(usage,name,None) for name in ("input_tokens","output_tokens","total_tokens")}
    for name in ("input_tokens_details","output_tokens_details"):
        details = getattr(usage,name,None)
        if details is not None:
            result[name] = details if isinstance(details,dict) else {key:getattr(details,key,None) for key in ("cached_tokens","reasoning_tokens") if getattr(details,key,None) is not None}
    return result


class ResponsesProvider:
    def __init__(self, *, model="gpt-6.1-sol", reasoning_effort="high", max_output_tokens=32768,
                 timeout_seconds=120, max_retries=1, retry_delay_seconds=.5, usage_log=None, client=None):
        if not model or not reasoning_effort or max_output_tokens < 1 or timeout_seconds <= 0 or not 0 <= max_retries <= 2 or retry_delay_seconds < 0:
            raise ValueError("Specify an explicit model/reasoning, positive caps, and at most two transport retries.")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.usage_log = Path(usage_log) if usage_log else None
        self._client = client
        self.records = []

    def provenance(self):
        return {"provider":"openai-responses","model":self.model,"reasoning_effort":self.reasoning_effort,
                "max_output_tokens":self.max_output_tokens,"timeout_seconds":self.timeout_seconds,
                "max_transport_retries":self.max_retries,"sdk_automatic_retries":0,"temperature":None,"store":False}

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise ProviderFailure("The selected interpreter lacks the OpenAI Responses SDK; use the qualified Urban interpreter or explicitly provision the environment.") from error
            try:
                self._client = OpenAI(timeout=self.timeout_seconds,max_retries=0)
            except Exception as error:
                # SDK/auth exception strings may contain request/environment details.
                raise ProviderFailure(f"Responses client initialization failed ({type(error).__name__}); check the approved credential environment.") from error
        return self._client

    def _append(self, record):
        self.records.append(record)
        if self.usage_log:
            self.usage_log.parent.mkdir(parents=True,exist_ok=True)
            with self.usage_log.open("a",encoding="utf-8") as handle:
                handle.write(json.dumps(record,allow_nan=False)+"\n")

    def __call__(self, prompt, context):
        payload = NATIVE_INSTRUCTION+prompt
        arguments = {"model":self.model,"reasoning":{"effort":self.reasoning_effort},"max_output_tokens":self.max_output_tokens,
                     "input":[{"role":"user","content":[{"type":"input_text","text":payload}]}],
                     "store":False,"timeout":self.timeout_seconds}
        for transport in range(1,self.max_retries+2):
            started = perf_counter()
            record = {"proposal_attempt":context.get("attempt"),"transport_attempt":transport,**self.provenance(),
                      "payload_sha256":sha256(payload.encode()).hexdigest(),"payload_characters":len(payload)}
            try:
                response = self._get_client().responses.create(**arguments)
            except Exception as error:
                status_code = getattr(error,"status_code",None)
                retryable = status_code == 429 or isinstance(status_code,int) and status_code >= 500 or type(error).__name__ in {"APITimeoutError","APIConnectionError","TimeoutError","ConnectionError"}
                record.update({"status":"transport_failed","error_type":type(error).__name__,"http_status":status_code,
                               "usage":None,"latency_seconds":perf_counter()-started,"retryable":retryable})
                self._append(record)
                if retryable and transport <= self.max_retries:
                    sleep(self.retry_delay_seconds)
                    continue
                raise ProviderFailure(f"Responses request failed after {transport} transport attempt(s) ({type(error).__name__}).") from error
            text = getattr(response,"output_text",None)
            status = getattr(response,"status",None)
            output_text = text if isinstance(text,str) else ""
            record.update({"status":status,"response_id":getattr(response,"id",None),"response_model":getattr(response,"model",None),
                           "request_id":getattr(response,"_request_id",None),"usage":usage_record(getattr(response,"usage",None)),
                           "latency_seconds":perf_counter()-started,"output_text_sha256":sha256(output_text.encode()).hexdigest(),"output_characters":len(output_text)})
            self._append(record)
            # Empty/incomplete responses are paid proposal outcomes, not hidden redraws.
            if status != "completed" or not isinstance(text,str) or not text.strip():
                raise ProviderFailure(f"Responses returned {status!r} or no usable feature code; the proposal attempt remains consumed.")
            return text
        raise AssertionError("Unreachable bounded retry state.")


def make_responses_provider(**kwargs):
    """Explicit factory; injected test clients and deferred SDK creation supported."""
    return ResponsesProvider(**kwargs)
