"""Opt-in, durable pre-request dollar reservations for bounded live studies.

Prices are deliberately conservative accounting bounds, not a billing API.
Uncertain/failed requests retain their entire reservation. Cached tokens receive
no discount. The opt-in client forces standard service and bounds tool calls.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from uuid import uuid4


class BudgetExceeded(RuntimeError):
    pass


@contextmanager
def _locked(path: Path):
    """A kernel file lock is released on process death; state uses atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    with lock.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        if os.name == "nt":
            import msvcrt
            for attempt in range(120):
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("API budget lock is busy")
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _write(path, data):
    temporary = path.with_name(path.name + f".{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def initialize_budget(path, *, limit_usd=50.0, deadline_utc=None, model="gpt-6.1-sol",
                      input_per_million=10.0, output_per_million=15.0,
                      input_token_ceiling=1_050_000, output_token_ceiling=32768,
                      tool_call_ceiling=1, tool_call_usd=0.02):
    path = Path(path)
    with _locked(path):
        if path.exists():
            raise FileExistsError("Preserve the existing budget ledger")
        data = dict(version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    limit_usd=float(limit_usd), deadline_utc=deadline_utc,
                    model=model, input_per_million=float(input_per_million),
                    output_per_million=float(output_per_million),
                    input_token_ceiling=int(input_token_ceiling),
                    output_token_ceiling=int(output_token_ceiling),
                    tool_call_ceiling=int(tool_call_ceiling), tool_call_usd=float(tool_call_usd),
                    accounting="conservative_token_rates_no_cache_discount_uncertain_calls_reserved",
                    requests=[])
        _write(path, data)
    return data


class ApiBudget:
    def __init__(self, path):
        self.path = Path(path)

    def reserve(self, *, model, max_output_tokens, tools=None, input_payload=None):
        with _locked(self.path):
            data = json.loads(self.path.read_text(encoding="utf-8"))
            now = datetime.now(timezone.utc)
            if data.get("deadline_utc") is not None and now >= datetime.fromisoformat(data["deadline_utc"]):
                raise BudgetExceeded("API work deadline reached")
            if model != data["model"]:
                raise BudgetExceeded("Model lacks an approved accounting bound")
            if max_output_tokens is None or max_output_tokens > data["output_token_ceiling"]:
                raise BudgetExceeded("Output-token request exceeds budget contract")
            if tools and any(tool.get("type") != "web_search" for tool in tools):
                raise BudgetExceeded("Tool lacks an approved accounting bound")
            # No tokenizer assumption: reject an obviously oversized plain payload.
            # Full context ceiling reserves room for retrieved web content too.
            if input_payload is not None:
                plain_bytes = len(json.dumps(input_payload, ensure_ascii=False).encode("utf-8"))
                if plain_bytes > data["input_token_ceiling"]:
                    raise BudgetExceeded("Conservative input byte ceiling exceeded")
            # A built-in tool can introduce another inference over the context.
            inference_ceiling = 1 + (data["tool_call_ceiling"] if tools else 0)
            reservation = (inference_ceiling * data["input_token_ceiling"] * data["input_per_million"]
                           + max_output_tokens * data["output_per_million"]) / 1_000_000
            if tools:
                reservation += data["tool_call_ceiling"] * data["tool_call_usd"]
            committed = sum(item["accounted_usd"] for item in data["requests"])
            if committed + reservation > data["limit_usd"]:
                raise BudgetExceeded("Insufficient reserved API allowance")
            request_id = uuid4().hex
            data["requests"].append(dict(request_id=request_id, reserved_utc=now.isoformat(),
                                         model=model, reserved_usd=reservation,
                                         accounted_usd=reservation, status="reserved",
                                         max_output_tokens=max_output_tokens))
            _write(self.path, data)
            requested_limit = data.get("requested_tool_call_limit", data["tool_call_ceiling"])
            if type(requested_limit) is not int or requested_limit < 1 or requested_limit > data["tool_call_ceiling"]:
                raise ValueError("Requested tool-call limit must fit the accounting ceiling")
            return request_id, requested_limit

    def complete(self, request_id, response):
        usage = getattr(response, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="json")
        with _locked(self.path):
            data = json.loads(self.path.read_text(encoding="utf-8"))
            record = next(item for item in data["requests"] if item["request_id"] == request_id)
            usage_valid = (isinstance(usage, dict)
                           and type(usage.get("input_tokens")) is int and usage["input_tokens"] >= 0
                           and type(usage.get("output_tokens")) is int and usage["output_tokens"] >= 0)
            response_model = getattr(response, "model", None)
            tier = getattr(response, "service_tier", None)
            searches = sum(getattr(item, "type", None) == "web_search_call"
                           for item in (getattr(response, "output", None) or []))
            mismatch = (response_model is not None and not (
                response_model == data["model"] or response_model.startswith(data["model"] + "-")))
            mismatch = mismatch or tier not in (None, "default") or searches > data["tool_call_ceiling"]
            if mismatch:
                record.update(status="provider_accounting_contract_mismatch_full_reservation_retained",
                              response_model=response_model, service_tier=tier, web_search_calls=searches)
                data["deadline_utc"] = datetime.now(timezone.utc).isoformat()
            elif not usage_valid:
                record["status"] = "completed_usage_unknown_full_reservation_retained"
            else:
                accounted = (int(usage["input_tokens"]) * data["input_per_million"]
                             + int(usage["output_tokens"]) * data["output_per_million"]) / 1_000_000
                accounted += searches * data["tool_call_usd"]
                record.update(status="completed", usage=usage, web_search_calls=searches,
                              accounted_usd=accounted, response_id=getattr(response, "id", None),
                              response_model=getattr(response, "model", None),
                              service_tier=getattr(response, "service_tier", None))
                if accounted > record["reserved_usd"]:
                    record["status"] = "accounting_bound_exceeded_stop"
                    data["deadline_utc"] = datetime.now(timezone.utc).isoformat()
            record["completed_utc"] = datetime.now(timezone.utc).isoformat()
            _write(self.path, data)

    def failed(self, request_id, error_type):
        with _locked(self.path):
            data = json.loads(self.path.read_text(encoding="utf-8"))
            record = next(item for item in data["requests"] if item["request_id"] == request_id)
            record.update(status="failed_charge_uncertain_full_reservation_retained",
                          error_type=error_type, completed_utc=datetime.now(timezone.utc).isoformat())
            _write(self.path, data)

