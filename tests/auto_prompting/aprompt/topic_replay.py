"""Save/replay the exact topic-stage prefix for a matched Phase-2 ablation."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from .models import ExpertState, Message, TopicRecord


def task_digest(task_variables: dict[str, Any]) -> str:
    # The selected procedure is not factual task information. Every actual
    # input/semantics field still participates, so it cannot change on replay.
    factual = {key: value for key, value in task_variables.items() if key != "workflow_variant"}
    return sha256(json.dumps(factual, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_topic_prefix(path: Path, orchestrator) -> dict:
    experts = [asdict(expert) for expert in orchestrator.experts]
    if any(expert["current_topic"] is None for expert in experts):
        raise ValueError("Cannot save an unfinished topic-stage prefix")
    doc = {"schema_version": "aprompt.topic_prefix.v1",
           "task_sha256": task_digest(orchestrator.task_variables),
           "call_index": orchestrator.call_index, "experts": experts,
           "origin_workflow_variant": orchestrator.task_variables.get("workflow_variant", "reference"),
           "task_digest_ignored_keys": ["workflow_variant"],
           "origin_template": str(orchestrator.template_path),
           "origin_task_profile": str(orchestrator.task_variables_path)}
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def restore_topic_prefix(path: Path, orchestrator) -> dict:
    payload = path.read_bytes()
    doc = json.loads(payload)
    if doc.get("schema_version") != "aprompt.topic_prefix.v1":
        raise ValueError("Unsupported topic-prefix schema")
    if doc.get("task_sha256") != task_digest(orchestrator.task_variables):
        raise ValueError("Topic prefix task information differs from the current recipe")
    records = doc.get("experts")
    expected_ids = [e.expert_id for e in orchestrator.experts]
    if not isinstance(records, list) or [r.get("expert_id") for r in records] != expected_ids:
        raise ValueError("Topic prefix must preserve expert identities and order")
    restored = []
    for record in records:
        current = record.get("current_topic")
        if not isinstance(current, dict) or current.get("expert_id") != record["expert_id"]:
            raise ValueError("Topic prefix has a missing or mismatched current topic")
        history = record.get("history")
        if not isinstance(history, list) or not history:
            raise ValueError("Topic prefix must retain each expert's exact message history")
        if any(not isinstance(m, dict) or m.get("role") not in {"system", "developer", "user", "assistant"}
               or not isinstance(m.get("content"), str) for m in history):
            raise ValueError("Invalid topic-prefix message history")
        topics = [TopicRecord(**item) for item in record.get("topic_history", [])]
        if not topics or asdict(topics[-1]) != current:
            raise ValueError("Topic prefix current topic and history disagree")
        expert = ExpertState(expert_id=record["expert_id"], frozen=record.get("frozen", False),
                             current_topic=topics[-1],
                             history=[Message(**item) for item in history], topic_history=topics)
        restored.append(expert)
    if type(doc.get("call_index")) is not int or doc["call_index"] < 0:
        raise ValueError("Invalid inherited topic-stage call index")
    orchestrator.experts = restored
    orchestrator.call_index = doc["call_index"]
    return {"kind": "replayed_topic_prefix_not_new_generation", "source": str(path.resolve()),
            "sha256": sha256(payload).hexdigest(), "inherited_calls": doc["call_index"],
            "expert_ids": expected_ids, "task_sha256": doc["task_sha256"]}
