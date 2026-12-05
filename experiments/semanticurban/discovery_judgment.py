"""Blinded input-only judgments of the fixed six fresh feature programs.

This is a post-primary diagnostic of effectiveness reasoning, not a production
selector or a preregistered primary comparison. No score reader or learner is
available here. Default CLI mode only plans; API calls require --judge.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban import discovery_study as discovery
from tests.auto_prompting import run_urban_feature_modules as urban
from tests.auto_prompting.aprompt.semantic_study_state import FeatureEvidence, content_hash, plain
from tests.auto_prompting.aprompt.urban_llm import UrbanSemanticLLM, urban_facts
from tests.auto_prompting.aprompt.urban_realization import mapping_columns


SCHEMA = "semanticurban.blinded-discovery-judgment.v1"
TRIALS = ("o1", "c1", "o2", "c2", "o3", "c3")
BANK_SEED = 20261204
JUDGE_SEEDS = (2026120401, 2026120402, 2026120403)
INSTRUCTION = """Judge which supplied supplementary feature programs are most likely to
add useful information to the SAME complete Urban recipient. This is prospective
input-only reasoning: no learner result, architecture, labels, predictions,
residuals, feature importance or generation-policy identity is supplied. Do not
invent such evidence. You may reason substantively from task knowledge, complete
recipient computation, actual candidate code/meaning and target-free qualification
observations. A valid program, absent dependency, nonzero variance or plausible
meaning alone does not establish learned usefulness. Consider what each candidate
exposes, preserves, duplicates or risks for this actual collection, while retaining
uncertainty about the opaque learner. No feature family or definition is favored
in advance. The bank order and anonymous identifiers carry no quality information.
Each bank item is a complete alternative addition to the same recipient, not an
instruction to combine all candidates. Common baseline meanings are in the task
facts; the recipient source supplies all retained supplementary computation.
Rank the SIX alternatives by expected conditional downstream contribution. Ties
and full abstention are permitted; do not force distinctions unsupported by your
reasoning. Nominate at most TWO most promising items for testing, not merely
unusual items or the ones that would be most interesting to diagnose. A full
abstention has all six tied and no nomination. No observations or outcomes can
be queried. Do not rewrite, execute or generate feature programs.
Return YAML ONLY with exactly these fields:
ranking: [[<anonymous IDs tied for highest expected contribution>], [<next group>]]
abstain: false
selected_for_testing: [<zero, one or two anonymous IDs from highest ranked groups>]
judgments:
  - id: <anonymous ID>
    reasoning: <why this concrete program may or may not add useful information>
    recipient_dependence: <how its contribution depends on retained information>
    uncertainty: <what this input-only evidence cannot decide>
overall_reasoning: <why the relative ordering or abstention is justified>
limitations: [<remaining limits, including unknown learner utility>]
Every ID must appear exactly once in ranking and once in judgments. Arrays are
[] rather than null. Do not provide a fabricated numerical learner score.
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping_view(mapping, names):
    dimensions = {d["name"]: d for block in plain(mapping)["blocks"]
                  for d in block.get("dimensions", [])}
    return [{key: dimensions[name].get(key, "Not specified in the frozen mapping") for key in
             ("name", "semantic_meaning", "unit", "expected_scale")} for name in names]


def _check_payload(payload):
    FeatureEvidence("observation", payload)
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, child in value.items():
                yield str(key)
                yield from strings(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from strings(child)
    text = "\n".join(strings(payload))
    require(not re.search(r"(?:(?<![\w])[A-Za-z]:[\\/]|launch_runs|semantic_afternoon|rework_improve1)", text),
            "Private source paths or run provenance leaked into judgment payload")
    return payload


def blind_bank(recipient, entries):
    """Randomize identifiers independently of input trial order, with fixed seed."""
    require(len(entries) == 6 and {x["trial_id"] for x in entries} == set(TRIALS),
            "The judgment bank must contain exactly all six fresh trials")
    ordered = sorted(entries, key=lambda x: x["trial_id"])
    random.Random(BANK_SEED).shuffle(ordered)
    public, private = [], []
    for index, entry in enumerate(ordered, 1):
        identity = "B" + str(index)
        public.append({"id": identity, **plain(entry["public"])})
        private.append({"id": identity, "trial_id": entry["trial_id"], **plain(entry["private"])})
    payloads = []
    for seed in JUDGE_SEEDS:
        shuffled = plain(public)
        random.Random(seed).shuffle(shuffled)
        payloads.append(_check_payload(dict(recipient=plain(recipient), alternatives=shuffled)))
    return payloads, private


def profile_identity(profile, primary_profiles):
    selected = Path(profile).resolve(strict=True)
    require(primary_profiles and all(Path(path).resolve(strict=True) == selected for path in primary_profiles),
            "Every judge must use the exact common primary task profile")
    return dict(profile=bridge.pin(selected), task_facts_hash=content_hash(urban_facts(selected)))


def bank_inputs(config):
    require(config.get("schema") == SCHEMA, "Wrong blinded-judgment schema")
    require(config.get("judge_count") == 3, "Exactly three independent judges are planned")
    require(config.get("maximum_selected") == 2, "The declared testing shortlist has at most two items")
    require(config.get("researcher_primary_results_already_inspected") is True,
            "This post-primary diagnostic must disclose researcher outcome knowledge")
    study = Path(config["study_dir"]).resolve()
    output = Path(config["output_dir"]).resolve()
    require(study.is_relative_to(bridge.REPO) and output.is_relative_to(bridge.REPO)
            and output != study, "Separate in-mirror judgment namespace is required")
    entries, pins, roots, profiles = [], [], [], []
    for trial in TRIALS:
        path = study / "configs" / (trial + ".json")
        primary = discovery.load(path)
        profiles.append(primary["profile"])
        root, _ = discovery.verify_config(primary)
        discovery.verify_cohort_seal(primary, config["formation_seal"])
        record, candidate = discovery._completed(primary)
        require(primary["trial_id"] == trial and record["status"] == "qualified",
                "The fixed six-item bank requires all primary attempts to be qualified")
        require(candidate.parent_id == root.candidate_id, "Bank candidate does not add to the common recipient")
        roots.append(root)
        old_names, names = mapping_columns(root.feature_mapping), mapping_columns(candidate.feature_mapping)
        require(names[:len(old_names)] == old_names and 1 <= len(names) - len(old_names) <= 4,
                "Bank changed the fixed recipient or output allowance")
        for name, source in root.code.items():
            require(candidate.code.get("parent/" + name) == source,
                    "Candidate bundle changed the frozen parent computation")
        spec = plain(candidate.provenance)["realization"]["spec"]
        require(spec["operation"] == "add" and not spec["drop_features"]
                and spec["change_code"] == candidate.code["delta.py"], "Bank delta differs from actual frozen source")
        audit = discovery.load(bridge.checked(record["audit"]))
        qpin = audit["local_qualification_receipt"]
        receipt = discovery.load(bridge.checked(qpin))
        comp, stats = receipt["computation_evidence"], receipt["distribution_evidence"]
        require(receipt["status"] == "qualified" and comp["candidate_id"] == candidate.candidate_id
                and comp["label_access"] is False and comp["learner_fits"] == 0
                and comp["valid"] is True and stats["candidate_id"] == candidate.candidate_id,
                "Bank qualification is not target-free or identifies another program")
        new_names = names[len(old_names):]
        public = dict(delta_code=spec["change_code"], new_outputs=_mapping_view(candidate.feature_mapping, new_names),
            qualification=dict(checks=comp["checks"], queries=comp["queries"], scenes=comp["scenes"]),
            feature_distributions=dict(n_rows=stats["n_rows"], population=stats["population"],
                                      columns={name: stats["columns"][name] for name in new_names}))
        private = dict(candidate_id=candidate.candidate_id, transformation_id=candidate.transformation_id,
                       formation_result=bridge.pin(Path(primary["output_dir"]) / "formation_result.json"),
                       qualification=qpin, delta_sha256=sha256(spec["change_code"].encode()).hexdigest())
        entries.append(dict(trial_id=trial, public=public, private=private))
        pins.append(dict(config=bridge.pin(path), candidate=record["selected_candidate"], qualification=qpin))
    require(len({root.candidate_id for root in roots}) == 1, "Judgment bank changes recipient")
    root = roots[0]
    recipient = dict(code=plain(root.code), supplementary_outputs=_mapping_view(root.feature_mapping, mapping_columns(root.feature_mapping)),
                     baseline_output_names=list(discovery.BASE_COLUMNS))
    payloads, private = blind_bank(recipient, entries)
    manifest = dict(schema=SCHEMA + ".bank", config_hash=content_hash(config), **profile_identity(config["profile"], profiles),
        implementation=bridge.pin(__file__), formation_seal=bridge.pin(config["formation_seal"]), sources=pins,
        recipient_id=root.candidate_id, bank_seed=BANK_SEED, judge_order_seeds=list(JUDGE_SEEDS),
        payload_hashes=[content_hash(p) for p in payloads], instruction_hash=content_hash(INSTRUCTION),
        researcher_primary_results_already_inspected=True, learner_outcomes_to_judges=False,
        model="gpt-6.1-sol", reasoning_effort="high", max_output_tokens=32768,
        new_feature_extractions=0, new_learner_fits=0)
    return manifest, payloads, private


def validate_judgment(value, identities):
    required = {"ranking", "abstain", "selected_for_testing", "judgments", "overall_reasoning", "limitations"}
    require(isinstance(value, dict) and set(value) == required, "Judgment fields differ")
    require(type(value["abstain"]) is bool and isinstance(value["ranking"], list)
            and value["ranking"] and all(isinstance(group, list) and group for group in value["ranking"]),
            "Judgment needs explicit ranking groups and abstention")
    ranked = [identity for group in value["ranking"] for identity in group]
    require(len(ranked) == len(identities) and set(ranked) == set(identities), "Ranking omits or duplicates a bank item")
    selected = value["selected_for_testing"]
    require(isinstance(selected, list) and len(selected) <= 2 and len(selected) == len(set(selected))
            and set(selected) <= set(identities), "Testing shortlist differs from its two-item allowance")
    rank = {identity: index for index, group in enumerate(value["ranking"]) for identity in group}
    require(not selected or all(rank[chosen] <= rank[omitted] for chosen in selected
            for omitted in set(identities) - set(selected)), "Shortlist skips an item ranked strictly higher")
    require(not value["abstain"] or (len(value["ranking"]) == 1 and not selected),
            "Full abstention must tie the bank and nominate no item")
    judgments = value["judgments"]
    require(isinstance(judgments, list) and len(judgments) == len(identities)
            and {row.get("id") for row in judgments} == set(identities), "Each bank item needs one judgment")
    for row in judgments:
        require(set(row) == {"id", "reasoning", "recipient_dependence", "uncertainty"}
                and all(isinstance(row[k], str) and row[k].strip() for k in set(row) - {"id"}),
                "Judgment needs contribution, recipient and uncertainty reasoning")
    require(isinstance(value["overall_reasoning"], str) and value["overall_reasoning"].strip()
            and isinstance(value["limitations"], list) and value["limitations"]
            and all(isinstance(x, str) and x.strip() for x in value["limitations"]), "Overall reasoning and limits required")
    return value


def validate_completed(result, number, bank_pin, payload_hash, identities):
    require(result.get("schema") == SCHEMA + ".result" and result.get("judge_number") == number
            and result.get("bank_manifest") == bank_pin and result.get("payload_hash") == payload_hash
            and result.get("learner_outcomes_seen") is False and result.get("new_learner_fits") == 0,
            "Completed judge belongs to another number/payload/bank or information boundary")
    validate_judgment(result["judgment"], identities)
    return result


def prepare(config):
    manifest, payloads, private = bank_inputs(config)
    output = Path(config["output_dir"])
    urban.save_exact(output / "bank_manifest.json", manifest)
    urban.save_exact(output / "private_index.json", private)
    for number, payload in enumerate(payloads, 1):
        urban.save_exact(output / ("judge_" + str(number) + "_payload.json"), payload)
    return manifest, payloads, private


def judge(config, number):
    require(type(number) is int and 1 <= number <= 3, "Judge number must be 1, 2 or 3")
    require(os.environ.get("APROMPT_BUDGET_FILE"), "Judgment needs a durable API ledger")
    discovery.deadline(config, api=True)
    manifest, payloads, _ = prepare(config)
    payload = payloads[number - 1]
    output = Path(config["output_dir"]) / ("judge_" + str(number))
    llm = UrbanSemanticLLM(output / "api", config["profile"])
    result_path = output / "result.json"
    if result_path.exists():
        result = discovery.load(result_path)
        return validate_completed(result, number, bridge.pin(Path(config["output_dir"]) / "bank_manifest.json"),
                                  manifest["payload_hashes"][number - 1], [x["id"] for x in payload["alternatives"]])
    response = llm.ask("judgment", INSTRUCTION, payload)
    validate_judgment(response, [x["id"] for x in payload["alternatives"]])
    result = dict(schema=SCHEMA + ".result", judge_number=number,
                  bank_manifest=bridge.pin(Path(config["output_dir"]) / "bank_manifest.json"),
                  payload_hash=manifest["payload_hashes"][number - 1], judgment=response,
                  learner_outcomes_seen=False, new_learner_fits=0)
    urban.save_exact(result_path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--judge", type=int, choices=(1, 2, 3))
    args = parser.parse_args(argv)
    config = discovery.load(args.config)
    if args.judge is not None:
        result = judge(config, args.judge)
    else:
        manifest = prepare(config)[0] if args.prepare else bank_inputs(config)[0]
        result = dict(status="prepared" if args.prepare else "plan", bank_items=6, judges=3,
                      payload_hashes=manifest["payload_hashes"], new_api_calls=0, new_learner_fits=0)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
