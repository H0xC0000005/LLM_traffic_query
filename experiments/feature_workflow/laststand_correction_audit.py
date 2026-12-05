"""Trace one native statistical correction without reading learner utility."""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

import yaml

from experiments.feature_workflow.laststand_information_audit import inspect_source, pin


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def checked(item):
    if pin(item["path"]) != item:
        raise ValueError("A correction artifact pin changed")
    return Path(item["path"])


def review(directory, formed_source_audit=None):
    directory = Path(directory).resolve(strict=True)
    manifest = json.loads((directory / "CORRECTION_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("opportunities") != 1 or manifest.get("current_task_outcomes_admitted") is not False:
        raise ValueError("The correction manifest violates the one-pass target-free contract")
    formed = checked(manifest["phase12_manifest"]).parent
    before = json.loads((formed / "COMPLETION.json").read_text(encoding="utf-8"))
    after = json.loads((directory / "COMPLETION.json").read_text(encoding="utf-8"))
    old_source, new_source = checked(before["extractor"]), checked(after["extractor"])
    old_mapping, new_mapping = checked(before["mapping"]), checked(after["mapping"])
    old_plans = read_yaml(formed / "expert_feature_plans.yaml")
    new_plans = read_yaml(directory / "updated_expert_feature_plans.yaml")
    old_codes = read_yaml(formed / "expert_code_pieces.yaml")
    new_codes = read_yaml(directory / "updated_expert_code_pieces.yaml")
    corrections = read_yaml(directory / "expert_corrections.yaml")
    evaluator = read_yaml(directory / "evaluator_feedback.yaml")
    old_map = read_yaml(old_mapping)
    new_map = read_yaml(new_mapping)
    boundaries = []
    rows = []
    for expert_id, correction in sorted(corrections.items()):
        decision = correction.get("correction_decision")
        same_plan = old_plans[expert_id] == new_plans[expert_id]
        same_code_piece = old_codes[expert_id] == new_codes[expert_id]
        old_slices = [m for m in old_map if m["expert_id"] == expert_id]
        new_slices = [m for m in new_map if m["expert_id"] == expert_id]
        before_names = [n for m in old_slices for n in m["feature_names"]]
        after_names = [n for m in new_slices for n in m["feature_names"]]
        before_topics = [m.get("aspect") for m in old_slices]
        after_topics = [m.get("aspect") for m in new_slices]
        if decision == "no_change" and not (same_plan and same_code_piece):
            boundaries.append(expert_id + ": no-change owner artifacts changed")
        if before_names != after_names:
            boundaries.append(expert_id + ": output names/order/count changed; inspect justification")
        if before_topics != after_topics:
            boundaries.append(expert_id + ": mapping topic wording changed; inspect broad responsibility")
        rows.append({"expert_id": expert_id, "decision": decision,
                     "reuse_previous_code": correction.get("reuse_previous_code"),
                     "same_plan": same_plan, "same_expert_code_record": same_code_piece,
                     "before_feature_names": before_names, "after_feature_names": after_names,
                     "before_aspects": before_topics, "after_aspects": after_topics,
                     "self_critique": correction.get("self_critique"),
                     "alignment_notes": correction.get("alignment_notes"),
                     "no_change_notes": correction.get("no_change_notes")})
    source_same = before["extractor"]["sha256"] == after["extractor"]["sha256"]
    mapping_same = before["mapping"]["sha256"] == after["mapping"]["sha256"]
    all_retained = (len(rows) == 4 and all(r["decision"] == "no_change"
                    and r["reuse_previous_code"] is True and r["same_plan"]
                    and r["same_expert_code_record"] for r in rows))
    exact_proof = source_same and mapping_same and all_retained
    reused_audit = None
    if source_same and formed_source_audit:
        prior = json.loads(Path(formed_source_audit).read_text(encoding="utf-8"))
        matches = [row for row in prior["programs"] if row.get("source") == before["extractor"]]
        if len(matches) != 1 or not matches[0].get("finding", "").startswith("No information-contract violation"):
            raise ValueError("Exact-source audit reuse lacks one matching reviewed formed source")
        reused_audit = {"audit_file": pin(formed_source_audit), "matching_review": matches[0],
                        "proof": "The audited formed source and corrected source have the same SHA256 bytes."}
    result = {"schema_version": "laststand.correction-source-review.v1",
              "scope": "One target-free correction; no current-candidate learner labels, predictions or performance read. The frozen historical case context, where admitted, is not new-candidate feedback.",
              "correction_directory": str(directory), "formed_directory": str(formed),
              "manifest": pin(directory / "CORRECTION_MANIFEST.json"),
              "completion": pin(directory / "COMPLETION.json"),
              "before_source": before["extractor"], "after_source": after["extractor"],
              "before_mapping": before["mapping"], "after_mapping": after["mapping"],
              "source_byte_identical": source_same, "mapping_byte_identical": mapping_same,
              "unanimous_exact_no_change_proof": exact_proof,
              "evaluator_feedback": evaluator, "expert_reviews": rows,
              "review_flags": boundaries,
              "static_audit": {"reuse_formed_source_audit_by_exact_source_hash": before["extractor"],
                               "bound_prior_review": reused_audit,
                               "status": "reused_by_exact_source_proof" if reused_audit else "prior_review_binding_required"}
                  if source_same else inspect_source(new_source),
              "broad_meaning_review": "unchanged_by_exact_proof" if exact_proof else "manual_review_required",
              "statistical_vs_semantic_summary": "No feature program or mapping changed."
                  if exact_proof else "Read the expert corrections and actual source diff before asserting statistical-only or same-topic realization changes.",
              "source_diff": "".join(difflib.unified_diff(old_source.read_text().splitlines(keepends=True),
                  new_source.read_text().splitlines(keepends=True), fromfile=str(old_source), tofile=str(new_source))),
              "source_audit_program": pin(__file__)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formed-source-audit", type=Path)
    args = parser.parse_args()
    result = review(args.correction_dir, args.formed_source_audit)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"exact_no_change": result["unanimous_exact_no_change_proof"],
                      "meaning_review": result["broad_meaning_review"], "flags": result["review_flags"]}))


if __name__ == "__main__":
    main()
