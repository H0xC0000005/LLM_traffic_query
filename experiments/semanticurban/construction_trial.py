"""Score-free focused construction trial; --construct never evaluates a learner.

Default CLI verifies metadata only. A subsequent explicit --evaluate requires
a separate release bound to the completed construction artifact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban.construction_adapter import UrbanConstructionAdapter
from experiments.semanticurban.semantic_probe import fixture_sources
from tests.auto_prompting import run_urban_feature_modules as urban
from tests.auto_prompting.aprompt.construction_decision_policy import DecisionReadyPolicy, NAME, validate_focus
from tests.auto_prompting.aprompt.semantic_construction import construct_candidate, finalized_construction_receipt
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, StageStore, content_hash, plain

ROOT_ID = "5f68d4dc174e35ae61b8405f4fa13d1488109445ad48d7bab4d0dca8138b7dc4"
SCHEMA = "semanticurban.focused-construction-trial.v2"
FROZEN_HELPERS = {
    "experiments/semanticurban/repeat_semantic_seeds.py": "600f80278d5c4969a57158117338d41f87f264b5ee894328343e5fa0e5c208b0",
    "experiments/semanticurban/development_feedback.py": "953df338dba984a81785a5b9999fa6b26e6933d7c8cd4baf6d24fae0454409ca"}
EPISODE = "focused-decision-ready-v2"
REQUIRED_SOURCES = (
    "experiments/semanticurban/construction_trial.py",
    "tests/auto_prompting/aprompt/construction_decision_policy.py",
    "tests/auto_prompting/aprompt/semantic_construction.py",
    "tests/auto_prompting/run_urban_feature_modules.py",
    "tests/auto_prompting/aprompt/urban_llm.py",
    "tests/auto_prompting/aprompt/urban_realization.py",
    "tests/auto_prompting/aprompt/semantic_study_state.py",
    "experiments/semanticurban/construction_adapter.py",
    "experiments/semanticurban/semantic_probe.py",
    "experiments/semanticurban/qualify_semantic_candidate.py",
    *FROZEN_HELPERS)


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def project_fork(archived_contrast, controls):
    """Allowlist projection: never accepts an old selector or learner outcome."""
    return validate_focus(dict(question=archived_contrast["question"], controls=plain(controls),
        alternatives=[{key: plain(row[key]) for key in ("id", "meaning", "realization", "observation_requirements")}
                      for row in archived_contrast["alternatives"]]))


def make_focus(contrast_path, controls):
    public = project_fork(load(contrast_path), controls)
    return dict(schema=SCHEMA + ".focus", public=public, focus_hash=content_hash(public),
        archived_contrast=bridge.pin(contrast_path), root_candidate_id=ROOT_ID,
        eligibility_rule="First chronological archived unscored Urban construction fork with an executable permissible choice and no alternative utility result; standalone normal weighting.",
        selection_basis="Eligibility, not measured usefulness; old selector and all task outcomes excluded")


def verify_focus(record):
    require(record.get("schema") == SCHEMA + ".focus" and record.get("root_candidate_id") == ROOT_ID,
            "Wrong focused construction artifact")
    public = validate_focus(record["public"])
    require(record["focus_hash"] == content_hash(public), "Focus identity differs")
    original = load(bridge.checked(record["archived_contrast"]))
    require(project_fork(original, public["controls"]) == public, "Archived operative fork differs from focus")
    return public


class TrialProbeAdapter(UrbanConstructionAdapter):
    """Same executor, with a separately frozen 192-query training inventory."""
    def sources(self, config):
        return super().sources({**config, "construction_fixture": config["probe_fixture"]})

    def observation_contract(self, sources):
        result = super().observation_contract(sources)
        result["max_input_queries"] = 192
        return result


def verify_config(config):
    require(config.get("schema") == SCHEMA and config.get("construction_policy") == NAME
            and config.get("development_revision") is False and config.get("construction") is True,
            "The focused continuation must be construction-only decision_ready_v2")
    require(config.get("policy_limits") == dict(maximum_probes=1, maximum_probe_queries=192, maximum_probe_seconds=60),
            "Focused trial limits changed")
    freeze = load(config["source_freeze"])
    require(freeze.get("schema") == SCHEMA + ".sources", "Wrong trial source freeze")
    paths = {Path(pin["path"]).resolve() for pin in freeze["files"]}
    require({(bridge.REPO / path).resolve() for path in REQUIRED_SOURCES}.issubset(paths),
            "Trial source freeze omits a required policy/runtime/helper implementation")
    for pin in freeze["files"]:
        bridge.checked(pin)
    require(all(bridge.file_hash(bridge.REPO / path) == expected for path, expected in FROZEN_HELPERS.items()),
            "Frozen seed or learner bridge helper changed")
    root = CandidateArtifact.load(config["root_candidate"])
    require(root.candidate_id == ROOT_ID, "Focused trial must start exact Original16")
    focus = verify_focus(load(bridge.checked(config["focus_artifact"])))
    packet = load(bridge.checked(config["initial_evidence_packet"]))
    require(packet["candidate_id"] == root.candidate_id
            and packet["profile_sha256"] == bridge.file_hash(config["profile"]), "Initial evidence candidate/profile differs")
    evidence = tuple(FeatureEvidence.from_dict(row) for row in packet["evidence"])
    require(bool(evidence) and all(row.provenance.get("candidate_id") == root.candidate_id for row in evidence),
            "Initial evidence is not pinned to the exact root")
    source = fixture_sources(config["probe_fixture"])
    require(len(source["scenes"]) == 3 and source["declared_queries"] == 192
            and all(len(row["query_indices"]) == 64 for row in source["scenes"]), "Trial requires exactly three fixed 64-query observation inventories")
    original = fixture_sources(config["construction_fixture"])
    require(len(original["scenes"]) == 3, "Original qualification fixture changed")
    for row, old in zip(source["scenes"], original["scenes"]):
        require(all(row[key] == old[key] for key in ("points", "colors", "intensity"))
                and set(row["query_indices"]).issubset(old["query_indices"]), "Probe changed observed scenes or introduced new queries")
    selection = load(bridge.checked(config["probe_selection"]))
    expected_queries = [[row["query_indices"][index * (len(row["query_indices"]) - 1) // 63] for index in range(64)]
                        for row in original["scenes"]]
    require(selection.get("method") == "64 evenly spaced inherited inventory positions per scene, original scene order"
            and selection.get("selection_criteria") == "position_only_no_labels_classes_or_outcomes"
            and selection.get("source_fixture") == original["fixture"]
            and selection.get("selected_query_indices") == expected_queries
            and [row["query_indices"] for row in source["scenes"]] == expected_queries
            and selection.get("canonical_json_query_lists_sha256") == content_hash(expected_queries),
            "Fixed training-query selection/order/hash differs")
    output = Path(config["output_dir"]).resolve()
    shared = Path(config["shared_dir"]).resolve()
    packet_folder = Path(config["initial_evidence_packet"]["path"]).resolve().parent
    require(output.is_relative_to(bridge.REPO) and not output.is_relative_to(shared)
            and not shared.is_relative_to(output) and output != packet_folder, "Trial needs a separate output namespace")
    return root, focus, evidence


def _identity(config):
    return dict(config_sha256=content_hash(config), source_freeze=bridge.pin(config["source_freeze"]),
        focus_hash=load(bridge.checked(config["focus_artifact"]))["focus_hash"], policy=DecisionReadyPolicy(**config["policy_limits"]).to_dict(),
        effective_hard_stop_utc=min(urban.HARD_STOP,datetime.fromisoformat(config["due_utc"].replace("Z","+00:00"))).isoformat())


def _saved_trial(config):
    folder = Path(config["output_dir"])
    result = load(folder / "construction_result.json")
    require(result["identity"] == _identity(config) and result["status"] == "complete", "Completed construction identity differs")
    candidate = CandidateArtifact.load(bridge.checked(result["selected_candidate"]))
    require(candidate.candidate_id == result["selected_id"], "Completed selected snapshot differs")
    bridge.checked(result["decision_audit"])
    receipt = finalized_construction_receipt(type("Saved", (), {"directory": folder})(), EPISODE)
    require(receipt == result["construction_receipt"], "Completed construction receipt differs")
    return result, candidate


def construct(config):
    root, focus, evidence = verify_config(config)
    folder = Path(config["output_dir"])
    if (folder / "construction_result.json").exists():
        return _saved_trial(config)[0]
    runtime = urban.UrbanModuleRuntime(config)
    require(runtime.root.candidate_id == root.candidate_id, "Runtime changed the trial root")
    # Cached control qualification only. No feature_evidence refresh, job,
    # recover/evaluate or full-cohort preparation is called by this entry point.
    qualified = runtime.qualify(root)
    require(qualified.valid and qualified.contrast_supported, "Original16 requires its cached successful qualification")
    runtime.construction_adapter = TrialProbeAdapter()
    ordinary_adapter, original_qualify = UrbanConstructionAdapter(), runtime.qualify

    def common_qualify(candidate, proposal=None):
        # C probes use the fixed trial inventory; the existing common qualifier
        # keeps its original fixture and observation-source provenance unchanged.
        runtime.construction_adapter = ordinary_adapter
        try:
            return original_qualify(candidate, proposal)
        finally:
            runtime.construction_adapter = TrialProbeAdapter()

    runtime.qualify = common_qualify
    original_ask = runtime.llm.ask

    def bounded_ask(*args, **kwargs):
        now = datetime.now(timezone.utc)
        cutoff = min(urban.HARD_STOP, datetime.fromisoformat(config["due_utc"].replace("Z", "+00:00")),
                     datetime.fromisoformat(config["api_cutoff_utc"].replace("Z", "+00:00")))
        require(now < cutoff, "Trial API or hard deadline has passed; preserve completed requests")
        return original_ask(*args, **kwargs)

    runtime.llm.ask = bounded_ask
    urban.save_exact(folder / "trial.identity.json", _identity(config))
    selected = construct_candidate(runtime, root, evidence, name=EPISODE,
        policy=DecisionReadyPolicy(**config["policy_limits"]), focus=focus)
    receipt = finalized_construction_receipt(runtime, EPISODE)
    directory = folder / "construction" / EPISODE
    manifest = load(directory / "manifest.json")
    state = StageStore(directory, manifest).load_state()
    if selected.candidate_id != root.candidate_id:
        require(receipt["classification"] == "constructed" and state["qualification"]["valid"] is True,
                "Changed trial candidate lacks the common bounded qualification")
    selected.save(folder / "selected_candidate.json")
    audit = dict(identity=_identity(config), contrast=state["contrast"], selection=state["selection"],
        construction_receipt=receipt, source_changed=plain(selected.code) != plain(root.code),
        mapping_changed=plain(selected.feature_mapping) != plain(root.feature_mapping),
        transformation_changed=selected.transformation_id != root.transformation_id,
        selected_id=selected.candidate_id, qualified=True, new_learner_fits=0,
        scope="Behavior and bounded execution only; utility, unique physical meaning and generalization remain unestablished.")
    urban.save_exact(folder / "decision_audit.json", audit)
    result = dict(schema=SCHEMA + ".result", status="complete", identity=_identity(config), selected_id=selected.candidate_id,
        selected_candidate=bridge.pin(folder / "selected_candidate.json"), decision_audit=bridge.pin(folder / "decision_audit.json"),
        construction_receipt=receipt, new_learner_fits=0, evaluated=False,
        artifact_status="qualified_executable_change" if selected.candidate_id != root.candidate_id else receipt["classification"])
    urban.save_exact(folder / "construction_result.json", result)
    return result


def evaluate(config, release_path):
    """Separate explicit action; cannot be reached from --construct."""
    verify_config(config)
    result, candidate = _saved_trial(config)
    require(candidate.candidate_id != ROOT_ID and result["artifact_status"] == "qualified_executable_change",
            "No changed qualified construction is available for a matched evaluation")
    release = load(release_path)
    require(release.get("approved") is True and release.get("candidate_id") == candidate.candidate_id
            and release.get("trial_result_sha256") == bridge.file_hash(Path(config["output_dir"]) / "construction_result.json")
            and release.get("config_sha256") == content_hash(config), "Evaluation needs an explicit artifact-bound release")
    runtime = urban.UrbanModuleRuntime(config)
    runtime.register(candidate)
    outcome = runtime.evaluate(candidate)
    payload = dict(schema=SCHEMA + ".external-evaluation", candidate_id=candidate.candidate_id,
        release=bridge.pin(release_path), outcome=outcome.to_dict(), feedback_to_construction=False)
    urban.save_exact(Path(config["output_dir"]) / "external_evaluation.json", payload)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--construct", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--evaluation-release", type=Path)
    args = parser.parse_args(argv)
    config = load(args.config)
    verify_config(config)
    require(args.evaluate == (args.evaluation_release is not None), "Only explicit evaluation accepts its separate release")
    if not args.construct and not args.evaluate:
        print(json.dumps(dict(status="plan", identity=_identity(config), root_candidate_id=ROOT_ID,
            probe_limit=1, query_limit=192, full_scenes=3, probe_seconds=60, technical_repair_limit=1,
            automatic_evaluation=False, planned_learner_fits=0, output_dir=config["output_dir"]), indent=2))
        return 0
    now = datetime.now(timezone.utc)
    require(now < min(urban.HARD_STOP, datetime.fromisoformat(config["due_utc"].replace("Z", "+00:00"))), "Trial hard deadline has passed")
    if args.construct:
        require(os.environ.get("APROMPT_BUDGET_FILE"), "Live construction requires the shared API budget ledger")
        cutoff = datetime.fromisoformat(config["api_cutoff_utc"].replace("Z", "+00:00"))
        require(now < cutoff, "Trial API cutoff has passed")
    print(json.dumps(construct(config) if args.construct else evaluate(config, args.evaluation_release), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
