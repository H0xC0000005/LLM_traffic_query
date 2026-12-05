"""Offline construction protocol checks; no real API, learner or cohort reads."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from aprompt import semantic_construction as construction
from aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, QualificationEvidence, StageStore, content_hash


def incumbent():
    return CandidateArtifact("fixture", "target-free", ("root",), {"root": "permitted meaning"},
                             {"assembled_feature_function.py": "x = 1\n"}, {"blocks": []})


def contrast(payload, probes=()):
    return {"question": "Which admitted reference supports a distinct relationship?",
            "why_consequential": "The reference changes what the measurement represents.",
            "surplus_role": "A relationship not expressed by the given baseline.",
            "alternatives": [
                {"id": "local", "meaning": "Relationship to a local reference", "realization": "Use admitted local observations",
                 "observation_requirements": ["Local support"], "support_warrants": "Local realization is available", "limits": "No usefulness conclusion"},
                {"id": "context", "meaning": "Relationship to a supplied context reference", "realization": "Use fixed caller context",
                 "observation_requirements": ["Independent context support"], "support_warrants": "Context realization is available", "limits": "Physical interpretation remains uncertain"}],
            "evidence_question": "Which observation support exists for the interpretations?",
            "probes": list(probes), "existing_evidence_sufficient": not bool(probes),
            "probe_justification": "Existing support suffices" if not probes else "The named support distinction is unresolved.",
            "question_preserved": True, "preservation_rationale": "Preserve incoming scope/controls, or no incoming question standalone.",
            "incoming_question_hash": payload["incoming_question_hash"]}


def selection(payload, action="select"):
    return {"action": action, "selected_ids": ["local"] if action == "select" else ["local", "context"] if action == "both" else [],
            "reason": "Available observation supports this realization; competing meanings remain possible.",
            "realization_request": "Realize the selected reference while preserving unrelated roles." if action in {"select", "both", "passthrough"} else "",
            "support_warrants": "The representation is computable with the admitted support, not proven useful.",
            "remaining_uncertainty": ["Learned usefulness has not been observed."],
            "question_preserved": True, "preservation_rationale": "Retain the original question and controls.",
            "incoming_question_hash": payload["incoming_question_hash"]}


class FakeLLM:
    facts = {"task": "permitted factual description"}
    def __init__(self, directory):
        self.directory = directory
        self.calls = []
        self.respond = None
    def ask(self, name, instruction, payload):
        self.calls.append((name, instruction, deepcopy(payload)))
        if self.respond:
            return self.respond(name, payload)
        return contrast(payload) if name.endswith("-contrast") else selection(payload)


class Runtime:
    def __init__(self, root):
        self.directory = root / "run"
        self.llm = FakeLLM(root / "api")
        fixture = root / "observations.parquet"
        fixture.write_bytes(b"synthetic target-free fixture identity; never decoded")
        manifest = root / "observations.json"
        manifest.write_text(json.dumps({"schema_version": "ashrae.semantic_observations.v1",
            "sample": {"path": str(fixture), "sha256": sha256(fixture.read_bytes()).hexdigest(), "rows": 6},
            "output_columns": ["air_temperature", "timestamp"], "coverage": {"stage_rows": {"inner_fit": 2, "early_stop": 2, "score": 2}}}))
        context = root / "context.json"
        context.write_text(json.dumps({"target_values_consumed": False, "tables": {}}))
        self.config = {"construction_observations": str(fixture), "construction_observation_manifest": str(manifest),
                       "context_artifact": str(context), "python_energy": sys.executable}
        self.builds = []
        self.qualified = []
        self.build_hook = None
        self.qualify_hook = None
    def build(self, request, *, repair=None, construction_result=None):
        self.builds.append((request, repair, deepcopy(construction_result)))
        if self.build_hook:
            return self.build_hook(request, repair, construction_result)
        parent = request.incumbent
        return CandidateArtifact(parent.task_id, parent.profile_id, ("new relationship",), {"selected": "realized"},
            {"assembled_feature_function.py": "x = 2\n"}, {"blocks": []},
            provenance={"construction": construction_result, "realization_plan": {"fixture": True}}, parent_id=parent.candidate_id)
    def qualify(self, candidate, question):
        self.qualified.append(candidate.candidate_id)
        if self.qualify_hook:
            return self.qualify_hook(candidate)
        return QualificationEvidence(candidate.candidate_id, True, True, checks=("fixture",))
    def evaluate(self, *args):
        raise AssertionError("Construction called a learner")
    def recover(self, *args):
        raise AssertionError("Construction read an outcome")


class SemanticConstructionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="construction-")
        self.addCleanup(self.temporary.cleanup)
        self.runtime = Runtime(Path(self.temporary.name))
        self.root = incumbent()
        self.evidence = (FeatureEvidence("feature_statistics", {"support": {"finite": 5}},
                                        {"candidate_id": self.root.candidate_id}),)
    def run_c(self, **kwargs):
        return construction.construct_candidate(self.runtime, self.root, self.evidence, name="episode", **kwargs)
    def state(self):
        path = self.runtime.directory / "construction" / "episode"
        return json.loads(sorted((path / "checkpoints").glob("*.json"))[-1].read_text())["state"]

    def test_standalone_selects_without_outcomes_or_revision_imports(self):
        with patch.dict(sys.modules, {"aprompt.development_revision": None,
                                     "tests.auto_prompting.aprompt.development_revision": None}):
            importlib.reload(construction)
            made = self.run_c()
        self.assertNotEqual(made.candidate_id, self.root.candidate_id)
        self.assertEqual(len(self.runtime.llm.calls), 2)
        self.assertEqual(len(self.runtime.builds), 1)
        record = made.provenance["construction"]
        self.assertEqual(record["mode"], "standalone")
        self.assertIn("Stratified support sample", record["sources"]["sample_scope"])
        for _, _, payload in self.runtime.llm.calls:
            self.assertNotIn("development_feedback", payload)
            self.assertNotIn("history", payload)
            self.assertNotIn("rmsle", json.dumps(payload))
        self.assertEqual(self.root.provenance, {})

    def test_keep_unresolved_and_both_are_legitimate(self):
        for action in ("retain", "unresolved", "both"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                runtime = Runtime(Path(directory))
                runtime.llm.respond = lambda name, payload: contrast(payload) if name.endswith("-contrast") else selection(payload, action)
                result = construction.construct_candidate(runtime, self.root, self.evidence, name="episode")
                self.assertEqual(result.candidate_id == self.root.candidate_id, action != "both")
                self.assertEqual(len(runtime.builds), int(action == "both"))

    def test_combined_passthrough_realizes_exact_incoming_question(self):
        view = {"concern": "Incoming concern", "hypothesis": "Incoming hypothesis", "intervention": "Requested actual change", "controls": ["Unrelated computations fixed"], "scope": "relationship"}
        incoming = construction.ConstructionQuestion(view, "incoming-id")
        self.runtime.llm.respond = lambda name, payload: contrast(payload) if name.endswith("-contrast") else selection(payload, "passthrough")
        result = self.run_c(proposal=incoming)
        self.assertNotEqual(result.candidate_id, self.root.candidate_id)
        self.assertEqual(len(self.runtime.builds), 1)
        request, _, record = self.runtime.builds[0]
        self.assertEqual(request.proposal.generation_view(), view)
        self.assertEqual(record["incoming_question_hash"], content_hash(view))
        self.assertEqual(record["incoming_proposal_id"], "incoming-id")
        self.assertTrue(record["question_preserved"])

    def test_combined_question_change_stops_before_realization(self):
        incoming = construction.ConstructionQuestion({"intervention": "Requested actual change", "controls": ["Fixed"]}, "incoming-id")
        def respond(name, payload):
            result = contrast(payload) if name.endswith("-contrast") else selection(payload)
            if name.endswith("-selection"):
                result["question_preserved"] = False
            return result
        self.runtime.llm.respond = respond
        self.assertEqual(self.run_c(proposal=incoming).candidate_id, self.root.candidate_id)
        self.assertEqual(self.runtime.builds, [])
        self.assertEqual(self.state()["disposition"], "incoming_question_not_preserved")

    def test_one_repair_shared_by_schema_and_realization(self):
        def respond(name, payload):
            if name.endswith("-contrast"):
                return {"bad": True}
            if name.endswith("-technical-repair"):
                return contrast(payload["original_request"])
            return selection(payload)
        self.runtime.llm.respond = respond
        self.runtime.build_hook = lambda *args: (_ for _ in ()).throw(ValueError("technical metadata"))
        with self.assertRaises(construction.ConstructionFailure):
            self.run_c()
        self.assertEqual(len(self.runtime.llm.calls), 3)
        self.assertEqual(len(self.runtime.builds), 1)
        self.assertEqual(self.state()["repairs"], 1)

    def test_one_realization_repair_can_fix_technical_metadata(self):
        def build_hook(request, repair, record):
            if repair is None:
                raise ValueError("code metadata fault")
            self.runtime.build_hook = None
            # Construct directly without adding another logical build call.
            return CandidateArtifact(self.root.task_id, self.root.profile_id, ("fixed",), {}, {"a.py": "x=3"}, {},
                provenance={"construction": record}, parent_id=self.root.candidate_id)
        self.runtime.build_hook = build_hook
        result = self.run_c()
        self.assertNotEqual(result.candidate_id, self.root.candidate_id)
        self.assertEqual(len(self.runtime.builds), 2)
        self.assertIsNotNone(self.runtime.builds[1][1])
        self.assertEqual(self.state()["repairs"], 1)

    def test_timeouts_do_not_trigger_new_repair_api(self):
        self.runtime.build_hook = lambda *args: (_ for _ in ()).throw(TimeoutError("timeout"))
        with self.assertRaises(construction.ConstructionFailure):
            self.run_c()
        self.assertEqual(len(self.runtime.builds), 1)
        self.assertEqual(len(self.runtime.llm.calls), 2)
        self.assertEqual(self.state()["repairs"], 0)

    def test_two_external_probes_are_necessary_bounded_and_recorded(self):
        spec = {"name": "support", "question": "Which support exists?", "code": "def observe(frame, context):\n    return {'support': frame['air_temperature'].notna().astype(float)}\n", "max_rows": 8, "max_seconds": 1}
        specs = [spec, {**spec, "name": "other"}]
        self.runtime.llm.respond = lambda name, payload: contrast(payload, specs) if name.endswith("-contrast") else selection(payload)
        def run(command, **kwargs):
            self.assertEqual(command[0], self.runtime.config["python_energy"])
            spec_path = Path(command[command.index("--spec") + 1])
            specification = json.loads(spec_path.read_text())
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir(parents=True)
            receipt = {"status": "complete", "probe_source_sha256": sha256(specification["code"].encode()).hexdigest(),
                "fixture": construction._pin(self.runtime.config["construction_observations"]),
                "context_artifact": construction._pin(self.runtime.config["context_artifact"]),
                "selection": {"selected_rows": 6, "stage_rows": {"inner_fit": 2, "early_stop": 2, "score": 2}},
                "observations": {"support": {"shape": [6], "statistics": {"mean": 1}}}}
            (output / "probe_receipt.json").write_text(json.dumps(receipt))
        with patch.object(construction.subprocess, "run", side_effect=run) as run_mock:
            result = self.run_c()
        self.assertNotEqual(result.candidate_id, self.root.candidate_id)
        self.assertEqual(run_mock.call_count, 2)
        self.assertEqual(len(result.provenance["construction"]["probe_evidence"]), 2)
        self.assertEqual(len(self.runtime.builds[0][0].feature_evidence), 3)
        counts = result.provenance["construction"]["probe_evidence"][0]["summary"]["selection"]["stage_rows"]
        self.assertEqual(counts["development_observations"], 2)
        self.assertNotIn("score", counts)

    def test_probe_overflow_rejected_with_only_one_schema_repair(self):
        bad = {"name": "support", "question": "Q", "code": "def observe(frame, context):\n    return {}\n", "max_rows": 4097, "max_seconds": 1}
        self.runtime.llm.respond = lambda name, payload: contrast(payload if name.endswith("-contrast") else payload["original_request"], [bad])
        with patch.object(construction.subprocess, "run") as run:
            with self.assertRaises(construction.ConstructionFailure):
                self.run_c()
            run.assert_not_called()
        self.assertEqual(len(self.runtime.llm.calls), 2)

    def test_inflight_probe_is_preserved_without_new_observation_execution(self):
        spec = {"name": "support", "question": "Is support available?", "code": "def observe(frame, context):\n    return {'support': frame['air_temperature'].notna().astype(float)}\n", "max_rows": 8, "max_seconds": 1}
        self.runtime.llm.respond = lambda name, payload: contrast(payload, [spec]) if name.endswith("-contrast") else selection(payload, "unresolved")
        original = StageStore.checkpoint
        def checkpoint(store, state, stage, event=None):
            original(store, state, stage, event)
            if stage == "probe_started":
                raise KeyboardInterrupt()
        with patch.object(StageStore, "checkpoint", checkpoint), self.assertRaises(KeyboardInterrupt):
            self.run_c()
        with patch.object(construction.subprocess, "run") as run:
            result = self.run_c()
            run.assert_not_called()
        self.assertEqual(result.candidate_id, self.root.candidate_id)
        self.assertEqual(self.state()["probes"][0]["status"], "incomplete")

    def test_large_coverage_is_compacted_without_weakening_outcome_guard(self):
        manifest = Path(self.runtime.config["construction_observation_manifest"])
        document = json.loads(manifest.read_text())
        document["coverage"]["strata"] = [{"size": i} for i in range(572)]
        manifest.write_text(json.dumps(document))
        self.run_c()
        coverage = self.runtime.llm.calls[0][2]["observation_contract"]["coverage"]
        self.assertNotIn("strata", coverage)
        self.assertEqual(coverage["stage_rows"]["development_observations"], 2)
        with self.assertRaises(ValueError):
            FeatureEvidence("observation", {"score": 0.1})

    def test_completed_resume_makes_no_calls(self):
        first = self.run_c()
        self.runtime.llm.ask = lambda *args, **kwargs: self.fail("Repeated completed API")
        self.runtime.build = lambda *args, **kwargs: self.fail("Repeated completed build")
        self.runtime.qualify = lambda *args, **kwargs: self.fail("Repeated qualification")
        self.assertEqual(self.run_c().candidate_id, first.candidate_id)

    def test_interrupted_api_is_preserved_without_resubmission(self):
        self.runtime.llm.respond = lambda *args: (_ for _ in ()).throw(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.run_c()
        calls = len(self.runtime.llm.calls)
        self.runtime.llm.respond = None
        with self.assertRaises(construction.ConstructionFailure):
            self.run_c()
        self.assertEqual(len(self.runtime.llm.calls), calls)

    def test_resume_selection_boundary_reuses_roles(self):
        original = StageStore.checkpoint
        def checkpoint(store, state, stage, event=None):
            original(store, state, stage, event)
            if stage == "selection_frozen":
                raise KeyboardInterrupt()
        with patch.object(StageStore, "checkpoint", checkpoint), self.assertRaises(KeyboardInterrupt):
            self.run_c()
        calls = len(self.runtime.llm.calls)
        result = self.run_c()
        self.assertNotEqual(result.candidate_id, self.root.candidate_id)
        self.assertEqual(len(self.runtime.llm.calls), calls)

    def test_source_identity_change_refuses_resume(self):
        self.run_c()
        Path(self.runtime.config["construction_observations"]).write_bytes(b"changed")
        with self.assertRaises(construction.ConstructionValidationError):
            self.run_c()

    def test_precise_static_contract_issue_reaches_the_single_repair(self):
        issue = "required_observables[2]: binding.columns must match its declared source_fields exactly."
        def build(request, repair, record):
            if repair is None:
                raise construction.ContractValidationError({"stage": "feature_plan", "errors": [issue]})
            self.assertEqual(repair.issues, (issue,))
            return CandidateArtifact(self.root.task_id, self.root.profile_id, ("fixed binding",), {}, {"x.py": "x=4"}, {},
                provenance={"construction": record}, parent_id=self.root.candidate_id)
        self.runtime.build_hook = build
        made = self.run_c()
        self.assertNotEqual(made.candidate_id, self.root.candidate_id)
        self.assertEqual(len(self.runtime.builds), 2)
        self.assertEqual(self.state()["repairs"], 1)
        receipt = construction.finalized_construction_receipt(self.runtime, "episode")
        self.assertEqual(receipt["safe_contract_issues"], [issue])
        self.assertEqual(receipt["status"], "constructed")

    def test_runtime_values_or_spoofed_safe_attributes_never_reach_repair(self):
        secret = "987654321 private row"
        for spoof in (False, True):
            with self.subTest(spoof=spoof), tempfile.TemporaryDirectory() as directory:
                runtime = Runtime(Path(directory))
                def build(request, repair, record):
                    if repair is None:
                        error = ValueError(secret)
                        if spoof:
                            error.safe_issues, error.stage = (secret,), "feature_plan"
                        raise error
                    self.assertEqual(repair.issues, ("ValueError: technical execution or construction metadata failed",))
                    self.assertNotIn(secret, json.dumps(repair.to_dict()))
                    return CandidateArtifact(self.root.task_id, self.root.profile_id, ("fixed",), {}, {"x.py": "x=5"}, {},
                        provenance={"construction": record}, parent_id=self.root.candidate_id)
                runtime.build_hook = build
                construction.construct_candidate(runtime, self.root, self.evidence, name="episode")
                receipt = construction.finalized_construction_receipt(runtime, "episode")
                self.assertEqual(receipt["safe_contract_issues"], [])
                self.assertNotIn(secret, json.dumps(receipt))

    def test_failed_fresh_and_completed_replay_raise_same_durable_failure(self):
        issue = "required_observables[2]: binding.columns must match its declared source_fields exactly."
        def fail(*args):
            raise construction.ContractValidationError({"stage": "feature_plan", "errors": [issue]})
        self.runtime.build_hook = fail
        with self.assertRaises(construction.ConstructionFailure) as first:
            self.run_c()
        first_receipt = first.exception.to_dict()
        self.assertEqual(first_receipt["status"], "failed")
        self.assertEqual(first_receipt["classification"], "technical_failure")
        self.assertEqual(first_receipt["disposition"], "realization_failed")
        self.assertEqual(first_receipt["safe_contract_issues"], [issue])
        self.assertTrue(self.state()["complete"])
        self.assertEqual(self.state()["disposition"], "realization_failed")
        calls, builds = len(self.runtime.llm.calls), len(self.runtime.builds)
        with self.assertRaises(construction.ConstructionFailure) as second:
            self.run_c()
        self.assertEqual(second.exception.to_dict(), first_receipt)
        self.assertEqual((len(self.runtime.llm.calls), len(self.runtime.builds)), (calls, builds))
        self.assertEqual(builds, 2)
        self.assertEqual(first_receipt["technical_repairs"], 1)
        self.assertNotIn("sources", first_receipt)
        self.assertNotIn("attempts", first_receipt)
        self.assertNotIn("traceback", json.dumps(first_receipt))

    def test_receipt_distinguishes_legitimate_keep_and_semantic_nonrealization(self):
        for action, status, classification in (("retain", "retained", "legitimate_retention"),
                                                ("unresolved", "unresolved", "semantic_nonrealization")):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                runtime = Runtime(Path(directory))
                runtime.llm.respond = lambda name, payload: contrast(payload) if name.endswith("-contrast") else selection(payload, action)
                result = construction.construct_candidate(runtime, self.root, self.evidence, name="episode")
                self.assertEqual(result.candidate_id, self.root.candidate_id)
                receipt = construction.finalized_construction_receipt(runtime, "episode")
                self.assertEqual((receipt["status"], receipt["classification"]), (status, classification))
                self.assertEqual(len(receipt["manifest_sha256"]), 64)
                self.assertEqual(len(receipt["selection_hash"]), 64)

    def test_outer_controller_records_invalid_and_next_question_sees_failure_without_fit(self):
        from aprompt.development_revision import RevisionController, RevisionProposal
        from aprompt.semantic_study_state import EvaluationEvidence, ModuleFlags
        issue = "required_observables[2]: binding.columns must match its declared source_fields exactly."
        def fail(*args):
            raise construction.ContractValidationError({"stage": "feature_plan", "errors": [issue]})
        self.runtime.build_hook = fail
        incoming = RevisionProposal(concern="An admitted relationship is missing.", hypothesis="The complete intervention may help.",
            competing_explanations=("Redundancy remains possible.",), intervention="Realize the requested relationship.",
            controls=("Keep unrelated computation fixed.",), gain_warrants="Conditional complete comparison.",
            no_gain_warrants="The cause remains unresolved.")
        def propose(request):
            if request.opportunity == 1:
                return incoming
            decision = request.history[0]["decision"]
            self.assertEqual(decision["disposition"], "invalid")
            self.assertIsNone(decision["paired_gain"])
            self.assertIn(issue, decision["explanation"])
            return RevisionProposal(action="stop", reason="The preceding challenger did not become executable.")
        def forbidden(*args):
            self.fail("Unrealized construction reached qualification or a learner")
        outcome = EvaluationEvidence(self.root.candidate_id, "fixture-eval", "fixed-protocol", "development", "base_plus", 0.5, 10, 4)
        result = RevisionController(self.runtime.directory / "outer", proposer=propose,
            generator=lambda request: construction.construct_candidate(self.runtime, request.incumbent,
                request.feature_evidence, name="episode", proposal=request.proposal),
            qualifier=forbidden, evaluator=forbidden, repair=None,
            flags=ModuleFlags(construction=True, development_revision=True)).run(self.root, outcome, self.evidence)
        self.assertEqual([decision.disposition for decision in result.decisions], ["invalid", "stop"])
        self.assertEqual(result.selected.candidate_id, self.root.candidate_id)


if __name__ == "__main__":
    unittest.main()
