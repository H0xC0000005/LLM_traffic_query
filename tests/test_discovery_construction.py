"""Matched-question construction checks; no API, production arrays or learner."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import discovery_construction as matched
from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban import discovery_study as discovery
from tests.test_urban_construction_hooks import FakeRuntime, contrast, selection
from tests.semanticurban.test_discovery_study import review as valid_nomination
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, plain


QUESTION = {
    "concern": "The collection lacks an observed context relation.",
    "hypothesis": "An admitted context relationship may complement the recipient.",
    "intervention": "Represent that context relationship; choose its concrete support within controls.",
    "controls": ["Preserve every existing output and the admitted scene inputs."],
    "scope": "relationship",
}


def policy_contrast(payload):
    value = contrast(payload, [])
    ids = [x["evidence_id"] for x in payload["feature_evidence"]]
    value["decision_contract"] = {
        "focus_hash": "", "decision": "Which admitted spatial support should be represented?",
        "fixed_controls": QUESTION["controls"], "permitted_changes": ["Choose one support of the same relationship."],
        "uncertainty_class": "mixed", "decision_scope": "executable_choice", "evidence_purpose": "decide",
        "input_status": [dict(requirement="Scene XYZ", alternative_ids=["local", "context"],
            availability="available", computation="uncomputed", basis="Admitted scene contract")],
        "sufficient_to_act": True, "sufficiency_basis": "A provisional definition is feasible; usefulness remains external.",
        "existing_evidence_refs": ids,
        "action_map": [dict(id="provisional", condition="Feasible admitted local support", basis_kind="provisional_test",
            action="select", selected_ids=["local"], expected_difference="executable", rationale="Test this provisional meaning"),
            dict(id="fallback", condition="Inputs cannot support scope", basis_kind="unresolved", action="unresolved",
                selected_ids=[], expected_difference="unchanged", rationale="No defensible realization")],
        "fallback_entry": "fallback", "remaining_learner_question": "Does the new collection help the learner?",
    }
    return value


def policy_selection(payload):
    value = selection(payload)
    value["decision_basis"] = dict(focus_hash="", kind="provisional_test", map_entry="provisional",
        evidence_refs=[], rationale="A feasible provisional choice, without a usefulness claim", unforeseen_limitation="",
        expected_difference="executable", retention_basis="none", remaining_learner_question="External utility remains unknown")
    return value


class MatchedConstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="matched-c-", dir=Path(__file__).resolve().parents[1] / "temp_content")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parent = CandidateArtifact("urban", "fixture", ("root",), {}, {"delta.py":"value=1\n"}, {})
        self.runtime = FakeRuntime(self.root / "run")
        self.runtime.ask = self.ask
        self.runtime.llm.ask = self.ask
        self.calls = []

    def ask(self, name, instruction, payload):
        self.calls.append((name, instruction, deepcopy(payload)))
        return policy_contrast(payload) if name.endswith("contrast") else policy_selection(payload)

    def test_same_question_survives_construction_and_realization_without_learner(self):
        evidence = (FeatureEvidence("computation_checks", {"finite":True}, {"candidate_id":self.parent.candidate_id}),)
        selected, result = matched.construct_same_question(self.runtime, self.parent, QUESTION, evidence)
        self.assertNotEqual(selected.candidate_id, self.parent.candidate_id)
        self.assertTrue(result["changed"])
        self.assertEqual(result["new_learner_fits"], 0)
        self.assertFalse(result["utility_established"])
        self.assertEqual(self.calls[0][2]["incoming_question"], QUESTION)
        self.assertIn("MATCHED DISCOVERY CHOICE AUTHORITY", self.calls[0][1])
        built_request = self.runtime.build_calls[0][0]
        self.assertEqual(built_request.proposal.generation_view(), QUESTION)
        self.assertEqual(plain(selected.provenance["construction"])["incoming_question_hash"], result["construction_receipt"]["incoming_question_hash"])
        self.assertEqual(len(self.calls), 2)

    def test_complete_replay_repeats_no_api_build_or_qualification(self):
        first = matched.construct_same_question(self.runtime, self.parent, QUESTION, ())
        with patch.object(self.runtime.llm, "ask", side_effect=AssertionError("Repeated API")), \
                patch.object(self.runtime, "build", side_effect=AssertionError("Repeated build")), \
                patch.object(self.runtime, "qualify", side_effect=AssertionError("Repeated qualification")):
            second = matched.construct_same_question(self.runtime, self.parent, QUESTION, ())
        self.assertEqual(first[0].candidate_id, second[0].candidate_id)
        self.assertEqual(first[1], second[1])

    def test_outcome_fields_in_question_are_rejected_before_any_role(self):
        with self.assertRaises(ValueError):
            matched.construct_same_question(self.runtime, self.parent, {**QUESTION, "scores":[0.7]}, ())
        self.assertEqual(self.calls, [])

    def test_wrong_parent_evidence_rejected_before_any_role(self):
        evidence = (FeatureEvidence("observation", {"finite":True}, {"candidate_id":"0"*64}),)
        with self.assertRaises(ValueError):
            matched.construct_same_question(self.runtime, self.parent, QUESTION, evidence)
        self.assertEqual(self.calls, [])

    def test_probe_limits_are_structurally_enforced(self):
        policy = matched.MatchedQuestionPolicy()
        self.assertEqual(policy.maximum_probes, 2)
        with self.assertRaises(ValueError):
            policy.validate_probe(dict(name="big",question="Support?",code="x=1",max_rows=193,max_seconds=1),
                self.runtime.construction_adapter.validate_probe)

    def test_restricted_runtime_has_no_outcome_routes(self):
        runtime = matched._ConstructionOnlyRuntime(self.runtime)
        for name in ("evaluate", "recover"):
            with self.assertRaises(RuntimeError):
                getattr(runtime, name)(self.parent)

    def cli_fixture(self):
        ordinary = self.root / "ordinary"
        ordinary.mkdir()
        base = dict(policy="ordinary", output_dir=str(ordinary), shared_dir=str(self.root / "shared"),
                    trial_id="o1", maximum_new_features=4, due_utc="2026-12-04T10:20:00Z",
                    api_cutoff_utc="2026-12-04T09:40:00Z", construction=False, development_revision=False)
        base_path = self.root / "ordinary.json"
        base_path.write_text(__import__("json").dumps(base), encoding="utf-8")
        audit_path = ordinary / "formation_audit.json"
        audit_path.write_text(__import__("json").dumps(dict(review=valid_nomination())), encoding="utf-8")
        (ordinary / "formation_result.json").write_text(__import__("json").dumps(dict(root_id=self.parent.candidate_id,
            audit=bridge.pin(audit_path))), encoding="utf-8")
        config = dict(schema=matched.SCHEMA + ".config", ordinary_config=bridge.pin(base_path),
            ordinary_audit=bridge.pin(audit_path), output_dir=str(self.root / "separate-C"), trial_id="matched-C")
        return config, base, audit_path

    def test_cli_inherits_same_clock_and_question_with_separate_construction_namespace(self):
        config, base, _ = self.cli_fixture()
        with patch.object(discovery, "verify_config", return_value=(self.parent, ())):
            resolved, parent, evidence, request = matched.cli_inputs(config)
        self.assertTrue(resolved["construction"])
        self.assertFalse(resolved["development_revision"])
        self.assertEqual(resolved["due_utc"], base["due_utc"])
        self.assertEqual(resolved["api_cutoff_utc"], base["api_cutoff_utc"])
        self.assertNotEqual(resolved["output_dir"], base["output_dir"])
        expected = discovery.nomination_request(self.parent, valid_nomination(), ())
        self.assertEqual(request.proposal.generation_view(), expected.proposal.generation_view())

    def test_cli_rejects_nomination_from_another_audit_path(self):
        config, _, audit_path = self.cli_fixture()
        other = self.root / "other_audit.json"
        other.write_bytes(audit_path.read_bytes())
        config["ordinary_audit"] = bridge.pin(other)
        with patch.object(discovery, "verify_config", return_value=(self.parent, ())), self.assertRaises(ValueError):
            matched.cli_inputs(config)

    def test_cli_rejects_reusing_ordinary_output_directory(self):
        config, base, _ = self.cli_fixture()
        config["output_dir"] = base["output_dir"]
        with patch.object(discovery, "verify_config", return_value=(self.parent, ())), self.assertRaises(ValueError):
            matched.cli_inputs(config)


if __name__ == "__main__":
    unittest.main()
