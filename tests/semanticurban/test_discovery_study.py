"""Offline boundaries for fresh nomination and sealed learner evaluation."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import discovery_study as d
from tests.auto_prompting.aprompt.contracts import ContractValidationError


def review():
    return dict(action="propose", reasoning=["A plausible permissible contrast"], uncertainty=["Utility unknown"], relation=dict(
        name="observation relationship", question="What is missing?", information_role="Contextual distinction",
        recipient_dependence="May complement existing measured geometry", requirements=[dict(source_fields=["points"],
        availability="provided_scene", support="Complete observed scene", fallback="Finite documented value")],
        realization_request="Express one meaningful scene-only relationship", controls=["Preserve parent"],
        computation_cost="Reusable tree, one CPU"))


def plan():
    return dict(operation="add", summary="One additional measurement", drop_features=[], declared_changed_features=["extra"],
        new_feature_blocks=[dict(expert_id="new", aspect="observed context", feature_group_name="extra", feature_names=["extra"],
            dimensions=[dict(name="extra", semantic_meaning="Observed contrast", unit="m", expected_scale="finite")])],
        topics=["observed context"], feature_plan=dict(required_observables=[dict(name="points", meaning="Observed geometry", unit="m",
            source_fields=["points"], availability="provided_scene", state_kind="scene_observation", owner="extractor", fallback_if_missing="Finite value")]))


class DiscoveryTests(unittest.TestCase):
    def test_nomination_policies_share_schema_and_omit_outcomes(self):
        self.assertEqual(d.validate_nomination(review()), review())
        self.assertIn("complete", d.POLICY_INSTRUCTIONS["coverage"].lower())
        self.assertNotEqual(d.POLICY_INSTRUCTIONS["ordinary"], d.POLICY_INSTRUCTIONS["coverage"])
        text = d.COMMON_INSTRUCTION.format(maximum_new_features=4)
        self.assertIn("4 new scalar", text)
        self.assertNotIn("learner_params", text)

    def test_no_change_cannot_hide_latent_generation(self):
        record = review(); record["action"] = "retain"
        with self.assertRaises(ValueError): d.validate_nomination(record)
        record["relation"] = None
        self.assertEqual(d.validate_nomination(record)["action"], "retain")

    def test_realization_request_propagates_output_ceiling(self):
        parent = SimpleNamespace(candidate_id="parent")
        request = d.nomination_request(parent, review(), (), maximum_new_features=4)
        view = request.proposal.generation_view()
        self.assertEqual(view["maximum_new_features"], 4)
        self.assertTrue(any("at most 4 new scalar" in text for text in view["controls"]))

    def test_labels_predictions_and_scores_blocked(self):
        for key in ("labels", "predictions", "rmsle", "reward"):
            record = review(); record["relation"]["requirements"][0]["source_fields"] = [key]
            with self.assertRaises(ValueError): d.validate_nomination(record)

    def test_unknown_observation_and_malformed_schema_blocked(self):
        record = review(); record["relation"]["requirements"][0]["availability"] = "unavailable"
        with self.assertRaises(ValueError): d.validate_nomination(record)
        record = review(); record["unexpected"] = "field"
        with self.assertRaises(ValueError): d.validate_nomination(record)

    def test_additive_plan_preserves_parent_and_width(self):
        parent = SimpleNamespace(feature_mapping={})
        with patch.object(d, "mapping_columns", return_value=["old"]):
            self.assertEqual(d.validate_additive_plan(plan(), parent, 4), plan())
            for changed in (dict(operation="replace"), dict(drop_features=["old"]), dict(declared_changed_features=["old"]),
                            dict(declared_changed_features=["old", "extra"])):
                record = {**plan(), **changed}
                with self.assertRaises(ContractValidationError): d.validate_additive_plan(record, parent, 4)
            record = plan()
            record["new_feature_blocks"][0]["feature_names"] = ["old"]
            record["new_feature_blocks"][0]["dimensions"][0]["name"] = "old"
            record["declared_changed_features"] = ["old"]
            with self.assertRaises(ContractValidationError): d.validate_additive_plan(record, parent, 4)

    def test_expired_deadline_fails_before_work(self):
        past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        with self.assertRaises(ValueError): d.deadline(dict(due_utc=past))

    def test_evaluation_requires_completed_outcome_free_cohort(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "seal.json"
            path.write_text('{"schema":"semanticurban.fresh-discovery.v1.cohort-seal","all_formations_frozen":false}', encoding="utf-8")
            with self.assertRaises(ValueError): d.verify_cohort_seal({}, path)

    def test_afternoon_runtime_uses_new_supervisor_without_legacy_patch(self):
        future = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
        runtime = object.__new__(d.AfternoonRuntime)
        runtime.config = dict(due_utc=future, python_supervisor="python")
        with tempfile.TemporaryDirectory() as temporary, patch.object(d.urban, "save_exact") as save, patch.object(d.urban, "run_small", return_value=SimpleNamespace(returncode=0)) as run:
            runtime._supervised(["python", "-c", "pass"], Path(temporary) / "worker", heavy=False,
                                limits=dict(wall_seconds=1), job_id="fixture")
            self.assertIn("experiments.feature_workflow.supervise_afternoon_20261204", run.call_args.args[0])
            self.assertEqual(save.call_args.args[1]["due_utc"], future)


if __name__ == "__main__": unittest.main()
