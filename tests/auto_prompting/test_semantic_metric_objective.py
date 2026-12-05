"""Named-objective mechanics and historical energy byte compatibility, offline."""
from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
from types import ModuleType
import sys
import unittest
from unittest.mock import patch

from aprompt.development_revision import RevisionController, RevisionPolicy
from aprompt.semantic_study_state import (
    EvaluationEvidence, FeatureEvidence, MetricEvidence, StageStore, canonical_json,
    evaluation_evidence_from_dict,
)
from test_semantic_revision_state_controller import candidate, outcome, proposal, valid


def miou(item, value=0.5, **overrides):
    record = dict(candidate_id=item.candidate_id, evaluation_id="miou-" + item.candidate_id,
                  protocol_id="fixed-scenes-sample-learner", split="development", arm="base_plus",
                  metric_name="pooled_miou", direction="maximize", value=value, n_fit=420000, n_dev=247827,
                  metric_scope="pooled 23-class development", units="fraction", value_bounds=(0, 1))
    record.update(overrides)
    return MetricEvidence(**record)


def snapshot(directory):
    return {str(path.relative_to(directory)): (sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in Path(directory).rglob("*") if path.is_file()}


class MetricObjectiveTests(unittest.TestCase):
    def controller(self, directory, *, evaluator=None, **overrides):
        args = dict(proposer=lambda request: proposal(), generator=lambda request: candidate("challenger", request.incumbent),
                    qualifier=valid, evaluator=evaluator or (lambda item: miou(item, 0.6)),
                    policy=RevisionPolicy(max_opportunities=1, metric_name="pooled_miou", direction="maximize"))
        args.update(overrides)
        return RevisionController(directory, **args)

    def test_legacy_constructor_json_views_and_policy_are_unchanged(self):
        root = candidate()
        legacy = outcome(root)
        expected = {"candidate_id": root.candidate_id, "evaluation_id": "eval-" + root.candidate_id,
                    "protocol_id": "development-frozen-v1", "split": "sep27-nov11", "arm": "baseline_plus",
                    "rmsle": 0.5, "n_fit": 120, "n_dev": 40, "status": "complete",
                    "costs": {"learner_fits": 2, "elapsed_seconds": 0.1}}
        self.assertEqual(legacy.to_dict(), expected)
        self.assertEqual(legacy.controller_view(), expected)
        self.assertEqual(canonical_json(legacy), canonical_json(expected))
        self.assertEqual(RevisionPolicy().to_dict(), {"max_opportunities": 2, "max_probes_per_opportunity": 2,
                                                     "max_technical_repairs": 1, "tie_tolerance": 0.000001})
        self.assertEqual((legacy.metric_name, legacy.direction, legacy.value), ("rmsle", "minimize", 0.5))
        self.assertIsInstance(evaluation_evidence_from_dict(expected), EvaluationEvidence)

    def test_named_metric_roundtrip_has_actual_objective_and_no_rmsle(self):
        named = miou(candidate(), 0.61)
        payload = named.controller_view()
        self.assertNotIn("rmsle", payload)
        self.assertFalse(hasattr(named, "rmsle"))
        self.assertEqual((payload["metric_name"], payload["direction"], payload["value"]), ("pooled_miou", "maximize", 0.61))
        self.assertEqual(payload["metric_scope"], "pooled 23-class development")
        self.assertEqual(payload["units"], "fraction")
        self.assertEqual(payload["value_bounds"], [0, 1])
        self.assertEqual(evaluation_evidence_from_dict(json.loads(json.dumps(payload))), named)
        for value in (-0.01, 1.01, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                miou(candidate(), value)

    def test_cross_family_matches_is_false_symmetrically(self):
        legacy, named = outcome(candidate()), miou(candidate())
        self.assertFalse(legacy.matches(named))
        self.assertFalse(named.matches(legacy))
        self.assertFalse(legacy.matches(object()))
        self.assertFalse(named.matches(object()))
        for fields in ({"metric_name": "accuracy"}, {"direction": "minimize"}, {"units": "percent"},
                       {"metric_scope": "per-scene mean"}, {"value_bounds": (0, 100)}):
            with self.subTest(fields=fields):
                self.assertFalse(named.matches(miou(candidate(), **fields)))

    def test_maximize_gain_tie_deterioration_and_exact_numerical_boundary(self):
        for old, new, expected in ((0.5, 0.6, "adopt"), (0.5, 0.5, "retain"), (0.5, 0.4, "retain"),
                                   (0.6, 0.6 + 1e-6, "retain"), (0.6, 0.6 + 0.9e-6, "retain"),
                                   (0.6, 0.6 + 1.1e-6, "adopt")):
            with self.subTest(old=old, new=new), tempfile.TemporaryDirectory() as directory:
                root = candidate()
                def propose(request):
                    self.assertEqual(request.to_dict()["development_feedback"]["metric_name"], "pooled_miou")
                    self.assertNotIn("rmsle", json.dumps(request.to_dict()))
                    return proposal()
                result = self.controller(directory, evaluator=lambda item: miou(item, new), proposer=propose).run(root, miou(root, old))
                decision = result.decisions[0]
                self.assertEqual(decision.disposition, expected)
                self.assertAlmostEqual(decision.paired_gain, new - old)
                self.assertNotIn("RMSLE", decision.explanation)
                self.assertIn("pooled_miou", decision.explanation)

    def test_opt_in_minimization_uses_original_metric_units(self):
        root = candidate()
        with tempfile.TemporaryDirectory() as directory:
            evidence = lambda item, value: miou(item, value, metric_name="absolute_error", direction="minimize",
                                               units="native", value_bounds=None, metric_scope="fixed development observations")
            control = self.controller(directory, evaluator=lambda item: evidence(item, 4.0),
                policy=RevisionPolicy(max_opportunities=1, metric_name="absolute_error", direction="minimize"))
            result = control.run(root, evidence(root, 5.0))
            self.assertEqual(result.decisions[0].disposition, "adopt")
            self.assertEqual(result.decisions[0].paired_gain, 1.0)
            self.assertIn("Lower absolute_error", result.decisions[0].explanation)

    def test_policy_rejects_wrong_initial_family_objective_or_partial_opt_in(self):
        root = candidate()
        cases = ((RevisionPolicy(), miou(root)),
                 (RevisionPolicy(metric_name="pooled_miou", direction="maximize"), outcome(root)),
                 (RevisionPolicy(metric_name="accuracy", direction="maximize"), miou(root)),
                 (RevisionPolicy(metric_name="pooled_miou", direction="minimize"), miou(root)))
        for policy, evidence in cases:
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.controller(directory, policy=policy).run(root, evidence)
        for args in ({"metric_name": "pooled_miou"}, {"direction": "maximize"},
                     {"metric_name": "pooled_miou", "direction": "sideways"},
                     {"metric_name": "pooled_miou", "direction": "maximize", "tie_tolerance": 0.01}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                RevisionPolicy(**args)

    def test_wrong_challenger_identity_scope_units_or_metric_never_adopts(self):
        root = candidate()
        for fields in ({"metric_name": "accuracy"}, {"direction": "minimize"}, {"units": "percent"},
                       {"metric_scope": "mean scene IoU"}, {"n_dev": 9}, {"value_bounds": (0, 100)}):
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as directory:
                result = self.controller(directory, evaluator=lambda item: miou(item, 0.9, **fields)).run(root, miou(root))
                self.assertEqual(result.decisions[0].disposition, "invalid")
                self.assertEqual(result.selected.candidate_id, root.candidate_id)
        with tempfile.TemporaryDirectory() as directory:
            result = self.controller(directory, evaluator=lambda item: outcome(item, 0.01)).run(root, miou(root))
            self.assertEqual(result.decisions[0].disposition, "invalid")

    def test_named_evidence_survives_saved_evaluation_boundary_without_repeated_fit(self):
        root = candidate()
        original = StageStore.checkpoint
        def checkpoint(store, state, stage, event=None):
            original(store, state, stage, event)
            if stage == "evaluation_completed":
                raise KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(StageStore, "checkpoint", checkpoint), self.assertRaises(KeyboardInterrupt):
                self.controller(directory).run(root, miou(root))
            def forbidden(*args):
                self.fail("Completed component was repeated")
            result = self.controller(directory, proposer=forbidden, generator=forbidden, evaluator=forbidden).run(root, miou(root))
            self.assertIsInstance(result.outcome, MetricEvidence)
            self.assertEqual(result.outcome.value, 0.6)
            self.assertEqual(result.decisions[0].disposition, "adopt")


class HistoricalEnergyReplayTests(unittest.TestCase):
    def run_complete(self, directory, **overrides):
        root = candidate()
        kwargs = dict(proposer=lambda request: proposal(), generator=lambda request: candidate("challenger", root),
                      qualifier=valid, evaluator=lambda item: outcome(item, 0.4), policy=RevisionPolicy(max_opportunities=1),
                      protocol_manifest={"fixed_input": "fixture"})
        kwargs.update(overrides)
        return root, RevisionController(directory, **kwargs).run(root, outcome(root))

    def rewrite_manifest_hash_for_archived_implementation(self, directory):
        path = Path(directory) / "manifest.json"
        value = json.loads(path.read_text())
        value["implementation_hashes"] = {"development_revision.py": "archived-controller-sha", "semantic_study_state.py": "archived-state-sha"}
        path.write_text(canonical_json(value) + "\n", encoding="utf-8")

    def test_completed_archived_result_replays_read_only_with_identical_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root, first = self.run_complete(directory)
            self.rewrite_manifest_hash_for_archived_implementation(directory)
            before = snapshot(directory)
            def forbidden(*args):
                self.fail("Historical replay invoked a callback or wrote a record")
            with patch.object(StageStore, "checkpoint", forbidden), patch.object(StageStore, "write_record", forbidden):
                second = RevisionController(directory, proposer=forbidden, generator=forbidden, qualifier=forbidden,
                    evaluator=forbidden, policy=RevisionPolicy(max_opportunities=1),
                    protocol_manifest={"fixed_input": "fixture"}).run(root, outcome(root))
            self.assertEqual(first.to_dict(), second.to_dict())
            self.assertEqual(snapshot(directory), before)

    def test_archived_replay_refuses_changed_protocol_policy_initial_or_evidence(self):
        for change in ("protocol", "policy", "candidate", "evidence", "features"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root, _ = self.run_complete(directory)
                self.rewrite_manifest_hash_for_archived_implementation(directory)
                kwargs = dict(policy=RevisionPolicy(max_opportunities=1), protocol_manifest={"fixed_input": "fixture"})
                initial, evidence, features = root, outcome(root), ()
                if change == "protocol":
                    kwargs["protocol_manifest"] = {"fixed_input": "changed"}
                elif change == "policy":
                    kwargs["policy"] = RevisionPolicy(max_opportunities=2)
                elif change == "candidate":
                    initial = candidate("different")
                elif change == "evidence":
                    evidence = outcome(root, 0.1)
                else:
                    features = (FeatureEvidence("observation", {"support": 1}),)
                def forbidden(*args):
                    self.fail("Mismatched replay called a component")
                with self.assertRaises(ValueError):
                    RevisionController(directory, proposer=forbidden, generator=forbidden, qualifier=forbidden,
                        evaluator=forbidden, **kwargs).run(initial, evidence, features)

    def test_unfinished_archived_code_cannot_continue(self):
        root = candidate()
        with tempfile.TemporaryDirectory() as directory:
            original = StageStore.checkpoint
            def checkpoint(store, state, stage, event=None):
                original(store, state, stage, event)
                if stage == "candidate_frozen":
                    raise KeyboardInterrupt()
            with patch.object(StageStore, "checkpoint", checkpoint), self.assertRaises(KeyboardInterrupt):
                self.run_complete(directory)
            self.rewrite_manifest_hash_for_archived_implementation(directory)
            before = snapshot(directory)
            def forbidden(*args):
                self.fail("Unfinished archived implementation invoked a component")
            with self.assertRaises(ValueError):
                RevisionController(directory, proposer=forbidden, generator=forbidden, qualifier=forbidden,
                    evaluator=forbidden, policy=RevisionPolicy(max_opportunities=1),
                    protocol_manifest={"fixed_input": "fixture"}).run(root, outcome(root))
            self.assertEqual(snapshot(directory), before)

    def test_completed_replay_requires_frozen_initial_outcome_even_without_supplied_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.run_complete(directory)
            self.rewrite_manifest_hash_for_archived_implementation(directory)
            (Path(directory) / "evaluations" / (outcome(root).evaluation_id + ".json")).unlink()
            def forbidden(*args):
                self.fail("Incomplete historical evidence invoked a component")
            with self.assertRaises(FileNotFoundError):
                RevisionController(directory, proposer=forbidden, generator=forbidden, qualifier=forbidden,
                    evaluator=forbidden, policy=RevisionPolicy(max_opportunities=1),
                    protocol_manifest={"fixed_input": "fixture"}).run(root)

    def test_actual_archived_energy_records_prompts_and_completed_replay(self):
        repo = Path(__file__).resolve().parents[2]
        archive = repo / "temp_content/milestones/semantic_modules_20261203/runtime_archive/module3_initial/tests/auto_prompting/aprompt"
        if not (archive / "development_revision.py").is_file():
            self.skipTest("Local frozen historical source archive is unavailable")
        package_name = "_frozen_energy_compatibility"
        package = ModuleType(package_name)
        package.__path__ = [str(archive)]
        with patch.dict(sys.modules, {package_name: package}):
            spec = importlib.util.spec_from_file_location(package_name + ".development_revision", archive / "development_revision.py")
            old = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = old
            spec.loader.exec_module(old)
            prior_state = sys.modules[package_name + ".semantic_study_state"]
            root = candidate()
            historical_root = prior_state.CandidateArtifact.from_dict(root.to_dict())
            historical_evidence = prior_state.EvaluationEvidence.from_dict(outcome(root).to_dict())
            old_prompts, new_prompts = [], []
            def old_proposer(request):
                old_prompts.append(request.to_dict())
                return old.RevisionProposal.from_dict(proposal().to_dict())
            def new_proposer(request):
                new_prompts.append(request.to_dict())
                return proposal()
            with tempfile.TemporaryDirectory() as directory:
                historical_dir, current_dir = Path(directory) / "old", Path(directory) / "new"
                old_result = old.RevisionController(historical_dir, proposer=old_proposer,
                    generator=lambda request: prior_state.CandidateArtifact.from_dict(candidate("challenger", root).to_dict()),
                    qualifier=lambda item, proposed: prior_state.QualificationEvidence.from_dict(valid(item, proposed).to_dict()),
                    evaluator=lambda item: prior_state.EvaluationEvidence.from_dict(outcome(item, 0.4).to_dict()),
                    policy=old.RevisionPolicy(max_opportunities=1), protocol_manifest={"fixed_input": "fixture"}).run(
                        historical_root, historical_evidence)
                _, new_result = self.run_complete(current_dir, proposer=new_proposer)
                self.assertEqual(old_prompts, new_prompts)
                self.assertEqual(old.RevisionPolicy().to_dict(), RevisionPolicy().to_dict())
                self.assertEqual(old_result.outcome.to_dict(), new_result.outcome.to_dict())
                self.assertEqual([entry.to_dict() for entry in old_result.decisions],
                                 [entry.to_dict() for entry in new_result.decisions])
                before = snapshot(historical_dir)
                def forbidden(*args):
                    self.fail("Archived completed replay repeated an API, component or learner")
                replay = RevisionController(historical_dir, proposer=forbidden, generator=forbidden, qualifier=forbidden,
                    evaluator=forbidden, policy=RevisionPolicy(max_opportunities=1),
                    protocol_manifest={"fixed_input": "fixture"}).run(root, outcome(root))
                self.assertEqual(replay.to_dict(), old_result.to_dict())
                self.assertEqual(snapshot(historical_dir), before)


if __name__ == "__main__":
    unittest.main()
