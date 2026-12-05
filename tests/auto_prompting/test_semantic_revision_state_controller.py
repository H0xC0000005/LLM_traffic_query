"""Offline module-3 contract tests. No API client, data scan or learner fit."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aprompt.development_revision import (
    GenerationRequest, IncompleteEvaluationError, OutcomeAssessment, ProbeRequest,
    RevisionController, RevisionPolicy, RevisionProposal,
)
from aprompt.semantic_study_state import (
    CandidateArtifact, EvaluationEvidence, FeatureEvidence, ModuleFlags,
    QualificationEvidence, StageStore,
)


def candidate(name="root", parent=None, **overrides):
    values = dict(task_id="ashrae", profile_id="development_contract_v1", topics=(name,),
                  plans={name: {"relationship": "temperature response"}},
                  code={"extractor.py": f"def extract(x):\n    return x * {len(name)}\n# {name}\n"},
                  feature_mapping={"feature_0": name},
                  runtime_bindings={"cache": {"sha256": "fixture-cache"}},
                  observation_provenance={"split": "earlier_permitted_covariates"},
                  provenance={"artifact_dir": "feature-side-only", "prompt_hash": "fixture"},
                  parent_id=parent.candidate_id if parent else None)
    values.update(overrides)
    return CandidateArtifact(**values)


def outcome(item, score=0.5, **overrides):
    values = dict(candidate_id=item.candidate_id, evaluation_id="eval-" + item.candidate_id,
                  protocol_id="development-frozen-v1", split="sep27-nov11", arm="baseline_plus",
                  rmsle=score, n_fit=120, n_dev=40, costs={"learner_fits": 2, "elapsed_seconds": 0.1})
    values.update(overrides)
    return EvaluationEvidence(**values)


def proposal(**overrides):
    values = dict(concern="An omitted temporal relationship may complement current geometry.",
                  hypothesis="A temperature-time relationship supplies a distinct complete representation.",
                  competing_explanations=("The relation is redundant with baseline.", "It supplies surplus information."),
                  intervention="Add a time-conditioned temperature relationship; retain existing roles.",
                  controls=("Keep recipient, split, raw view and learner fixed.",),
                  gain_warrants="Conditional support for the complete added representation.",
                  no_gain_warrants="Retain the incumbent; the cause remains unresolved.")
    values.update(overrides)
    return RevisionProposal(**values)


def valid(item, prospective):
    return QualificationEvidence(item.candidate_id, True, True,
                                 checks=("row alignment", "fit/transform separation"),
                                 actual_difference=prospective.intervention)


class SemanticStateTests(unittest.TestCase):
    def test_candidate_is_deep_immutable_and_hash_verified(self):
        original = {"role": {"values": [1, 2]}}
        item = candidate(plans=original)
        original["role"]["values"].append(3)
        self.assertEqual(item.plans["role"]["values"], (1, 2))
        with self.assertRaises(TypeError):
            item.plans["role"]["values"] = (9,)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            item.save(path)
            self.assertEqual(CandidateArtifact.load(path).candidate_id, item.candidate_id)
            altered = item.to_dict()
            altered["code"]["extractor.py"] += "# semantic edit"
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                CandidateArtifact.from_dict(altered)
            candidate("different").save(Path(directory) / "other.json")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                candidate("different").save(path)

    def test_transformation_identity_covers_mapping_and_runtime(self):
        item = candidate()
        changed_metadata = CandidateArtifact.from_dict({**item.to_dict(), "candidate_id": None,
                                                        "provenance": {"manual_edit": "none"}})
        self.assertNotEqual(item.candidate_id, changed_metadata.candidate_id)
        self.assertEqual(item.transformation_id, changed_metadata.transformation_id)
        self.assertNotEqual(item.transformation_id,
                            candidate(runtime_bindings={"cache": {"sha256": "changed"}}).transformation_id)
        self.assertNotEqual(item.transformation_id,
                            candidate(feature_mapping={"feature_0": "different-meaning"}).transformation_id)

    def test_separate_evidence_views_reject_row_outcomes(self):
        for private in ("labels", "predictions", "residuals", "feature_importance", "rmsle", "meter_reading"):
            with self.subTest(private=private), self.assertRaises(ValueError):
                FeatureEvidence("feature_statistics", {"nested": {private: [1]}})
        with self.assertRaises(TypeError):
            EvaluationEvidence(**{**outcome(candidate()).to_dict(), "residuals": []})
        safe = FeatureEvidence("feature_statistics", {"features": {"value": {"missing_fraction": 0.2}}})
        self.assertNotIn("provenance", safe.feature_view())
        self.assertEqual(set(outcome(candidate()).controller_view()), {
            "candidate_id", "evaluation_id", "protocol_id", "split", "arm", "rmsle",
            "n_fit", "n_dev", "status", "costs"})

    def test_checkpoint_manifest_and_chain_are_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            store = StageStore(directory, {"protocol": "one"})
            store.checkpoint({"status": "candidate_complete"}, "candidate_frozen")
            store.checkpoint({"status": "evaluation_complete"}, "evaluation_completed")
            self.assertEqual(store.load_state()["status"], "evaluation_complete")
            self.assertEqual(len(store.checkpoints()), 2)
            with self.assertRaises(ValueError):
                StageStore(directory, {"protocol": "changed"})
            path = Path(directory) / "checkpoints" / "000001.json"
            record = json.loads(path.read_text())
            record["state"]["status"] = "edited"
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "chain mismatch"):
                store.load_state()


class RevisionControllerTests(unittest.TestCase):
    def controller(self, directory, **overrides):
        values = dict(proposer=lambda request: proposal(),
                      generator=lambda request: candidate("challenger", request.incumbent),
                      qualifier=valid, evaluator=lambda item: outcome(item, 0.4),
                      policy=RevisionPolicy(max_opportunities=1))
        values.update(overrides)
        return RevisionController(directory, **values)

    def test_disabled_module_makes_no_calls_or_output(self):
        def forbidden(*args):
            self.fail("A disabled module called a component")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "unused"
            result = self.controller(output, proposer=forbidden, generator=forbidden,
                                     qualifier=forbidden, evaluator=forbidden,
                                     flags=ModuleFlags()).run(candidate())
            self.assertEqual(result.stopped_reason, "development_revision_disabled")
            self.assertFalse(output.exists())

    def test_gain_tie_deterioration_and_fixed_tolerance(self):
        for score, expected in ((0.49, "adopt"), (0.5, "retain"), (0.50001, "retain"),
                                (0.5 - 0.0000009, "retain"), (0.5 - 0.0000011, "adopt")):
            with self.subTest(score=score), tempfile.TemporaryDirectory() as directory:
                root = candidate()
                control = self.controller(directory, evaluator=lambda item: outcome(item, score))
                result = control.run(root, outcome(root))
                self.assertEqual(result.decisions[0].disposition, expected)
                self.assertEqual(result.selected.candidate_id == root.candidate_id, expected == "retain")
                self.assertIn("does not identify a unique cause", result.decisions[0].explanation)
        with self.assertRaises(ValueError):
            RevisionPolicy(tie_tolerance=0.01)
        with tempfile.TemporaryDirectory() as directory:
            root = candidate()
            result = self.controller(directory, evaluator=lambda item: outcome(item, 0.6 - 0.000001)).run(
                root, outcome(root, 0.6))
            self.assertEqual(result.decisions[0].disposition, "retain")

    def test_prospective_hypothesis_precedes_score_and_generation_is_score_free(self):
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            root = candidate()
            def generate(request):
                payload = request.to_dict()
                self.assertNotIn("development_feedback", payload)
                self.assertNotIn("history", payload)
                self.assertNotIn("rmsle", json.dumps(payload))
                self.assertNotIn("provenance", payload["incumbent"])
                seen.append("generate")
                return candidate("other-topic", root)
            def evaluate(item):
                stages = [r["stage"] for r in control.store.checkpoints()]
                self.assertIn("prospective_hypothesis_frozen", stages)
                self.assertIn("candidate_frozen", stages)
                seen.append("score")
                return outcome(item, 0.4)
            control = self.controller(directory, generator=generate, evaluator=evaluate)
            result = control.run(root, outcome(root))
            self.assertEqual(seen, ["generate", "score"])
            self.assertEqual(result.selected.topics, ("other-topic",))

    def test_second_question_receives_prior_complete_decision_and_updated_incumbent(self):
        requests = []
        def propose(request):
            requests.append(request)
            if request.opportunity == 2:
                self.assertEqual(request.incumbent.topics, ("first-change",))
                self.assertEqual(request.history[0]["decision"]["disposition"], "adopt")
                self.assertEqual(request.history[0]["development_feedback"]["rmsle"], 0.4)
                return RevisionProposal(action="stop", reason="No sufficiently consequential next question.")
            return proposal(scope="collection")
        with tempfile.TemporaryDirectory() as directory:
            root = candidate()
            result = self.controller(directory, proposer=propose,
                generator=lambda request: candidate("first-change", request.incumbent),
                policy=RevisionPolicy()).run(root, outcome(root))
            self.assertEqual(len(requests), 2)
            self.assertEqual([d.disposition for d in result.decisions], ["adopt", "stop"])
            self.assertEqual(result.stopped_reason, "proposer_stop")

    def test_refresh_after_adoption_tracks_same_named_new_measurement_and_recorded_packet(self):
        root = candidate()
        # The output names remain identical, while source and measurement change.
        changed = candidate("new-measurement", root, feature_mapping=root.feature_mapping)
        provided = []
        generated = []
        seen = []
        initial = FeatureEvidence("feature_statistics", {"features": {"feature_0": {"mean": -99}}})
        def provider(item):
            provided.append(item.candidate_id)
            value = FeatureEvidence("feature_statistics", {"features": {"feature_0": {
                "mean": 1 if item.candidate_id == root.candidate_id else 7}}},
                provenance={"candidate_id": item.candidate_id, "source_sha256": item.transformation_id})
            return (value, value)  # repeated identical evidence is recorded once
        def propose(request):
            seen.append(request)
            self.assertEqual(len(request.feature_evidence), 1)
            packet = request.feature_evidence[0]
            self.assertEqual(packet.provenance["candidate_id"], request.incumbent.candidate_id)
            self.assertEqual(request.to_dict()["feature_evidence_candidate_id"], request.incumbent.candidate_id)
            if request.opportunity == 2:
                self.assertEqual(packet.summary["features"]["feature_0"]["mean"], 7)
                self.assertEqual(request.incumbent.feature_mapping, root.feature_mapping)
                self.assertEqual(request.history[0]["feature_evidence_candidate_id"], root.candidate_id)
                return RevisionProposal(action="stop", reason="Current observation support leaves no worthwhile next question.")
            self.assertEqual(packet.summary["features"]["feature_0"]["mean"], 1)
            return proposal()
        def generate(request):
            generated.extend(request.feature_evidence)
            return changed
        with tempfile.TemporaryDirectory() as directory:
            control = self.controller(directory, proposer=propose, generator=generate,
                                      feature_evidence_provider=provider, policy=RevisionPolicy())
            result = control.run(root, outcome(root), (initial,))
            self.assertEqual(provided, [root.candidate_id, changed.candidate_id])
            self.assertEqual([d.disposition for d in result.decisions], ["adopt", "stop"])
            self.assertEqual(generated[0].evidence_id, seen[0].feature_evidence[0].evidence_id)
            state = control.store.load_state()
            for ep, request in zip(state["opportunities"], seen):
                self.assertEqual(ep["feature_evidence_candidate_id"], request.incumbent.candidate_id)
                self.assertEqual(ep["feature_evidence_ids"], [request.feature_evidence[0].evidence_id])
                saved = control.store.read_record("feature_evidence", ep["feature_evidence_ids"][0])
                self.assertEqual(FeatureEvidence.from_dict(saved), request.feature_evidence[0])

    def test_invalid_feature_provider_consumes_opportunity_before_any_proposer_call(self):
        root = candidate()
        def forbidden(*args):
            self.fail("An invalid evidence provider reached the proposer or learner")
        invalid_providers = (
            lambda item: (outcome(item),),
            lambda item: [FeatureEvidence("observation", {"support": 1})],
            lambda item: (FeatureEvidence("observation", {"support": 1}, {"candidate_id": "stale"}),),
            lambda item: (FeatureEvidence("observation", {"rmsle": 0.3}),),
        )
        for provider in invalid_providers:
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as directory:
                control = self.controller(directory, proposer=forbidden, evaluator=forbidden,
                                          feature_evidence_provider=provider, policy=RevisionPolicy())
                result = control.run(root, outcome(root))
                self.assertEqual([d.disposition for d in result.decisions], ["invalid", "invalid"])
                self.assertTrue(all(ep["attempts"][0]["stage"] == "feature_evidence"
                                    for ep in control.store.load_state()["opportunities"]))

    def test_resume_frozen_provider_packet_avoids_refresh_before_pending_proposal(self):
        root = candidate()
        original_checkpoint = StageStore.checkpoint
        calls = []
        def provider(item):
            calls.append(item.candidate_id)
            return (FeatureEvidence("observation", {"support": 0.7}, {"candidate_id": item.candidate_id}),)
        def checkpoint(store, state, stage, event=None):
            original_checkpoint(store, state, stage, event)
            if stage == "proposal_feature_evidence_frozen":
                raise KeyboardInterrupt("after completed evidence boundary")
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(StageStore, "checkpoint", checkpoint), self.assertRaises(KeyboardInterrupt):
                self.controller(directory, feature_evidence_provider=provider).run(root, outcome(root))
            def forbidden_provider(item):
                self.fail("Resumption repeated a completed evidence refresh")
            result = self.controller(directory, feature_evidence_provider=forbidden_provider).run(root, outcome(root))
            self.assertEqual(len(calls), 1)
            self.assertEqual(result.decisions[0].disposition, "adopt")

    def test_invalid_proposals_consume_two_opportunities_without_scoring(self):
        calls = []
        def broken(request):
            calls.append(request.opportunity)
            raise ValueError("Malformed proposal")
        def no_fit(item):
            self.fail("Invalid proposals must not reach the learner")
        with tempfile.TemporaryDirectory() as directory:
            root = candidate()
            result = self.controller(directory, proposer=broken, evaluator=no_fit,
                                     policy=RevisionPolicy()).run(root, outcome(root))
            self.assertEqual(calls, [1, 2])
            self.assertEqual([d.disposition for d in result.decisions], ["invalid", "invalid"])

    def test_two_bounded_probes_and_overflow_is_invalid(self):
        probes = (ProbeRequest("Check support", ("floor_count",), 32, 1),
                  ProbeRequest("Check variability", ("air_temperature",), 64, 1))
        calls = []
        def observe(request, incumbent):
            calls.append(request.max_rows)
            return FeatureEvidence("observation", {"support_fraction": 0.7}, {"probe": request.question})
        def generate(request):
            self.assertEqual(len(request.feature_evidence), 2)
            return request.incumbent
        with tempfile.TemporaryDirectory() as directory:
            root = candidate()
            result = self.controller(directory, proposer=lambda request: proposal(probes=probes),
                                     probe=observe, generator=generate).run(root, outcome(root))
            self.assertEqual(calls, [32, 64])
            self.assertEqual(result.decisions[0].disposition, "reuse")
        with tempfile.TemporaryDirectory() as directory:
            root = candidate()
            result = self.controller(directory, proposer=lambda request: proposal(probes=probes + probes[:1]),
                                     probe=observe).run(root, outcome(root))
            self.assertEqual(result.decisions[0].disposition, "invalid")
            self.assertEqual(calls, [32, 64])
        with self.assertRaises(ValueError):
            ProbeRequest("Inspect errors", ("meter_reading",))

    def test_one_technical_repair_and_unsupported_semantics_never_scored(self):
        root = candidate()
        repairs = []
        qualifications = []
        def qualify(item, prospective):
            qualifications.append(item.topics)
            return QualificationEvidence(item.candidate_id, False, False,
                issues=("execution failure",), technical_failure=True)
        def repair(request):
            repairs.append(request.to_dict())
            return candidate("repaired", root)
        def no_fit(item):
            self.fail("Invalid candidate reached evaluator")
        with tempfile.TemporaryDirectory() as directory:
            result = self.controller(directory, qualifier=qualify, repair=repair,
                                     evaluator=no_fit).run(root, outcome(root))
            self.assertEqual(len(repairs), 1)
            self.assertEqual(len(qualifications), 2)
            self.assertEqual(result.decisions[0].disposition, "invalid")
            self.assertNotIn("rmsle", json.dumps(repairs))
        with tempfile.TemporaryDirectory() as directory:
            result = self.controller(directory, qualifier=lambda item, p: QualificationEvidence(
                item.candidate_id, True, False, issues=("Claimed meaning lacks observation support",)),
                repair=repair, evaluator=no_fit).run(root, outcome(root))
            self.assertEqual(result.decisions[0].disposition, "invalid")
            self.assertEqual(len(repairs), 1)

    def test_exact_no_change_reuses_but_metadata_only_identity_needs_validation(self):
        root = candidate()
        def no_fit(item):
            self.fail("No-change reuse called the evaluator")
        with tempfile.TemporaryDirectory() as directory:
            result = self.controller(directory, generator=lambda request: root,
                                     evaluator=no_fit).run(root, outcome(root))
            self.assertEqual(result.decisions[0].disposition, "reuse")
        changed = candidate(provenance={"new_generation": True})
        self.assertEqual(root.transformation_id, changed.transformation_id)
        with tempfile.TemporaryDirectory() as directory:
            result = self.controller(directory, generator=lambda request: changed,
                                     evaluator=no_fit, reuse_validator=lambda a, b, e: True).run(root, outcome(root))
            self.assertEqual(result.decisions[0].disposition, "reuse")

    def test_mismatched_evaluation_cannot_be_adopted(self):
        for update in ({"protocol_id": "other"}, {"split": "final_fold"}, {"n_dev": 42},
                       {"candidate_id": "some-other-candidate"}):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as directory:
                root = candidate()
                result = self.controller(directory, evaluator=lambda item: outcome(item, 0.1, **update)).run(root, outcome(root))
                self.assertEqual(result.decisions[0].disposition, "invalid")
                self.assertEqual(result.selected.candidate_id, root.candidate_id)

    def test_resume_completed_decision_does_not_repeat_calls(self):
        root = candidate()
        with tempfile.TemporaryDirectory() as directory:
            first = self.controller(directory).run(root, outcome(root))
            def forbidden(*args):
                self.fail("Completed study repeated a side effect")
            second = self.controller(directory, proposer=forbidden, generator=forbidden,
                                     evaluator=forbidden).run(root, outcome(root))
            self.assertEqual(first.to_dict(), second.to_dict())

    def test_interrupted_evaluation_requires_saved_result_recovery(self):
        root = candidate()
        scored = []
        def interrupt(item):
            scored.append(item)
            raise KeyboardInterrupt("simulated interruption")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(KeyboardInterrupt):
                self.controller(directory, evaluator=interrupt).run(root, outcome(root))
            with self.assertRaises(IncompleteEvaluationError):
                self.controller(directory).run(root, outcome(root))
            def no_fit(item):
                self.fail("Resumption restarted a learner fit")
            result = self.controller(directory, evaluator=no_fit,
                evaluation_recovery=lambda item: outcome(item, 0.4)).run(root, outcome(root))
            self.assertEqual(result.decisions[0].disposition, "adopt")
            self.assertEqual(len(scored), 1)

    def test_interrupted_proposal_is_abandoned_without_replacement(self):
        root = candidate()
        def interrupt(request):
            raise KeyboardInterrupt()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(KeyboardInterrupt):
                self.controller(directory, proposer=interrupt).run(root, outcome(root))
            def forbidden(request):
                self.fail("Interrupted proposal was replaced")
            result = self.controller(directory, proposer=forbidden).run(root, outcome(root))
            self.assertEqual([d.disposition for d in result.decisions], ["abandon"])

    def test_resume_each_completed_candidate_evaluation_and_decision_boundary(self):
        for boundary in ("candidate_frozen", "evaluation_completed", "decision_completed"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as directory:
                root = candidate()
                original_checkpoint = StageStore.checkpoint
                def checkpoint(store, state, stage, event=None):
                    original_checkpoint(store, state, stage, event)
                    if stage == boundary:
                        raise KeyboardInterrupt("after durable boundary")
                with patch.object(StageStore, "checkpoint", checkpoint), self.assertRaises(KeyboardInterrupt):
                    self.controller(directory).run(root, outcome(root))
                def forbidden(*args):
                    self.fail("A completed component was repeated on resume")
                resumed = self.controller(directory, proposer=forbidden, generator=forbidden,
                    evaluator=(lambda item: outcome(item, 0.4)) if boundary == "candidate_frozen" else forbidden).run(root, outcome(root))
                self.assertEqual(resumed.decisions[0].disposition, "adopt")
                self.assertNotEqual(resumed.selected.candidate_id, root.candidate_id)

    def test_stop_after_adoption_is_atomic_and_assessor_cannot_claim_unique_cause(self):
        root = candidate()
        with self.assertRaises(ValueError):
            OutcomeAssessment("The score proves a unique mechanism", unique_cause_established=True)
        with tempfile.TemporaryDirectory() as directory:
            result = self.controller(directory, assessor=lambda request: OutcomeAssessment(
                "Complete comparison supports selection; mechanism is unresolved.",
                unresolved=("Confounding collection changes",), next_action="stop")).run(root, outcome(root))
            state = json.loads(sorted((Path(directory) / "checkpoints").glob("*.json"))[-1].read_text())["state"]
            self.assertTrue(state["done"])
            self.assertEqual(state["incumbent_id"], result.selected.candidate_id)
            self.assertEqual(state["stopped_reason"], "assessor_stop")


if __name__ == "__main__":
    unittest.main()
