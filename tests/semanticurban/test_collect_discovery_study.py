"""Synthetic saved-evidence tests; no real outcome, API, data or learner access."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import collect_discovery_study as c


def score(evaluation="eval-a", new=True):
    return dict(evaluation_id=evaluation, candidate_id="candidate", value=0.25,
        delta_miou_points=0.5, new_physical_fit_in_this_pass=new,
        costs=dict(preparation_seconds=4, fit_seconds=2, scoring_seconds=1,
                   model_artifact_seconds=0.1, elapsed_seconds=7.1), learner_result=dict(path="saved", sha256="pin"))


def row(trial, *, status="qualified", delta=0.5):
    failed = status == "realization_failed"
    value = score(evaluation="eval-" + trial) if not failed else None
    if value: value["delta_miou_points"] = delta
    return dict(trial_id=trial, policy="ordinary" if trial.startswith("o") else "coverage",
        formation_status=status, usefulness="technical_or_contract_failure" if failed else "single_seed_gain",
        qualified=not failed, changed_from_recipient=not failed, score=value, transformation_id="transform-" + trial,
        relation_name="Finite observed relation", total_predictors=38)


class CollectorTests(unittest.TestCase):
    def test_no_score_reader_before_complete_formation_barrier(self):
        with patch.object(c, "read_cohort", side_effect=ValueError("seal missing")), patch.object(c, "reference") as reference:
            with self.assertRaisesRegex(ValueError, "seal missing"):
                c.collect("unused", "unused")
            reference.assert_not_called()

    def test_failed_attempts_remain_in_opportunity_denominator(self):
        rows = [row("o1"), row("o2", status="realization_failed"), row("o3", delta=-0.2),
                row("c1"), row("c2"), row("c3")]
        result = c.summarize_policies(rows)["ordinary"]
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["unchanged"], 0)
        self.assertEqual(result["positive_changes"], 1)
        self.assertEqual(result["positive_changes_denominator_all_attempts"], 3)
        self.assertAlmostEqual(result["mean_delta_points_among_scored"], 0.15)

    def test_policy_requires_three_fresh_attempts(self):
        with self.assertRaises(ValueError): c.summarize_policies([row("o1"), row("c1")])

    def test_unique_fit_accounting_deduplicates_shared_saved_outcome(self):
        value = score()
        result = c.unique_fit_accounting([dict(score=value), dict(score=deepcopy(value)), dict(score=score("old", new=False))])
        self.assertEqual(result["unique_scored_evaluations"], 2)
        self.assertEqual(result["unique_new_physical_fits"], 1)
        self.assertEqual(result["new_fit_costs"]["fit_seconds"], 2)

    def test_completion_requires_scored_or_terminal_construction(self):
        rows = [row(t) for t in c.TRIALS]
        partial = c.completion(rows, dict(formation_status="constructed", changed_from_recipient=True, score=None))
        self.assertTrue(partial["primary_complete"])
        self.assertFalse(partial["construction_evaluation_complete"])
        self.assertEqual(partial["status"], "partial")
        failed = c.completion(rows, dict(formation_status="technical_failure", score=None))
        self.assertEqual(failed["status"], "complete")
        unchanged = c.completion(rows, dict(formation_status="retained", changed_from_recipient=False, score=None))
        self.assertEqual(unchanged["status"], "complete")

    def test_one_evaluation_identity_cannot_disagree(self):
        first, second = score(), score()
        second["value"] = 0.26
        with self.assertRaises(ValueError): c.unique_fit_accounting([dict(score=first), dict(score=second)])

    def test_budget_separates_known_usage_and_uncertain_reservation(self):
        data = dict(limit_usd=80, requests=[dict(status="completed", accounted_usd=0.4, usage=dict(input_tokens=100, output_tokens=50)),
            dict(status="failed_charge_uncertain_full_reservation_retained", accounted_usd=10.9)])
        with patch.object(c, "load", return_value=data), patch.object(c.b, "pin", return_value=dict(path="ledger", sha256="pin")):
            result = c.api_accounting("unused")
        self.assertEqual(result["known_completed_requests"], 1)
        self.assertEqual(result["known_accounted_usd"], 0.4)
        self.assertEqual(result["uncertain_or_pending_reserved_usd"], 10.9)
        self.assertAlmostEqual(result["conservative_committed_usd"], 11.3)
        self.assertEqual(result["input_tokens"], 100)

    def test_negative_or_nonfinite_accounting_rejected(self):
        with patch.object(c, "load", return_value=dict(requests=[dict(accounted_usd=-1)])):
            with self.assertRaises(ValueError): c.api_accounting("unused")

    def test_transport_timing_never_reads_or_emits_response_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            transport = folder / "api/request/transport"
            transport.mkdir(parents=True)
            (transport / "00001_response.json").write_text('{"text":"PRIVATE_PAYLOAD","elapsed_seconds":2.5,"usage":{"input_tokens":3,"output_tokens":4},"response_id":"id"}', encoding="utf-8")
            result = c.transport_cost(folder)
            self.assertEqual(result["completed_transport_seconds"], 2.5)
            self.assertNotIn("PRIVATE_PAYLOAD", str(result))

    def test_empty_transport_folder_reports_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = c.transport_cost(temporary)
            self.assertEqual(result["completed_transport_calls"], 0)
            self.assertEqual(result["failed_transport_calls"], 0)

    def test_markdown_is_utf8_and_keeps_limits_explicit(self):
        rows = [row(t) for t in c.TRIALS]
        result = dict(primary_rows=rows, status="complete", policy_summary=c.summarize_policies(rows),
            matched_construction=dict(formation_status="constructed", score=None), physical_fits=dict(unique_new_physical_fits=6),
            api_accounting=dict(known_accounted_usd=1, uncertain_or_pending_reserved_usd=10))
        text = c.markdown(result)
        self.assertEqual(text.encode("utf-8").decode("utf-8"), text)
        self.assertIn("not a general isolated component-effect", text)
        self.assertIn("learner-seed repetition", text)
        self.assertIn("not observed billing", text)


if __name__ == "__main__": unittest.main()
