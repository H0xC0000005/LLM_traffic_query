"""Offline prospective-barrier checks with synthetic metadata only."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import seal_discovery_study as s


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class SealerTests(unittest.TestCase):
    def test_checks_absence_without_opening_outcomes(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary + "/formation", shared_dir=temporary + "/shared")
            with patch.object(s, "load", side_effect=AssertionError("No outcome reads")):
                checks = s.assert_no_started_evaluation(config, "a" * 64)
            self.assertEqual(len(checks), 4)
            self.assertTrue(all(not row["existed_before_seal"] for row in checks))

    def test_started_new_candidate_worker_blocks_sealing(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary + "/formation", shared_dir=temporary + "/shared")
            path = Path(config["shared_dir"]) / "eval" / ("a" * 16) / "supervisor.started.json"
            save(path, {"no_score_yet": True})
            with self.assertRaisesRegex(ValueError, "evaluation started"):
                s.assert_no_started_evaluation(config, "a" * 64)

    def test_existing_new_candidate_result_blocks_sealing(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary + "/formation", shared_dir=temporary + "/shared")
            path = Path(config["shared_dir"]) / "eval" / ("a" * 16) / "result/learner_result.json"
            save(path, {"do_not_open": True})
            with self.assertRaises(ValueError): s.assert_no_started_evaluation(config, "a" * 64)

    def test_archived_recipient_result_is_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary + "/formation", shared_dir=temporary + "/shared")
            path = Path(config["shared_dir"]) / "eval" / s.RECIPIENT_ID[:16] / "result/learner_result.json"
            save(path, {"archived_reference": True})
            self.assertEqual(len(s.assert_no_started_evaluation(config, s.RECIPIENT_ID)), 1)

    def test_external_formation_score_blocks_sealing_even_for_retention(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(output_dir=temporary + "/formation", shared_dir=temporary + "/shared")
            save(Path(config["output_dir"]) / "external_evaluation.json", {})
            with self.assertRaises(ValueError): s.assert_no_started_evaluation(config, s.RECIPIENT_ID)

    def test_construction_failure_remains_failure_not_reused_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "mc/matched_construction/matched-construction"
            view = dict(question="same public question")
            contract = dict(parent_id=s.RECIPIENT_ID, incoming_question_hash=s.content_hash(view), new_learner_fits=0)
            result = dict(schema="semanticurban.matched-discovery-construction.v1.failure", new_learner_fits=0,
                contract_hash=s.content_hash(contract), construction_receipt=dict(classification="technical_failure"))
            save(folder / "contract.json", contract)
            save(folder / "technical_failure.json", result)
            save(folder / "ordinary_audit.json", dict(review={}))
            pin = s.b.pin(folder / "ordinary_audit.json")
            request = SimpleNamespace(proposal=SimpleNamespace(generation_view=lambda: view))
            with patch.object(s.d, "nomination_request", return_value=request):
                row, checks = s.verify_auxiliary(folder / "technical_failure.json", {}, dict(audit=pin), None, ())
            self.assertEqual(row["status"], "technical_failure")
            self.assertIsNone(row["selected_id"])
            self.assertEqual(checks, [])

    def test_construction_changed_question_rejected_before_any_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            contract = dict(parent_id=s.RECIPIENT_ID, incoming_question_hash="different", new_learner_fits=0)
            result = dict(schema="semanticurban.matched-discovery-construction.v1.failure", new_learner_fits=0,
                contract_hash=s.content_hash(contract), construction_receipt={})
            save(folder / "contract.json", contract); save(folder / "failure.json", result)
            save(folder / "ordinary_audit.json", dict(review={}))
            request = SimpleNamespace(proposal=SimpleNamespace(generation_view=lambda: dict(question="original")))
            with patch.object(s.d, "nomination_request", return_value=request):
                with self.assertRaisesRegex(ValueError, "exact first ordinary incoming question"):
                    s.verify_auxiliary(folder / "failure.json", {}, dict(audit=s.b.pin(folder / "ordinary_audit.json")), None, ())


if __name__ == "__main__": unittest.main()
