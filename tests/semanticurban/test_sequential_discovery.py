"""Secondary-discovery contracts; no API, production array or learner fit."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import sequential_discovery as s


def pairs(gains=(.01, .01, .01, .01)):
    return [dict(seed=seed, gain=gain) for seed, gain in zip((155, 156, 157, 158), gains)]


class SequentialDiscoveryTests(unittest.TestCase):
    def test_fixed_four_seed_gate_has_no_best_program_fallback(self):
        self.assertEqual(s.positive_gate(pairs()), "eligible")
        for values in ((.01, .01, .01, 0), (.1, .1, .1, -.001)):
            self.assertEqual(s.positive_gate(pairs(values)), "defer")
        for rows in (pairs()[:3], list(reversed(pairs())), pairs((.01, .01, .01, float("nan")))):
            with self.assertRaises(ValueError): s.positive_gate(rows)

    def test_rejected_gate_creates_no_runtime_configs_or_alternative(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            request = dict(study_dir=str(folder))
            gate = dict(status="defer", rule="fixed o1, no alternative", pairs=pairs((1, 1, 1, 0)))
            with patch.object(s, "request_inputs", return_value=({}, {}, None)), patch.object(s, "eligibility", return_value=gate), \
                    patch.object(s.d, "runtime_for", side_effect=AssertionError("Runtime created after rejected gate")):
                result = s.prepare(request, folder / "request.json")
            self.assertEqual(result["status"], "defer")
            self.assertFalse(result["alternative_selected"])
            self.assertFalse((folder / "configs").exists())

    def test_pending_does_not_freeze_eligible_gate_or_touch_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with patch.object(s, "request_inputs", return_value=({}, {}, None)), \
                    patch.object(s, "eligibility", return_value=dict(status="pending", reason="still fitting")), \
                    patch.object(s.d, "runtime_for", side_effect=AssertionError("API runtime on pending eligibility")):
                result = s.prepare(dict(study_dir=str(folder)), folder / "request.json")
            self.assertEqual(result["new_API_calls"], 0)
            self.assertTrue((folder / "ELIGIBILITY_PENDING.json").exists())
            self.assertFalse((folder / "ELIGIBILITY.json").exists())

    def test_individual_config_requires_exact_parent_and_all_three_opportunities(self):
        config = dict(sequential_eligibility={}, sequential_request={}, recipient_width=41, maximum_new_features=4,
            trial_id="n1", cohort_trial_ids=list(s.TRIALS), expected_auxiliary_trial_ids=[], policy="ordinary")
        gate = dict(status="eligible", parent_id=s.PARENT_ID, pairs=pairs())
        root = SimpleNamespace(candidate_id=s.PARENT_ID)
        with patch.object(s.b, "checked", return_value="fixture.json"), patch.object(s, "load", return_value=gate), \
                patch.object(s.d, "verify_config", return_value=(root, ())):
            self.assertEqual(s.check_config(config)[0], root)
            for change in (dict(cohort_trial_ids=["n1"]), dict(trial_id="n4"), dict(policy="coverage"),
                           dict(recipient_width=37), dict(maximum_new_features=5), dict(expected_auxiliary_trial_ids=["C"])):
                with self.assertRaises(ValueError): s.check_config({**config, **change})
            with patch.object(s.d, "verify_config", return_value=(SimpleNamespace(candidate_id="alternate winner"), ())):
                with self.assertRaises(ValueError): s.check_config(config)

    def test_private_eligibility_metadata_never_enters_ordinary_payload(self):
        private = dict(sequential_eligibility=dict(pairs=[dict(gain=0.017481881989412)]), recipient_width=41)
        root = SimpleNamespace(construction_view=lambda: dict(code="complete original plus new code", feature_mapping={}), feature_mapping={})
        adapter = SimpleNamespace(sources=lambda config: {}, observation_contract=lambda sources: dict(fields=["points", "colors", "intensity"]))
        with patch.object(s.d, "UrbanConstructionAdapter", return_value=adapter), patch.object(s.d, "mapping_columns", return_value=["old"]):
            payload = s.d.review_payload(private, root, ())
        text = json.dumps(payload)
        self.assertNotIn("eligibility", text)
        self.assertNotIn("0.017481881989412", text)
        self.assertIn("complete original plus new code", text)
        self.assertNotIn("color works", s.d.POLICY_INSTRUCTIONS["ordinary"])

    def test_collect_checks_all_three_seals_before_loading_any_metric(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "configs").mkdir()
            (folder / "ELIGIBILITY.json").write_text('{"status":"eligible"}', encoding="utf-8")
            for trial in s.TRIALS:
                (folder / "configs" / (trial + ".json")).write_text(json.dumps(dict(cohort_seal=str(folder / "seal.json"))), encoding="utf-8")
            with patch.object(s, "check_config"), patch.object(s.d, "verify_cohort_seal", side_effect=ValueError("incomplete cohort")), \
                    patch.object(s.b, "ingest_result", side_effect=AssertionError("Metric read before seal")), self.assertRaises(ValueError):
                s.collect(dict(study_dir=str(folder)), folder / "out")

    def test_primary_source_files_are_not_overwritten(self):
        self.assertNotEqual(Path(s.__file__), Path(s.d.__file__))
        self.assertEqual(s.TRIALS, ("n1", "n2", "n3"))
        self.assertEqual(s.d.POLICY_INSTRUCTIONS["ordinary"].count("coverage"), 0)


if __name__ == "__main__": unittest.main()
