import json
from pathlib import Path
import tempfile
import unittest

from experiments.feature_workflow.laststand_costs import summarize


class CostTests(unittest.TestCase):
    @staticmethod
    def save(root, relative, value):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_replayed_responses_are_paid_once_and_uncertain_failures_remain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "api_budget.json").write_text(json.dumps({"requests": [
                {"response_id": "r1", "status": "completed", "accounted_usd": .2,
                 "usage": {"input_tokens": 100, "output_tokens": 20}},
                {"status": "failed_charge_uncertain", "accounted_usd": 1.5}
            ]}), encoding="utf-8")
            response = {"response_id": "r1", "usage": {"input_tokens": 100, "output_tokens": 20}, "elapsed_seconds": 12}
            for suffix in ("", "_resume_01"):
                p = root / "formation" / "ordinary" / ("draw_01" + suffix) / "transport"
                p.mkdir(parents=True)
                (p / "00001_response.json").write_text(json.dumps(response | ({"replayed_from": "original"} if suffix else {})), encoding="utf-8")
            result = summarize(root)
            self.assertEqual(result["formation"][0]["unique_provider_responses"], 1)
            self.assertEqual(result["formation"][0]["sum_request_elapsed_seconds"], 12)
            self.assertEqual(result["formation"][0]["conservative_accounted_usd"], .2)
            self.assertEqual(result["uncertain_charge_upper_usd"], 1.5)

    def test_phase3_and_shortlist_are_separate_and_policy_pays_for_four_designs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = []
            for variant in ("ordinary", "contrast", "semantic_cases", "outcome_cases"):
                for folder in ("formation", "correction"):
                    response_id = f"{folder}-{variant}"
                    usage = {"input_tokens": 10, "output_tokens": 5}
                    ledger.append({"response_id": response_id, "status": "completed", "accounted_usd": .1,
                                   "usage": usage, "web_search_calls": int(folder == "formation")})
                    self.save(root, f"{folder}/{variant}/draw_01/transport/00001_response.json",
                              {"response_id": response_id, "usage": usage, "elapsed_seconds": 2})
            usage = {"input_tokens": 100, "output_tokens": 20}
            ledger.append({"response_id": "judge1", "status": "completed", "accounted_usd": .3,
                           "usage": usage, "web_search_calls": 0})
            self.save(root, "shortlists/draw_01/judge/transport/00001_response.json",
                      {"response_id": "judge1", "usage": usage, "elapsed_seconds": 7})
            self.save(root, "api_budget.json", {"requests": ledger})
            result = summarize(root)
            self.assertEqual(len(result["corrections"]), 4)
            self.assertEqual(len(result["shortlist_reviews"]), 1)
            self.assertEqual(result["shortlist_reviews"][0]["actual_web_search_calls"], 0)
            self.assertEqual(result["shortlist_reviews"][0]["sum_request_elapsed_seconds"], 7)
            self.assertTrue(all(abs(row["conservative_accounted_usd"] - .2) < 1e-9
                                for row in result["single_recipe_acquisition"]))
            bank = result["four_candidate_policy_acquisition"][0]
            self.assertAlmostEqual(bank["uniform_policy_acquisition_conservative_usd"], .8)
            self.assertAlmostEqual(bank["ranked_policy_acquisition_conservative_usd"], 1.1)
            self.assertAlmostEqual(result["completed_other_or_peer_accounted_usd"], 0)
            self.assertEqual(result["completed_web_search_counts"]["actual_web_search_calls"], 4)

    def test_peer_uncertain_upper_bounds_and_residual_are_not_candidate_charges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"request_id": f"unknown{i}", "status": "failed_charge_uncertain_tight_supplied_text_bound",
                     "accounted_usd": .7, "accounting_amendment": "peer_infrastructure_cost_bound_001",
                     "input_token_upper_bound": 100, "output_token_upper_bound": 200} for i in range(8)]
            rows.append({"response_id": "peer_response", "status": "completed", "accounted_usd": .5,
                         "usage": {"input_tokens": 50, "output_tokens": 10}, "web_search_calls": 0})
            self.save(root, "api_budget.json", {"requests": rows})
            result = summarize(root)
            self.assertEqual(result["uncertain_peer_network"]["request_records"], 8)
            self.assertAlmostEqual(result["uncertain_peer_network"]["conservative_charge_upper_usd"], 5.6)
            self.assertFalse(result["uncertain_peer_network"]["actual_usage_known"])
            self.assertEqual(result["formation"], [])
            self.assertEqual(result["completed_attributed_accounted_usd"], 0)
            self.assertEqual(result["completed_other_or_peer_accounted_usd"], .5)

    def test_cross_identity_response_reuse_and_conflicting_replay_usage_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = {"response_id": "same", "usage": {"input_tokens": 10, "output_tokens": 5}}
            self.save(root, "api_budget.json", {"requests": [response | {"status": "completed", "accounted_usd": .1}]})
            self.save(root, "formation/ordinary/draw_01/transport/00001_response.json", response)
            second = self.save(root, "formation/contrast/draw_01/transport/00001_response.json", response)
            with self.assertRaisesRegex(ValueError, "different scientific identities"):
                summarize(root)
            second.unlink()
            self.save(root, "formation/ordinary/draw_01_resume/transport/00001_response.json",
                      response | {"replayed_from": "original", "usage": {"input_tokens": 11, "output_tokens": 5}})
            with self.assertRaisesRegex(ValueError, "Replay usage differs"):
                summarize(root)

    def test_live_partial_receipt_and_unknown_web_counts_remain_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.save(root, "api_budget.json", {"requests": [{"response_id": "r", "status": "completed",
                      "accounted_usd": .1, "usage": {"input_tokens": 1, "output_tokens": 1}}]})
            self.save(root, "correction/ordinary/draw_01/transport/00001_response.json",
                      {"response_id": "r", "usage": {"input_tokens": 1, "output_tokens": 1}})
            path = root / "shortlists/draw_01/judge/transport/00001_response.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"response_id":', encoding="utf-8")
            result = summarize(root)
            self.assertEqual(len(result["partial_receipt_files_not_yet_counted"]), 1)
            group = result["corrections"][0]
            self.assertIsNone(group["actual_web_search_calls"])
            self.assertEqual(group["responses_missing_web_call_counts"], 1)
            self.assertEqual(group["responses_missing_elapsed_time"], 1)


if __name__ == "__main__":
    unittest.main()
