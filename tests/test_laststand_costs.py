import json
from pathlib import Path
import tempfile
import unittest

from experiments.feature_workflow.laststand_costs import summarize


class CostTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
