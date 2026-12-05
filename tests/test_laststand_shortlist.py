import json
from pathlib import Path
import tempfile
import unittest

from experiments.feature_workflow.laststand_shortlist import feature_statistics, parse_ranking, check_candidate, pin


class ShortlistTests(unittest.TestCase):
    def test_statistics_of_an_earlier_program_cannot_qualify_corrected_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {}
            def put(name, value, raw=False):
                path = root / name
                path.write_text(value if raw else json.dumps(value), encoding="utf-8")
                return pin(path)
            files["source"] = put("extractor.py", "def extractor(): pass\n", True)
            files["mapping"] = put("mapping.yaml", "[]\n", True)
            files["statistics"] = put("statistics.json", {
                "scope": "fixed permitted validation observation queries", "rows": 247827,
                "base_columns": 11, "generated_columns": 1, "columns": []})
            files["qualification"] = put("qualification.json", {"status": "passed", "source": files["source"],
                "mapping": files["mapping"], "labels_opened": False, "learner_fits": 0})
            files["correction"] = put("correction.json", {"status": "one_correction_complete",
                "extractor": files["source"], "mapping": files["mapping"], "total_supplementary_columns": 1})
            plan = {"arms": [{"source_record": files["source"], "mapping_record": files["mapping"]}]}
            plan_pin = put("plan.json", plan)
            receipt = {"status": "completed", "rows": 247827, "base_dimensions": 11,
                "supplementary_dimensions": 1, "labels_opened": False, "learner_fits": 0,
                "utility_obtained": False, "statistics": files["statistics"], "formed_plan": plan_pin}
            files["statistics_receipt"] = put("receipt.json", receipt)
            self.assertEqual(check_candidate({}, files)["generated_columns"], 1)
            plan["arms"][0]["source_record"] = {"path": "earlier.py", "sha256": "other"}
            receipt["formed_plan"] = put("earlier_plan.json", plan)
            files["statistics_receipt"] = put("wrong_receipt.json", receipt)
            with self.assertRaises(ValueError):
                check_candidate({}, files)

    def test_ranking_cannot_omit_or_duplicate_or_silently_change_pair(self):
        valid = "ranking: [C, A, B, D]\nshortlist: [C, A]\nreasons: {A: a, B: b, C: c, D: d}\nuncertainty: No learner utility observed"
        self.assertEqual(parse_ranking(valid)["shortlist"], ["C", "A"])
        for broken in (valid.replace("C, A, B, D", "C, A, B, B"),
                       valid.replace("shortlist: [C, A]", "shortlist: [B, D]")):
            with self.assertRaises(ValueError):
                parse_ranking(broken)

    def test_statistics_export_rejects_unapproved_information_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.json"
            row = {"scope": "fixed permitted validation observation queries", "rows": 20,
                   "base_columns": 11, "generated_columns": 1,
                   "columns": [{"name": "height", "mean": 2, "quantiles": {"0.5": 1}}]}
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(feature_statistics(path)["rows"], 20)
            row["columns"][0]["validation_score"] = .8
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                feature_statistics(path)


if __name__ == "__main__":
    unittest.main()
