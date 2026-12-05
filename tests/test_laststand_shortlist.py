import json
from pathlib import Path
import tempfile
import unittest

from experiments.feature_workflow.laststand_shortlist import feature_statistics, parse_ranking


class ShortlistTests(unittest.TestCase):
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
