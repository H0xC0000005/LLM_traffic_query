"""Evidence reuse requires exact source bytes and a matching reviewed input."""
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from experiments.feature_workflow.laststand_correction_audit import pin, review


class CorrectionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.old = self.root / "formed"
        self.new = self.root / "corrected"
        self.old.mkdir()
        self.new.mkdir()
        source = "import numpy as np\ndef extract_expert_features(points, colors, intensity, query_indices, *, cache=None):\n    return colors[query_indices, :1]\n"
        for directory in (self.old, self.new):
            (directory / "assembled_feature_function.py").write_text(source, encoding="utf-8")
        self.maps = [{"expert_id": f"expert_{i:02d}", "aspect": f"meaning{i}",
                      "feature_names": [f"value{i}"]} for i in range(1, 5)]
        self.plans = {f"expert_{i:02d}": {"topic": f"meaning{i}"} for i in range(1, 5)}
        self.codes = {f"expert_{i:02d}": {"response": {"feature_code": f"code{i}"}} for i in range(1, 5)}
        self.yaml(self.old / "expert_feature_mapping.yaml", self.maps)
        self.yaml(self.new / "expert_feature_mapping.yaml", self.maps)
        self.yaml(self.old / "expert_feature_plans.yaml", self.plans)
        self.yaml(self.new / "updated_expert_feature_plans.yaml", self.plans)
        self.yaml(self.old / "expert_code_pieces.yaml", self.codes)
        self.yaml(self.new / "updated_expert_code_pieces.yaml", self.codes)
        self.yaml(self.new / "expert_corrections.yaml", {
            key: {"correction_decision": "no_change", "reuse_previous_code": True} for key in self.plans})
        self.yaml(self.new / "evaluator_feedback.yaml", {"no_issues": True})
        self.json(self.old / "FORMATION_MANIFEST.json", {"variant": "ordinary"})
        self.json(self.new / "CORRECTION_MANIFEST.json", {"opportunities": 1,
                  "current_task_outcomes_admitted": False,
                  "phase12_manifest": pin(self.old / "FORMATION_MANIFEST.json")})
        self.complete(self.old)
        self.complete(self.new)
        self.prior = self.root / "source_review.json"
        self.json(self.prior, {"programs": [{"source": pin(self.old / "assembled_feature_function.py"),
                  "finding": "No information-contract violation found in the inspected source."}]})

    @staticmethod
    def json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def yaml(path, value):
        path.write_text(yaml.safe_dump(value), encoding="utf-8")

    def complete(self, directory):
        self.json(directory / "COMPLETION.json", {"extractor": pin(directory / "assembled_feature_function.py"),
                  "mapping": pin(directory / "expert_feature_mapping.yaml")})

    def test_exact_no_change_reuses_a_bound_review(self):
        item = review(self.new, self.prior)
        self.assertTrue(item["unanimous_exact_no_change_proof"])
        self.assertEqual(item["broad_meaning_review"], "unchanged_by_exact_proof")
        self.assertEqual(item["static_audit"]["status"], "reused_by_exact_source_proof")

    def test_changed_source_cannot_reuse_audit_by_declaration(self):
        path = self.new / "assembled_feature_function.py"
        path.write_text(path.read_text() + "\n# changed program bytes\n", encoding="utf-8")
        self.complete(self.new)
        item = review(self.new, self.prior)
        self.assertFalse(item["unanimous_exact_no_change_proof"])
        self.assertEqual(item["broad_meaning_review"], "manual_review_required")
        self.assertIn("query_reference_contexts", item["static_audit"])

    def test_renamed_mapping_is_not_exact_retention(self):
        self.maps[0]["feature_names"] = ["renamed"]
        self.yaml(self.new / "expert_feature_mapping.yaml", self.maps)
        self.complete(self.new)
        item = review(self.new, self.prior)
        self.assertFalse(item["unanimous_exact_no_change_proof"])
        self.assertTrue(any("names/order/count" in flag for flag in item["review_flags"]))

    def test_wrong_prior_source_review_rejected(self):
        self.json(self.prior, {"programs": []})
        with self.assertRaisesRegex(ValueError, "matching reviewed formed source"):
            review(self.new, self.prior)


if __name__ == "__main__":
    unittest.main()
