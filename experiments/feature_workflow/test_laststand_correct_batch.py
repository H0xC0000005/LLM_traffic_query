"""Correction inventory must reject labels and mismatched feature statistics."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from experiments.feature_workflow.laststand_correct_batch import build_entry, freeze, record


class CorrectionBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.formed = self.root / "formed"
        self.formed.mkdir()
        self.source = self.save("formed/assembled_feature_function.py", "fixture source", raw=True)
        self.mapping = self.save("formed/expert_feature_mapping.yaml", "fixture mapping", raw=True)
        self.done = {"status": "phase12_complete", "extractor": record(self.source),
                     "mapping": record(self.mapping), "total_supplementary_columns": 4}
        self.save("formed/COMPLETION.json", self.done)
        self.plan = self.save("plan.json", {"arms": [{"source_record": self.done["extractor"],
                                                      "mapping_record": self.done["mapping"]}]})
        self.qualified = self.save("qualification.json", {"status": "passed", "labels_opened": False,
                "learner_fits": 0, "source": self.done["extractor"], "mapping": self.done["mapping"]})
        inputs = {}
        for name in ("expert_stats.csv", "baseline_stats.csv", "baseline_feature_description.yaml"):
            inputs[name] = record(self.save(name, "fixture statistics", raw=True))
        self.receipt = {"status": "completed", "rows": 247827, "base_dimensions": 11,
                        "supplementary_dimensions": 4, "labels_opened": False,
                        "learner_fits": 0, "utility_obtained": False,
                        "formed_plan": record(self.plan), "qualification": record(self.qualified),
                        "phase3_inputs": inputs}
        self.receipt_path = self.save("receipt.json", self.receipt)
        self.job = {"job_id": "phase12-ordinary-draw-01", "variant": "ordinary", "draw": 1}

    def save(self, path, value, raw=False):
        result = self.root / path
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(value if raw else json.dumps(value), encoding="utf-8")
        return result

    def build(self):
        return build_entry(self.job, {"output_dir": str(self.formed)}, self.receipt_path,
                           Path(sys.executable), self.root)

    def test_exact_target_free_receipt_builds_one_native_correction(self):
        item = self.build()
        self.assertEqual(item["job_id"], "phase3-ordinary-draw-01")
        self.assertEqual(item["argv"].count("phase3"), 1)
        self.assertEqual(item["phase12_dir"], str(self.formed))

    def test_labels_or_utility_or_other_cohort_rejected(self):
        for key, value in (("labels_opened", True), ("utility_obtained", True),
                           ("learner_fits", 1), ("rows", 4000)):
            with self.subTest(key=key):
                self.save("receipt.json", self.receipt | {key: value})
                with self.assertRaisesRegex(ValueError, "target-free observation"):
                    self.build()

    def test_statistics_bound_to_exact_source(self):
        self.save("plan.json", {"arms": [{"source_record": {"path": "other", "sha256": "other"},
                                           "mapping_record": self.done["mapping"]}]})
        self.save("receipt.json", self.receipt | {"formed_plan": record(self.plan)})
        with self.assertRaisesRegex(ValueError, "another formed extractor"):
            self.build()

    def test_changed_statistics_rejected(self):
        self.save("expert_stats.csv", "changed", raw=True)
        with self.assertRaisesRegex(ValueError, "pinned correction input changed"):
            self.build()

    def test_incomplete_formation_bank_rejected_before_request(self):
        self.save("GENERATION_BATCH_STATUS.json", {"status": "running", "active": ["one"]})
        with self.assertRaisesRegex(ValueError, "all twelve"):
            freeze(self.root, sys.executable)


if __name__ == "__main__":
    unittest.main()
