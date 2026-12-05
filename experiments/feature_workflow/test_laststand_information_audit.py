"""Offline inventory checks keep forbidden access and identifier emission visible."""
from pathlib import Path
import tempfile
import unittest

from experiments.feature_workflow.laststand_information_audit import inspect_source


class InformationInventoryTests(unittest.TestCase):
    def inspect(self, body, imports="import numpy as np\n"):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "extractor.py"
            path.write_text(imports + "\ndef extract_expert_features(points, colors, intensity, query_indices, *, cache=None):\n"
                            + "\n".join("    " + line for line in body.splitlines()) + "\n", encoding="utf-8")
            return inspect_source(path)

    def test_observation_selector_has_permitted_signature(self):
        item = self.inspect("q = np.asarray(query_indices)\nreturn colors[q, :1]")
        self.assertTrue(item["permitted_signature"])
        self.assertFalse(item["external_call_hits"])
        self.assertTrue(any("colors[q" in x["expression"] for x in item["query_reference_contexts"]))

    def test_file_and_network_access_visible(self):
        item = self.inspect("data = np.load('labels.npy')\nreturn points[query_indices, :1]",
                            imports="import numpy as np\nimport requests\n")
        self.assertEqual(item["external_import_hits"], ["requests"])
        self.assertTrue(any("np.load" in x["expression"] for x in item["external_call_hits"]))

    def test_direct_identifier_predictor_is_visible_for_review(self):
        item = self.inspect("q = np.asarray(query_indices)\nreturn np.column_stack([q])")
        self.assertTrue(any("return np.column_stack([q])" == x["expression"]
                            for x in item["query_reference_contexts"]))
        self.assertIn("not a formal", item["analysis_limit"])

    def test_label_name_is_inventory_not_automatic_supervised_label_verdict(self):
        item = self.inspect("labels = np.arange(len(points))\nreturn points[query_indices, :1]")
        self.assertTrue(item["label_scene_file_identifier_hits"])
        self.assertNotIn("pass", item)


if __name__ == "__main__":
    unittest.main()
