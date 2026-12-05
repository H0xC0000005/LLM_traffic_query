from copy import deepcopy
import unittest
from pathlib import Path
import tempfile

from experiments.feature_workflow.laststand_collect import confusion_values, formation_barrier, verify_score, utility_release


class CollectionTests(unittest.TestCase):
    def test_formation_completion_does_not_release_outcomes_without_policies(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(utility_release(Path(directory)))

    def test_fixed_class_mean_and_empty_class(self):
        values = confusion_values([[3, 1, 0], [2, 4, 0], [0, 0, 0]])
        self.assertEqual(values["points"], 10)
        self.assertAlmostEqual(values["miou"], (3 / 6 + 4 / 7) / 3)

    def test_barrier_requires_every_frozen_identity_and_terminal_state(self):
        freeze = {"schedule": [{"job_id": "a"}, {"job_id": "b"}]}
        partial = {"status": "running", "completed": [{"job_id": "a"}], "pending": ["b"]}
        self.assertFalse(formation_barrier(freeze, partial))
        complete = {"status": "complete", "completed": [{"job_id": "a"}, {"job_id": "b"}], "pending": [], "active": []}
        self.assertTrue(formation_barrier(freeze, complete))
        complete["completed"][1]["job_id"] = "a"
        self.assertFalse(formation_barrier(freeze, complete))

    def fixture(self):
        counts = [[3, 1], [2, 4]]
        return {"score_points": 10, "pooled": {"confusion_matrix": counts, "miou23": (3 / 6 + 4 / 7) / 2},
                "by_scene": [{"scene_id": "fixture", "points": 10, "confusion_matrix": counts}]}

    def test_recomputes_confusion_arithmetic_and_scene_coverage(self):
        self.assertEqual(verify_score(self.fixture(), expected_points=10, expected_scenes=["fixture"])["points"], 10)
        bad = deepcopy(self.fixture())
        bad["pooled"]["miou23"] += .01
        with self.assertRaises(ValueError):
            verify_score(bad)
        with self.assertRaises(ValueError):
            verify_score(self.fixture(), expected_points=11)
        with self.assertRaises(ValueError):
            verify_score(self.fixture(), expected_scenes=["another_scene"])


if __name__ == "__main__":
    unittest.main()
