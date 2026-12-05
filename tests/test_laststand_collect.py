from copy import deepcopy
import unittest
from pathlib import Path
import tempfile
import json
from hashlib import sha256

from experiments.feature_workflow.laststand_collect import confusion_values, formation_barrier, verify_score, utility_release, generation_summary


class CollectionTests(unittest.TestCase):
    def test_release_binds_each_policy_to_its_exact_bank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(name, value):
                path = root / name
                path.write_text(json.dumps(value), encoding="utf-8")
                return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
            policies = []
            for draw in (1, 2, 3):
                ids = [f"draw{draw}_{i}" for i in range(4)]
                bank = write(f"bank{draw}.json", {"draw": draw, "candidates": [{"candidate_id": i} for i in ids]})
                policy = write(f"policy{draw}.json", {"bank": bank, "ranked_candidates": ids,
                    "judge_shortlist": ids[:2], "uniform_shortlist": ids[2:], "utility_read": False})
                policies.append({"draw": draw, "bank": bank, "policy": policy})
            release = {"schema": "laststand.utility-release.v1", "prior_candidate_utility_read": False, "policies": policies}
            write("UTILITY_RELEASE.json", release)
            self.assertTrue(utility_release(root))
            # A newly pinned bank with the same IDs must not silently replace the judged bank.
            old = json.loads(Path(policies[0]["bank"]["path"]).read_text())
            policies[0]["bank"] = write("changed_bank.json", old | {"changed_source": True})
            write("UTILITY_RELEASE.json", release)
            with self.assertRaises(ValueError):
                utility_release(root)

    def test_generation_unit_is_three_designs_and_missing_draw_cannot_pass(self):
        identities = [{"variant": "synthetic", "draw": draw, "arm": str(draw)} for draw in (1, 2, 3)]
        rows = [{"arm": str(draw), "seed": seed, "miou_percent": mean + offset}
                for draw, mean in ((1, 60), (2, 61), (3, 59))
                for seed, offset in zip((155, 156, 157, 158), (-3, -1, 1, 3))]
        summary = generation_summary(rows, identities, baseline_mean=55, reference_mean=61)[0]
        self.assertEqual(summary["mean_miou_percent"], 60)
        self.assertEqual(summary["generation_sample_std_pp"], 1)
        self.assertTrue(summary["promising_one_shot_feasibility"])
        partial = generation_summary(rows[:-1], identities, baseline_mean=55, reference_mean=61)[0]
        self.assertEqual(partial["completed_fresh_designs"], 2)
        self.assertIsNone(partial["promising_one_shot_feasibility"])
        self.assertIsNone(partial["mean_miou_percent"])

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
