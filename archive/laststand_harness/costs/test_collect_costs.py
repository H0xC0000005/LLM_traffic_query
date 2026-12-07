"""Bounded accounting checks; no experiment workers or API clients."""
from pathlib import Path
import tempfile
import unittest

from collect_costs import fit_identity, fits, guards, phase_for_guard
import json


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class AccountingTests(unittest.TestCase):
    def test_same_bytes_at_different_paths_are_not_reuse(self):
        self.assertNotEqual(fit_identity({"model": {"path": "a.joblib", "sha256": "same"}}),
                            fit_identity({"model": {"path": "b.joblib", "sha256": "same"}}))

    def test_reference_alias_reuses_one_physical_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            model = repo / "model.joblib"; model.write_bytes(b"fixture")
            data = {"model": {"path": str(model), "sha256": "same"}, "fit_seconds": 17,
                    "seed": 155, "fit_points": 1680000, "columns": ["base"]}
            for version in ("references_v2", "references_v3"):
                write(repo / f"launch_runs/laststand_urban/{version}/learner/base11/seed-155/fit.json", data)
            result = fits(repo, [], [], [])
            self.assertEqual(result["physical_completed_rf_fits"], 1)
            self.assertEqual(result["receipt_aliases"], 1)
            self.assertEqual(result["groups"]["references"]["fit_component_elapsed_seconds"], 17)
            self.assertEqual(result["purposes"], {"references": 1})

    def test_native_guard_phase_and_corrected_qualification(self):
        path = Path("launch_runs/laststand_peer/search_01/endpoints/guards/source/seed-156/fit/execution-001/execution.json")
        self.assertEqual(phase_for_guard(path, []), "native_confirmation_fit")
        self.assertEqual(phase_for_guard(Path("guard.json"), ["corrected_jobs.py", "reuse-qualification"]), "qualification")

    def test_identical_base_feature_window_call_counts_once(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            window = repo / "window.json"
            call = {"path": "onepage.npz", "metadata_sha256": "one", "seconds": 3, "hit": True}
            write(window, {"role": "fit", "scenes": [{"scene_id": "scene", "base": call, "features": call}]})
            write(repo / "launch_runs/laststand_urban/guards/base/guard.json",
                  {"status": "completed", "elapsed_seconds": 5,
                   "spec": {"argv": ["reference_window.py", "--role", "fit", "--receipt", str(window)]}})
            result = guards(repo, [])
            self.assertEqual(result["physical_guard_files"], 1)
            self.assertEqual(result["window_page_calls"]["calls"], 1)
            self.assertEqual(result["window_page_calls"]["elapsed_seconds"], 3)


if __name__ == "__main__":
    unittest.main()
