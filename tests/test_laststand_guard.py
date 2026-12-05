from pathlib import Path
import sys
import tempfile
import unittest

from experiments.feature_workflow.laststand_guard import ROOT, resolve_spec, run


class GuardTests(unittest.TestCase):
    def spec(self, output):
        return {"argv": [sys.executable, "-c", "print('fixture completed')"],
                "cwd": str(ROOT), "output_root": str(output)}

    def test_rejects_old_checkout_output(self):
        spec = self.spec(ROOT.parent.parent / "outside_laststand")
        with self.assertRaises(ValueError):
            resolve_spec(spec)

    def test_no_old_deadline_is_required(self):
        spec = resolve_spec(self.spec(ROOT / "temp_content" / "guard_fixture"))
        self.assertNotIn("due_utc", spec)

    def test_desktop_guards_cannot_be_weakened(self):
        spec = self.spec(ROOT / "temp_content" / "guard_fixture")
        spec["limits"] = {"min_available_gib": 1}
        with self.assertRaises(ValueError):
            resolve_spec(spec)

    def test_stop_marker_prevents_dispatch(self):
        parent = ROOT / "temp_content"
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stop = Path(tmp) / "STOP"
            stop.touch()
            spec = self.spec(Path(tmp) / "new_worker")
            spec["stop_file"] = str(stop)
            with self.assertRaises(RuntimeError):
                run(spec)
            self.assertFalse(Path(spec["output_root"]).exists())

    def test_real_hidden_worker_keeps_receipts(self):
        parent = ROOT / "temp_content"
        parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            output = Path(tmp) / "new_worker"
            spec = self.spec(output)
            spec["limits"] = {"startup_available_gib": 8}
            self.assertEqual(run(spec), 0)
            self.assertIn("fixture completed", (output / "worker.stdout.log").read_text())
            self.assertTrue((output / "guard.json").is_file())


if __name__ == "__main__":
    unittest.main()
