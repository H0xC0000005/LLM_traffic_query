"""Scheduling-only checks: no worker, data, learner or API execution."""
from contextlib import redirect_stdout
from datetime import timedelta
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.feature_workflow import supervise as core
from experiments.feature_workflow import supervise_extension_1705 as extension


class RenewalSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.root_patch = patch.object(core, "ROOT", self.root)
        self.root_patch.start()
        self.original_stop = core.HARD_STOP_UTC
        self.job = dict(job_id="future-test", argv=[sys.executable, "unchanged-worker.py", "--fixed", "155"],
            cwd=str(self.root), output_root=str(self.root / "output"), heavy=True,
            due_utc="2026-12-03T21:45:00Z", start_before_utc="2026-12-03T20:45:00Z",
            native_num_threads_zero=False, limits=dict(startup_available_gib=36, max_tree_rss_gib=6,
                min_available_gib=8, wall_seconds=3600, poll_seconds=.1, progress_seconds=5))
        self.path = self.root / "future.job.json"
        self.path.write_text(json.dumps(self.job))

    def tearDown(self):
        self.assertEqual(core.HARD_STOP_UTC, self.original_stop)
        self.root_patch.stop()
        self.directory.cleanup()

    def test_authorized_plan_preserves_worker_and_limits_and_original_ceiling(self):
        capture = io.StringIO()
        with redirect_stdout(capture), patch.object(core, "run_spec") as run:
            self.assertEqual(extension.main(["--job-spec", str(self.path), "--plan"]), 0)
        run.assert_not_called()
        planned = json.loads(capture.getvalue())["spec"]
        self.assertEqual(planned["argv"], self.job["argv"])
        self.assertEqual(planned["limits"], self.job["limits"])
        self.assertEqual(core.utc_value(planned["due_utc"]), extension.EXTENDED_HARD_STOP_UTC)
        self.assertFalse((self.root / "output").exists())
        self.assertEqual(self.original_stop, core.utc_value("2026-12-03T20:50:00Z"))
        with self.assertRaises(ValueError):
            core.resolve_spec(self.job)

    def test_deadline_above_renewed_ceiling_is_rejected_and_restored(self):
        self.job["due_utc"] = (extension.EXTENDED_HARD_STOP_UTC + timedelta(microseconds=1)).isoformat()
        self.path.write_text(json.dumps(self.job))
        with self.assertRaisesRegex(ValueError, "hard stop"):
            extension.main(["--job-spec", str(self.path), "--plan"])
        self.assertEqual(core.HARD_STOP_UTC, self.original_stop)

    def test_changed_authorization_or_core_source_is_rejected_before_delegation(self):
        changed = self.root / "changed.authorization.json"
        changed.write_bytes(extension.AUTHORIZATION_SNAPSHOT.read_bytes() + b" ")
        with patch.object(core, "main") as delegated:
            with self.assertRaisesRegex(ValueError, "snapshot differs"):
                extension.main(["--authorization-snapshot", str(changed), "--job-spec", str(self.path), "--plan"])
            delegated.assert_not_called()
            with patch.object(extension, "CORE_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "supervisor source"):
                extension.main(["--job-spec", str(self.path), "--plan"])
            delegated.assert_not_called()

    def test_exception_restores_original_guard_and_delegates_exact_arguments(self):
        arguments = ["--job-spec", str(self.path), "--run"]
        before = self.path.read_bytes()
        def fake_main(received):
            self.assertEqual(received, arguments)
            self.assertEqual(core.HARD_STOP_UTC, extension.EXTENDED_HARD_STOP_UTC)
            self.assertEqual(self.path.read_bytes(), before)
            raise RuntimeError("synthetic delegated failure")
        with patch.object(core, "main", side_effect=fake_main), self.assertRaisesRegex(RuntimeError, "synthetic"):
            extension.main(arguments)
        self.assertEqual(core.HARD_STOP_UTC, self.original_stop)


if __name__ == "__main__":
    unittest.main()
