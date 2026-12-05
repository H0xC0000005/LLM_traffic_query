"""Afternoon scheduling checks; no data, worker, learner or API is executed."""
from contextlib import redirect_stdout
from datetime import timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.feature_workflow import supervise as core
from experiments.feature_workflow import supervise_afternoon_20261204 as afternoon


class AfternoonSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.original_stop = core.HARD_STOP_UTC
        self.authorization = dict(status="user_released_implementation_api_and_training",
            observed_start_utc="2026-12-04T05:39:30+00:00", branch="rework_improve1",
            preserve_information_boundaries=True, preserve_partial_outputs=True,
            all_owned_workers_stop_before_utc="2026-12-04T10:20:00+00:00",
            new_heavy_job_cutoff_utc="2026-12-04T09:30:00+00:00",
            user_limit_utc="2026-12-04T10:39:30+00:00")
        self.auth = self.root / "authorization.json"
        self.auth.write_text(json.dumps(self.authorization), encoding="utf-8")
        self.patches = [patch.object(core, "ROOT", self.root),
            patch.object(afternoon, "AUTHORIZATION_PATH", self.auth),
            patch.object(afternoon, "AUTHORIZATION_SHA256", sha256(self.auth.read_bytes()).hexdigest())]
        for item in self.patches:
            item.start()
        self.job = dict(job_id="afternoon-test", argv=[sys.executable, "unchanged-worker.py", "--fixed", "155"],
            cwd=str(self.root), output_root=str(self.root / "output"), heavy=True,
            due_utc="2026-12-04T10:20:00Z", start_before_utc="2026-12-04T09:30:00Z",
            native_num_threads_zero=False, limits=dict(startup_available_gib=36, max_tree_rss_gib=6,
                min_available_gib=8, wall_seconds=3600, poll_seconds=.1, progress_seconds=5))
        self.path = self.root / "afternoon.job.json"
        self.save_job()

    def save_job(self):
        self.path.write_text(json.dumps(self.job), encoding="utf-8")

    def tearDown(self):
        self.assertEqual(core.HARD_STOP_UTC, self.original_stop)
        for item in reversed(self.patches):
            item.stop()
        self.directory.cleanup()

    def test_plan_preserves_worker_limits_and_frozen_original_guard(self):
        capture = io.StringIO()
        with redirect_stdout(capture), patch.object(core, "run_spec") as run:
            self.assertEqual(afternoon.main(["--job-spec", str(self.path), "--plan"]), 0)
        run.assert_not_called()
        spec = json.loads(capture.getvalue())["spec"]
        self.assertEqual(spec["argv"], self.job["argv"])
        self.assertEqual(spec["limits"], self.job["limits"])
        self.assertFalse((self.root / "output").exists())
        self.assertEqual(self.original_stop, core.utc_value("2026-12-03T20:50:00Z"))
        with self.assertRaises(ValueError):
            core.resolve_spec(self.job)

    def test_later_start_or_worker_deadline_is_rejected(self):
        for key, value in (("start_before_utc", afternoon.START_CUTOFF_UTC),
                           ("due_utc", afternoon.WORKER_HARD_STOP_UTC)):
            with self.subTest(key=key):
                previous = self.job[key]
                self.job[key] = (value + timedelta(microseconds=1)).isoformat()
                self.save_job()
                with patch.object(core, "main") as delegate, self.assertRaises(ValueError):
                    afternoon.main(["--job-spec", str(self.path), "--run"])
                delegate.assert_not_called()
                self.job[key] = previous

    def test_changed_authorization_or_core_is_rejected_before_delegation(self):
        with patch.object(core, "main") as delegate:
            with patch.object(afternoon, "AUTHORIZATION_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "authorization differs"):
                afternoon.main(["--job-spec", str(self.path), "--plan"])
            delegate.assert_not_called()
            with patch.object(afternoon, "CORE_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "supervisor source"):
                afternoon.main(["--job-spec", str(self.path), "--plan"])
            delegate.assert_not_called()

    def test_internally_wrong_clocks_fail_even_with_matching_payload_hash(self):
        self.authorization["user_limit_utc"] = "2026-12-04T11:39:30+00:00"
        self.auth.write_text(json.dumps(self.authorization), encoding="utf-8")
        with patch.object(afternoon, "AUTHORIZATION_SHA256", sha256(self.auth.read_bytes()).hexdigest()), \
                self.assertRaisesRegex(ValueError, "fixed five-hour clocks"):
            afternoon.authorized_ceiling()

    def test_delegated_exception_restores_original_guard(self):
        before = self.path.read_bytes()
        def delegated(received):
            self.assertEqual(received, ["--job-spec", str(self.path), "--run"])
            self.assertEqual(core.HARD_STOP_UTC, afternoon.WORKER_HARD_STOP_UTC)
            self.assertEqual(self.path.read_bytes(), before)
            raise RuntimeError("synthetic delegated failure")
        with patch.object(core, "main", side_effect=delegated), self.assertRaisesRegex(RuntimeError, "synthetic"):
            afternoon.main(["--job-spec", str(self.path), "--run"])


if __name__ == "__main__":
    unittest.main()
