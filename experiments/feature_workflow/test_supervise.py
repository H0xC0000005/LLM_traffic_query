"""Offline supervisor checks; no subprocess or heavy worker is launched."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from experiments.feature_workflow import supervise as s


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.root_patch = patch.object(s, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.directory.cleanup()

    def spec(self, **changes):
        raw = dict(argv=[sys.executable, "training.py", "--num-threads", "0"], cwd=str(self.root),
                   output_root=str(self.root / "result"), due_utc=s.HARD_STOP_UTC.isoformat(),
                   native_num_threads_zero=True, guard_log="events.jsonl")
        raw.update(changes)
        return s.resolve_spec(raw)

    def test_plan_validates_without_creating_output(self):
        spec = self.spec()
        self.assertFalse(Path(spec["output_root"]).exists())
        self.assertEqual(spec["limits"]["max_tree_rss_gib"], 28)

    def test_guard_weakening_and_deadline_or_path_escape_rejected(self):
        cases = [dict(limits={"max_tree_rss_gib": 29}), dict(limits={"min_available_gib": 7}),
                 dict(limits={"startup_available_gib": 35}), dict(limits={"wall_seconds": 5401}),
                 dict(due_utc=(s.HARD_STOP_UTC + timedelta(seconds=1)).isoformat()),
                 dict(guard_log="../escaped.jsonl"), dict(limits={"poll_seconds": float("nan")}),
                 dict(native_num_threads_zero=True, argv=[sys.executable, "no_native_option.py"]),
                 dict(guard_log="progress.json"), dict(argv=["python", "unfixed_interpreter.py"])]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.spec(**change)

    def test_thread_cleanup_is_explicit_and_parent_untouched(self):
        parent = {name: "2" for name in s.THREAD_KEYS} | {"KEEP": "yes"}
        preserved = s.child_environment(parent, False)
        cleared = s.child_environment(parent, True)
        self.assertTrue(all(name in preserved for name in s.THREAD_KEYS))
        self.assertTrue(all(name not in cleared for name in s.THREAD_KEYS))
        self.assertEqual(parent["OMP_NUM_THREADS"], "2")
        self.assertEqual(cleared["CUDA_VISIBLE_DEVICES"], "-1")

    def test_ram_preflight_starts_no_worker_and_preserves_outputs(self):
        spec = self.spec()
        worker = MagicMock()
        with patch.object(s, "utc_now", return_value=s.HARD_STOP_UTC - timedelta(hours=1)):
            code = s.run_spec(spec, popen=worker, available=lambda: 35 * s.GIB, slot_path=self.root / "slot.lock")
        self.assertEqual(code, 4)
        worker.assert_not_called()
        self.assertTrue((self.root / "result/supervisor.started.json").exists())
        self.assertEqual(json.loads((self.root / "result/progress.json").read_text())["status"], "resource_deferred")

    def test_duplicate_attempt_is_never_overwritten(self):
        spec = self.spec()
        with patch.object(s, "utc_now", return_value=s.HARD_STOP_UTC - timedelta(hours=1)):
            s.run_spec(spec, available=lambda: 0, slot_path=self.root / "slot.lock")
            with self.assertRaises(FileExistsError):
                s.run_spec(spec, available=lambda: 0, slot_path=self.root / "slot.lock")

    def test_worker_flags_priority_and_first_durable_record(self):
        spec = self.spec()
        process = MagicMock(pid=123)
        process.poll.return_value = 0
        spawn = MagicMock(return_value=process)
        observed = []
        def watcher(child, selected, writer):
            events = [json.loads(line) for line in Path(selected["guard_log"]).read_text().splitlines()]
            self.assertEqual(events[-1]["kind"], "worker_started")
            self.assertEqual(events[-1]["worker_pid"], 123)
            observed.append("durable_before_monitor")
            return dict(returncode=0, guard=None, elapsed_seconds=1, peak_tree_rss_gib=1, minimum_available_gib=39)
        with patch.object(s, "utc_now", return_value=s.HARD_STOP_UTC - timedelta(hours=1)):
            code = s.run_spec(spec, popen=spawn, available=lambda: 40 * s.GIB,
                              priority=lambda pid: {"status": "verified", "pid": pid}, watcher=watcher,
                              slot_path=self.root / "slot.lock")
        self.assertEqual(code, 0)
        self.assertEqual(observed, ["durable_before_monitor"])
        kwargs = spawn.call_args.kwargs
        self.assertEqual(kwargs["stdin"], s.subprocess.DEVNULL)
        if s.os.name == "nt":
            self.assertTrue(kwargs["creationflags"] & s.subprocess.CREATE_NO_WINDOW)
            self.assertTrue(kwargs["creationflags"] & s.subprocess.BELOW_NORMAL_PRIORITY_CLASS)

    def test_memory_and_deadline_guards_stop_only_owned_process(self):
        spec = self.spec()
        for rss, free, now, reason in [
            (29 * s.GIB, 40 * s.GIB, s.HARD_STOP_UTC - timedelta(hours=1), "maximum_tree_RSS"),
            (1 * s.GIB, 7 * s.GIB, s.HARD_STOP_UTC - timedelta(hours=1), "desktop_memory_reserve"),
            (1 * s.GIB, 40 * s.GIB, s.HARD_STOP_UTC, "wall_or_absolute_deadline"),
        ]:
            with self.subTest(reason=reason):
                process = MagicMock(pid=123)
                process.poll.return_value = None
                process.wait.return_value = 1
                stop = MagicMock()
                result = s.monitor(process, spec, MagicMock(), sample=lambda pid: (rss, free), stop=stop,
                                   monotonic=lambda: 0, now=lambda: now, sleeper=lambda seconds: None)
                self.assertEqual(result["guard"], reason)
                stop.assert_called_once_with(process)

    def test_administrative_checkpoint_failure_does_not_stop_worker(self):
        output = self.root / "result"
        output.mkdir()
        writer = s.Progress(output, output / "events.jsonl")
        with patch.object(s.os, "replace", side_effect=PermissionError("fixture reader lock")):
            self.assertTrue(writer.emit("resources", {"worker_pid": 123}))
        self.assertTrue((output / "events.jsonl").exists())
        self.assertEqual(writer.errors[0]["operation"], "progress_checkpoint")

    def test_resource_inspection_failure_stops_owned_worker(self):
        process = MagicMock(pid=123)
        process.poll.return_value = None
        process.wait.return_value = 1
        stop = MagicMock()
        def unavailable(pid):
            raise s.psutil.AccessDenied(pid)
        result = s.monitor(process, self.spec(), MagicMock(), sample=unavailable, stop=stop,
                           monotonic=lambda: 0, now=lambda: s.HARD_STOP_UTC - timedelta(hours=1))
        self.assertEqual(result["guard"], "resource_accounting_unavailable")
        stop.assert_called_once_with(process)

    def test_heavy_slot_cannot_be_acquired_twice(self):
        with s.heavy_slot(self.root / "slot.lock"):
            with self.assertRaises(RuntimeError):
                with s.heavy_slot(self.root / "slot.lock"):
                    self.fail("Second heavy lock unexpectedly acquired")

    def test_priority_failure_stops_owned_worker(self):
        process = MagicMock(pid=123)
        process.poll.return_value = None
        stop = MagicMock()
        def fail_priority(pid):
            raise s.psutil.AccessDenied(pid)
        with patch.object(s, "utc_now", return_value=s.HARD_STOP_UTC - timedelta(hours=1)):
            code = s.run_spec(self.spec(), popen=MagicMock(return_value=process),
                              available=lambda: 40 * s.GIB, priority=fail_priority, stop=stop,
                              slot_path=self.root / "slot.lock")
        self.assertEqual(code, 1)
        stop.assert_called_once_with(process)

    def test_wall_limit_stops_without_sampling_data(self):
        process = MagicMock(pid=123)
        process.poll.return_value = None
        process.wait.return_value = 1
        sample, stop = MagicMock(), MagicMock()
        times = iter([0, 5400, 5400])
        result = s.monitor(process, self.spec(), MagicMock(), sample=sample, stop=stop,
                           monotonic=lambda: next(times), now=lambda: s.HARD_STOP_UTC - timedelta(hours=1))
        self.assertEqual(result["guard"], "wall_or_absolute_deadline")
        sample.assert_not_called()
        stop.assert_called_once_with(process)


if __name__ == "__main__":
    unittest.main()
