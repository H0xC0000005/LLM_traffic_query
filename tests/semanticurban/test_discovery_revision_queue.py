"""Offline pipelining/locking checks; no API, data or learner execution."""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timedelta, timezone
import os
import subprocess
import sys
import time
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import discovery_revision as r


class RevisionQueueTests(unittest.TestCase):
    def test_core_slot_probe_is_released_before_return(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(r, "queue_deadline"), \
                patch.object(r, "_try_lock", side_effect=[False, True]), patch.object(r, "_unlock") as unlock, \
                patch.object(r.time, "sleep"), patch.object(r, "queue_progress") as progress:
            r.wait_for_core_slot({}, Path(temporary) / "progress.json", lock_path=Path(temporary) / "core.lock")
            unlock.assert_called_once()
            self.assertEqual(progress.call_args.args[1], "waiting_for_core_slot")

    def test_D_mutex_releases_even_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(r, "queue_deadline"):
            lock = Path(temporary) / "D.lock"
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                with r.revision_slot({}, Path(temporary) / "progress.json", lock_path=lock):
                    raise RuntimeError("fixture")
            with lock.open("a+b") as stream:
                self.assertTrue(r._try_lock(stream))
                r._unlock(stream)

    def test_C_terminal_status_may_be_failed_without_exposing_a_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "Cprogress.json"
            path.write_text("{}", encoding="utf-8")
            with patch.object(r, "queue_deadline"), patch.object(r.discovery, "load", side_effect=[dict(kind="resources"), dict(status="stopped_or_failed")]), \
                    patch.object(r.time, "sleep"), patch.object(r, "queue_progress") as progress:
                r.wait_for_construction(dict(wait_for_worker_progress=str(path)), Path(temporary) / "wait.json")
            self.assertEqual(progress.call_args.args[1], "C_worker_terminal")
            self.assertEqual(progress.call_args.kwargs["construction_status"], "stopped_or_failed")

    def test_heavy_mutex_spans_the_entire_inner_supervised_call(self):
        events, held = [], dict(value=False)
        @contextmanager
        def slot(*args, **kwargs):
            held["value"] = True; events.append("acquire_D")
            try: yield
            finally: held["value"] = False; events.append("release_D")
        def inner(*args, **kwargs):
            self.assertTrue(held["value"]); events.append("inner")
        runtime = object.__new__(r.QueuedRevisionRuntime)
        runtime.config = {}; runtime.directory = Path("unused")
        with patch.object(r, "wait_for_construction", side_effect=lambda *a: events.append("C_terminal")), \
                patch.object(r, "revision_slot", slot), patch.object(r, "wait_for_core_slot", side_effect=lambda *a: events.append("core_free")), \
                patch.object(r, "wait_for_memory", side_effect=lambda *a: events.append("memory_ready")), \
                patch.object(r, "queue_deadline"), patch.object(r, "queue_progress"), \
                patch.object(r.discovery.AfternoonRuntime, "_supervised", side_effect=inner):
            runtime._supervised([], "unused", heavy=True, limits=dict(startup_available_gib=36), job_id="fixture")
        self.assertEqual(events, ["C_terminal", "acquire_D", "memory_ready", "core_free", "inner", "release_D"])

    def test_light_qualification_bypasses_waits_and_D_mutex(self):
        runtime = object.__new__(r.QueuedRevisionRuntime)
        with patch.object(r, "wait_for_construction") as wait, patch.object(r, "revision_slot") as slot, \
                patch.object(r.discovery.AfternoonRuntime, "_supervised", return_value="light") as inner:
            result = runtime._supervised([], "unused", heavy=False, limits={}, job_id="fixture")
        self.assertEqual(result, "light"); wait.assert_not_called(); slot.assert_not_called()
        inner.assert_called_once()

    def test_controller_payload_is_identical_under_execution_barrier_flags(self):
        pair = dict(reference=dict(metric_name="pooled_miou", value=.24), fresh_initial=dict(metric_name="pooled_miou", value=.25))
        forwarded = []
        for flag in (False, True):
            llm = object.__new__(r.RevisionLLM)
            llm.config = dict(allow_pending_construction_evaluation=flag)
            llm.initial_comparison = pair; llm.private_values = set()
            with patch.object(r.discovery, "deadline"), patch.object(r.UrbanSemanticLLM, "ask", return_value={}) as ask:
                llm.ask("opportunity-1", "controller", dict(development_feedback=dict(metric_name="pooled_miou", value=.25)))
                forwarded.append(ask.call_args)
        self.assertEqual(forwarded[0], forwarded[1])

    def test_strict_collection_barrier_remains_the_default(self):
        config = dict(maximum_new_or_replaced_outputs=4, max_challenger_opportunities=2,
                      primary_collection=dict(path="collection", sha256="x"))
        collection = dict(schema="semanticurban.fresh-discovery-collection.v1", status="partial", primary_complete=True, construction_evaluation_complete=False)
        with patch.object(r.bridge, "checked", return_value="collection"), patch.object(r.discovery, "load", return_value=collection), \
                patch.object(r, "select_first_qualified") as select, self.assertRaisesRegex(ValueError, "completed primary"):
            r.resolve(config)
        select.assert_not_called()

    def test_explicit_pending_C_mode_requires_the_exact_sealed_worker_path(self):
        shared = r.bridge.REPO / "launch_runs/queue-fixture/shared"
        progress = shared / "eval" / ("a" * 16) / "progress.json"
        config = dict(schema=r.SCHEMA, primary_policy="ordinary", maximum_new_or_replaced_outputs=4,
            max_challenger_opportunities=2, primary_collection=dict(path="collection", sha256="pin"),
            cohort_seal="seal", primary_configs=["o1", "o2", "o3"], output_dir=str(r.bridge.REPO / "temp_content/queue-fixture"),
            allow_pending_construction_evaluation=True, wait_for_worker_progress=str(progress))
        primary = dict(trial_id="o1", policy="ordinary", shared_dir=str(shared), output_dir=str(r.bridge.REPO / "launch_runs/primary-fixture"))
        collection = dict(schema="semanticurban.fresh-discovery-collection.v1", status="partial", primary_complete=True,
            construction_evaluation_complete=False, cohort_seal=dict(path="seal", sha256="pin"),
            primary_rows=[dict(trial_id=t) for t in ("o1", "c1", "o2", "c2", "o3", "c3")])
        seal = dict(auxiliary_formations=[dict(trial_id="matched-C", receipt=dict(path="Cresult", sha256="pin"))])
        result = dict(schema="semanticurban.matched-discovery-construction.v1.result", selected_id="a" * 64)
        def read(path):
            return {"collection": collection, "seal": seal, "Cresult": result,
                    "o1": primary, "o2": {**primary, "trial_id": "o2"}, "o3": {**primary, "trial_id": "o3"}}[str(path)]
        with patch.object(r.bridge, "checked", side_effect=lambda pin: pin["path"]), \
                patch.object(r.bridge, "pin", side_effect=lambda path: dict(path=str(path), sha256="pin")), \
                patch.object(r.discovery, "load", side_effect=read), patch.object(r.discovery, "verify_config"), \
                patch.object(r.discovery, "verify_cohort_seal"), patch.object(r, "validate_primary_completion"), \
                patch.object(r, "select_first_qualified", return_value=(primary, dict(selected_candidate=dict(path="candidate")),
                    SimpleNamespace(candidate_id="selected"), [dict(status="qualified")])):
            manifest, runtime, _ = r.resolve(config)
            self.assertTrue(manifest["execution_amendment"]["allow_pending_construction_evaluation"])
            self.assertEqual(runtime["wait_for_worker_progress"], str(progress))
            self.assertEqual(manifest["execution_amendment"]["primary_collection_status"], "partial")
            with self.assertRaisesRegex(ValueError, "exact sealed C worker"):
                r.resolve({**config, "wait_for_worker_progress": str(progress.with_name("wrong.json"))})

    def test_deadline_stops_wait_without_launching_a_worker(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(r, "queue_deadline", side_effect=ValueError("cutoff")), \
                patch.object(r, "_try_lock") as lock, self.assertRaisesRegex(ValueError, "cutoff"):
            r.wait_for_core_slot({}, Path(temporary) / "progress.json", lock_path=Path(temporary) / "core.lock")
        lock.assert_not_called()

    def test_transient_C_progress_read_is_retried_not_a_semantic_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "Cprogress.json"; path.write_text("{}", encoding="utf-8")
            with patch.object(r, "queue_deadline"), patch.object(r.discovery, "load", side_effect=[PermissionError(), dict(status="completed")]), \
                    patch.object(r.time, "sleep"), patch.object(r, "queue_progress") as progress:
                r.wait_for_construction(dict(wait_for_worker_progress=str(path)), Path(temporary) / "wait.json")
            self.assertEqual(progress.call_args_list[0].kwargs["transient_read_error"], "PermissionError")
            self.assertEqual(progress.call_args.args[1], "C_worker_terminal")

    def test_memory_preflight_waits_for_36_GiB_without_psutil(self):
        with patch.object(r, "queue_deadline"), patch.object(r, "available_memory_bytes", side_effect=[35 * 2**30, 38 * 2**30]), \
                patch.object(r.time, "sleep"), patch.object(r, "queue_progress") as progress:
            r.wait_for_memory({}, "unused", 36)
        self.assertEqual(progress.call_args.args[1], "waiting_for_desktop_memory")
        self.assertEqual(progress.call_args.kwargs["startup_available_gib"], 36)

    def test_successful_primary_flags_require_pinned_actual_metric_and_progress(self):
        row = dict(formation_status="qualified", selected_id="candidate", score=dict(candidate_id="candidate", evaluation_id="evaluation", value=.25,
            learner_result=dict(path="metric"), supervisor_progress=dict(path="progress")))
        evidence = dict(status="complete", candidate_id="candidate", evaluation_id="evaluation", value=.25, metric_name="pooled_miou", direction="maximize")
        with patch.object(r.bridge, "checked", side_effect=lambda x: x["path"]), \
                patch.object(r.discovery, "load", side_effect=lambda p: {"metric": dict(evidence=evidence), "progress": dict(status="completed", returncode=0, guard=None)}[p]):
            r.validate_primary_completion(dict(primary_rows=[row]))
            with self.assertRaises(ValueError): r.validate_primary_completion(dict(primary_rows=[{**row, "score": None}]))
        with patch.object(r.bridge, "checked", side_effect=lambda x: x["path"]), \
                patch.object(r.discovery, "load", side_effect=[dict(evidence=evidence), dict(status="running")]), self.assertRaisesRegex(ValueError, "did not complete"):
            r.validate_primary_completion(dict(primary_rows=[row]))

    def test_real_two_process_kernel_mutex_serializes_and_releases(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mutex.lock"
            due = (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat()
            config = dict(due_utc=due, start_before_utc=due)
            code = "from pathlib import Path; import sys,time; from experiments.semanticurban import discovery_revision as r; c=dict(due_utc=sys.argv[2],start_before_utc=sys.argv[2]);\nwith r.revision_slot(c,Path(sys.argv[1]).with_suffix('.child.json'),lock_path=Path(sys.argv[1])):\n print('locked',flush=True); time.sleep(.4)\n"
            child = subprocess.Popen([sys.executable, "-c", code, str(path), due], cwd=r.bridge.REPO, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                self.assertEqual(child.stdout.readline().strip(), "locked")
                started = time.monotonic()
                with r.revision_slot(config, Path(temporary) / "parent.json", lock_path=path):
                    elapsed = time.monotonic() - started
                self.assertGreaterEqual(elapsed, .15)
                self.assertEqual(child.wait(timeout=5), 0)
            finally:
                if child.poll() is None: child.terminate(); child.wait(timeout=5)
                child.stdout.close(); child.stderr.close()


if __name__ == "__main__": unittest.main()
