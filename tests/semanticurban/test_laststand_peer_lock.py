"""Real separate-process lock tests; no API, real data or learner fits."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from experiments.semanticurban.laststand_peer_lock import PreparationLockStopped, feature_preparation_lock


A, B = "a" * 64, "b" * 64


def publish(root, key, start, queue):
    from experiments.semanticurban.laststand_eval import save_page, read_page
    path = Path(root) / (key + ".npz")
    ids = np.array([1, 3], dtype="<i8")
    matrix = np.array([[1, 2], [3, 4]], dtype=np.float32)
    metadata = {"columns": ["a", "b"], "fixture": "identical source and inputs"}
    start.wait(10)
    with feature_preparation_lock(root, key, timeout_seconds=15) as receipt:
        if path.exists():
            actual = read_page(path, metadata, ids)
            action = "reused"
        else:
            time.sleep(.25)
            save_page(path, metadata, ids, matrix)
            actual, action = read_page(path, metadata, ids), "published"
        queue.put({"action": action, "equal": bool(np.array_equal(matrix, actual)),
                   "nonce": receipt["owner"]["nonce"]})


def hold(root, key, acquired, release):
    with feature_preparation_lock(root, key, timeout_seconds=15):
        acquired.set()
        release.wait(20)


def wait_and_stop(root, key, stop, started, queue):
    started.set()
    try:
        with feature_preparation_lock(root, key, stop_file=stop, timeout_seconds=15):
            queue.put("unexpected_acquire")
    except PreparationLockStopped:
        queue.put("stopped")


def crash_owner(root, acquired):
    with feature_preparation_lock(root, A, timeout_seconds=15):
        acquired.set()
        time.sleep(.1)
        os._exit(0)


class SeparateProcessPreparationLocks(unittest.TestCase):
    def setUp(self):
        self.context = mp.get_context("spawn")
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "temp_content")
        self.root = Path(self.temporary.name)
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.is_alive():
                process.terminate()
            process.join(10)
        self.temporary.cleanup()

    def spawn(self, function, *args):
        process = self.context.Process(target=function, args=args)
        self.processes.append(process)
        process.start()
        return process

    def owner(self, key=A):
        return self.root / ".peer-preparation-locks" / (key + ".owner.json")

    def test_identical_source_first_publication_is_serialized(self):
        start, queue = self.context.Event(), self.context.Queue()
        first = self.spawn(publish, str(self.root), A, start, queue)
        second = self.spawn(publish, str(self.root), A, start, queue)
        start.set()
        results = [queue.get(timeout=20), queue.get(timeout=20)]
        first.join(10)
        second.join(10)
        self.assertEqual((first.exitcode, second.exitcode), (0, 0))
        self.assertEqual(sorted(r["action"] for r in results), ["published", "reused"])
        self.assertTrue(all(r["equal"] for r in results))
        self.assertEqual(len(list(self.root.glob("*.npz"))), 1)
        self.assertEqual(json.loads(self.owner().read_text())["state"], "released")

    def test_different_keys_acquire_while_other_is_held(self):
        acquired_a, acquired_b, release = self.context.Event(), self.context.Event(), self.context.Event()
        self.spawn(hold, str(self.root), A, acquired_a, release)
        self.assertTrue(acquired_a.wait(10))
        self.spawn(hold, str(self.root), B, acquired_b, release)
        self.assertTrue(acquired_b.wait(10), "Different feature keys must not share a global writer lock.")
        release.set()

    def test_stopped_waiter_never_deletes_active_ownership(self):
        acquired, release = self.context.Event(), self.context.Event()
        holder = self.spawn(hold, str(self.root), A, acquired, release)
        self.assertTrue(acquired.wait(10))
        before = json.loads(self.owner().read_text())
        started, queue = self.context.Event(), self.context.Queue()
        stop = self.root / "STOP"
        waiter = self.spawn(wait_and_stop, str(self.root), A, str(stop), started, queue)
        self.assertTrue(started.wait(10))
        stop.write_text("graceful stop", encoding="utf-8")
        self.assertEqual(queue.get(timeout=10), "stopped")
        waiter.join(10)
        self.assertTrue(holder.is_alive())
        after = json.loads(self.owner().read_text())
        self.assertEqual(before, after)
        self.assertEqual(after["state"], "active")
        release.set()

    def test_crash_releases_kernel_lock_without_removing_lockfile(self):
        acquired = self.context.Event()
        process = self.spawn(crash_owner, str(self.root), acquired)
        self.assertTrue(acquired.wait(10))
        lock = self.owner().with_name(A + ".lock")
        file_identity = lock.stat().st_ino
        process.join(10)
        self.assertEqual(process.exitcode, 0)
        old = json.loads(self.owner().read_text())
        self.assertEqual(old["state"], "active")
        with feature_preparation_lock(self.root, A, timeout_seconds=5) as receipt:
            self.assertTrue(receipt["stale_metadata_recovered"])
            self.assertNotEqual(receipt["owner"]["nonce"], old["nonce"])
            self.assertEqual(lock.stat().st_ino, file_identity)
        self.assertEqual(lock.stat().st_ino, file_identity)


if __name__ == "__main__":
    unittest.main()
