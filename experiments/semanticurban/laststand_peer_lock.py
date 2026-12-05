"""Cooperative preparation locks outside the pinned common feature evaluator.

The operating system owns the lock; a persistent owner JSON is diagnostic only.
No lock file is unlinked, including after a crashed owner leaves stale metadata.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4


class PreparationLockStopped(RuntimeError):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp-" + uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _try_lock(handle):
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK} or getattr(error, "winerror", None) in {33, 36}:
            return False
        raise


def _unlock(handle):
    handle.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def feature_preparation_lock(cache_root, feature_id, *, stop_file=None, timeout_seconds=18 * 3600,
                             poll_seconds=.05):
    """Serialize first publication for one feature; unrelated keys stay parallel.

    An interrupted waiter never writes ownership metadata or deletes a file.
    A subsequent kernel-lock acquisition safely supersedes stale crash metadata.
    """
    if len(feature_id) != 64 or any(c not in "0123456789abcdef" for c in feature_id):
        raise ValueError("Feature lock keys must be full lowercase SHA256 identifiers.")
    if timeout_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("Positive lock waiting bounds are required.")
    root = Path(cache_root).resolve() / ".peer-preparation-locks"
    root.mkdir(parents=True, exist_ok=True)
    path, owner_path = root / (feature_id + ".lock"), root / (feature_id + ".owner.json")
    started, acquired = monotonic(), False
    receipt = {"feature_id": feature_id, "lock_path": str(path), "owner_path": str(owner_path)}
    # LockFile supports byte ranges beyond EOF. An empty persistent file avoids
    # an initialization writer racing with a process that already owns byte0.
    with path.open("a+b") as handle:
        try:
            while True:
                if stop_file and Path(stop_file).exists():
                    raise PreparationLockStopped("Study stop requested while waiting for feature preparation.")
                if _try_lock(handle):
                    acquired = True
                    break
                if monotonic() - started >= timeout_seconds:
                    raise TimeoutError("Timed out waiting for the feature preparation writer.")
                sleep(min(poll_seconds, max(0, timeout_seconds - (monotonic() - started))))
            previous = json.loads(owner_path.read_text(encoding="utf-8")) if owner_path.exists() else None
            owner = {"state": "active", "pid": os.getpid(), "nonce": uuid4().hex,
                     "feature_id": feature_id, "acquired_utc": _now()}
            _write(owner_path, owner)
            receipt.update(wait_seconds=monotonic() - started, owner=owner,
                           previous_owner=previous,
                           stale_metadata_recovered=bool(previous and previous.get("state") == "active"))
            held = monotonic()
            try:
                yield receipt
            finally:
                receipt.update(held_seconds=monotonic() - held, released_utc=_now())
                _write(owner_path, {**owner, "state": "released", "released_utc": receipt["released_utc"]})
        finally:
            if acquired:
                _unlock(handle)
