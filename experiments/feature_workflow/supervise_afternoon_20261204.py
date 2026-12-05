"""Scheduling-only entry for the explicitly authorized 4 December afternoon.

The frozen core supervisor is delegated unchanged. This entry admits only the
exact local authorization and fixed clocks; callers cannot extend either one.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from experiments.feature_workflow import supervise as core


CORE_SHA256 = "25f5f4b8e2f4d8f77c2051d379bfdcb3ad921fb68a5a3d8e1075b0cccc3b8159"
AUTHORIZATION_SHA256 = "c8ed311ea1ea81b196df501baaf1125b3f66706ea211ef15eb8ca726abed92a8"
AUTHORIZATION_PATH = core.ROOT / "temp_content/milestones/semantic_afternoon_20261204/authorization.json"
START_OBSERVED_UTC = core.utc_value("2026-12-04T05:39:30Z")
WORKER_HARD_STOP_UTC = core.utc_value("2026-12-04T10:20:00Z")
START_CUTOFF_UTC = core.utc_value("2026-12-04T09:30:00Z")
USER_HARD_STOP_UTC = core.utc_value("2026-12-04T10:39:30Z")


def authorized_ceiling():
    """Verify the pinned record without accepting a caller-chosen path or hash."""
    payload = AUTHORIZATION_PATH.read_bytes()
    if sha256(payload).hexdigest() != AUTHORIZATION_SHA256:
        raise ValueError("Afternoon authorization differs from the frozen pin")
    document = json.loads(payload.decode("utf-8-sig"))
    if (document.get("status") != "user_released_implementation_api_and_training"
            or core.utc_value(document["observed_start_utc"]) != START_OBSERVED_UTC
            or core.utc_value(document["all_owned_workers_stop_before_utc"]) != WORKER_HARD_STOP_UTC
            or core.utc_value(document["new_heavy_job_cutoff_utc"]) != START_CUTOFF_UTC
            or core.utc_value(document["user_limit_utc"]) != USER_HARD_STOP_UTC
            or document.get("branch") != "rework_improve1"
            or document.get("preserve_information_boundaries") is not True
            or document.get("preserve_partial_outputs") is not True
            or USER_HARD_STOP_UTC != START_OBSERVED_UTC + timedelta(hours=5)
            or not START_CUTOFF_UTC < WORKER_HARD_STOP_UTC < USER_HARD_STOP_UTC):
        raise ValueError("Afternoon authorization does not match the fixed five-hour clocks")
    return WORKER_HARD_STOP_UTC


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--job-spec", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = parser.parse_args(argv)
    ceiling = authorized_ceiling()
    if sha256(Path(core.__file__).read_bytes()).hexdigest() != CORE_SHA256:
        raise ValueError("The original supervisor source differs from its frozen pin")
    previous = core.HARD_STOP_UTC
    try:
        core.HARD_STOP_UTC = ceiling
        document = json.loads(args.job_spec.read_text(encoding="utf-8-sig"))
        spec = core.resolve_spec(document)
        if core.utc_value(spec["start_before_utc"]) > START_CUTOFF_UTC:
            raise ValueError("Afternoon worker start exceeds the fixed 09:30 UTC cutoff")
        delegated = ["--job-spec", str(args.job_spec), "--run" if args.run else "--plan"]
        return core.main(delegated)
    finally:
        core.HARD_STOP_UTC = previous


if __name__ == "__main__":
    raise SystemExit(main())
