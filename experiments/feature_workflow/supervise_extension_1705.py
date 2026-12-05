"""Future-job entry for the explicit 3 December 17:05 five-hour renewal.

Scheduling only: delegate the pinned supervisor unchanged, with a temporary
21:45 UTC ceiling. Frozen jobs and the original entry keep their earlier limit.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

from experiments.feature_workflow import supervise as core

CORE_SHA256 = "25f5f4b8e2f4d8f77c2051d379bfdcb3ad921fb68a5a3d8e1075b0cccc3b8159"
AUTHORIZATION_SHA256 = "540b30b6640be45bfb0e356f13b51f9ad7cbbf74c51fa6ed3fd195ab2d0d332b"
AUTHORIZATION_SNAPSHOT = core.ROOT / (
    "temp_content/milestones/semantic_modules_20261203/urban/continuation_1705/"
    "supervisor_extension_1705/v1/authorization.snapshot.json")
RENEWAL_OBSERVED_UTC = core.utc_value("2026-12-03T17:05:06Z")
EXTENDED_HARD_STOP_UTC = core.utc_value("2026-12-03T21:45:00Z")


def authorized_ceiling(snapshot=AUTHORIZATION_SNAPSHOT):
    """Only the pinned renewal can release this ceiling; no caller-chosen SHA."""
    payload = Path(snapshot).read_bytes()
    if sha256(payload).hexdigest() != AUTHORIZATION_SHA256:
        raise ValueError("Authorization snapshot differs from the frozen renewal")
    document = json.loads(payload.decode("utf-8-sig"))
    renewals = [row for row in document.get("amendments", [])
                if row.get("clock_observed_utc") == RENEWAL_OBSERVED_UTC.isoformat()]
    if len(renewals) != 1:
        raise ValueError("The explicit 17:05 five-hour renewal is required")
    renewal = renewals[0]
    active = renewal.get("active_conservative_limits", {})
    if (document.get("status") != "user_released_implementation_api_and_training"
            or "5 hrs left from exactly now" not in renewal.get("user_instruction", "")
            or core.utc_value(renewal["nominal_sleep_utc"]) != RENEWAL_OBSERVED_UTC + timedelta(hours=5)
            or core.utc_value(active["all_owned_workers_stop_before_utc"]) != EXTENDED_HARD_STOP_UTC
            or core.utc_value(document["all_owned_workers_stop_before_utc"]) != EXTENDED_HARD_STOP_UTC
            or EXTENDED_HARD_STOP_UTC >= core.utc_value(renewal["nominal_sleep_utc"])):
        raise ValueError("Renewal clocks do not authorize the fixed 21:45 UTC ceiling")
    return EXTENDED_HARD_STOP_UTC


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--authorization-snapshot", type=Path, default=AUTHORIZATION_SNAPSHOT)
    args, delegated = parser.parse_known_args(argv)
    ceiling = authorized_ceiling(args.authorization_snapshot)
    if sha256(Path(core.__file__).read_bytes()).hexdigest() != CORE_SHA256:
        raise ValueError("The original supervisor source differs from its frozen pin")
    previous = core.HARD_STOP_UTC
    try:
        core.HARD_STOP_UTC = ceiling
        return core.main(delegated)
    finally:
        core.HARD_STOP_UTC = previous


if __name__ == "__main__":
    raise SystemExit(main())
