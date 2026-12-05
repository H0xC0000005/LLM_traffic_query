"""Read saved study artifacts; never generate features, train or call an API."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def formation_barrier(freeze, status):
    expected = {row["job_id"] for row in freeze["schedule"]}
    actual = [row["job_id"] for row in status.get("completed", [])]
    return (status.get("status") in {"complete", "complete_with_failures"}
            and not status.get("active") and not status.get("pending")
            and len(actual) == len(set(actual)) and set(actual) == expected)


def utility_release(study):
    """A closed generation schedule alone must not release outcome inspection."""
    path = Path(study) / "UTILITY_RELEASE.json"
    if not path.is_file():
        return False
    release = read(path)
    if release.get("schema") != "laststand.utility-release.v1" or release.get("prior_candidate_utility_read") is not False:
        return False
    policies = release.get("policies", [])
    if len(policies) != 3 or {row.get("draw") for row in policies} != {1, 2, 3}:
        return False
    all_candidates = set()
    for row in policies:
        for key in ("bank", "policy"):
            record = row[key]
            if sha256(Path(record["path"]).read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("A prospective policy artifact changed after utility release")
        bank, policy = read(row["bank"]["path"]), read(row["policy"]["path"])
        ids = {candidate["candidate_id"] for candidate in bank["candidates"]}
        if (bank["draw"] != row["draw"] or len(ids) != 4
                or policy.get("bank") != row["bank"]
                or all_candidates.intersection(ids)
                or set(policy["ranked_candidates"]) != ids
                or policy["judge_shortlist"] != policy["ranked_candidates"][:2]
                or len(set(policy["uniform_shortlist"])) != 2
                or not set(policy["uniform_shortlist"]).issubset(ids)
                or policy.get("utility_read") is not False):
            raise ValueError("Released shortlist is inconsistent with its frozen candidate bank")
        all_candidates.update(ids)
    return True


def confusion_values(counts):
    n = len(counts)
    if not n or any(len(row) != n for row in counts):
        raise ValueError("Confusion matrix must be square")
    if any(type(value) is not int or value < 0 for row in counts for value in row):
        raise ValueError("Confusion entries must be nonnegative integers")
    rows = [sum(row) for row in counts]
    columns = [sum(counts[i][j] for i in range(n)) for j in range(n)]
    total = sum(rows)
    ious = []
    for i in range(n):
        union = rows[i] + columns[i] - counts[i][i]
        ious.append(counts[i][i] / union if union else 0.0)
    return {"points": total, "miou": sum(ious) / n,
            "accuracy": sum(counts[i][i] for i in range(n)) / total if total else 0.0}


def verify_score(score, *, expected_points=None, expected_scenes=None, expected_classes=None):
    if expected_classes is not None and len(score["pooled"]["confusion_matrix"]) != expected_classes:
        raise ValueError("Score class count differs from the fixed task")
    values = confusion_values(score["pooled"]["confusion_matrix"])
    if expected_points is not None and values["points"] != expected_points:
        raise ValueError("Score does not cover the frozen validation point count")
    if score["score_points"] != values["points"]:
        raise ValueError("Reported score count differs from the confusion count")
    if abs(score["pooled"]["miou23"] - values["miou"]) > 1e-12:
        raise ValueError("Reported mIoU differs from independently recomputed arithmetic")
    if ("overall_accuracy" in score["pooled"]
            and abs(score["pooled"]["overall_accuracy"] - values["accuracy"]) > 1e-12):
        raise ValueError("Reported accuracy differs from independently recomputed arithmetic")
    n = len(score["pooled"]["confusion_matrix"])
    accumulated = [[0] * n for _ in range(n)]
    names = []
    for scene in score["by_scene"]:
        names.append(scene["scene_id"])
        counts = scene["confusion_matrix"]
        local = confusion_values(counts)
        if local["points"] != scene["points"]:
            raise ValueError("Scene confusion count differs from its query count")
        for i in range(n):
            for j in range(n):
                accumulated[i][j] += counts[i][j]
    if len(names) != len(set(names)) or accumulated != score["pooled"]["confusion_matrix"]:
        raise ValueError("Per-scene counts do not uniquely sum to the pooled matrix")
    if expected_scenes is not None and set(names) != set(expected_scenes):
        raise ValueError("Scored scenes differ from the frozen validation cohort")
    return values


def status_snapshot(study):
    freeze = read(study / "GENERATION_FREEZE.json") if (study / "GENERATION_FREEZE.json").exists() else None
    batch = read(study / "GENERATION_BATCH_STATUS.json") if (study / "GENERATION_BATCH_STATUS.json").exists() else {}
    budget = read(study / "api_budget.json")
    requests = budget["requests"]
    complete = [row for row in requests if str(row["status"]).startswith("completed")]
    uncertain = [row for row in requests if "uncertain" in row["status"]]
    guards = []
    for path in study.rglob("guard.json"):
        try:
            record = read(path)
        except (OSError, ValueError):
            continue
        if record.get("status") in {"running", "starting"}:
            guards.append({"path": str(path), "status": record["status"], "pid": record.get("pid"),
                           "job_id": record.get("spec", {}).get("job_id")})
    return {"observed_utc": datetime.now(timezone.utc).isoformat(),
            "formation_planned": len(freeze["schedule"]) if freeze else 0,
            "formation_finished": len(batch.get("completed", [])),
            "formation_status": batch.get("status", "not_started"),
            "formation_barrier": formation_barrier(freeze, batch) if freeze else False,
            "prospective_policy_released": utility_release(study),
            "api_request_statuses": dict(Counter(row["status"] for row in requests)),
            "completed_conservative_usage_usd": sum(row["accounted_usd"] for row in complete),
            "uncertain_charge_upper_usd": sum(row["accounted_usd"] for row in uncertain),
            "pending_reservations_usd": sum(row["accounted_usd"] for row in requests if row["status"] == "reserved"),
            "api_accounting_cap_usd": budget["limit_usd"], "api_dispatch_deadline": budget.get("deadline_utc"),
            "active_guard_receipts": guards,
            "active_guard_receipts_exhaustive": False,
            "active_guard_receipts_scope": "Only study-local guard.json files. Urban and native peer workers also use other execution/status receipts; an empty list is not evidence that those workers are idle.",
            "quality_read": False}


def quality_rows(study, plans):
    if not formation_barrier(read(study / "GENERATION_FREEZE.json"), read(study / "GENERATION_BATCH_STATUS.json")):
        raise RuntimeError("Do not read candidate/peer utility before the frozen formation schedule closes")
    if not utility_release(study):
        raise RuntimeError("Freeze corrected banks and prospective shortlist policies before reading utility")
    result, seen = [], set()
    for path in plans:
        plan = read(path)
        manifest = read(plan["manifest"]["path"])
        scenes = [row["scene_id"] for row in manifest["score"]]
        for arm in plan["arms"]:
            for seed in plan["seeds"]:
                root = Path(plan["output_root"]) / "learner" / arm["id"] / f"seed-{seed}"
                if not (root / "score.json").exists():
                    continue
                score, fit = read(root / "score.json"), read(root / "fit.json")
                if score["plan_id"] != plan["plan_id"] or fit["plan_id"] != plan["plan_id"]:
                    raise ValueError("A fit or score belongs to a different plan")
                values = verify_score(score, expected_points=plan["score_points"], expected_scenes=scenes,
                                      expected_classes=23)
                if fit["fit_points"] != plan["fit_points"] or fit["columns"] != arm["columns"]:
                    raise ValueError("Fit input dimensions or rows differ from the plan")
                if score["columns"] != arm["columns"] or not Path(fit["model"]["path"]).is_file():
                    raise ValueError("Score columns or durable model artifact differ from the plan")
                key = (fit["feature_id"], plan["manifest"]["sha256"], seed, fit["model"]["sha256"])
                if key in seen:
                    continue
                seen.add(key)
                result.append({"plan": str(path), "plan_id": plan["plan_id"], "arm": arm["id"],
                               "seed": seed, "fit_points": fit["fit_points"], "score_points": values["points"],
                               "inputs": len(arm["columns"]), "additions": len(arm["columns"]) - 11,
                               "split_candidates_sqrt": math.isqrt(len(arm["columns"])),
                               "miou_percent": 100 * values["miou"], "accuracy_percent": 100 * values["accuracy"],
                               "fit_seconds": fit["fit_seconds"], "model_bytes": fit["model_bytes"],
                               "model_sha256": fit["model"]["sha256"], "score": str(root / "score.json")})
    return result


def generation_summary(rows, identities, *, baseline_mean=None, reference_mean=None, margin_pp=1.0):
    """Fresh designs are the repetition unit; four learner seeds are nested within them.

    Missing designs retain their denominator and cannot satisfy the feasibility
    rule. This function performs arithmetic only; callers own utility release.
    """
    result = []
    for variant in sorted({identity["variant"] for identity in identities}):
        declared = sorted((identity for identity in identities if identity["variant"] == variant),
                          key=lambda identity: identity["draw"])
        if ({identity["draw"] for identity in declared} != {1, 2, 3}
                or len(declared) != 3 or len({identity["arm"] for identity in declared}) != 3):
            raise ValueError("A recipe must retain its three distinct declared generation identities")
        designs = []
        for identity in declared:
            values = [row for row in rows if row["arm"] == identity["arm"]]
            seeds = [row["seed"] for row in values]
            if len(seeds) != len(set(seeds)):
                raise ValueError("A fresh design has duplicate learner seeds")
            complete = set(seeds) == {155, 156, 157, 158}
            scores = [row["miou_percent"] for row in values]
            designs.append({"draw": identity["draw"], "arm": identity["arm"],
                "completed_seeds": sorted(seeds), "complete": complete,
                "mean_miou_percent": statistics.mean(scores) if complete else None,
                "learner_seed_range_pp": max(scores) - min(scores) if complete else None})
        means = [design["mean_miou_percent"] for design in designs if design["complete"]]
        complete = len(designs) == 3 and len(means) == 3
        mean = statistics.mean(means) if complete else None
        parity_count = (sum(value >= reference_mean - margin_pp for value in means)
                        if reference_mean is not None else None)
        feasibility = None
        if complete and baseline_mean is not None and reference_mean is not None:
            feasibility = mean >= reference_mean - margin_pp and parity_count >= 2 and mean > baseline_mean
        result.append({"variant": variant, "designs": designs,
            "planned_fresh_designs": 3, "completed_fresh_designs": len(means),
            "complete": complete, "mean_miou_percent": mean,
            "generation_sample_std_pp": statistics.stdev(means) if complete else None,
            "within_parity_margin_designs": parity_count,
            "practical_parity_margin_pp": margin_pp,
            "promising_one_shot_feasibility": feasibility,
            "interpretation": "Working feasibility rule; three fresh designs do not establish statistical equivalence."})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = status_snapshot(args.study)
    if args.quality:
        result["rows"] = quality_rows(args.study, args.plan)
        result["quality_read"] = True
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(args.output)
    print(encoded)


if __name__ == "__main__":
    main()
