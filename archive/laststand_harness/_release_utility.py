"""Close prospective decisions before any learner outcome is inspected."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.feature_workflow.laststand_shortlist import pin, write_new
from experiments.feature_workflow.laststand_collect import utility_release, formation_barrier


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    if not formation_barrier(read(STUDY / "GENERATION_FREEZE.json"), read(STUDY / "GENERATION_BATCH_STATUS.json")):
        raise ValueError("Initial formation is not closed")
    if read(STUDY / "CORRECTION_BATCH_STATUS.json")["status"] != "complete":
        raise ValueError("Correction is not closed")
    if read(STUDY / "SHORTLIST_BATCH_STATUS.json")["status"] != "complete":
        raise ValueError("Prospective judgment is not closed")
    prior_fits = list((ROOT / "launch_runs/laststand_urban/corrected").rglob("fit.json"))
    if prior_fits:
        raise ValueError("Unexpected pre-release corrected-candidate learner fits")
    inventory = read(STUDY / "CORRECTED_CANDIDATES.json")
    by_id = {entry["candidate_id"]: entry for entry in inventory["candidates"]}
    policies, paths = [], []
    for draw in (1, 2, 3):
        bank = STUDY / f"shortlists/draw_{draw:02d}/bank/BANK_FREEZE.json"
        policy = STUDY / f"shortlists/draw_{draw:02d}/judge/POLICY_FREEZE.json"
        decision = read(policy)
        policies.append({"draw": draw, "bank": pin(bank), "policy": pin(policy)})
        ids = list(dict.fromkeys(decision["judge_shortlist"] + decision["uniform_shortlist"]))
        jobs = []
        for candidate_id in ids:
            entry = by_id[candidate_id]
            receipt = read(entry["statistics_receipt"])
            plan = read(receipt["formed_plan"]["path"])
            if plan["seeds"] != [155, 156, 157, 158] or plan["fit_points"] != 1680000 or plan["score_points"] != 247827:
                raise ValueError("Prospective learner conditions differ")
            jobs.append({"candidate_id": candidate_id, "plan": receipt["formed_plan"],
                         "arm": plan["arms"][0]["id"], "seed": 155})
        paths.append({"draw": draw, "judge_pair": decision["judge_shortlist"],
                      "uniform_pair": decision["uniform_shortlist"], "primary_jobs": jobs})
    write_new(STUDY / "PROSPECTIVE_FIT_SCHEDULE.json", {
        "schema": "laststand.prospective-fit-schedule.v1", "paths": paths,
        "primary_order": "Fit/score the declared seed155 candidate unions before all-bank audit; ready candidates may run while other features prepare.",
        "selection": "Select highest seed155 pooled mIoU within each declared pair, exact ties by candidate ID lexical order; never choose using confirmation/audit results.",
        "confirmation": "Confirm each selected source at seeds156,157,158; reuse overlapping selected sources.",
        "audit": "After declared policy paths, complete all twelve candidates at all four seeds, retaining every failure and cost.",
        "additional_fits_authorized": False, "total_corrected_candidate_fits_planned": 48,
        "utility_read_before_freeze": False, "source": pin(__file__)})
    write_new(STUDY / "UTILITY_RELEASE.json", {
        "schema": "laststand.utility-release.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "prior_candidate_utility_read": False, "prior_corrected_candidate_fits": 0,
        "policies": policies, "corrected_inventory": pin(STUDY / "CORRECTED_CANDIDATES.json"),
        "fit_schedule": pin(STUDY / "PROSPECTIVE_FIT_SCHEDULE.json"), "source": pin(__file__),
        "scope": "Released planned corrected-candidate fits and saved matched utility collection. No new generation, feedback revision or experimental condition."})
    assert utility_release(STUDY)
    print(json.dumps({"utility_released": True, "banks": 3,
                      "primary_unique_fits": sum(len(path["primary_jobs"]) for path in paths),
                      "corrected_candidate_fits_total": 48, "utility_read_before_release": False}))


if __name__ == "__main__":
    main()
