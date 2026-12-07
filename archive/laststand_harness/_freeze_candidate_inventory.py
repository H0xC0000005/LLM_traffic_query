"""Bind all corrected bank inputs; read no learner outputs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.feature_workflow.laststand_shortlist import (
    check_candidate, check_lineage, check_source_review, pin, write_new,
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    frozen = read(STUDY / "GENERATION_FREEZE.json")
    expected = {(job["variant"], job["draw"]) for job in frozen["schedule"]}
    entries = [read(path) for path in sorted((STUDY / "urban/corrected").glob("*_candidate_manifest_entry.json"))]
    actual = {(entry["variant"], entry["draw"]) for entry in entries}
    if len(entries) != 12 or actual != expected:
        raise ValueError(f"Wait for all twelve canonical corrected designs: currently {len(entries)}")
    baseline_descriptions = []
    for entry in entries:
        if entry["status"] != "corrected_qualified" or entry["candidate_id"] != f"{entry['variant']}_draw{entry['draw']:02d}":
            raise ValueError("Corrected identity or status differs")
        files = {name: pin(entry[name]) for name in (
            "source", "mapping", "statistics", "qualification", "correction", "statistics_receipt")}
        files["correction_manifest"] = check_lineage(STUDY, entry)
        files["source_review"] = check_source_review(entry["source_review"], files)
        for name, value in entry["expected_sha256"].items():
            if files[name]["sha256"] != value:
                raise ValueError("A corrected manifest artifact changed")
        check_candidate(entry, files)
        description = read(entry["statistics_receipt"])["phase3_inputs"]["baseline_feature_description.yaml"]
        if pin(description["path"]) != description:
            raise ValueError("A baseline description changed")
        baseline_descriptions.append(description)
    if len({row["sha256"] for row in baseline_descriptions}) != 1:
        raise ValueError("Bank designs do not share identical baseline meanings")
    order = {name: index for index, name in enumerate(("ordinary", "contrast", "semantic_cases", "outcome_cases"))}
    entries.sort(key=lambda entry: (entry["draw"], order[entry["variant"]]))
    task = ROOT / "tests/auto_prompting/templates/semanticurban.yaml"
    destination = STUDY / "CORRECTED_CANDIDATES.json"
    write_new(destination, {
        "schema": "laststand.corrected-bank-inventory.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_variables": str(task), "task_source": pin(task),
        "baseline_description": baseline_descriptions[0]["path"],
        "generation_freeze": pin(STUDY / "GENERATION_FREEZE.json"),
        "correction_freeze": pin(STUDY / "CORRECTION_FREEZE.json"),
        "candidates": entries, "candidate_utility_read": False,
        "collector_source": pin(__file__),
    })
    print(json.dumps({"corrected_candidates": len(entries), "inventory": str(destination), "utility_read": False}))


if __name__ == "__main__":
    main()
