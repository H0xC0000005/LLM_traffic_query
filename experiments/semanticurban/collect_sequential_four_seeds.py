"""Publish all secondary arms' four-seed saved evidence; no arrays or learner.

The accepted o1 program, not historical Root16, is the paired reference. This
collector performs no generation, model deserialization, prediction or fitting.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from experiments.semanticurban import sequential_discovery_repeats as r

b, load, require = r.b, r.load, r.require
SCHEMA = r.study.SCHEMA + ".four-seed-collection"
SEEDS = (155, 156, 157, 158)


def summarize(values, references):
    require(set(values) == set(references) == set(SEEDS), "Every candidate and recipient requires all four exact seeds")
    require(all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                for value in [*values.values(), *references.values()]), "mIoU values must be finite fractions")
    pairs = [dict(seed=seed, candidate_miou=values[seed], recipient_miou=references[seed],
                  gain_points=100 * (values[seed] - references[seed])) for seed in SEEDS]
    gains = [values[seed] - references[seed] for seed in SEEDS]
    return dict(seeds=pairs, mean_miou=fmean(values[seed] for seed in SEEDS),
        mean_recipient_miou=fmean(references[seed] for seed in SEEDS), mean_gain_points=100*fmean(gains),
        min_gain_points=100*min(gains), max_gain_points=100*max(gains),
        positive_seeds=sum(value > 1e-6 for value in gains), tied_seeds=sum(abs(value) <= 1e-6 for value in gains),
        negative_seeds=sum(value < -1e-6 for value in gains))


def check_repeat_input(saved, inputs):
    """Bind saved metrics/model provenance to this batch's shared cached inputs."""
    require(saved["candidate_id"] in inputs["matrix_sha256"]
            and saved.get("matrix_sha256") == inputs["matrix_sha256"][saved["candidate_id"]]
            and saved.get("target_sha256") == inputs["target_sha256"],
            "Repeat matrix/target identity differs from the frozen batch input manifest")


def collect(primary_path, repeat_spec_path):
    primary_path, repeat_spec_path = Path(primary_path), Path(repeat_spec_path)
    primary = load(primary_path)
    require(primary.get("schema") == r.study.SCHEMA + ".collection" and primary.get("status") == "complete"
            and primary["reference"]["candidate_id"] == r.study.PARENT_ID, "Completed secondary collection with the exact o1 reference required")
    raw_spec = load(repeat_spec_path)
    folder = Path(raw_spec["output_dir"])
    summary, progress = load(folder/"summary.json"), load(folder/"progress.json")
    require(summary.get("status") == "complete" and summary.get("repeat_spec_id") == raw_spec["repeat_spec_id"]
            and progress.get("status") == "completed" and progress.get("returncode") == 0 and progress.get("guard") is None,
            "Complete successfully supervised secondary repeats are required before collection")
    # The verifier reads historical reference/source records, so it belongs after
    # this preliminary terminal-success barrier, before any publication work.
    spec = r.verify_spec(raw_spec)
    require(load(folder/"spec.snapshot.json") == spec and primary["cohort_seal"] == spec["formation_seal"]
            and primary["eligibility"] == spec["eligibility"], "Primary/repeat cohort or eligibility changed")
    inputs = load(folder/"input_manifest.json")
    require(inputs.get("repeat_spec_id") == spec["repeat_spec_id"]
            and set(inputs.get("matrix_sha256", {})) == {spec["reference_candidate_id"], *[row["candidate_id"] for row in spec["sources"]]}
            and set(inputs.get("target_sha256", {})) == {"fit", "score"},
            "Input manifest identifies another batch, representation set or target view")
    require(all(row["matrix_sha256"] == inputs["matrix_sha256"][spec["reference_candidate_id"]]
                and row["target_sha256"] == inputs["target_sha256"]
                for row in spec["historical_reference"]["rows"]),
            "Reused updated-recipient reference input identities differ from this batch")
    entries = primary["rows"]
    require(len(entries) == 3 and {row["trial_id"] for row in entries} == set(r.study.TRIALS)
            and all(row["formation_status"] == "qualified" and not row["failure"] and row["score"] for row in entries),
            "This completed batch must retain all three qualified changed attempts")
    sources = {row["candidate_id"]: row for row in spec["sources"]}
    require(set(sources) == {row["selected_id"] for row in entries} and len(sources) == 3,
            "Repeated sources differ from all three scored secondary arms")
    gate = load(b.checked(spec["eligibility"]))
    refs = {row["seed"]: row["value"] for row in [spec["historical_reference"]["primary"], *spec["historical_reference"]["rows"]]}
    require(set(refs) == set(SEEDS) and all(refs[row["seed"]] == row["parent"] for row in gate["pairs"])
            and primary["reference"]["value"] == refs[155], "Matched updated-recipient reference differs")
    jobs = r.fit_jobs(spec)
    declared = {row["repeat_id"]: row for row in summary["scores"]}
    require(len(jobs) == len(summary["scores"]) == 9 and set(declared) == {row["repeat_id"] for row in jobs}
            and summary["physical_new_fits"] == 9 and summary["reference_new_fits"] == 0, "Nine exact repeat fits required")
    values, result_pins = {}, []
    for job in jobs:
        fit_folder = r.repeat._fit_directory(spec, job)
        saved = r.repeat._saved_repeat(job, fit_folder, r.repeat.COUNTS)
        check_repeat_input(saved, inputs)
        pin = b.pin(fit_folder/"result.json")
        require(declared[job["repeat_id"]]["result_sha256"] == pin["sha256"]
                and declared[job["repeat_id"]]["value"] == saved["value"], "Repeat table/source result mismatch")
        values[(saved["candidate_id"], saved["seed"])] = saved["value"]
        result_pins.append(pin)
    rows = []
    by_trial = {row["trial_id"]: row for row in entries}
    for trial in r.study.TRIALS:
        entry = by_trial[trial]; source = sources[entry["selected_id"]]; score = entry["score"]
        require(score["source_job"] == source["source_job"] and score["learner_result"] == source["learner_result"],
                "Primary score does not belong to its exact repeated program")
        actual = b.ingest_result(load(b.checked(source["source_job"])))
        require(actual["value"] == score["value"] and actual["candidate_id"] == source["candidate_id"], "Primary score differs from saved source")
        values[(source["candidate_id"], 155)] = score["value"]
        result = summarize({seed: values[(source["candidate_id"], seed)] for seed in SEEDS}, refs)
        width = source["total_width"]
        require(width == entry["total_width"] and 42 <= width <= 45 and math.isqrt(width) == 6, "Width/mtry differs")
        rows.append(dict(trial_id=trial, candidate_id=source["candidate_id"], total_width=width, effective_mtry=6,
            formation_status=entry["formation_status"], new_outputs=entry["new_outputs"], primary_result=source["learner_result"], **result))
    return dict(schema=SCHEMA, status="complete", rows=rows, reference_candidate_id=r.study.PARENT_ID,
        reference_width=41, reference_values=[dict(seed=seed, miou=refs[seed]) for seed in SEEDS],
        reference_scope="Accepted o1 recipient at the same learner seed; historical Root16 is not this reference",
        units=dict(miou="fraction", gain="percentage points"), generation_contexts=3, learner_seeds=list(SEEDS),
        physical_new_primary_fits=3, physical_new_repeat_fits=9, reused_reference_fits=4,
        adaptive_secondary_episode=True, experts_outcome_free=True, no_winner_filter=True,
        new_API_calls=0, new_fits=0, new_predictions=0, new_extractions=0,
        provenance=dict(primary_collection=b.pin(primary_path), repeat_spec=b.pin(repeat_spec_path), repeat_snapshot=b.pin(folder/"spec.snapshot.json"),
            repeat_summary=b.pin(folder/"summary.json"), repeat_progress=b.pin(folder/"progress.json"), repeat_input_manifest=b.pin(folder/"input_manifest.json"), eligibility=spec["eligibility"],
            cohort_seal=spec["formation_seal"], repeat_results=result_pins, reference_evidence=spec["historical_reference"], implementation=b.pin(__file__)),
        limits=["The accepted recipient is outcome-gated fixed o1; this is an adaptive secondary episode, not an unbiased new primary trial.",
                "Three fresh contexts produce three programs. Four learner seeds repeat the same programs/cohort, not generation or new-data replication.",
                "The 1e-6 mIoU numerical tie band defines sign counts; no significance, semantic saturation or search-efficiency claim follows."])


def markdown(result):
    lines = ["# Sequential discovery: four-seed conditional comparison", "",
        "**Purpose.** Assess whether each fresh frozen addition helps after the accepted chromatic-context program is already present. All gains use that same updated 41-input recipient at the matched learner seed.", "",
        "| Arm | Inputs / mtry | Mean mIoU | Mean gain, points | Gain range, points | Positive / tied / negative |",
        "| --- | ---: | ---: | ---: | ---: | --- |"]
    for row in result["rows"]:
        lines.append(f"| {row['trial_id']} | {row['total_width']} / {row['effective_mtry']} | {100*row['mean_miou']:.4f}% | "
            f"{row['mean_gain_points']:+.4f} | {row['min_gain_points']:+.4f} to {row['max_gain_points']:+.4f} | "
            f"{row['positive_seeds']} / {row['tied_seeds']} / {row['negative_seeds']} |")
    lines += ["", "| Arm | Gain at seed155, points | 156 | 157 | 158 |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in result["rows"]: lines.append("| "+row["trial_id"]+" | "+" | ".join(f"{pair['gain_points']:+.4f}" for pair in row["seeds"])+" |")
    lines += ["", "All three attempts are retained. The experiment contains three new primary fits and nine seed-repeat fits; the four exact recipient models are reused. This publication step reads saved evidence only and performs no prediction, API call, extraction or fitting.", ""]
    lines.extend("- "+value for value in result["limits"])
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-collection", type=Path, required=True)
    parser.add_argument("--repeat-spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args=parser.parse_args(argv)
    result=collect(args.primary_collection,args.repeat_spec)
    b.write_new(args.output_dir/"comparison.json",result)
    text=markdown(result);path=args.output_dir/"comparison.md"
    require(not path.exists() or path.read_text(encoding="utf-8")==text,"Use a new publication snapshot")
    path.write_text(text,encoding="utf-8")
    print(json.dumps(dict(status=result["status"],arms=3,seeds=list(SEEDS),output=str(args.output_dir)),indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
