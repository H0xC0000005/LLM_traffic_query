"""Read-only comparison after all three blinded judgments are frozen.

Outcome readers are deliberately separate from the input-only judge driver.
The bank mean is the expected average of a uniformly sampled shortlist of the
same size; no inferential test or realized screening-cost saving is claimed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

from experiments.semanticurban import discovery_judgment as judgment
from experiments.semanticurban import discovery_repeats as repeats

b = judgment.bridge
require = judgment.require
load = judgment.discovery.load
SCHEMA = "semanticurban.blinded-discovery-judgment-comparison.v1"


def frozen_judgments(config):
    """Verify all input-only results before any new outcome file is opened."""
    manifest, payloads, private = judgment.bank_inputs(config)
    folder = Path(config["output_dir"])
    require(load(folder / "bank_manifest.json") == manifest, "Frozen judgment bank changed")
    require(load(folder / "private_index.json") == private, "Private unblinding map changed")
    bank_pin = b.pin(folder / "bank_manifest.json")
    results = []
    for number in (1, 2, 3):
        payload = payloads[number - 1]
        path = folder / ("judge_" + str(number)) / "result.json"
        result = load(path)
        judgment.validate_completed(result, number, bank_pin, manifest["payload_hashes"][number - 1],
                                    [x["id"] for x in payload["alternatives"]])
        results.append(dict(result=result, source=b.pin(path)))
    return manifest, private, results


def measured_bank(manifest, private, primary_path, repeat_spec_path, repeat_summary_path):
    primary = load(primary_path)
    require(primary.get("schema") == "semanticurban.fresh-discovery-collection.v1"
            and primary.get("status") == "complete" and primary.get("primary_complete") is True
            and primary.get("cohort_seal") == manifest["formation_seal"], "Primary outcome collection differs from the fixed bank")
    rows = {row["trial_id"]: row for row in primary["primary_rows"]}
    require(set(rows) == set(judgment.TRIALS) and len(primary["primary_rows"]) == 6,
            "Primary collection must retain the exact six attempts")
    spec = repeats.verify_spec(load(repeat_spec_path))
    require(spec["formation_seal"] == manifest["formation_seal"]
            and spec["reference_candidate_id"] == manifest["recipient_id"], "Repeat cohort/reference differs from the judged bank")
    summary = load(repeat_summary_path)
    require(summary.get("status") == "complete" and summary.get("repeat_spec_id") == spec["repeat_spec_id"]
            and summary.get("seeds") == [156, 157, 158], "Three complete fixed learner seeds are required")
    input_manifest = load(Path(spec["output_dir"]) / "input_manifest.json")
    require(input_manifest["repeat_spec_id"] == spec["repeat_spec_id"], "Repeat input manifest differs")
    jobs = {job["repeat_id"]: job for job in repeats.fit_jobs(spec)}
    verified = {}
    for row in summary["scores"]:
        job = jobs[row["repeat_id"]]
        folder = repeats.repeat._fit_directory(spec, job)
        actual = repeats.repeat._saved_repeat(job, folder, repeats.repeat.COUNTS)
        require(row["result_sha256"] == b.file_hash(folder / "result.json")
                and row["value"] == actual["value"] and row["seed"] == actual["seed"]
                and row["candidate_id"] == actual["candidate_id"], "Repeat summary and saved result differ")
        require(actual["matrix_sha256"] == input_manifest["matrix_sha256"][actual["candidate_id"]]
                and actual["target_sha256"] == input_manifest["target_sha256"], "Repeat input hash differs")
        key = (actual["candidate_id"], actual["seed"])
        require(key not in verified, "Duplicate repeat result")
        verified[key] = actual["value"]
    require(len(verified) == len(jobs), "Repeat summary omits a planned result")
    references = {155: primary["reference"]["value"],
                  **{row["seed"]: row["value"] for row in spec["historical_reference"]["rows"]}}
    require(set(references) == {155, 156, 157, 158}, "Four paired recipient seeds required")
    bank = []
    for item in private:
        row = rows[item["trial_id"]]
        require(row["qualified"] and row["selected_id"] == item["candidate_id"]
                and row["score"]["candidate_id"] == item["candidate_id"], "Outcome identifies another bank program")
        values = {155: row["score"]["value"],
                  **{seed: verified[(item["candidate_id"], seed)] for seed in (156, 157, 158)}}
        require(all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                    for value in [*values.values(), *references.values()]), "Nonfinite or out-of-bound outcome")
        bank.append(dict(id=item["id"], trial_id=item["trial_id"], candidate_id=item["candidate_id"],
                         values_by_seed={str(k): v for k, v in values.items()},
                         mean_miou=statistics.mean(values.values()),
                         mean_gain_points=100 * statistics.mean(values[seed] - references[seed] for seed in values)))
    return bank, references


def describe_selections(bank, judges):
    index = {row["id"]: row for row in bank}
    bank_mean = statistics.mean(row["mean_miou"] for row in bank)
    rows = []
    for wrapped in judges:
        result = wrapped["result"]
        response = result["judgment"]
        selected = response["selected_for_testing"]
        selected_mean = statistics.mean(index[identity]["mean_miou"] for identity in selected) if selected else None
        rows.append(dict(judge_number=result["judge_number"], abstain=response["abstain"],
            selected=selected, selected_count=len(selected), ranking=response["ranking"],
            selected_mean_miou=selected_mean, bank_mean_miou=bank_mean,
            selected_minus_bank_points=None if selected_mean is None else 100 * (selected_mean - bank_mean),
            random_same_size_expected_mean=None if not selected else bank_mean,
            reasoning=response["overall_reasoning"], source=wrapped["source"]))
    return rows


def analyze(config, primary_path, repeat_spec_path, repeat_summary_path):
    manifest, private, judges = frozen_judgments(config)
    bank, references = measured_bank(manifest, private, primary_path, repeat_spec_path, repeat_summary_path)
    return dict(schema=SCHEMA, status="complete", judge_count=3, bank_items=6, seeds=[155, 156, 157, 158],
        bank_manifest=b.pin(Path(config["output_dir"]) / "bank_manifest.json"),
        primary_collection=b.pin(primary_path), repeat_spec=b.pin(repeat_spec_path), repeat_summary=b.pin(repeat_summary_path),
        implementation=b.pin(__file__), bank=bank, reference_values_by_seed={str(k): v for k, v in references.items()},
        judge_comparisons=describe_selections(bank, judges),
        researcher_primary_results_already_inspected=True, judges_received_learner_outcomes=False,
        limits=["Post-primary diagnostic: the researcher knew early outcomes; the entire six-item bank was fixed and judges were blinded.",
                "The bank is small and contains related constructions; three fresh contexts do not establish calibrated reliability.",
                "Four learner seeds share one development cohort and are not independent generation or data replications.",
                "The random-shortlist reference is an arithmetic expectation, not an inferential test.",
                "All candidates were already fit; this diagnostic demonstrates no realized training-cost saving or search superiority."])


def markdown(result):
    lines = ["# Can input-only reasoning identify the more useful programs?", "",
        "**Purpose.** Compare three frozen, outcome-blinded judgments with the already measured contribution of all six supplied programs.", "",
        "**Scope.** This is a post-primary researcher diagnostic. All six programs were fixed; no outcome or policy identity was supplied to the judges. All utility values below average learner seeds155-158 on the same development cohort.", "",
        "| Anonymous item | Mean development mIoU | Mean change from paired recipient, points |",
        "| --- | ---: | ---: |"]
    for row in sorted(result["bank"], key=lambda x: x["id"]):
        lines.append(f"| {row['id']} | {100 * row['mean_miou']:.4f}% | {row['mean_gain_points']:+.4f} |")
    lines += ["", "| Judge | Shortlist | Mean mIoU | Difference from bank/random-shortlist expectation, points |",
              "| --- | --- | ---: | ---: |"]
    for row in result["judge_comparisons"]:
        value = "abstained/no shortlist" if row["selected_mean_miou"] is None else f"{100 * row['selected_mean_miou']:.4f}%"
        delta = "not applicable" if row["selected_minus_bank_points"] is None else f"{row['selected_minus_bank_points']:+.4f}"
        lines.append(f"| {row['judge_number']} | {', '.join(row['selected']) or 'none'} | {value} | {delta} |")
    lines += ["", "**Interpretation.** A shortlist above the bank mean is better than the arithmetic expectation of a uniformly sampled shortlist of the same size on this bank. It is not a significance test or proof that a new search policy saves training. All six programs had already been fit. Ties, abstention and contrary judgments remain recorded.", "",
              "**Limits.** Small related-feature bank, one development cohort, four learner seeds and three model contexts. Reasoned plausibility, correct relative judgment and dependable autonomous screening remain distinct claims.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgment-config", type=Path, required=True)
    parser.add_argument("--primary-collection", type=Path, required=True)
    parser.add_argument("--repeat-spec", type=Path, required=True)
    parser.add_argument("--repeat-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    require(args.output_dir.resolve().is_relative_to(b.REPO), "Judgment analysis output must stay in the improvement mirror")
    result = analyze(load(args.judgment_config), args.primary_collection, args.repeat_spec, args.repeat_summary)
    b.write_new(args.output_dir / "comparison.json", result)
    path = args.output_dir / "comparison.md"
    text = markdown(result)
    if path.exists():
        require(path.read_text(encoding="utf-8") == text, "Existing judgment comparison differs; preserve it")
    else:
        path.write_text(text, encoding="utf-8")
    print(json.dumps(dict(status="complete", bank_items=6, judges=3, new_learner_fits=0,
                          comparison=str(args.output_dir / "comparison.json")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
