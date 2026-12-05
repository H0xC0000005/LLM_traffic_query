"""Post-hoc, zero-fit counterfactual of retaining the best after two checks.

The original shortlist-average analysis remains unchanged. This secondary
analysis selects only by seed155, then measures the selected item at156-158.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import statistics

from experiments.semanticurban import analyze_discovery_judgment as mean_analysis

b = mean_analysis.b
require = mean_analysis.require
load = mean_analysis.load
SCHEMA = "semanticurban.blinded-judgment-best-after-two.v1"


def retained(pair, index, references):
    require(len(pair) == 2 and len(set(pair)) == 2, "Each comparison needs exactly two distinct items")
    require(all(identity in index for identity in pair), "Unknown bank identity")
    # Ascending anonymous ID is the fixed tie-break; confirmation is never read here.
    selected = min(pair, key=lambda identity: (-index[identity]["values_by_seed"]["155"], identity))
    values = index[selected]["values_by_seed"]
    confirmation = statistics.mean(values[str(seed)] for seed in (156, 157, 158))
    reference = statistics.mean(references[str(seed)] for seed in (156, 157, 158))
    return dict(pair=sorted(pair), selected_id=selected,
                selected_trial=index[selected]["trial_id"],
                selected_candidate_id=index[selected]["candidate_id"],
                selection_seed155_miou=values["155"],
                confirmation_values_by_seed={str(seed): values[str(seed)] for seed in (156, 157, 158)},
                confirmation_mean_miou=confirmation,
                confirmation_gain_over_paired_rich_points=100 * (confirmation - reference))


def describe(bank, judges, references):
    index = {row["id"]: row for row in bank}
    require(len(bank) == len(index) == 6, "The fixed six-item bank is required")
    pairs = [retained(pair, index, references)
             for pair in itertools.combinations(sorted(index), 2)]
    require(len(pairs) == 15, "All fifteen unordered pairs must remain")
    expected = statistics.mean(row["confirmation_mean_miou"] for row in pairs)
    compared = []
    for row in judges:
        selected = row["selected"]
        if not selected:
            compared.append(dict(judge_number=row["judge_number"], status="abstained", selected=None))
            continue
        outcome = retained(selected, index, references)
        compared.append(dict(judge_number=row["judge_number"], status="complete", **outcome,
                             uniform_pair_expected_confirmation_miou=expected,
                             confirmation_minus_uniform_pair_points=100 * (outcome["confirmation_mean_miou"] - expected)))
    return dict(selection_seed=155, confirmation_seeds=[156, 157, 158],
                selection_rule="Larger seed155 mIoU within the frozen two-item shortlist; exact ties use ascending anonymous ID.",
                random_pair_count=15, random_pairs=pairs,
                uniform_pair_expected_confirmation_miou=expected,
                judge_comparisons=compared)


def analyze(config, primary, repeat_spec, repeat_summary, declaration):
    declared = load(declaration)
    require(declared.get("schema") == "semanticurban.best-after-two-posthoc-declaration.v1"
            and declared.get("post_hoc") is True
            and declared.get("selection_seed") == 155
            and declared.get("confirmation_seeds") == [156, 157, 158]
            and declared.get("uniform_pair_count") == 15
            and declared.get("researcher_primary_and_partial_repeat_knowledge") is True,
            "The explicit post-hoc declaration must precede this analysis")
    # This existing reader verifies all frozen judges before opening any outcomes.
    measured = mean_analysis.analyze(config, primary, repeat_spec, repeat_summary)
    result = describe(measured["bank"], measured["judge_comparisons"], measured["reference_values_by_seed"])
    return dict(schema=SCHEMA, status="complete", declaration=b.pin(declaration),
                implementation=b.pin(__file__), inputs=dict(
                    bank_manifest=measured["bank_manifest"], primary_collection=measured["primary_collection"],
                    repeat_spec=measured["repeat_spec"], repeat_summary=measured["repeat_summary"]),
                bank=measured["bank"], reference_values_by_seed=measured["reference_values_by_seed"],
                new_api_calls=0, new_learner_fits=0, **result,
                limitations=[
                    "Explicitly post-hoc: the researcher knew primary and partial-repeat outcomes before proposing this estimand.",
                    "Shortlists, bank and judges were already frozen; selection uses seed155 only, never confirmation values.",
                    "The fifteen-pair mean is the arithmetic expectation of a uniform pair followed by the same selection rule, not an inferential test.",
                    "No rich-reference fallback is added: this evaluates the retained program among the shortlisted two.",
                    "Learner seeds156-158 share the same observations and development labels; this is not unseen-scene generalization.",
                    "All programs were already trained: this counterfactual shows no realized cost saving.",
                    "Tied judge rankings and their original shortlist tie-break choices are retained without reinterpretation."])


def markdown(result):
    lines = ["# What would be retained after two learner checks?", "",
             "**Purpose.** Separately examine the quality of the program retained after checking two input-only nominations. The original analysis measures average usefulness per check; this one measures the retained result.", "",
             "**Post-hoc scope.** The researcher already knew primary and partial-repeat outcomes when this question was added. Each frozen shortlist is unchanged. Its larger seed155 result selects the program; only that program's seeds156-158 measure confirmation quality. All fifteen uniform pairs use exactly the same rule.", "",
             "| Judge | Frozen pair | Retained program | Confirmation mIoU | Gain over paired rich reference, points | Difference from uniform-pair expectation, points |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in result["judge_comparisons"]:
        if row["status"] != "complete":
            lines.append(f"| {row['judge_number']} | Abstained | — | — | — | — |")
        else:
            lines.append(f"| {row['judge_number']} | {', '.join(row['pair'])} | {row['selected_id']} ({row['selected_trial']}) | {100*row['confirmation_mean_miou']:.4f}% | {row['confirmation_gain_over_paired_rich_points']:+.4f} | {row['confirmation_minus_uniform_pair_points']:+.4f} |")
    lines += ["", f"The uniform-pair expectation is **{100*result['uniform_pair_expected_confirmation_miou']:.4f}%** after applying the same seed155 choice to all fifteen pairs. This is a descriptive arithmetic reference, not a statistical test.", "",
              "**Interpretation.** A shortlist can contain one weak candidate yet still retain a strong program after both are checked. That does not make its average test quality high, so both estimands matter. No actual screening was avoided; all programs had already been trained. These learner-seed confirmations reuse the development cohort and do not establish performance on new scenes.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgment-config", type=Path, required=True)
    parser.add_argument("--primary-collection", type=Path, required=True)
    parser.add_argument("--repeat-spec", type=Path, required=True)
    parser.add_argument("--repeat-summary", type=Path, required=True)
    parser.add_argument("--declaration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    require(args.output_dir.resolve().is_relative_to(b.REPO), "Output must stay in the improvement mirror")
    result = analyze(load(args.judgment_config), args.primary_collection, args.repeat_spec,
                     args.repeat_summary, args.declaration)
    b.write_new(args.output_dir / "comparison.json", result)
    report = args.output_dir / "comparison.md"
    text = markdown(result)
    if report.exists():
        require(report.read_text(encoding="utf-8") == text, "Existing report differs; preserve it")
    else:
        report.write_text(text, encoding="utf-8")
    print(json.dumps(dict(status="complete", pairs=15, new_learner_fits=0,
                         comparison=str(args.output_dir / "comparison.json")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
