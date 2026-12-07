"""Bind one corrected design to canonical runtime and observation-statistics evidence."""
from pathlib import Path
import argparse
import ast
import json
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow import laststand_shortlist as shortlist
import formed_jobs

STUDY = Path(__file__).resolve().parent.parent
URBAN = STUDY / "urban"
VARIANTS = {"ordinary", "contrast", "semantic_cases", "outcome_cases"}


def key_for(variant, draw):
    if variant not in VARIANTS or draw not in (1, 2, 3):
        raise ValueError("Use one frozen recipe/draw identity.")
    return f"{variant}_draw{draw:02d}"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def path_independent(source):
    forbidden = {"__file__", "__name__", "__package__", "__spec__", "globals", "locals", "eval", "exec"}
    return not any(isinstance(node, ast.Name) and node.id in forbidden
                   for node in ast.walk(ast.parse(Path(source).read_text(encoding="utf-8-sig"))))


def prepare(variant, draw, correction_dir):
    key = key_for(variant, draw)
    completion_path = Path(correction_dir).resolve(strict=True) / "COMPLETION.json"
    completion = read(completion_path)
    if completion["status"] != "one_correction_complete":
        raise ValueError("Correction must finish before qualification is planned.")
    source, mapping = completion["extractor"], completion["mapping"]
    corrections_path = completion_path.parent / "expert_corrections.yaml"
    corrections_pin = evaluate.pin(corrections_path)
    evaluate.checked(source)
    evaluate.checked(mapping)
    lineage = shortlist.check_lineage(STUDY, {"variant": variant, "draw": draw, "correction": str(completion_path)})
    old_receipt_path = URBAN / (key + "_statistics_receipt.json")
    old_receipt = read(old_receipt_path)
    old = evaluate.load_plan(evaluate.checked(old_receipt["formed_plan"]))
    old_arm = old["arms"][0]
    proposed = evaluate._arm_record({"id": key + "_corrected", "kind": "generated",
                                     "source": source["path"], "source_sha256": source["sha256"],
                                     "mapping": mapping["path"], "mapping_sha256": mapping["sha256"]})
    if len(proposed["addition_columns"]) != completion["total_supplementary_columns"]:
        raise ValueError("Corrected completion dimensions differ from its mapping.")
    same = (source["sha256"] == old_arm["source_record"]["sha256"]
            and evaluate.checked(source).read_bytes() == evaluate.checked(old_arm["source_record"]).read_bytes()
            and proposed["feature_id"] == old_arm["feature_id"]
            and path_independent(source["path"]))
    if same:
        custom = [sys.executable, str(Path(__file__)), "reuse-qualification", "--variant", variant, "--draw", str(draw)]
    else:
        custom = [sys.executable, str(URBAN / 'qualify_generated.py'),
                  '--plan', str(ROOT / 'launch_runs/laststand_urban/corrected' / key / 'plan.json'),
                  '--arm', key + '_corrected', '--receipt', str(URBAN / (key + '_corrected_qualification.json')),
                  '--formed-plan', old_receipt['formed_plan']['path'], '--corrections', str(corrections_path)]
    jobs = formed_jobs.prepare(key, completion_path.parent, source["sha256"], mapping["sha256"],
                               role="corrected", source_path=source["path"], mapping_path=mapping["path"],
                               qualification_argv=custom)
    new = evaluate.load_plan(evaluate.checked(jobs["plan"]))
    for field in ("manifest", "dataset_root", "source_pins", "versions", "full_scene_context"):
        if new[field] != old[field]:
            raise ValueError("Corrected comparison inputs or evaluator differ from formation.")
    context = {"variant": variant, "draw": draw, "candidate_id": key,
               "correction": evaluate.pin(completion_path), "correction_manifest": lineage,
               "expert_corrections": corrections_pin,
               "old_statistics_receipt": evaluate.pin(old_receipt_path),
               "old_plan": old_receipt["formed_plan"], "corrected_plan": jobs["plan"],
               "reuse_mode": "exact_source_feature_input_equivalence" if same else "independent_corrected_program",
               "source_unchanged": same, "labels_opened": False, "learner_fits": 0, "utility_obtained": False}
    write_once(URBAN / (key + "_corrected_context.json"), context)
    queue_path = URBAN / (key + '_corrected_queue.json')
    write_once(queue_path, {'jobs': [jobs['jobs']['qualify'], jobs['jobs']['stats']],
                            'status': str(URBAN / (key + '_CORRECTED_STATUS.json')),
                            'stop_file': new['stop_file'],
                            'yield_file': str(STUDY / 'CORRECTED_WORK_YIELD_REQUESTED')})
    return {"context": str(URBAN / (key + "_corrected_context.json")), **jobs,
            "queue": str(queue_path), "reuse_mode": context["reuse_mode"]}


def reuse_qualification(variant, draw):
    key = key_for(variant, draw)
    context = read(URBAN / (key + "_corrected_context.json"))
    if context["reuse_mode"] != "exact_source_feature_input_equivalence":
        raise ValueError("Changed programs require actual corrected runtime qualification.")
    evaluate.checked(context["correction"])
    evaluate.checked(context["correction_manifest"])
    old = evaluate.load_plan(evaluate.checked(context["old_plan"]))
    new = evaluate.load_plan(evaluate.checked(context["corrected_plan"]))
    evaluate.check_stop(new)
    old_arm, arm = old["arms"][0], new["arms"][0]
    if (old_arm["feature_id"] != arm["feature_id"]
            or evaluate.checked(old_arm["source_record"]).read_bytes() != evaluate.checked(arm["source_record"]).read_bytes()
            or not path_independent(arm["source_record"]["path"])):
        raise ValueError("Exact code/feature equivalence no longer holds.")
    for field in ("manifest", "dataset_root", "source_pins", "versions", "full_scene_context"):
        if old[field] != new[field]:
            raise ValueError("Input/evaluator identity changed during correction.")
    old_receipt = read(evaluate.checked(context["old_statistics_receipt"]))
    decisions = yaml.safe_load(evaluate.checked(context['expert_corrections']).read_text(encoding='utf-8-sig'))
    old_qualification = read(evaluate.checked(old_receipt["qualification"]))
    if (old_qualification["status"] != "passed" or old_qualification["source"] != old_arm["source_record"]
            or old_qualification["mapping"] != old_arm["mapping_record"]
            or old_qualification["labels_opened"] is not False or old_qualification["learner_fits"]):
        raise ValueError("The original source lacks matching target-free runtime qualification.")
    manifest = read(evaluate.checked(new["manifest"]))
    pages = []
    for row in manifest["score"]:
        evaluate.check_stop(new)
        scene = evaluate.load_scene(new["dataset_root"], row["scene_id"])
        observations = evaluate.scene_observations(scene)
        for provider in (evaluate._base_arm(), arm):
            metadata = evaluate.page_metadata(new, provider, "score", row, observations)
            path = evaluate.page_path(new, metadata)
            ids = np.asarray(row["point_indices"], dtype="<i8")
            # A missing/different page is not silently recomputed under an equivalence claim.
            values = evaluate.read_page(path, metadata, ids)
            pages.append({"page": evaluate.pin(path), "feature_id": provider["feature_id"],
                          "queries": len(ids), "matrix_sha256": evaluate.array_hash(values)})
    proof = {"status": "passed", "mode": context["reuse_mode"],
             "old_plan": context["old_plan"], "corrected_plan": context["corrected_plan"],
             "old_source": old_arm["source_record"], "corrected_source": arm["source_record"],
             "old_mapping": old_arm["mapping_record"], "corrected_mapping": arm["mapping_record"],
             "columns_and_order_identical": True, "source_bytes_identical": True,
             "module_path_independent": True, "fixed_observation_pages_verified": pages,
             "validation_queries": new["score_points"], "extractor_executions": 0,
             "labels_opened": False, "learner_fits": 0, "utility_obtained": False,
             "script_sha256": evaluate.file_sha256(Path(__file__))}
    proof['source_review'] = evaluate.pin(Path(context['correction']['path']).parent / 'SOURCE_REVIEW.json')
    proof_path = URBAN / (key + "_corrected_reuse_proof.json")
    write_once(proof_path, proof)
    qualification = {**old_qualification, "plan_id": new["plan_id"], "arm": arm["id"],
                     "source": arm["source_record"], "mapping": arm["mapping_record"],
                     "original_runtime_script_sha256": old_qualification["script_sha256"],
                     "script_sha256": evaluate.file_sha256(Path(__file__)),
                     "qualification_basis": "Exact source, feature and observation-input equivalence; original runtime checks retained without extractor reexecution.",
                     "unchanged_owner_comparison": {
                         "status": "passed", "basis": "Exact source/feature/input equivalence, no extractor executions.",
                         "no_change_owners": [owner for owner, record in decisions.items() if record['correction_decision'] == 'no_change'],
                         "max_absolute_difference": 0.0, "corrections": context['expert_corrections']},
                     "reused_qualification": old_receipt["qualification"], "reuse_proof": evaluate.pin(proof_path)}
    write_once(URBAN / (key + "_corrected_qualification.json"), qualification)
    return {"status": "passed", "reuse_proof": str(proof_path), "extractor_executions": 0}


def finalize(variant, draw):
    key = key_for(variant, draw)
    context = read(URBAN / (key + "_corrected_context.json"))
    receipt = formed_jobs.finalize(key, role="corrected")
    completion = read(evaluate.checked(context["correction"]))
    review_path = Path(context['correction']['path']).parent / 'SOURCE_REVIEW.json'
    review = read(review_path)
    if (review['completion'] != context['correction'] or review['after_source'] != completion['extractor']
            or review['after_mapping'] != completion['mapping']):
        raise ValueError('Source/meaning audit does not bind these canonical corrected artifacts.')
    paths = {"source": completion["extractor"]["path"], "mapping": completion["mapping"]["path"],
             "statistics": receipt["statistics"]["path"], "qualification": receipt["qualification"]["path"],
             "correction": context["correction"]["path"], "statistics_receipt": receipt["receipt"]}
    files = {name: evaluate.pin(path) for name, path in paths.items()}
    entry = {"candidate_id": key, "variant": variant, "draw": draw, "status": "corrected_qualified",
             **paths, "source_review": evaluate.pin(review_path),
             "expected_sha256": {name: pin["sha256"] for name, pin in files.items()}}
    shortlist.check_lineage(STUDY, entry)
    shortlist.check_candidate(entry, files)
    output = URBAN / "corrected" / (key + "_candidate_manifest_entry.json")
    write_once(output, entry)
    return {"entry": str(output), "reuse_mode": context["reuse_mode"], **entry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "reuse-qualification", "finalize"))
    parser.add_argument("--variant", required=True)
    parser.add_argument("--draw", required=True, type=int)
    parser.add_argument("--correction-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        if not args.correction_dir:
            parser.error("prepare requires a completed correction directory")
        result = prepare(args.variant, args.draw, args.correction_dir)
    elif args.stage == "reuse-qualification":
        result = reuse_qualification(args.variant, args.draw)
    else:
        result = finalize(args.variant, args.draw)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
