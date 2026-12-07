"""Recover only the legacy fourth-fold outer refit using the failed run's saved state."""

import argparse
import ast
import gc
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import re
from shutil import copyfile
import sys


REPO = Path(__file__).resolve().parents[3]
THIS = Path(__file__).resolve()
FOLD = 4
REFERENCE_RUNNER_SHA = "971bcc4a784d9a14c94acf3806a832185abdf2385143191f2e4284336af2e1bc"
REFERENCE_EXTRACTOR_SHA = "8ffbc802738b1f7e32c2af8d0327641e3a6c2c951de3cf2a1ef670970b84d9b7"
COMPLETE_FOLD_FILES = ("feature_manifest.json", "fold_metrics.json", "inner_evals_result.json",
                       "expert_feature_cache.pkl", "lgbm_model.txt")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        result = sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def without_output(arguments):
    return {key: value for key, value in arguments.items() if key != "out_dir"}


def checked_inputs(failed_job, partial, output):
    entry = read_json(failed_job / "entry.json")
    resolved = read_json(failed_job / "resolved.json")
    status = read_json(failed_job / "status.json")
    stderr = (failed_job / "stderr.log").read_text(encoding="utf-8")
    require(status["id"] == resolved["id"] == "ashrae-paper-expert-four-fold"
            and status["status"] == "failed" and status["returncode"] == 1
            and "_ArrayMemoryError" in stderr and "band_center" in stderr,
            "Expected the original expert run stopped during fold-four feature preparation.")
    require(Path(resolved["cwd"]).resolve() == Path.cwd() == REPO
            and Path(resolved["python"]).resolve() == Path(sys.executable).resolve(),
            "Use the original job's working directory and energy interpreter.")
    require(partial.parent.parent == Path(resolved["args"]["--out_dir"]).resolve()
            and not (partial / "cv_summary.json").exists(), "Expected the incomplete native result from this job.")
    require(output.is_relative_to(REPO / "launch_runs") and not output.exists(),
            "Use a new, short result root beneath launch_runs.")
    require(not output.is_relative_to(partial.parent.parent) and not output.is_relative_to(failed_job),
            "Keep recovery outputs outside the original attempt.")

    inputs = {Path(record["path"]).name: record for record in resolved["input_artifacts"] if "snapshot" in record}
    preflight_input = inputs["legacy_four_fold_preflight.json"]
    preflight_path = Path(preflight_input["snapshot"]).resolve()
    require(digest(preflight_path) == preflight_input["sha256"], "Preflight snapshot differs from the original job.")
    preflight = read_json(preflight_path)
    require(preflight["status"] == "passed", "Original preflight did not pass.")
    running_packages = {name: metadata.version(name) for name in preflight["packages"]}
    require(running_packages == preflight["packages"] and sys.version == preflight["python_version"],
            "The energy software environment differs from the failed job's preflight.")

    runner = Path(entry["script"]).resolve()
    extractor = Path(entry["extractor"]).resolve()
    require(extractor.parent == failed_job / "inputs" and digest(extractor) == REFERENCE_EXTRACTOR_SHA,
            "Use the exact extractor snapshot executed by the failed job.")
    pinned_sources = {}
    for name in (runner.name, "supplementary_feature_expert.py", "supplementary_feature_registry.py", "utility.py"):
        item = inputs[name]
        path = (runner.parent / name).resolve()
        snapshot = Path(item["snapshot"]).resolve()
        require(path == Path(item["path"]).resolve() and digest(path) == digest(snapshot) == item["sha256"]
                == preflight["source_pins"][str(path)], f"Legacy source differs: {name}.")
        pinned_sources[name] = {"path": str(path), "snapshot": str(snapshot), "sha256": item["sha256"]}
    require(pinned_sources[runner.name]["sha256"] == REFERENCE_RUNNER_SHA, "Recovery slices require the pinned runner.")
    pinned_sources["extractor"] = {"snapshot": str(extractor), "sha256": REFERENCE_EXTRACTOR_SHA}

    args = read_json(partial / "train_args_and_params.json")
    archive = Path(preflight["reference_archive"]).resolve()
    archive_args = archive / "train_args_and_params.json"
    require(digest(archive_args) == preflight["reference_args_sha256"]
            and without_output(args) == without_output(read_json(archive_args)),
            "Saved scientific parameters differ from the historical archive.")
    require(Path(args["out_dir"]).resolve() == partial.parent.parent, "Partial output root does not match saved args.")
    data = Path(args["data_parquet"]).resolve()
    require(data == Path(preflight["dataset_path"]).resolve() == Path(resolved["args"]["--data_parquet"]).resolve(),
            "Input dataset path changed.")
    actual_inventory = {}
    for path in data.rglob("*.parquet"):
        stat = path.stat()
        actual_inventory[str(path.relative_to(data))] = (stat.st_size, stat.st_mtime_ns)
    expected_inventory = {row["path"]: (row["bytes"], row["mtime_ns"]) for row in preflight["dataset_files"]}
    require(actual_inventory == expected_inventory, "Parquet files differ from the pinned preflight inventory.")

    folds, copied = [], {}
    for number in range(1, FOLD + 1):
        name = f"fold_{number:02}"
        file_names = COMPLETE_FOLD_FILES if number < FOLD else ("inner_evals_result.json",)
        require({path.name for path in (partial / name).iterdir()} == set(file_names),
                f"Unexpected artifact set in {name}.")
        for file in file_names:
            path = partial / name / file
            copied[f"models/{name}/{file}"] = {"source": str(path), "sha256": digest(path)}
        for file in ("fold_metrics.json", "feature_manifest.json", "inner_evals_result.json"):
            path = archive / name / file
            require(digest(path) == preflight["reference_pins"][str(path)], f"Archive reference differs in {name}/{file}.")
        require(read_json(partial / name / "inner_evals_result.json") == read_json(archive / name / "inner_evals_result.json"),
                f"Completed inner curve differs in {name}.")
        if number < FOLD:
            fold = read_json(partial / name / "fold_metrics.json")
            archived_fold = read_json(archive / name / "fold_metrics.json")
            require(all(fold[key] == archived_fold[key] for key in ("fold_no", "best_iteration", "row_counts", "boundaries"))
                    and read_json(partial / name / "feature_manifest.json") == read_json(archive / name / "feature_manifest.json"),
                    f"Completed run metadata differs in {name}.")
            folds.append(fold)
        original_tb = partial.parent.parent / "tb_lgbm" / partial.name / name / "inner_tail"
        events = list(original_tb.glob("events.out.tfevents.*"))
        require(len(events) == 1, f"Expected one saved inner TensorBoard event for {name}.")
        copied[f"tb/{name}/inner_tail/{events[0].name}"] = {"source": str(events[0]), "sha256": digest(events[0])}

    timing, = re.findall(r"^\[Fold 4\] Stage 1 done in (\d+\.\d)s\s+best_iter=(\d+)\s*$",
                         (failed_job / "stdout.log").read_text(encoding="utf-8"), flags=re.MULTILINE)
    dt_inner, best = float(timing[0]), int(timing[1])
    expected_fold = read_json(archive / "fold_04/fold_metrics.json")
    expected_schema = read_json(archive / "fold_04/feature_manifest.json")
    require(best == expected_fold["best_iteration"] == expected_schema["best_iteration_from_inner_tail"],
            "The failed run's selected round does not match its verified reference curve.")
    preview = [output / ("models" if key.startswith("models/") else "tb_lgbm") / partial.name / key.split("/", 1)[1]
               for key in copied]
    require(max(len(str(path)) for path in preview) < 260,
            "Choose a shorter native output root to preserve Windows path compatibility.")
    arrow_fields = preflight["dataset_schema"].split("\n-- schema metadata --", 1)[0].splitlines()
    raw_columns = [field.split(": ", 1)[0] for field in arrow_fields]
    plan = {
        "mode": "plan",
        "failed_job": str(failed_job),
        "partial_model_dir": str(partial),
        "archive": str(archive),
        "output_root": str(output),
        "fold": FOLD,
        "operations": ["original dataset load and masks", "original fold-four outer stage",
                       "original four-fold summary using verified prior folds"],
        "best_iteration": best,
        "inner_seconds": dt_inner,
        "inner_seconds_source": "failed job stdout, recorded to 0.1 s",
        "prior_job_record_sha256": {name: digest(failed_job / name) for name in ("status.json", "entry.json", "resolved.json",
                                                                                "stdout.log", "stderr.log")},
        "preflight_sha256": digest(preflight_path),
        "source_pins": pinned_sources,
        "dataset": {"path": str(data), "preflight_inventory_sha256": preflight["input_inventory_sha256"],
                    "files": preflight["dataset_files"], "metadata_rows": preflight["dataset_metadata_rows"],
                    "raw_columns": raw_columns,
                    "checked": "exact path, byte size and modification time for every inventoried Parquet file"},
        "arguments": {**args, "out_dir": str(output)},
        "entry_argv": entry["argv"],
        "packages": running_packages,
        "python_version": sys.version,
        "interpreter": sys.executable,
        "recovery_adapter_sha256": digest(THIS),
        "saved_fold_summaries": folds,
        "expected_fold_schema": expected_schema,
        "expected_fold_windows": expected_fold["boundaries"],
        "expected_fold_counts": expected_fold["row_counts"],
        "byte_preserved_prior_artifacts": copied,
        "longest_preview_artifact_path": max(len(str(path)) for path in preview),
    }
    return plan


def load_runner(plan):
    source_record = plan["source_pins"]["train_tree_lgbm_registry_cv.py"]
    source, snapshot = Path(source_record["path"]), Path(source_record["snapshot"])
    contents = snapshot.read_bytes()
    require(sha256(contents).hexdigest() == source_record["sha256"], "Runner snapshot changed.")
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(source.parent))
    from launchers._entry import FeatureModuleFinder

    extractor = plan["source_pins"]["extractor"]["snapshot"]
    require("expert_feature_extractor" not in sys.modules, "Use a clean Python process for recovery.")
    sys.meta_path.insert(0, FeatureModuleFinder(extractor))
    trainer = {"__name__": "_ashrae_legacy_fold4", "__file__": str(source)}
    exec(compile(contents, str(source), "exec"), trainer)
    require(Path(sys.modules["expert_feature_extractor"].__file__).resolve() == Path(extractor).resolve(),
            "The runtime did not bind the saved extractor snapshot.")

    main, = [node for node in ast.parse(contents).body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    loop_index, = [i for i, node in enumerate(main.body) if isinstance(node, ast.For) and isinstance(node.iter, ast.Name)
                   and node.iter.id == "folds"]
    loop = main.body[loop_index]
    outer_index, = [i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
                    and any(isinstance(item, ast.Name) and item.id == "cache_path" for item in node.targets)]
    learner_index, = [i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
                      and any(isinstance(item, ast.Name) and item.id == "dtrain_outer" for item in node.targets)]
    blocks = {"setup": main.body[:loop_index], "outer_features": loop.body[outer_index:learner_index],
              "outer_learner": loop.body[learner_index:], "summary": main.body[loop_index + 1:]}
    compiled = {name: compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec") for name, nodes in blocks.items()}
    intervals = {name: [nodes[0].lineno, nodes[-1].end_lineno] for name, nodes in blocks.items()}
    return trainer, compiled, intervals


def parse_original_args(trainer, plan):
    argv = list(plan["entry_argv"])
    argv[argv.index("--out_dir") + 1] = plan["output_root"]
    old_argv = sys.argv
    try:
        sys.argv = [trainer["__file__"], *argv]
        args = trainer["parse_args"]()
    finally:
        sys.argv = old_argv
    require({**vars(args), "params": trainer["_lightgbm_params"](args)} == plan["arguments"],
            "Original argument parsing differs from the pinned recipe.")
    return args


def copy_verified(plan, model_dir, tb_dir):
    for name, record in plan["byte_preserved_prior_artifacts"].items():
        group, relpath = name.split("/", 1)
        target = (model_dir if group == "models" else tb_dir) / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), f"Recovery artifact already exists: {target}.")
        copyfile(Path(record["source"]), target)
        require(digest(target) == record["sha256"], f"Copied artifact has different bytes: {target}.")


def prepare_fourth_fold(trainer, code, plan, args):
    context = {**trainer, "parse_args": lambda: args}
    exec(code["setup"], context)
    require(list(context["df"].columns) == plan["dataset"]["raw_columns"]
            and len(context["df"]) == plan["dataset"]["metadata_rows"],
            "The reconstructed full input rows or column schema differ from the preflight.")
    fold = context["folds"][FOLD - 1]
    require(fold["boundaries"] == plan["expected_fold_windows"] and fold["row_counts"] == plan["expected_fold_counts"],
            "The reconstructed fold differs from the verified reference windows and counts.")
    context.update(fold=fold, fold_no=FOLD, best_iter=plan["best_iteration"], dt_inner=plan["inner_seconds"],
                   fold_dir=context["model_out_dir"] / "fold_04",
                   cv_fold_summaries=list(plan["saved_fold_summaries"]))
    copy_verified(plan, context["model_out_dir"], context["tb_dir"])
    context["fold_dir"].mkdir(parents=True, exist_ok=True)
    for name in ("df_min", "day_index", "folds"):
        context.pop(name)
    return context


def finish_fourth_fold(context, code, plan):
    gc.collect()
    exec(code["outer_features"], context)
    stage = context["outer_stage"]
    expected = plan["expected_fold_schema"]
    require(stage["feature_columns"] == expected["feature_columns"]
            and stage["cat_present"] == expected["categorical_columns"]
            and len(stage["X_fit"]) == plan["expected_fold_counts"]["outer_train"]
            and len(stage["X_eval"]) == plan["expected_fold_counts"]["outer_eval"],
            "Recovered matrix counts or ordered predictor schema differ from the verified reference.")
    del stage
    exec(code["outer_learner"], context)
    model_dir = context["model_out_dir"]
    schema = read_json(model_dir / "fold_04/feature_manifest.json")
    require(schema == plan["expected_fold_schema"], "Recovered fold-four predictor manifest differs from the verified schema.")
    context.pop("outer_stage")
    exec(code["summary"], context)
    return model_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-job", type=Path, required=True)
    parser.add_argument("--partial-model-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--run", action="store_true")
    options = parser.parse_args()
    failed_job = options.failed_job.resolve(strict=True)
    partial = options.partial_model_dir.resolve(strict=True)
    output = options.output_root.resolve()
    plan = checked_inputs(failed_job, partial, output)
    trainer, code, intervals = load_runner(plan)
    args = parse_original_args(trainer, plan)
    plan["original_runner_statement_lines"] = intervals
    if options.plan:
        summary = {key: plan[key] for key in ("mode", "failed_job", "partial_model_dir", "output_root", "fold", "operations",
                                              "best_iteration", "expected_fold_counts", "expected_fold_windows", "arguments",
                                              "longest_preview_artifact_path", "original_runner_statement_lines")}
        print(json.dumps(summary, indent=2))
        return

    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    write_json(output / "recovery_manifest.json", {**plan, "mode": "run", "started_at": started,
                                                  "recovery_command": [sys.executable, *sys.argv]})
    try:
        context = prepare_fourth_fold(trainer, code, plan, args)
        # The interrupted run had imported TensorBoard during its completed inner fits.
        from torch.utils.tensorboard import SummaryWriter

        require(SummaryWriter is not None, "The original TensorBoard dependency is unavailable.")
        print(f"[Recovery] Starting fold 4 outer feature preparation with {plan['best_iteration']} selected rounds.", flush=True)
        result = finish_fourth_fold(context, code, plan)
    except Exception as exc:
        write_json(output / "recovery_status.json", {"status": "failed", "started_at": started,
                   "finished_at": datetime.now(timezone.utc).isoformat(), "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json(output / "recovery_status.json", {"status": "completed", "started_at": started,
               "finished_at": datetime.now(timezone.utc).isoformat(), "model_dir": str(result),
               "cv_summary_sha256": digest(result / "cv_summary.json")})
    print(f"Recovered four-fold model directory: {result}", flush=True)


if __name__ == "__main__":
    main()
