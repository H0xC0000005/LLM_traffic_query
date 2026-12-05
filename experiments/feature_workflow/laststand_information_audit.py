"""Static information-boundary inventory; no extractor execution or utility reads."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


EXTERNAL_ROOTS = {"os", "sys", "pathlib", "socket", "requests", "http", "urllib",
                  "subprocess", "shutil", "pickle", "joblib", "pandas", "sklearn"}
EXTERNAL_FUNCTIONS = {"open", "eval", "exec", "compile", "__import__", "input"}
EXTERNAL_METHODS = {"load", "save", "savez", "savez_compressed", "fromfile", "tofile",
                    "memmap", "read_text", "read_bytes", "write_text", "write_bytes",
                    "read_csv", "read_parquet", "to_csv", "to_parquet", "urlopen"}
DISALLOWED_IDENTIFIERS = {"labels", "label", "targets", "target", "y_true", "y_train",
                          "scene_id", "scene_ids", "filename", "filepath", "dataset_root"}


def pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def inspect_source(path):
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    imports = []
    external = []
    identifiers = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
        elif isinstance(node, ast.Call):
            func = node.func
            if ((isinstance(func, ast.Name) and func.id in EXTERNAL_FUNCTIONS)
                    or (isinstance(func, ast.Attribute) and func.attr in EXTERNAL_METHODS)):
                external.append({"line": node.lineno, "expression": ast.unparse(node)[:250]})
        elif isinstance(node, ast.Name) and node.id in DISALLOWED_IDENTIFIERS:
            identifiers.append({"line": node.lineno, "name": node.id})
    external_imports = [name for name in imports if name.split(".")[0] in EXTERNAL_ROOTS]
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "extract_expert_features")
    args = [a.arg for a in function.args.args]
    keyword_args = [a.arg for a in function.args.kwonlyargs]
    aliases = {"query_indices"}

    def selector_value(node):
        if isinstance(node, ast.Name):
            return node.id in aliases
        if isinstance(node, ast.Subscript):
            return selector_value(node.value)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in {"int"} and node.args:
                return selector_value(node.args[0])
            if isinstance(func, ast.Attribute):
                if func.attr in {"astype", "copy", "reshape", "ravel"}:
                    return selector_value(func.value)
                if func.attr in {"asarray", "array", "ascontiguousarray"} and node.args:
                    return selector_value(node.args[0])
        return False

    for _ in range(8):
        before = set(aliases)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and selector_value(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.add(target.id)
        if before == aliases:
            break
    contexts = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in aliases:
            statement = node
            while statement in parents and not isinstance(statement, (ast.stmt, ast.comprehension)):
                statement = parents[statement]
            expression = ast.unparse(statement)
            if isinstance(statement, (ast.For, ast.If, ast.While)):
                expression = expression.split("\n")[0]
            contexts[(statement.lineno, expression[:350])] = True
    return {"source": pin(path), "imports": sorted(set(imports)),
            "signature": ast.unparse(function.args),
            "permitted_signature": args == ["points", "colors", "intensity", "query_indices"]
                and keyword_args == ["cache"] and function.args.vararg is None and function.args.kwarg is None,
            "external_import_hits": external_imports, "external_call_hits": external,
            "label_scene_file_identifier_hits": identifiers,
            "query_selector_aliases": sorted(aliases),
            "query_reference_contexts": [{"line": line, "expression": expression}
                for line, expression in sorted(contexts)],
            "analysis_limit": "Alias collection is deliberately simple and merges names across nested scopes. It is source-reading evidence, not a formal dataflow or security proof."}


def collect(study):
    study = Path(study).resolve()
    frozen = json.loads((study / "GENERATION_FREEZE.json").read_text(encoding="utf-8"))
    overrides = {}
    for path in sorted(study.glob("GENERATION_RESUME_MAP_*.json")):
        overrides.update(json.loads(path.read_text(encoding="utf-8")))
    rows = []
    for job in frozen["schedule"]:
        directory = Path(overrides.get(job["job_id"], {}).get("output_dir", job["output_dir"]))
        completion = directory / "COMPLETION.json"
        if not completion.exists():
            rows.append({"job_id": job["job_id"], "status": "not_complete"})
            continue
        done = json.loads(completion.read_text(encoding="utf-8"))
        result = inspect_source(done["extractor"]["path"])
        if result["source"] != done["extractor"]:
            raise ValueError("A completed source pin changed")
        resolved_inputs = [directory / "task_variables.yaml", directory / "prompt_templates.yaml"]
        learner_terms = sorted(set(re.findall(
            r"RF32|random.?forest|LightGBM|sklearn|n_estimators|max_features",
            "\n".join(path.read_text(encoding="utf-8") for path in resolved_inputs), re.IGNORECASE)))
        rows.append({"job_id": job["job_id"], "status": "static_inventory_complete",
                     "variant": job["variant"], "draw": job["draw"],
                     "current_learner_implementation_directly_disclosed": False,
                     "resolved_prompt_inputs": [pin(path) for path in resolved_inputs],
                     "learner_metadata_terms_in_resolved_inputs": learner_terms,
                     "historical_learner_metadata_admitted": job["variant"].endswith("cases"),
                     "explicit_historical_outcomes_admitted": job["variant"] == "outcome_cases",
                     **result})
    return {"schema_version": "laststand.static-information-audit.v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Only frozen generation sources/manifests and resolved prompt profiles read; no current-candidate labels, learner metrics or predictions, no execution and no API. Historical case metadata remains admitted exactly as frozen.",
            "legacy_manifest_field_interpretation": "current_task_outcomes_admitted=false means no new-candidate outcome feedback; it does not deny the historical same-task Urban outcomes explicitly admitted to outcome_cases.",
            "learner_disclosure_interpretation": "The ordinary and contrast prompt profiles disclose task/scenario/base meanings, without current learner implementation. Both case profiles additionally admit matched historical context, including RF32 and cohort/width metadata; the outcome profile adds the historical outcome/evaluation bundle. Historical metadata may indirectly describe the current learner family; these case profiles are not learner-information-free.",
            "programs": rows, "source": pin(__file__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = collect(args.study_root)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"complete_programs": sum(p["status"] == "static_inventory_complete" for p in value["programs"]),
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
