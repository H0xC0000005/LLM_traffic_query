"""Recorded Urban roles: scene observations and feature meanings, never labels."""
from __future__ import annotations

import ast
from pathlib import Path

from .contracts import ContractValidationError
from .io_utils import load_yaml
from .semantic_llm import SemanticLLM
from .semantic_study_state import plain


INPUTS = {"points", "colors", "intensity", "query_indices"}


def urban_facts(profile_path):
    variables = load_yaml(Path(profile_path))["variables"]
    names = ("task_name", "general_prior", "scenario_prior", "scenario_instance",
             "feature_plan_prior", "expert_feature_function_contract", "assembler_function_contract")
    facts = {key:variables[key] for key in names if key in variables}
    facts["role_information_boundary"] = (
        "Only the development-revision controller receives admitted aggregate development results. "
        "Construction and ordinary realization receive no raw labels, learner predictions, scores, "
        "learner internals, scene identifiers or file paths. Public semantic class definitions and "
        "the admitted baseline meanings are task knowledge. Spatial state is observation-only and "
        "local to one complete scene; no target-derived or cross-scene fitted state is permitted.")
    return facts


def construction_view(record):
    """Keep the semantic decision while excluding private scene-file provenance."""
    if record is None:
        return None
    names = ("schema_version", "mode", "incoming_question_hash", "question_preserved",
             "preservation_rationale", "contrast", "selection", "feature_evidence_ids")
    result = {key:plain(record[key]) for key in names if key in record}
    result["probe_evidence"] = [
        {key:plain(item[key]) for key in ("kind", "summary", "evidence_id") if key in item}
        for item in record.get("probe_evidence", ())]
    return result


def validate_plan(plan):
    errors = []
    if not isinstance(plan, dict):
        raise ContractValidationError({"stage":"feature_plan", "errors":["Plan must be a mapping."]})
    required = ("operation", "summary", "drop_features", "declared_changed_features",
                "new_feature_blocks", "topics", "feature_plan")
    for name in required:
        if name not in plan:
            errors.append("Missing plan field: " + name)
    if plan.get("operation") not in {"add", "replace", "remove"}:
        errors.append("operation must be add, replace or remove.")
    if not isinstance(plan.get("summary"), str) or not plan["summary"].strip():
        errors.append("summary must explain the concrete semantic change.")
    for name in ("drop_features", "declared_changed_features", "topics"):
        value = plan.get(name)
        if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
            errors.append(name + " must be a list of nonempty names.")
    blocks = plan.get("new_feature_blocks")
    if not isinstance(blocks, list):
        errors.append("new_feature_blocks must be a list, including [] for removal-only changes.")
    else:
        for index, block in enumerate(blocks):
            prefix = f"new_feature_blocks[{index}]"
            if not isinstance(block, dict):
                errors.append(prefix + " must be a mapping.")
                continue
            for key in ("expert_id", "aspect", "feature_group_name"):
                if not isinstance(block.get(key), str) or not block[key].strip():
                    errors.append(prefix + "." + key + " must be nonempty text.")
            names = block.get("feature_names")
            dimensions = block.get("dimensions")
            if (not isinstance(names, list) or not names or any(not isinstance(x,str) or not x.strip() for x in names)
                    or len(names) != len(set(names))):
                errors.append(prefix + ".feature_names must contain unique nonempty names.")
            if not isinstance(dimensions, list) or any(not isinstance(x,dict) for x in dimensions):
                errors.append(prefix + ".dimensions must be a list of named output descriptions.")
            else:
                if [x.get("name") for x in dimensions] != names:
                    errors.append(prefix + ".dimensions must describe feature_names in the same order.")
                for dimension in dimensions:
                    for key in ("semantic_meaning", "unit", "expected_scale"):
                        if not isinstance(dimension.get(key), str) or not dimension[key].strip():
                            errors.append(prefix + ".dimensions." + key + " must be nonempty text.")
    feature_plan = plan.get("feature_plan", {})
    requirements = feature_plan.get("required_observables") if isinstance(feature_plan, dict) else None
    if not isinstance(requirements, list):
        errors.append("feature_plan.required_observables must be a list.")
    else:
        for index, item in enumerate(requirements):
            prefix = f"required_observables[{index}]"
            if not isinstance(item, dict):
                errors.append(prefix + " must be a mapping.")
                continue
            for key in ("name", "meaning", "unit", "fallback_if_missing"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    errors.append(prefix + "." + key + " must be nonempty text.")
            fields = item.get("source_fields")
            if (not isinstance(fields, list) or not fields or any(not isinstance(x, str) for x in fields)
                    or len(fields) != len(set(fields)) or set(fields).difference(INPUTS)):
                errors.append(prefix + ".source_fields must name only admitted scene arrays/query indices.")
            if item.get("availability") != "provided_scene":
                errors.append(prefix + ".availability must be provided_scene.")
            if item.get("state_kind") not in {"none", "scene_observation"}:
                errors.append(prefix + ".state_kind must be none or scene_observation; no label-fitted state.")
            if item.get("owner") not in {"caller", "extractor"}:
                errors.append(prefix + ".owner must be caller or extractor.")
    if errors:
        raise ContractValidationError({"stage":"feature_plan", "errors":errors})
    return {"stage":"feature_plan", "ok":True, "errors":[]}


def validate_code(code, plan):
    errors = []
    if code.get("required_inputs") != plan["feature_plan"]["required_observables"]:
        errors.append("required_inputs must reproduce the selected required_observables exactly.")
    source = code.get("change_code")
    if not isinstance(source, str) or not source.strip():
        errors.append("change_code must contain the complete numeric delta module.")
    else:
        try:
            tree = ast.parse(source)
        except SyntaxError as error:
            raise ContractValidationError({"stage":"expert_code", "errors":[
                "change_code contains invalid Python syntax at line " + str(error.lineno) + "."]}) from error
        if not any(isinstance(node, ast.FunctionDef) and node.name == "apply_feature_change" for node in tree.body):
            errors.append("Define apply_feature_change with the admitted scene-array interface.")
        allowed = {"numpy", "scipy", "math", "collections", "typing", "functools", "heapq"}
        external = {"open", "load", "loadtxt", "loadmat", "readsav", "save", "savez", "savetxt",
                    "fromfile", "tofile", "memmap", "DataSource", "ctypeslib", "io", "getenv",
                    "environ", "system", "popen", "mmread", "mmwrite", "netcdf_file"}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if getattr(node, "level", 0) or any(x.split(".")[0] not in allowed for x in imports):
                    errors.append("Use only the admitted numerical/standard-library imports.")
                if isinstance(node, ast.ImportFrom) and any(x.name in external or x.name == "*" for x in node.names):
                    errors.append("Generated code cannot import external-data or dynamic helpers.")
            if isinstance(node, ast.Attribute) and (node.attr in external or node.attr.startswith("__")
                    or node.attr.startswith("read_") or node.attr.startswith("to_") and node.attr != "to_numpy"):
                errors.append("Generated code cannot obtain external-data or introspection helpers.")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {
                        "open", "eval", "exec", "__import__", "compile", "getattr", "globals", "locals", "vars"}:
                    errors.append("Generated code cannot access external execution or files.")
                if isinstance(node.func, ast.Attribute) and (node.func.attr.startswith("read_")
                        or node.func.attr in {"load", "loadtxt", "save", "savetxt", "fromfile", "tofile"}):
                    errors.append("Generated code cannot load or save external data.")
    if errors:
        raise ContractValidationError({"stage":"expert_code", "errors":list(dict.fromkeys(errors))})
    return {"stage":"expert_code", "ok":True, "errors":[]}


class UrbanSemanticLLM(SemanticLLM):
    def __init__(self, directory, profile_path, *, model="gpt-6.1-sol"):
        super().__init__(directory, profile_path, model=model)
        self.facts = urban_facts(profile_path)

    def realization_plan(self, name, request, *, construction_result=None, technical_issues=None):
        payload = request.to_dict()
        if construction_result is not None:
            payload["selected_construction"] = construction_view(construction_result)
        if technical_issues is not None:
            payload["technical_issues"] = list(technical_issues)
        instruction = """Plan one concrete Urban feature intervention prospectively, without learner outcomes.
Use the task's baseline meanings and the complete incumbent. If selected_construction
is supplied, preserve its selected meaning, actual support conditions and incoming
question. Explicit observations do not certify predictive usefulness or physical truth.
The full scene contains XYZ metres, RGB0..255 and recorded intensity. Query positions
give alignment, never identity predictors. All spatial state must derive only from
the current scene. Labels, scene identities, files, predictions and scores are absent.
Use physically interpretable scales, honest reference assumptions and documented
finite fallback/support outputs when observations are insufficient. Do not claim an
unobserved physical quantity merely because a proxy can be calculated.
The deterministic assembler preserves parent code and unrelated outputs. The delta
receives the frozen parent's canonical float32 supplementary matrix for these exact
queries and a separate scene-local cache. Add, replace or retire relationships/topics
when the requested contrast warrants it; no fixed width or topic count is required.
Keep whole-scene spatial computation practical: reusable observation structures,
bounded query batches and intermediate storage, NumPy/SciPy, one worker. Do not scan
all scene points separately for every query when a spatial index/voxel structure fits.
Return YAML ONLY:
operation: add | replace | remove
summary: <what changes and why>
drop_features: [old names removed completely]
declared_changed_features: [ALL old/new outputs intentionally removed/replaced/added]
new_feature_blocks: [new/replacement mapping blocks only; expert_id, aspect,
  feature_group_name, feature_names, dimensions; each dimension has name,
  semantic_meaning, unit, expected_scale]
topics: [final semantic responsibilities including retained ones]
feature_plan: {responsible_topic_application: <meaning>, computation_strategy: <logic>,
  expected_outputs: [<named descriptions>], required_observables: [<requirements>]}
Each requirement has name, meaning, unit, source_fields (only points/colors/intensity/
query_indices), availability: provided_scene, state_kind: none | scene_observation,
owner: caller | extractor, fallback_if_missing: <honest finite fallback>.
No extra caller context binding or training-fitted state is available. Use [] for
empty lists, never null. No downstream score-based choice is made by this role.
"""
        return self.ask(name, instruction, payload)

    def synthesize_delta(self, name, payload):
        instruction = """Implement exactly this selected Urban plan, with no task outcomes or external data.
Return YAML ONLY: change_code: | <complete Python>; required_inputs: <exact copy of
selected required_observables>; implementation_notes: <meaning/support/cache account>.
Define apply_feature_change(points, colors, intensity, query_indices, parent_features,
*, cache) returning the FULL final supplementary matrix in final_feature_names order.
Return a finite real NumPy array of shape(Q,D), including(0,D) for empty queries.
Parent outputs are canonical float32. Preserve every unrelated parent's exact values
and positions. Change only declared names. Query order may reverse, duplicate or
split across calls; cache=None is handled by the wrapper and scene caches are separate.
Scene arrays and query indices are read-only. Do not mutate them, use identity as a
predictor, fit labels, read files/network/environment/clocks, or infer scene identity.
Only NumPy/SciPy and numerical standard-library imports are admitted. Use workers=1
for spatial queries. Build observation-only reusable spatial structures once per scene;
bound batches and intermediate arrays. A scene can contain millions of points.
Document any voxelization, bounded-neighbor or fallback assumption in the plan; do not
silently change the reference or support to achieve speed. Do not emit NaN/Inf or turn
unavailable physical evidence into a falsely measured quantity. No known winning
formula or learner internals are supplied: realize this prospective plan faithfully.
"""
        return self.ask(name, instruction, payload)
