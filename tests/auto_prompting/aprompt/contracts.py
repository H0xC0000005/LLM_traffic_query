"""Opt-in checks for declared information rights and realization metadata.

These checks validate declarations and routing. They do not prove that arbitrary
generated Python implements its declared semantics; task-side behavioral
qualification remains necessary and must also be applied to reference recipes.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from copy import deepcopy
import re
from typing import Any


SCHEMA_VERSION = "aprompt.information_contract.v1"
AVAILABILITY = {"same_row", "provided_context", "chronological_history", "training_fit_only"}
STATE_KINDS = {"none", "history", "training_fitted"}
OWNERS = {"caller", "extractor"}
CONTEXT_KINDS = {"calendar", "weather"}
WEATHER_COLUMNS = {
    "air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr",
    "sea_level_pressure", "wind_direction", "wind_speed",
}
REQUIREMENT_FIELDS = (
    "name", "meaning", "unit", "source_fields", "availability", "state_kind",
    "owner", "fallback_if_missing",
)
LIMIT = (
    "Declaration/schema agreement is not proof of generated-program semantics; "
    "qualify the realized function on task-side behavioral cases."
)


class ContractValidationError(ValueError):
    def __init__(self, report: dict[str, Any]):
        self.report = report
        self.stage = report["stage"]
        # These reports are produced by the static metadata validators, rather
        # than generated-program execution. Only their bounded diagnostics may
        # cross the repair boundary; arbitrary execution messages remain private.
        self.safe_issues = tuple(
            issue.replace("\r", " ").replace("\n", " ")[:2048]
            for issue in report["errors"][:16] if isinstance(issue, str)
        ) if self.stage in {"feature_plan", "expert_code"} else ()
        super().__init__(f"{report['stage']}: " + "; ".join(report["errors"]))


def _report(stage: str, errors: list[str], warnings: list[str] | None = None) -> dict[str, Any]:
    return {"stage": stage, "ok": not errors, "errors": errors,
            "warnings": warnings or [], "limits": [LIMIT]}


def _unit(value: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", value.lower())
    aliases = {
        "celsius": "degc", "degreecelsius": "degc", "degreescelsius": "degc",
        "degreec": "degc", "degreesc": "degc", "c": "degc",
        "fahrenheit": "degf", "degreesfahrenheit": "degf", "f": "degf",
        "kelvin": "k", "meterpersecond": "ms", "meterspersecond": "ms",
        "metrepersecond": "ms", "metrespersecond": "ms",
        "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
        "hectopascal": "hpa", "hectopascals": "hpa", "millibar": "hpa", "millibars": "hpa",
        "degrees": "degree", "bool": "boolean", "categorical": "category",
        "sqft": "squarefoot", "squarefeet": "squarefoot", "years": "year",
        "kilowatthour": "kwh", "kilowatthours": "kwh",
        "log1pkwhequivalent": "log1pkwh",
    }
    return aliases.get(key, key)


def _check_unit(actual: Any, expected: Any, where: str, errors: list[str], warnings: list[str]) -> None:
    if not isinstance(actual, str) or not actual.strip():
        errors.append(f"{where}: unit must be a nonempty string.")
        return
    if not isinstance(expected, str) or not expected.strip() or _unit(actual) == _unit(expected):
        return
    known = {"degc", "degf", "k", "ms", "mm", "hpa", "degree", "squarefoot", "year",
             "count", "category", "boolean", "timestamp", "kwh", "log1pkwh"}
    if _unit(actual) in known and _unit(expected) in known:
        errors.append(f"{where}: declared unit {actual!r} conflicts with admitted unit {expected!r}.")
    else:
        warnings.append(f"{where}: unit wording {actual!r} versus {expected!r} needs qualification.")


def validate_information_contract(contract: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(contract, Mapping):
        return _report("information_contract", ["Information contract must be a mapping."])
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}.")
    names = contract.get("permitted_inputs")
    if (not isinstance(names, list) or not names
            or any(not isinstance(n, str) or not n.strip() for n in names)):
        errors.append("permitted_inputs must be a nonempty list of names.")
        names = []
    elif len(names) != len(set(names)):
        errors.append("permitted_inputs must not repeat names.")
    fields = contract.get("fields")
    if not isinstance(fields, Mapping):
        errors.append("fields must describe the admitted inputs.")
        fields = {}
    for name in names:
        field = fields.get(name)
        if not isinstance(field, Mapping):
            errors.append(f"{name}: missing field description.")
            continue
        for key in ("meaning", "unit"):
            if not isinstance(field.get(key), str) or not field[key].strip():
                errors.append(f"{name}: {key} must be a nonempty string.")
        allowed = field.get("allowed_availability")
        if (not isinstance(allowed, list) or not allowed
                or any(not isinstance(value, str) for value in allowed)
                or set(allowed).difference(AVAILABILITY)):
            errors.append(f"{name}: allowed_availability must use the declared availability classes.")
    target = contract.get("target")
    if target is not None:
        if not isinstance(target, Mapping) or target.get("name") not in names:
            errors.append("target must identify an admitted training-only input.")
        else:
            if target.get("fit_only") is not True:
                errors.append("target.fit_only must be true.")
            field = fields.get(target["name"], {})
            if not isinstance(field, Mapping):
                field = {}
            if field.get("allowed_availability") != ["training_fit_only"]:
                errors.append("The target is available only during training fit.")
    return _report("information_contract", errors)


def _field(contract: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    fields = contract["fields"]
    if name in contract["permitted_inputs"]:
        return fields.get(name)
    # A supplied scene/simulator object can explicitly admit queryable members.
    root = name.split(".", 1)[0]
    field = fields.get(root)
    if root in contract["permitted_inputs"] and isinstance(field, Mapping) and field.get("queryable") is True:
        return field
    return None


def _context_binding(item: Mapping[str, Any], contract: Mapping[str, Any], where: str,
                     errors: list[str], warnings: list[str]) -> Mapping[str, Any] | None:
    """Validate caller provisioning declarations, without inferring them from prose."""
    binding = item.get("binding")
    external = item.get("owner") == "caller" and item.get("availability") == "provided_context"
    if binding is None:
        if external:
            warnings.append(
                f"{where}: runtime provider unresolved: caller-provided context has no machine-readable binding. "
                "A separately qualified explicit artifact binding remains possible."
            )
        return None
    if not external:
        errors.append(f"{where}: a runtime binding is only valid for caller-owned provided_context.")
    if not isinstance(binding, Mapping):
        errors.append(f"{where}: binding must be a mapping or null.")
        return None
    required = {"kind", "cache_path", "format", "columns"}
    if set(binding) != required:
        errors.append(f"{where}: binding must contain exactly kind, cache_path, format and columns.")
    kind = binding.get("kind")
    if not isinstance(kind, str) or kind not in CONTEXT_KINDS:
        errors.append(f"{where}: binding.kind must be calendar or weather.")
    if binding.get("format") != "dataframe":
        errors.append(f"{where}: binding.format must be dataframe.")
    path = binding.get("cache_path")
    valid_path = isinstance(path, list) and bool(path) and all(isinstance(key, str) and key.strip() for key in path)
    if not valid_path:
        errors.append(f"{where}: binding.cache_path must be a nonempty ordered list of literal nonempty keys.")
    columns = binding.get("columns")
    if (not isinstance(columns, list) or not columns
            or any(not isinstance(column, str) or not column.strip() for column in columns)
            or len(set(columns)) != len(columns)):
        errors.append(f"{where}: binding.columns must be distinct canonical source-field names.")
        return None
    sources = item.get("source_fields")
    if not isinstance(sources, list) or any(not isinstance(value, str) for value in sources) or set(columns) != set(sources):
        errors.append(f"{where}: binding.columns must match its declared source_fields exactly.")
    target = (contract.get("target") or {}).get("name")
    for column in columns:
        if column == target:
            errors.append(f"{where}: a runtime context binding cannot include the target.")
        if column not in contract["permitted_inputs"]:
            errors.append(f"{where}: binding column {column!r} is outside canonical admitted inputs.")
            continue
        field = contract["fields"].get(column, {})
        if "provided_context" not in field.get("allowed_availability", []):
            errors.append(f"{where}: binding column {column!r} is not admitted as provided_context.")
    if kind == "calendar" and not {"timestamp", "IsHoliday"}.issubset(columns):
        errors.append(f"{where}: calendar dataframe bindings require timestamp and IsHoliday.")
    if kind == "calendar" and set(columns).difference({"timestamp", "IsHoliday", "site_id"}):
        errors.append(f"{where}: calendar dataframe bindings permit only timestamp, IsHoliday and optional site_id.")
    if kind == "weather" and (not {"timestamp", "site_id"}.issubset(columns)
                              or not WEATHER_COLUMNS.intersection(columns)):
        errors.append(f"{where}: weather dataframe bindings require timestamp, site_id and an admitted weather measurement.")
    if kind == "weather" and set(columns).difference({"timestamp", "site_id"} | WEATHER_COLUMNS):
        errors.append(f"{where}: weather dataframe bindings permit only timestamp, site_id and canonical weather measurements.")
    common = contract.get("provided_context_interface", {})
    if valid_path and isinstance(common, Mapping):
        path_tuple = tuple(path)
        for name, supplied in common.items():
            supplied_path = supplied.get("cache_path") if isinstance(supplied, Mapping) else None
            if (not isinstance(supplied_path, list) or not supplied_path
                    or any(not isinstance(key, str) for key in supplied_path)):
                continue
            supplied_tuple = tuple(supplied_path)
            shared = min(len(path_tuple), len(supplied_tuple))
            if path_tuple[:shared] == supplied_tuple[:shared] and (
                path_tuple != supplied_tuple or not _same_context_binding(binding, supplied)
            ):
                errors.append(
                    f"{where}: binding conflicts with the supplied common {name!r} path/schema; "
                    "retain that complete table schema or declare a distinct nonoverlapping path."
                )
    return binding if valid_path else None


def _binding_conflicts(bindings: list[tuple[str, Mapping[str, Any]]], errors: list[str]) -> None:
    for index, (name, binding) in enumerate(bindings):
        path = tuple(binding["cache_path"])
        for other_name, other in bindings[:index]:
            other_path = tuple(other["cache_path"])
            shared = min(len(path), len(other_path))
            if path[:shared] != other_path[:shared]:
                continue
            if path == other_path and _same_context_binding(binding, other):
                continue
            errors.append(f"{name} and {other_name}: conflicting runtime context cache paths.")


def _same_context_binding(actual: Any, expected: Any) -> bool:
    if not isinstance(actual, Mapping) or not isinstance(expected, Mapping):
        return actual == expected
    for key in ("kind", "cache_path", "format"):
        if actual.get(key) != expected.get(key):
            return False
    left, right = actual.get("columns"), expected.get("columns")
    return (isinstance(left, list) and isinstance(right, list)
            and sorted(left, key=str) == sorted(right, key=str))


def _preserve_context_binding(item: Mapping[str, Any], previous: Mapping[str, Any], where: str,
                              errors: list[str], warnings: list[str]) -> None:
    if previous.get("binding") is not None:
        if not _same_context_binding(item.get("binding"), previous["binding"]):
            errors.append(f"{where}: typed runtime context binding differs from or loses the prior declaration.")
    elif item.get("binding") is not None:
        warnings.append(
            f"{where}: runtime context binding was added after the prior plan/code; "
            "record the explicit integration and qualify it on task-side cases."
        )


def _requirements(items: Any, contract: Mapping[str, Any], where: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(items, list):
        return [f"{where} must be a list."], warnings
    names: set[str] = set()
    context_bindings: list[tuple[str, Mapping[str, Any]]] = []
    target_name = (contract.get("target") or {}).get("name")
    for index, item in enumerate(items):
        at = f"{where}[{index}]"
        if not isinstance(item, Mapping):
            errors.append(f"{at} must be a mapping.")
            continue
        missing = [key for key in REQUIREMENT_FIELDS if key not in item]
        if missing:
            errors.append(f"{at} lacks contract fields: {missing}.")
            continue
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            errors.append(f"{at}: name must be a unique nonempty string.")
        else:
            names.add(name)
        if not isinstance(item["meaning"], str) or not item["meaning"].strip():
            errors.append(f"{at}: meaning must be a nonempty string.")
        if not isinstance(item["unit"], str) or not item["unit"].strip():
            errors.append(f"{at}: unit must be a nonempty string.")
        sources = item["source_fields"]
        if (not isinstance(sources, list) or any(not isinstance(n, str) for n in sources)
                or len(sources) != len(set(sources))):
            errors.append(f"{at}: source_fields must be unique input names.")
            continue
        if not sources and item.get("availability_class") != "default_parameter":
            errors.append(f"{at}: non-default observables need explicit source_fields.")
        if not isinstance(item["availability"], str) or item["availability"] not in AVAILABILITY:
            errors.append(f"{at}: unknown availability class.")
        if not isinstance(item["state_kind"], str) or item["state_kind"] not in STATE_KINDS:
            errors.append(f"{at}: unknown state_kind.")
        if not isinstance(item["owner"], str) or item["owner"] not in OWNERS:
            errors.append(f"{at}: owner must be caller or extractor.")
        if item["fallback_if_missing"] is not None and not isinstance(item["fallback_if_missing"], str):
            errors.append(f"{at}: fallback_if_missing must be text or null.")
        for source in sources:
            field = _field(contract, source)
            if field is None:
                errors.append(f"{at}: source {source!r} is outside the admitted input view.")
                continue
            allowed = field.get("allowed_availability", [])
            # Restricting an otherwise admitted observation to fitting is safe.
            if item["availability"] not in allowed and item["availability"] != "training_fit_only":
                errors.append(f"{at}: {source!r} is not admitted as {item['availability']!r}.")
            if name == source and len(sources) == 1:
                _check_unit(item["unit"], field.get("unit"), at, errors, warnings)
        if target_name in sources:
            if item["availability"] != "training_fit_only" or item["state_kind"] != "training_fitted":
                errors.append(f"{at}: target access requires training-only fitted state, never row-target features.")
        binding = _context_binding(item, contract, at, errors, warnings)
        if binding is not None:
            context_bindings.append((at, binding))
    _binding_conflicts(context_bindings, errors)
    return errors, warnings


def _payload(record: Any) -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        return {}
    payload = record.get("response", record)
    return payload if isinstance(payload, Mapping) else {}


def _items(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _same_binding(actual: Any, expected: Any, field: str) -> bool:
    if field == "source_fields" and isinstance(actual, list) and isinstance(expected, list):
        return sorted(actual, key=str) == sorted(expected, key=str)
    return actual == expected


def validate_plan_contract(plan_record: Mapping[str, Any], contract: Mapping[str, Any]) -> dict[str, Any]:
    base = validate_information_contract(contract)
    if not base["ok"]:
        return _report("feature_plan", base["errors"])
    plan = _payload(plan_record).get("feature_plan", {})
    if not isinstance(plan, Mapping):
        return _report("feature_plan", ["feature_plan must be a mapping."])
    errors, warnings = _requirements(plan.get("required_observables"), contract, "required_observables")
    return _report("feature_plan", errors, warnings)


def validate_code_contract(code_record: Mapping[str, Any], plan_record: Mapping[str, Any],
                           contract: Mapping[str, Any]) -> dict[str, Any]:
    base = validate_information_contract(contract)
    if not base["ok"]:
        return _report("expert_code", base["errors"])
    code = _payload(code_record)
    errors, warnings = _requirements(code.get("required_inputs"), contract, "required_inputs")
    plan = _payload(plan_record).get("feature_plan", {})
    plan = plan if isinstance(plan, Mapping) else {}
    planned = {r["name"]: r for r in _items(plan.get("required_observables"))
               if isinstance(r, Mapping) and isinstance(r.get("name"), str)}
    actual_names = set()
    for item in _items(code.get("required_inputs")):
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            continue
        actual_names.add(item["name"])
        if item["name"] not in planned:
            continue
        previous = planned[item["name"]]
        for key in ("source_fields", "availability", "state_kind", "owner"):
            if not _same_binding(item.get(key), previous.get(key), key):
                errors.append(f"{item['name']}: code metadata changes planned {key}.")
        _check_unit(item.get("unit"), previous.get("unit"), item["name"], errors, warnings)
        _preserve_context_binding(item, previous, item["name"], errors, warnings)
        if item.get("fallback_if_missing") != previous.get("fallback_if_missing"):
            warnings.append(
                f"{item['name']}: fallback description differs from the plan; neither semantic "
                "equivalence nor safety is established by text comparison. Task-side fallback qualification is required."
            )
    for name in sorted(set(planned) - actual_names):
        if planned[name].get("binding") is not None:
            errors.append(f"{name}: planned runtime context binding is missing from code inputs.")
        else:
            warnings.append(f"{name}: planned observable has no explicit code input; inspect faithful realization.")
    return _report("expert_code", errors, warnings)


def validate_assembly_contract(assembly: Mapping[str, Any], code_records: Mapping[str, Any],
                               contract: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    base = validate_information_contract(contract)
    errors.extend(base["errors"])
    if not isinstance(assembly, Mapping):
        return _report("assembly", errors + ["Assembly must be a mapping."])
    source = assembly.get("feature_engineering_function_code")
    if not isinstance(source, str) or not source.strip():
        errors.append("Assembly must contain nonempty Python source.")
    try:
        ast.parse(source or "")
    except (SyntaxError, TypeError) as error:
        errors.append(f"Assembled Python is not syntactically valid: {error}.")
    intervals: list[tuple[int, int, str]] = []
    ids: set[str] = set()
    mapping = assembly.get("expert_feature_mapping")
    if not isinstance(mapping, list) or not mapping:
        errors.append("Assembly requires a nonempty expert_feature_mapping list.")
    for entry in _items(mapping):
        if not isinstance(entry, Mapping):
            errors.append("Each feature mapping entry must be a mapping.")
            continue
        expert_id = entry.get("expert_id")
        if not isinstance(expert_id, str):
            errors.append("Feature mapping expert_id must be text.")
            continue
        if expert_id not in code_records or expert_id in ids:
            errors.append(f"Mapping contains unknown or repeated expert {expert_id!r}.")
        ids.add(expert_id)
        bounds = entry.get("feature_indices", {})
        if not isinstance(bounds, Mapping):
            errors.append(f"{expert_id}: feature_indices must be a mapping.")
            continue
        start, end = bounds.get("start"), bounds.get("end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            errors.append(f"{expert_id}: invalid half-open feature range.")
            continue
        intervals.append((start, end, expert_id))
        if "feature_names" in entry and (not isinstance(entry["feature_names"], list)
                                         or len(entry["feature_names"]) != end - start):
            errors.append(f"{expert_id}: feature_names do not match its index range.")
    # Work with intervals rather than allocating a set for untrusted range ends.
    last_end = 0
    for start, end, expert_id in sorted(intervals):
        if start < last_end:
            errors.append(f"{expert_id}: overlapping feature ownership.")
        elif start > last_end:
            errors.append("Feature ownership has unmapped indices.")
        last_end = max(last_end, end)
    if ids != set(code_records):
        warnings.append("Some expert code pieces have no mapped output; inspect declared realization.")
    bindings = assembly.get("information_bindings")
    if not isinstance(bindings, list):
        errors.append("Assembly must retain information_bindings for its declared expert inputs.")
        bindings = []
    expected = {(expert, item["name"]): item for expert, record in code_records.items()
                for item in _items(_payload(record).get("required_inputs"))
                if isinstance(item, Mapping) and isinstance(item.get("name"), str)}
    seen: set[tuple[str, str]] = set()
    context_bindings: list[tuple[str, Mapping[str, Any]]] = []
    for binding in bindings:
        if not isinstance(binding, Mapping):
            errors.append("Each information binding must be a mapping.")
            continue
        key = (binding.get("expert_id"), binding.get("name"))
        if any(not isinstance(value, str) for value in key):
            errors.append("Information binding expert_id and name must be text.")
            continue
        if key not in expected or key in seen:
            errors.append(f"Unknown or repeated assembly information binding: {key}.")
            continue
        seen.add(key)
        previous = expected[key]
        for field in ("source_fields", "availability", "state_kind", "owner"):
            if not _same_binding(binding.get(field), previous.get(field), field):
                errors.append(f"{key}: assembly changes declared {field}.")
        _check_unit(binding.get("unit"), previous.get("unit"), str(key), errors, warnings)
        declared_context = _context_binding(binding, contract, str(key), errors, warnings) if base["ok"] else None
        if declared_context is not None:
            context_bindings.append((str(key), declared_context))
        _preserve_context_binding(binding, previous, str(key), errors, warnings)
        if "fallback_if_missing" not in binding or (
            binding["fallback_if_missing"] is not None and not isinstance(binding["fallback_if_missing"], str)
        ):
            errors.append(f"{key}: assembly fallback_if_missing must be declared as text or null.")
        elif binding["fallback_if_missing"] != previous.get("fallback_if_missing"):
            warnings.append(
                f"{key}: assembly fallback description differs from expert code; semantic "
                "equivalence and safety require task-side fallback qualification."
            )
    if seen != set(expected):
        errors.append("Assembly information bindings do not cover all declared expert inputs.")
    _binding_conflicts(context_bindings, errors)
    return _report("assembly", errors, warnings)


def runtime_bindings_manifest(assembly: Mapping[str, Any], *, extractor_sha256: str | None = None) -> dict[str, Any]:
    """Export explicit caller bindings; absent declarations are never guessed.

    This is an export of already-qualified declarations, not another validator
    or evidence that an arbitrary generated function reads the declared path.
    The runtime provider must independently validate its manifest and source.
    """
    bindings = []
    unresolved = []
    entries = assembly.get("information_bindings")
    for entry in _items(entries):
        if not isinstance(entry, Mapping) or entry.get("owner") != "caller" or entry.get("availability") != "provided_context":
            continue
        identity = {"expert_id": entry.get("expert_id"), "name": entry.get("name")}
        binding = entry.get("binding")
        if (isinstance(binding, Mapping) and set(binding) == {"kind", "cache_path", "format", "columns"}
                and isinstance(binding.get("kind"), str) and binding["kind"] in CONTEXT_KINDS
                and binding.get("format") == "dataframe"
                and isinstance(binding.get("cache_path"), list) and binding["cache_path"]
                and all(isinstance(key, str) and key.strip() for key in binding["cache_path"])
                and isinstance(binding.get("columns"), list) and binding["columns"]
                and all(isinstance(column, str) and column.strip() for column in binding["columns"])
                and len(set(binding["columns"])) == len(binding["columns"])):
            bindings.append(identity | deepcopy(dict(binding)))
        else:
            reason = "no machine-readable binding" if binding is None else "malformed or unsupported machine-readable binding"
            unresolved.append(identity | {"reason": "runtime provider unresolved: " + reason})
    return {
        "schema_version": "ashrae.context_bindings.v1", "bindings": bindings, "unresolved": unresolved,
        "provenance": {"information_bindings_present": isinstance(entries, list),
                       "source": "Explicit assembly declarations only; no natural-language inference"},
        **({"extractor_sha256": extractor_sha256} if extractor_sha256 is not None else {}),
    }
