"""Execute pinned legacy AST blocks in independent scopes, without editing them.

The original function retains every family's large local array until returning.
These scopes shorten those lifetimes. They preserve the admitted whole input
batch, helper definitions, formulas, defaults, statement order and used caches.
Selected output families remain a diagnostic selection, not a new feature method.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tests/energy_prediction/expert_feature_extractor.py"
SOURCE_SHA256 = "8ffbc802738b1f7e32c2af8d0327641e3a6c2c951de3cf2a1ef670970b84d9b7"
FAMILIES = ("thermal", "psychrometric", "reliability", "balance_point")
NAMESPACES = dict(zip(FAMILIES, ("meter_aware_thermal_response", "psychrometric_weather_load", "contextual_reliability_spike", "meter_specific_balance_point")))


def _partition():
    payload = SOURCE.read_bytes()
    if sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("Frozen legacy source changed; component extraction must be reviewed again")
    text = payload.decode("utf-8")
    module = ast.parse(text, filename=str(SOURCE))
    original = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "extract_expert_features")
    markers = [int(text[:match.start()].count("\n") + 1) for match in re.finditer(r"^    # Expert [1-4]:", text, flags=re.MULTILINE)]
    if len(markers) != 4:
        raise ValueError("Expected the four pinned expert boundaries")
    starts = [next(i for i, node in enumerate(original.body) if node.lineno > line) for line in markers]
    footer = next(i for i, node in enumerate(original.body) if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "out" for t in node.targets))
    if not starts == sorted(set(starts)) or not starts[-1] < footer:
        raise ValueError("Invalid family boundaries in pinned source")
    blocks = [original.body[start:end] for start, end in zip(starts, starts[1:] + [footer])]
    return module, original, starts[0], footer, blocks


@lru_cache(maxsize=16)
def _compiled(families: tuple[str, ...]):
    module, original, prefix_end, footer, blocks = _partition()
    function = deepcopy(original)
    function.body = deepcopy(original.body[:prefix_end])
    for family, block in zip(FAMILIES, blocks):
        if family not in families:
            continue
        name = "_legacy_scoped_" + family
        scoped = ast.FunctionDef(name=name,
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=deepcopy(block), decorator_list=[])
        function.body += [scoped, ast.Expr(value=ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=[], keywords=[]))]
    function.body += deepcopy(original.body[footer:])
    module.body = [function if node is original else node for node in module.body]
    ast.fix_missing_locations(module)
    namespace = {"__name__": "ashrae_legacy_scoped_" + "_".join(families)}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace[original.name]


def normalize_families(families: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(families)
    if not selected or len(selected) != len(set(selected)) or set(selected).difference(FAMILIES):
        raise ValueError(f"Choose nonempty distinct legacy families from {FAMILIES}")
    # Original append/concat ordering is scientific state, not caller preference.
    if selected != tuple(name for name in FAMILIES if name in selected):
        raise ValueError("Legacy families must retain their original order")
    return selected


def execution_record(families: Sequence[str]) -> dict[str, Any]:
    selected = normalize_families(families)
    _, _, _, _, blocks = _partition()
    return {"engine": "pinned_AST_family_scopes", "source": {"path": str(SOURCE), "sha256": SOURCE_SHA256},
        "adapter": {"path": str(Path(__file__)), "sha256": sha256(Path(__file__).read_bytes()).hexdigest()},
        "families": list(selected), "cache_namespaces": [NAMESPACES[name] for name in selected],
        "source_blocks": {name: {"first_line": block[0].lineno, "last_line": block[-1].end_lineno,
            "AST_sha256": sha256(ast.dump(ast.Module(body=block, type_ignores=[]), include_attributes=False).encode()).hexdigest()}
            for name, block in zip(FAMILIES, blocks) if name in selected},
        "policy": "Unchanged source statements/helpers/defaults on the complete admitted batch; selected family locals released after appending outputs; used cache namespaces preserved",
        "exception_scope": "Qualification applies to the complete admitted schema; missing-column errors from unexecuted families are outside this subset interface"}


def execute_legacy_families(frame, *, cache: dict | None = None, families: Sequence[str] = FAMILIES, **options):
    selected = normalize_families(families)
    # Revalidate even when the compiled function is cached within this process.
    if sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Frozen legacy source changed")
    return _compiled(selected)(frame, cache=cache, **options)
