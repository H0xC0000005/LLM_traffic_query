"""Execute one bounded, target-free observation probe on an existing fixture.

Generated code defines ``observe(frame, context)`` and returns at most 32 named
numeric Series/arrays. Only aggregate summaries leave the worker. The AST/import
checks reduce accidental access; this is trusted project code, not a security
sandbox. No learner, API, semantic decision policy or full-cohort fallback exists.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_FIXTURE_ROWS = 50000
MAX_PROBE_ROWS = 4096
MAX_OUTPUTS = 32
MAX_SECONDS = 60.0
MAX_WORKER_RSS = 4 * 2**30
MIN_AVAILABLE = 8 * 2**30
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,79}$")
_IMPORTS = {"numpy", "pandas", "math", "statistics", "datetime", "calendar", "collections"}
_PRIVATE_FIELDS = {"meter_reading", "building_id", "row_id", "pair_id", "ts_idx", "target", "targets",
                   "label", "labels", "prediction", "predictions", "residual", "residuals", "reward", "rewards"}
_DANGEROUS_NAMES = {"open", "input", "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals",
                    "locals", "vars", "dir", "help", "breakpoint", "__import__", "exit", "quit", "print"}
_DANGEROUS_ATTRIBUTES = {"load", "loads", "loadtxt", "loadmat", "load_library", "save", "savez", "savetxt",
                         "dump", "dumps", "fromfile", "tofile", "memmap", "ctypeslib", "ctypes", "io",
                         "system", "popen", "spawn", "fork", "run", "call", "Popen", "connect", "request",
                         "urlopen", "getenv", "environ", "show_versions", "set_option", "option_context", "open_memmap",
                         "open", "read", "write", "fdopen", "remove", "unlink", "mkdir", "makedirs", "listdir", "walk",
                         "chdir", "os", "sys", "subprocess", "socket", "http", "urllib", "requests", "builtins",
                         "importlib", "inspect", "pickle", "modules"}
_STAT_KEYS = {"count", "nan", "inf", "finite", "min", "max", "mean", "std", "p05", "p50", "p95"}


class ProbeValidationError(ValueError):
    pass


class ProbeOutputError(ValueError):
    pass


def validate_probe_code(code):
    tree = ast.parse(code, filename="probe_source.py")
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "observe"]
    if len(definitions) != 1 or len(definitions[0].args.args) != 2 or definitions[0].decorator_list:
        raise ProbeValidationError("Define exactly one undecorated observe(frame, context) function")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [entry.name for entry in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if getattr(node, "level", 0) or any(name not in _IMPORTS for name in names):
                raise ProbeValidationError("Probe imports must use the declared numerical/calendar modules")
            if isinstance(node, ast.ImportFrom) and any(entry.name == "*" or _blocked_attribute(entry.name) for entry in node.names):
                raise ProbeValidationError("Probe cannot import external-data or private helpers")
        if isinstance(node, ast.Name) and (node.id in _DANGEROUS_NAMES or node.id.startswith("__")):
            raise ProbeValidationError("Probe requests external execution, introspection or output")
        if isinstance(node, ast.Attribute):
            name = node.attr
            if _blocked_attribute(name):
                raise ProbeValidationError("Probe requests external data, process or private access")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.lower() in _PRIVATE_FIELDS:
            raise ProbeValidationError("Probe references a forbidden target/identity/outcome field")
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)):
            raise ProbeValidationError("Probe must be an ordinary local observation function")
    compile(tree, "probe_source.py", "exec")
    return tree


def _blocked_attribute(name):
    return (name.startswith("_") or name in _DANGEROUS_ATTRIBUTES or name.startswith("read_")
            or name.startswith("to_") and name not in {"to_numpy", "to_numeric", "to_datetime", "to_timedelta"})


@dataclass(frozen=True)
class ProbeSpec:
    name: str
    question: str
    code: str
    max_rows: int = MAX_PROBE_ROWS
    max_seconds: float = MAX_SECONDS

    def __post_init__(self):
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ProbeValidationError("Probe name must be a short safe identifier")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ProbeValidationError("Probe needs its prospective observation question")
        if type(self.max_rows) is not int or not 1 <= self.max_rows <= MAX_PROBE_ROWS:
            raise ProbeValidationError("Probe max_rows must be between 1 and 4096")
        if (type(self.max_seconds) not in (int, float) or not math.isfinite(self.max_seconds)
                or not 0 < self.max_seconds <= MAX_SECONDS):
            raise ProbeValidationError("Probe max_seconds must be positive and at most 60")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ProbeValidationError("Probe code must be nonempty source")
        validate_probe_code(self.code)

    def to_dict(self):
        return {entry.name: getattr(self, entry.name) for entry in fields(self)}

    @classmethod
    def from_dict(cls, document):
        if not isinstance(document, Mapping):
            raise ProbeValidationError("Probe specification must be a mapping")
        return cls(**dict(document))


def _hash_file(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pin(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": _hash_file(path)}


def _context_files(manifest):
    manifest = Path(manifest).resolve(strict=True)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    result = []
    for table in document.get("tables", {}).values():
        path = (manifest.parent / table["file"]).resolve(strict=True)
        if not path.is_relative_to(manifest.parent):
            raise ProbeValidationError("Context payload must remain inside its frozen artifact")
        pin = _pin(path)
        if pin["sha256"] != table["file_sha256"]:
            raise ProbeValidationError("Frozen context payload hash differs")
        result.append(pin)
    return result


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_probe_frame(fixture, *, max_rows):
    """Read no labels/identity fields; derive the same declared calendar aliases."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from experiments.ashrae.data import EXTRACTOR_COLUMNS, OBSERVATION_COLUMNS, fold_masks

    fixture = Path(fixture).resolve(strict=True)
    if not fixture.is_file() or fixture.suffix.lower() != ".parquet":
        raise ProbeValidationError("An explicit single existing Parquet fixture is required")
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_PROBE_ROWS:
        raise ProbeValidationError("Invalid observation row allowance")
    metadata = pq.ParquetFile(fixture)
    source_rows = metadata.metadata.num_rows
    if not 0 < source_rows <= MAX_FIXTURE_ROWS:
        raise ProbeValidationError("Fixture exceeds the 50000-row metadata limit")
    columns = list(dict.fromkeys((*OBSERVATION_COLUMNS, "timestamp", "site_id", "is_holiday_any")))
    if set(columns).difference(metadata.schema_arrow.names):
        raise ProbeValidationError("Fixture lacks required admitted observation source columns")
    frame = pd.read_parquet(fixture, columns=columns, engine="pyarrow")
    if len(frame) != source_rows or not frame.columns.is_unique:
        raise ProbeValidationError("Fixture metadata/schema changed during loading")
    times = pd.to_datetime(frame["timestamp"], errors="raise")
    if times.isna().any() or times.dt.tz is not None:
        raise ProbeValidationError("Observation timestamps must use the prepared site-local clock")
    frame["timestamp"] = times
    frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    frame["day"] = frame["timestamp"].dt.day.astype("int8")
    frame["hour"] = frame["timestamp"].dt.hour.astype("int8")
    frame["weekday"] = frame["timestamp"].dt.dayofweek.astype("int8")
    frame["IsHoliday"] = frame["is_holiday_any"]
    frame["is_day_off_or_holiday"] = frame["weekday"].ge(5) | frame["IsHoliday"].eq(1)
    frame["year_built_cat"] = frame["year_built"]
    masks = fold_masks(frame, evaluation="development")
    groups = {name: np.flatnonzero(masks[name].to_numpy()) for name in ("inner_fit", "early_stop", "score")}
    if any(not len(positions) for positions in groups.values()):
        raise ProbeValidationError("Fixture must cover the three declared development stages")
    budget = min(max_rows, sum(len(positions) for positions in groups.values()))
    counts = {name: 0 for name in groups}
    remaining = budget
    while remaining:
        for name, positions in groups.items():
            if remaining and counts[name] < len(positions):
                counts[name] += 1
                remaining -= 1
    selected = sorted(int(positions[index]) for name, positions in groups.items()
                      for index in np.linspace(0, len(positions) - 1, counts[name], dtype=int))
    bounded = frame.iloc[selected].loc[:, list(EXTRACTOR_COLUMNS)].copy().reset_index(drop=True)
    if _PRIVATE_FIELDS.intersection(bounded.columns):
        raise ProbeValidationError("An unadmitted identity/outcome entered observation columns")
    selection = {"source_rows": source_rows, "selected_rows": len(bounded),
                 "stage_rows": counts, "maximum_fixture_rows": MAX_FIXTURE_ROWS,
                 "maximum_probe_rows": max_rows,
                 "policy": "Round-robin allowance across disjoint development stages; evenly spaced chronological positions within each stage; no final-window rows",
                 "selected_positions_sha256": sha256(json.dumps(selected).encode()).hexdigest(),
                 "source_columns_read": columns, "probe_columns": list(bounded.columns),
                 "target_columns_read": False}
    return bounded, selection


def load_probe_context(manifest):
    from experiments.ashrae.context_provider import SuppliedContext
    supplied = SuppliedContext.load(manifest)
    tables = {}
    for key, table in supplied.tables.items():
        kind = supplied.receipt["tables"][key]["kind"]
        if kind not in {"calendar", "weather"} or kind in tables:
            raise ProbeValidationError("Require one frozen supplied table per declared context kind")
        tables[kind] = table.copy(deep=True)
    return tables


def summarize_outputs(outputs, *, max_rows):
    import numpy as np
    import pandas as pd
    if not isinstance(outputs, Mapping) or not 1 <= len(outputs) <= MAX_OUTPUTS:
        raise ProbeOutputError("Return one to 32 named numeric vectors")
    summaries = {}
    for name, value in outputs.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name.lower() in _PRIVATE_FIELDS:
            raise ProbeOutputError("Output vector needs an admitted safe name")
        if not isinstance(value, (pd.Series, np.ndarray)):
            raise ProbeOutputError("Output values must be numeric Series or arrays, never nested mappings/scalars/rows")
        dtype = value.dtype
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
            raise ProbeOutputError("Output vectors must have a real numeric dtype")
        values = value.to_numpy(dtype=float, na_value=np.nan) if isinstance(value, pd.Series) else value.astype(float, copy=False)
        if values.ndim != 1 or not 1 <= len(values) <= max_rows:
            raise ProbeOutputError("Output vector shape exceeds its observation allowance")
        finite = values[np.isfinite(values)]
        statistics = {"count": len(values), "nan": int(np.isnan(values).sum()),
                      "inf": int(np.isinf(values).sum()), "finite": len(finite)}
        if len(finite):
            with np.errstate(over="ignore", invalid="ignore"):
                statistics.update(min=float(finite.min()), max=float(finite.max()),
                                  mean=float(finite.mean()), std=float(finite.std()))
                statistics.update(zip(("p05", "p50", "p95"), map(float, np.percentile(finite, [5, 50, 95]))))
        else:
            statistics.update({key: None for key in ("min", "max", "mean", "std", "p05", "p50", "p95")})
        if any(isinstance(v, float) and not math.isfinite(v) for v in statistics.values()):
            raise ProbeOutputError("Numerical summary is not finite JSON")
        summaries[name] = {"shape": [len(values)], "dtype": str(dtype), "statistics": statistics}
    json.dumps(summaries, allow_nan=False)
    return summaries


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name not in _IMPORTS or level:
        raise ProbeValidationError("Unadmitted probe import")
    return __import__(name, globals, locals, fromlist, level)


def _validate_worker_result(result, spec):
    """A second allowlist at the subprocess boundary prevents diagnostic spill."""
    if not isinstance(result, dict):
        raise ProbeOutputError("Invalid worker envelope")
    if result.get("status") == "failed":
        if set(result) != {"status", "error_type", "elapsed_seconds"} or not _NAME.fullmatch(result["error_type"]):
            raise ProbeOutputError("Invalid worker failure envelope")
    elif result.get("status") == "complete":
        if set(result) != {"status", "selection", "context_schema", "observations", "elapsed_seconds"}:
            raise ProbeOutputError("Unexpected worker output field")
        observations = result["observations"]
        if not isinstance(observations, dict) or not 1 <= len(observations) <= MAX_OUTPUTS:
            raise ProbeOutputError("Invalid worker observation count")
        for name, output in observations.items():
            if (not _NAME.fullmatch(name) or name.lower() in _PRIVATE_FIELDS
                    or set(output) != {"shape", "dtype", "statistics"}):
                raise ProbeOutputError("Invalid worker observation schema")
            shape, stats = output["shape"], output["statistics"]
            if (not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int
                    or not 1 <= shape[0] <= spec.max_rows or set(stats) != _STAT_KEYS):
                raise ProbeOutputError("Invalid worker observation shape/statistics")
            for field in ("count", "nan", "inf", "finite"):
                if type(stats[field]) is not int or not 0 <= stats[field] <= shape[0]:
                    raise ProbeOutputError("Invalid worker observation counts")
            if stats["count"] != shape[0] or stats["nan"] + stats["inf"] + stats["finite"] != shape[0]:
                raise ProbeOutputError("Worker observation counts disagree")
            for field in _STAT_KEYS.difference({"count", "nan", "inf", "finite"}):
                value = stats[field]
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ProbeOutputError("Worker statistics must be finite scalars or null")
    else:
        raise ProbeOutputError("Unknown worker status")
    if (type(result["elapsed_seconds"]) not in (int, float)
            or not math.isfinite(result["elapsed_seconds"]) or result["elapsed_seconds"] < 0):
        raise ProbeOutputError("Invalid worker elapsed time")
    json.dumps(result, allow_nan=False)


def _observe(spec, frame, context):
    import builtins
    import math as math_module
    import numpy as np
    import pandas as pd
    safe_names = ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len",
                  "list", "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip",
                  "Exception", "ValueError", "TypeError")
    namespace = {"__builtins__": {name: getattr(builtins, name) for name in safe_names},
                 "np": np, "numpy": np, "pd": pd, "pandas": pd, "math": math_module}
    namespace["__builtins__"]["__import__"] = _safe_import
    exec(compile(validate_probe_code(spec.code), "probe_source.py", "exec"), namespace)
    return namespace["observe"](frame, context)


def _run_worker(request_path):
    """Private subprocess entry; stdout/stderr are suppressed by its parent."""
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    started = time.monotonic()
    try:
        spec = ProbeSpec.from_dict(json.loads(Path(request["spec"]).read_text(encoding="utf-8")))
        if _hash_file(request["fixture"]) != request["fixture_sha256"] or _hash_file(request["context_artifact"]) != request["context_sha256"]:
            raise ProbeValidationError("Pinned probe input changed before execution")
        frame, selection = load_probe_frame(request["fixture"], max_rows=spec.max_rows)
        context = load_probe_context(request["context_artifact"])
        from experiments.ashrae.context_provider import frame_digest
        frame_before = frame_digest(frame)
        context_before = {name: frame_digest(value) for name, value in context.items()}
        outputs = _observe(spec, frame, context)
        if frame_digest(frame) != frame_before or {name: frame_digest(value) for name, value in context.items()} != context_before:
            raise ProbeValidationError("Observation probe mutated its admitted inputs or supplied context")
        result = {"status": "complete", "selection": selection,
                  "context_schema": {name: {"columns": list(value.columns), "rows": len(value)} for name, value in context.items()},
                  "observations": summarize_outputs(outputs, max_rows=spec.max_rows),
                  "elapsed_seconds": time.monotonic() - started}
    except Exception as error:
        result = {"status": "failed", "error_type": type(error).__name__, "elapsed_seconds": time.monotonic() - started}
    _write(request["worker_result"], result)
    return 0 if result["status"] == "complete" else 1


def _stop(process):
    import psutil
    try:
        members = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        members = []
    for member in reversed(members):
        try:
            member.kill()
        except psutil.Error:
            pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


def _monitor(process, *, max_seconds, clock=time.monotonic, sleep=time.sleep,
             available=None, tree_rss=None):
    import psutil
    available = available or (lambda: psutil.virtual_memory().available)
    def measured_rss():
        try:
            root = psutil.Process(process.pid)
            return sum(member.memory_info().rss for member in [root, *root.children(recursive=True)]
                       if member.is_running())
        except psutil.NoSuchProcess:
            return 0
    tree_rss = tree_rss or measured_rss
    started, peak = clock(), 0
    while True:
        if process.poll() is not None:
            return {"status": "exited", "returncode": process.returncode, "peak_tree_rss_bytes": peak}
        reason = None
        elapsed = clock() - started
        if elapsed >= max_seconds:
            reason = "timeout"
        elif available() < MIN_AVAILABLE:
            reason = "desktop_reserve"
        else:
            peak = max(peak, tree_rss())
            if peak > MAX_WORKER_RSS:
                reason = "worker_rss"
        if reason:
            _stop(process)
            return {"status": reason, "returncode": process.returncode, "peak_tree_rss_bytes": peak}
        sleep(min(0.025, max_seconds - elapsed))


def execute_probe(spec, *, fixture, context_artifact, output_dir):
    """Execute one immutable attempt; never retry or return raw worker output.

    The 60-second ceiling includes child imports, fixture/context loading and the
    generated function. Sampled child-tree RSS is capped at 4 GiB; available RAM
    below 8 GiB stops this worker. An external supervisor may tighten these guards.
    """
    if not isinstance(spec, ProbeSpec):
        spec = ProbeSpec.from_dict(spec)
    fixture, context_artifact = Path(fixture).resolve(strict=True), Path(context_artifact).resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = {"schema_version": "ashrae.semantic_probe.v1", "name": spec.name, "question": spec.question,
               "started_utc": datetime.now(timezone.utc).isoformat(), "limits": {
                   "max_rows": spec.max_rows, "max_seconds": spec.max_seconds, "max_outputs": MAX_OUTPUTS,
                   "max_worker_tree_rss_bytes": MAX_WORKER_RSS, "min_available_bytes": MIN_AVAILABLE},
               "probe_source_sha256": sha256(spec.code.encode("utf-8")).hexdigest(),
               "executor": _pin(__file__), "fixture": _pin(fixture), "context_artifact": _pin(context_artifact),
               "context_files": _context_files(context_artifact),
               "interpreter": sys.executable, "python_version": sys.version.split()[0],
               "package_versions": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "psutil")},
               "new_api_calls": 0, "new_model_fits": 0,
               "scope": "Summaries are conditional on this bounded fixture/support sample and stage allocation; no full-cohort frequency estimate, task usefulness or semantic decision claim"}
    _write(output_dir / "spec.json", spec.to_dict())
    with (output_dir / "probe_source.py").open("x", encoding="utf-8", newline="") as handle:
        handle.write(spec.code)
    request = {"spec": str(output_dir / "spec.json"), "fixture": str(fixture),
               "context_artifact": str(context_artifact), "worker_result": str(output_dir / "worker_result.json"),
               "fixture_sha256": receipt["fixture"]["sha256"], "context_sha256": receipt["context_artifact"]["sha256"]}
    _write(output_dir / "worker_request.json", request)
    _write(output_dir / "started.json", receipt)
    process = None
    try:
        import psutil
        if psutil.virtual_memory().available < MIN_AVAILABLE:
            raise ProbeValidationError("Desktop memory reserve is unavailable")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(output_dir / "worker_request.json")],
                                   cwd=ROOT, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=flags)
        guard = _monitor(process, max_seconds=float(spec.max_seconds))
        receipt["guard"] = guard
        if guard["status"] == "exited" and (output_dir / "worker_result.json").is_file():
            result = json.loads((output_dir / "worker_result.json").read_text(encoding="utf-8"))
            _validate_worker_result(result, spec)
            if guard["returncode"] != 0 and result["status"] == "complete":
                raise ProbeOutputError("Worker exited unsuccessfully despite a complete result")
            receipt.update(result)
        else:
            receipt.update(status="failed", error_type="Probe" + guard["status"].title().replace("_", "") + "Error")
    except BaseException as error:
        if process is not None and process.poll() is None:
            _stop(process)
        receipt.update(status="failed", error_type=type(error).__name__)
        receipt["elapsed_seconds"] = time.monotonic() - started
        _write(output_dir / "probe_receipt.json", receipt)
        if not isinstance(error, Exception):
            raise
        return receipt
    receipt["elapsed_seconds"] = time.monotonic() - started
    _write(output_dir / "probe_receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--context-artifact", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return _run_worker(args.worker)
    if any(value is None for value in (args.spec, args.fixture, args.context_artifact, args.output_dir)):
        parser.error("--spec, --fixture, --context-artifact and --output-dir are required")
    try:
        receipt = execute_probe(ProbeSpec.from_dict(json.loads(args.spec.read_text(encoding="utf-8-sig"))),
                                fixture=args.fixture, context_artifact=args.context_artifact, output_dir=args.output_dir)
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
