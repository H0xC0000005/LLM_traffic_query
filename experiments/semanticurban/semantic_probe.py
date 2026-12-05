"""Bounded label-free full-scene Urban probes; only numeric summaries return.

The manifest names observation arrays and alignment queries, never labels.
Generated code is trusted project code with accidental-access guards, not a
security sandbox. This module imports numerical libraries only in the worker.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
MAX_QUERIES = 4096
MAX_OUTPUTS = 32
MAX_SECONDS = 60.0
MAX_RSS = 3 * 2**30
MIN_AVAILABLE = 8 * 2**30
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,79}$")
_IMPORTS = {"numpy", "scipy", "scipy.spatial", "math", "statistics", "collections"}
_PRIVATE = {"target", "targets", "label", "labels", "segment", "scene_id", "predictions", "prediction", "residual", "residuals",
            "score", "scores", "miou", "rmsle", "accuracy", "reward", "rewards", "feature_importance"}
_DANGEROUS = {"open", "input", "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "__import__", "print"}


class ProbeValidationError(ValueError):
    pass


def validate_probe_code(source):
    tree = ast.parse(source, filename="probe_source.py")
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "observe"]
    if len(definitions) != 1 or len(definitions[0].args.args) != 4 or definitions[0].decorator_list:
        raise ProbeValidationError("Define observe(points, colors, intensity, query_indices, *, cache)")
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [v.name for v in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if getattr(n, "level", 0) or any(name not in _IMPORTS for name in names):
                raise ProbeValidationError("Only admitted numerical/spatial imports are allowed")
            if isinstance(n, ast.ImportFrom) and any(v.name == "*" or v.name.startswith("_") for v in n.names):
                raise ProbeValidationError("Private/wildcard imports are forbidden")
        if isinstance(n, ast.Name) and (n.id in _DANGEROUS or n.id.startswith("__")):
            raise ProbeValidationError("External execution/introspection is forbidden")
        if isinstance(n, ast.Attribute) and (n.attr.startswith("_") or n.attr.startswith(("read_", "save", "load"))
                or n.attr in {"io", "os", "sys", "ctypes", "ctypeslib", "fromfile", "tofile", "memmap", "environ", "setflags", "flags", "dump", "dumps"}):
            raise ProbeValidationError("External data or mutable input access is forbidden")
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.lower() in _PRIVATE:
            raise ProbeValidationError("Probe requested an identity/label/outcome field")
        if isinstance(n, (ast.ClassDef, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef)):
            raise ProbeValidationError("Probe must use an ordinary local observation function")
    compile(tree, "probe_source.py", "exec")
    return tree


@dataclass(frozen=True)
class ProbeSpec:
    name: str
    question: str
    code: str
    max_rows: int = MAX_QUERIES
    max_seconds: float = MAX_SECONDS

    def __post_init__(self):
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name) or not isinstance(self.question, str) or not self.question.strip():
            raise ProbeValidationError("Use a safe name and prospective question")
        if type(self.max_rows) is not int or not 1 <= self.max_rows <= MAX_QUERIES:
            raise ProbeValidationError("max_rows caps input queries at 1..4096")
        if type(self.max_seconds) not in (float, int) or not math.isfinite(self.max_seconds) or not 0 < self.max_seconds <= MAX_SECONDS:
            raise ProbeValidationError("max_seconds must be positive and at most 60")
        validate_probe_code(self.code)

    def to_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value))


def hash_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spec_hash(spec):
    return sha256(json.dumps(spec.to_dict(),sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def fixture_sources(path):
    """Validate only manifest/file metadata; do not load numerical arrays here."""
    path = Path(path).resolve(strict=True)
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if document.get("schema_version") != "semanticurban.observation_fixture.v1":
        raise ProbeValidationError("Wrong observation fixture schema")
    records = document.get("scenes")
    if not isinstance(records, list) or not 1 <= len(records) <= 16:
        raise ProbeValidationError("Select one to sixteen full observed scenes")
    sources, total_queries = [], 0
    for record in records:
        if not isinstance(record, dict) or set(record).difference({"points", "colors", "intensity", "query_indices", "context_points"}):
            raise ProbeValidationError("Fixture records contain only three observations and alignment queries")
        ids = record.get("query_indices")
        if not isinstance(ids, list) or not ids or any(type(v) is not int or v < 0 for v in ids):
            raise ProbeValidationError("Declare explicit nonnegative query indices")
        total_queries += len(ids)
        item = {"query_indices": list(ids)}
        if "context_points" in record:
            if type(record["context_points"]) is not int or record["context_points"] < 1:
                raise ProbeValidationError("context_points must be a positive declared count")
            item["context_points"] = record["context_points"]
        for kind in ("points", "colors", "intensity"):
            pin = record.get(kind)
            if not isinstance(pin, dict) or set(pin) != {"path", "sha256"} or not re.fullmatch(r"[a-f0-9]{64}", str(pin.get("sha256"))):
                raise ProbeValidationError("Each observation requires an exact path/SHA256 pin")
            source = Path(pin["path"])
            source = (path.parent / source).resolve(strict=True) if not source.is_absolute() else source.resolve(strict=True)
            if source.suffix.lower() != ".npy" or any(term in source.stem.lower() for term in ("segment", "label", "target")):
                raise ProbeValidationError("Only observation .npy files may be opened")
            item[kind] = {"path": str(source), "sha256": pin["sha256"], "bytes": source.stat().st_size,
                          "mtime_ns": source.stat().st_mtime_ns}
        sources.append(item)
    if total_queries > 65536:
        raise ProbeValidationError("Fixture query inventory is too large")
    return {"fixture": {"path": str(path), "sha256": hash_file(path)}, "scenes": sources,
            "declared_queries": total_queries, "declared_context_points": sum(r.get("context_points", 0) for r in sources),
            "scope": document.get("scope", "Fixed label-free support scenes and query inventory; conditional observations, not population frequencies")}


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())


def _queries(records, allowance):
    counts = [0] * len(records)
    remaining = min(allowance, sum(len(r["query_indices"]) for r in records))
    while remaining:
        for index, record in enumerate(records):
            if remaining and counts[index] < len(record["query_indices"]):
                counts[index] += 1; remaining -= 1
    import numpy as np
    return [np.asarray(record["query_indices"], dtype=np.intp)[np.linspace(0, len(record["query_indices"])-1, count, dtype=int)]
            if count else np.empty(0, dtype=np.intp) for count,record in zip(counts,records)]


def _observe(spec, sources):
    import builtins
    import numpy as np
    safe_names = ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len", "list", "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError", "TypeError")
    namespace = {"np": np, "numpy": np, "__builtins__": {n: getattr(builtins, n) for n in safe_names}}
    # AST validation controls every generated import and rejects direct
    # __import__/private access. SciPy's compiled numerical routines themselves
    # import internal dependencies through the caller's builtins; restricting
    # those to public module spellings breaks installed cKDTree.__init__.
    namespace["__builtins__"]["__import__"] = builtins.__import__
    exec(compile(validate_probe_code(spec.code), "probe_source.py", "exec"), namespace)
    outputs, context_points, selected_counts = {}, 0, []
    for record, ids in zip(sources["scenes"], _queries(sources["scenes"], spec.max_rows)):
        if not len(ids):
            continue
        arrays = []
        for kind in ("points", "colors", "intensity"):
            pin = record[kind]
            stat=Path(pin["path"]).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(pin["bytes"],pin["mtime_ns"]):
                raise ProbeValidationError("Observation metadata changed")
            if hash_file(pin["path"]) != pin["sha256"]:
                raise ProbeValidationError("Observation bytes changed")
            value = np.load(pin["path"], mmap_mode="r", allow_pickle=False)
            if value.dtype.kind not in "fiu":
                raise ProbeValidationError("Observation arrays must be real numeric values")
            arrays.append(value)
        points, colors, intensity = arrays
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or colors.shape != points.shape or intensity.shape not in ((len(points),), (len(points),1)):
            raise ProbeValidationError("Observation arrays are not aligned")
        if "context_points" in record and record["context_points"] != len(points) or ids.max() >= len(points):
            raise ProbeValidationError("Declared scene/query counts disagree with observation arrays")
        intensity = intensity.reshape(-1)
        for value in (points, colors, intensity, ids):
            value.flags.writeable = False
        context_points += len(points); selected_counts.append(len(ids))
        values = namespace["observe"](points, colors, intensity, ids, cache={})
        if not isinstance(values, dict) or not 1 <= len(values) <= MAX_OUTPUTS:
            raise ProbeValidationError("Return one to thirty-two named numeric vectors")
        if outputs and set(values) != set(outputs):
            raise ProbeValidationError("Named observation meanings must be stable across scenes")
        for name, value in values.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name) or name.lower() in _PRIVATE:
                raise ProbeValidationError("Observation name is unsafe or names an outcome")
            array = np.asarray(value)
            if array.ndim != 1 or not 1 <= len(array) <= len(ids) or array.dtype.kind not in "fiu":
                raise ProbeValidationError("Each output must be a real numeric vector bounded by input queries")
            outputs.setdefault(name, []).append(array.astype(np.float64, copy=True))
        for kind in ("points","colors","intensity"):
            pin=record[kind];stat=Path(pin["path"]).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(pin["bytes"],pin["mtime_ns"]):
                raise ProbeValidationError("Observation metadata changed during probing")
    summaries = {}
    for name, pieces in outputs.items():
        values = np.concatenate(pieces)
        finite = values[np.isfinite(values)]
        stats = dict(count=len(values), nan=int(np.isnan(values).sum()), inf=int(np.isinf(values).sum()), finite=len(finite))
        for key, func in (("min",np.min),("max",np.max),("mean",np.mean),("std",np.std)):
            stats[key] = float(func(finite)) if len(finite) else None
        for key, percentile in (("p05",5),("p50",50),("p95",95)):
            stats[key] = float(np.percentile(finite,percentile)) if len(finite) else None
        summaries[name] = dict(shape=[len(values)], dtype="float64", statistics=stats)
    return dict(status="complete", selection=dict(query_count=sum(selected_counts), scene_count=len(selected_counts),
        context_points=context_points, max_input_queries=spec.max_rows,
        query_policy="Round-robin scene allocation, evenly spaced positions in each fixed query inventory; full scene observations retained"),
        observations=summaries)


def _worker(request_path):
    request = json.loads(Path(request_path).read_text())
    start = time.monotonic()
    try:
        spec = ProbeSpec.from_dict(request["spec"])
        if hash_file(request["sources"]["fixture"]["path"]) != request["sources"]["fixture"]["sha256"]:
            raise ProbeValidationError("Fixture manifest changed")
        result = _observe(spec, request["sources"])
    except Exception as error:
        result = dict(status="failed", error_type=type(error).__name__)
    result["elapsed_seconds"] = time.monotonic()-start
    _write(request["result"], result)
    return 0 if result["status"] == "complete" else 1


def _stop(process):
    import psutil
    try:
        owned = psutil.Process(process.pid)
        processes = owned.children(recursive=True) + [owned]
    except psutil.NoSuchProcess:
        return
    for child in reversed(processes):
        try: child.terminate()
        except psutil.NoSuchProcess: pass
    _, alive = psutil.wait_procs(processes, timeout=1)
    for child in alive:
        try: child.kill()
        except psutil.NoSuchProcess: pass
    process.wait(timeout=5)


def execute_probe(spec, *, fixture, output_dir):
    if not isinstance(spec, ProbeSpec): spec = ProbeSpec.from_dict(spec)
    sources = fixture_sources(fixture)
    output = Path(output_dir).resolve(); output.mkdir(parents=True,exist_ok=False)
    request = dict(spec=spec.to_dict(), sources=sources, result=str(output/"worker_result.json"))
    _write(output/"worker_request.json", request)
    receipt = dict(schema_version="semanticurban.semantic_probe.v1", name=spec.name, question=spec.question,
        created_utc=datetime.now(timezone.utc).isoformat(), probe_source_sha256=sha256(spec.code.encode()).hexdigest(),
        executor_sha256=hash_file(__file__), fixture=sources["fixture"], sources=sources,
        spec_sha256=spec_hash(spec),python=sys.version.split()[0],
        packages={name:version(name) for name in ("numpy","scipy","psutil")},
        new_api_calls=0,new_model_fits=0,scope="Conditional full-scene support observations, not label evidence, population frequencies, or learner usefulness",
        limits=dict(max_input_queries=spec.max_rows,max_seconds=spec.max_seconds,max_tree_rss_bytes=MAX_RSS,min_available_bytes=MIN_AVAILABLE),
        interpreter=sys.executable,supervisor_pid=os.getpid())
    process = None; start=time.monotonic(); peak=0; guard=None
    try:
        import psutil
        if psutil.virtual_memory().available < MIN_AVAILABLE:
            raise ProbeValidationError("Desktop reserve unavailable")
        flags=getattr(subprocess,"CREATE_NO_WINDOW",0)|getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0)
        environment={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":""}
        process=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--worker",str(output/"worker_request.json")],cwd=ROOT,env=environment,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=flags)
        receipt.update(worker_pid=process.pid, worker_created_time=psutil.Process(process.pid).create_time())
        _write(output/"started.json",receipt)
        while process.poll() is None:
            try:
                worker=psutil.Process(process.pid); tree=worker.children(recursive=True)+[worker]
                rss=sum(p.memory_info().rss for p in tree if p.is_running());peak=max(peak,rss)
            except psutil.NoSuchProcess: rss=0
            if time.monotonic()-start > spec.max_seconds: guard="wall_limit"
            elif rss > MAX_RSS: guard="memory_limit"
            elif psutil.virtual_memory().available < MIN_AVAILABLE: guard="desktop_reserve"
            if guard: _stop(process);break
            time.sleep(0.05)
        if guard or not (output/"worker_result.json").exists():
            receipt.update(status="failed",error_type="ProbeGuardError" if guard else "MissingWorkerResult")
        else:
            result=json.loads((output/"worker_result.json").read_text());validate_worker_result(result,spec)
            if result["status"]=="complete" and process.returncode!=0:
                raise ProbeValidationError("Worker status and exit code disagree")
            receipt.update(result)
    except Exception as error:
        if process is not None and process.poll() is None:_stop(process)
        receipt.update(status="failed",error_type=type(error).__name__)
    receipt.update(guard=guard,peak_tree_rss_bytes=peak,elapsed_seconds=time.monotonic()-start)
    if not (output/"started.json").exists():_write(output/"started.json",receipt)
    _write(output/"probe_receipt.json",receipt)
    return receipt


def validate_worker_result(result,spec):
    if not isinstance(result,dict) or result.get("status") not in {"complete","failed"}:
        raise ProbeValidationError("Invalid worker result")
    if result["status"]=="failed":
        if set(result)!={"status","error_type","elapsed_seconds"} or not _NAME.fullmatch(result["error_type"]):
            raise ProbeValidationError("Invalid worker error envelope")
    else:
        if set(result)!={"status","selection","observations","elapsed_seconds"}:
            raise ProbeValidationError("Worker leaked nonaggregate fields")
        if set(result["selection"])!={"query_count","scene_count","context_points","max_input_queries","query_policy"}:
            raise ProbeValidationError("Worker leaked alignment details")
        if not 1<=result["selection"]["query_count"]<=spec.max_rows:
            raise ProbeValidationError("Input query ceiling violated")
        selection=result["selection"]
        if (any(type(selection[k]) is not int or selection[k]<1 for k in ("query_count","scene_count","context_points","max_input_queries"))
                or selection["scene_count"]>min(16,selection["query_count"]) or selection["max_input_queries"]!=spec.max_rows
                or not isinstance(selection["query_policy"],str)):
            raise ProbeValidationError("Invalid aggregate observation counts")
        if not isinstance(result["observations"],dict) or not 1<=len(result["observations"])<=MAX_OUTPUTS:
            raise ProbeValidationError("Wrong observation count")
        stat_keys={"count","nan","inf","finite","min","max","mean","std","p05","p50","p95"}
        for name,value in result["observations"].items():
            if not _NAME.fullmatch(name) or name.lower() in _PRIVATE or set(value)!={"shape","dtype","statistics"} or value["dtype"]!="float64":
                raise ProbeValidationError("Unexpected observation fields")
            stats=value["statistics"];shape=value["shape"]
            if not isinstance(shape,list) or len(shape)!=1 or type(shape[0]) is not int or not 1<=shape[0]<=spec.max_rows or set(stats)!=stat_keys:
                raise ProbeValidationError("Invalid observation shape/statistics")
            if any(type(stats[k]) is not int or stats[k]<0 for k in ("count","nan","inf","finite")) or stats["count"]!=shape[0] or stats["nan"]+stats["inf"]+stats["finite"]!=shape[0]:
                raise ProbeValidationError("Observation counts disagree")
            if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v)) for v in stats.values()):
                raise ProbeValidationError("Statistics must be finite scalars or null")
    if type(result["elapsed_seconds"]) not in (int,float) or not math.isfinite(result["elapsed_seconds"]) or result["elapsed_seconds"]<0:
        raise ProbeValidationError("Bad worker duration")
    json.dumps(result,allow_nan=False)


def stop_owned_from_receipt(path):
    """Outer CLI-timeout cleanup; refuse PID reuse or unrelated command lines."""
    import psutil
    path=Path(path).resolve(strict=True)
    receipt=json.loads(path.read_text())
    try:
        worker=psutil.Process(receipt["worker_pid"])
        if abs(worker.create_time()-receipt["worker_created_time"])>0.000001:
            return False
        if str(path.parent/"worker_request.json") not in worker.cmdline():
            return False
        tree=worker.children(recursive=True)+[worker]
        for process in tree:
            try:process.terminate()
            except psutil.NoSuchProcess:pass
        _,alive=psutil.wait_procs(tree,timeout=1)
        for process in alive:
            try:process.kill()
            except psutil.NoSuchProcess:pass
        return True
    except psutil.NoSuchProcess:
        return False


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec",type=Path);parser.add_argument("--fixture",type=Path);parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--stop-owned",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.stop_owned:
        stop_owned_from_receipt(args.stop_owned);return 0
    if args.worker:return _worker(args.worker)
    if not args.spec or not args.fixture or not args.output_dir:parser.error("--spec, --fixture and --output-dir required")
    result=execute_probe(ProbeSpec.from_dict(json.loads(args.spec.read_text(encoding="utf-8-sig"))),fixture=args.fixture,output_dir=args.output_dir)
    print(json.dumps(result,indent=2,allow_nan=False));return 0 if result["status"]=="complete" else 1


if __name__=="__main__":raise SystemExit(main())
