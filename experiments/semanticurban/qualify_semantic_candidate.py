"""Bounded observation-only Urban qualification, no labels or learner imports."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban.development_feedback import (
    _column_statistics, _load_extractor, _native, checked, pin, verify_job, write_new,
)


def check_application(extractor, observations, ids):
    """Full/warm/reverse/fresh split calls must agree in canonical float32."""
    import numpy as np
    from experiments.semanticurban.data import Scene
    scene = Scene("qualification", *observations)
    application = extractor.for_scene(scene)
    full = application.transform(ids)
    if full.dtype != np.float32:
        raise ValueError("Output must have canonical float32 dtype")
    if not np.array_equal(application.transform(ids), full):
        raise ValueError("Warm repeat changes feature outputs")
    if not np.array_equal(application.transform(ids[::-1])[::-1], full):
        raise ValueError("Query order changes feature outputs")
    if application.transform(ids[:0]).shape != (0, len(extractor.names)):
        raise ValueError("Empty query schema differs")
    del application
    gc.collect()
    split_application = extractor.for_scene(scene)
    pieces = [split_application.transform(part) for part in np.array_split(ids, 2)]
    if not np.array_equal(np.concatenate(pieces), full):
        raise ValueError("Query batch composition changes feature outputs")
    # Parent hook must implement the same standalone output on fixed observations.
    namespace = extractor.function.__globals__
    hook = namespace.get("extract_from_parent")
    if hook is not None:
        config = namespace["_CONFIG"]
        parent = namespace["_load"](config["parent_entry"], config["parent_symbol"])(
            *observations, ids, cache={}, **config["parent_options"])
        parent = np.asarray(parent, dtype=np.float32)
        actual = hook(*observations, ids, parent, cache={})
        if actual.dtype != np.float32 or not np.array_equal(actual, full):
            raise ValueError("Trusted parent-reuse hook differs from standalone output")
    return full, {"finite_float32": True, "warm_repeat": True, "warm_reversed_order": True,
                  "fresh_cache_chunking": True, "empty_queries": True,
                  "trusted_parent_hook_equivalence": True if hook else "not_applicable"}


def qualify_candidate(job, fixture_manifest, *, output_dir=None, max_queries_per_scene=64):
    """Check at most 3×64 frozen queries against full immutable observations.

    Fixture schema is shared with semantic_probe. No labels, identity columns,
    outcome records, cached RFs or training imports are read by this function.
    """
    import numpy as np
    from experiments.semanticurban.semantic_probe import fixture_sources
    if type(max_queries_per_scene) is not int or not 1 <= max_queries_per_scene <= 64:
        raise ValueError("Qualification allows 1..64 queries per scene")
    verify_job(job); _native(job)
    sources = fixture_sources(fixture_manifest)
    if not 1 <= len(sources["scenes"]) <= 3:
        raise ValueError("Qualification fixture requires at most three scenes")
    start = time.monotonic()
    extractor = _load_extractor(job)
    matrices, checks, counts = [], [], []
    for record in sources["scenes"]:
        arrays = [np.load(checked(record[k]), mmap_mode="r", allow_pickle=False)
                  for k in ("points", "colors", "intensity")]
        points, colors, intensity = arrays
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or colors.shape != points.shape or intensity.shape not in ((len(points),), (len(points), 1))
                or any(a.dtype.kind not in "fiu" for a in arrays)):
            raise ValueError("Observation arrays do not satisfy aligned real scene contract")
        if record.get("context_points", len(points)) != len(points):
            raise ValueError("Full context count differs")
        count = min(max_queries_per_scene, len(record["query_indices"]))
        ids = np.asarray(record["query_indices"], dtype=np.intp)[
            np.linspace(0, len(record["query_indices"])-1, count, dtype=int)]
        if ids.max() >= len(points):
            raise ValueError("Query IDs lie outside full scene")
        observations = (points, colors, intensity.reshape(-1))
        for a in (*observations, ids):
            a.flags.writeable = False
        matrix, passed = check_application(extractor, observations, ids)
        matrices.append(matrix); checks.append(passed); counts.append(len(ids))
        del arrays, observations, matrix
        gc.collect()
    evidence = {"schema": "semanticurban.computation-qualification.v1", "candidate_id": job["candidate_id"],
                "evaluation_id": job["evaluation_id"], "valid": True, "queries": sum(counts),
                "scenes": len(counts), "per_scene_queries": counts, "checks": checks,
                "columns": list(extractor.names), "label_access": False, "learner_fits": 0}
    distributions = {"schema": "semanticurban.feature-distributions.v1", "candidate_id": job["candidate_id"],
                     "population": "fixed bounded technical fixture; no population-frequency claim",
                     "n_rows": sum(counts), "columns": _column_statistics(np.concatenate(matrices), extractor.names)}
    receipt = {"status": "qualified", "job": {"evaluation_id": job["evaluation_id"]},
               "fixture": sources["fixture"], "worker": pin(__file__),
               "elapsed_seconds": time.monotonic()-start, "computation_evidence": evidence,
               "distribution_evidence": distributions}
    if output_dir:
        write_new(Path(output_dir) / "qualification_receipt.json", receipt)
        write_new(Path(output_dir) / "computation_evidence.json", evidence)
        write_new(Path(output_dir) / "feature_statistics.json", distributions)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-queries-per-scene", type=int, default=64)
    args = parser.parse_args(argv)
    try:
        receipt = qualify_candidate(json.loads(Path(args.job).read_text()), args.fixture,
                    output_dir=args.output_dir, max_queries_per_scene=args.max_queries_per_scene)
    except Exception as exc:
        # Arbitrary generated exceptions may contain observation rows.
        write_new(Path(args.output_dir) / "qualification_failure.json", {"status": "failed", "exception_type": type(exc).__name__})
        print(json.dumps({"status": "failed", "exception_type": type(exc).__name__}))
        return 1
    print(json.dumps({"status": receipt["status"], "elapsed_seconds": receipt["elapsed_seconds"],
                      "queries": receipt["computation_evidence"]["queries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
