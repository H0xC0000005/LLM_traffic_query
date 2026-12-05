"""Researcher-only paired normal diagnostic on existing qualification queries.

One Original16 evaluation and one cached-parent hook per scene. No learner,
labels, API or new output-query selection; private reports contain aggregates.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban import development_feedback as b
from experiments.semanticurban import qualify_semantic_candidate as qualifier
from experiments.semanticurban import semantic_probe
from experiments.semanticurban import verify_semantic_result as saved_verification
from experiments.semanticurban.semantic_probe import fixture_sources
from experiments.semanticurban.verify_semantic_result import _mapping_names

PARENT_SHA = "c8ffa563b6a6bea9a785193acb35e4b3d359e25cfda5d32d2a36238cda41cb60"
PROGRAM_SHA = "7c688c7b220af8b8b7682333130fdfec1fa02174afdc3a5cf68d8ce654bac5e3"
FREEZE_SHA = "40e1dfb5e07589766d4064f48e10bc5627b255ea7751b04dc1fef3a8f763e2ad"
SCHEMA = "semanticurban.paired-normal-check.v1"
RADII = ((0.20, "0p20m"), (0.40, "0p40m"))
MAX_HITS = 131072


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selected_queries(record):
    import numpy as np
    # Exact frozen qualifier policy, not a new first-64 or probe subset.
    count = min(64, len(record["query_indices"]))
    return np.asarray(record["query_indices"], dtype=np.intp)[
        np.linspace(0, len(record["query_indices"]) - 1, count, dtype=int)]


def layout(old_names, new_names):
    require(len(old_names) == 16 and len(new_names) == 18 and len(set(old_names)) == 16 and len(set(new_names)) == 18,
            "Expected unique Original16 and R5 eighteen-column schemas")
    result = {}
    replaced = set()
    for radius, suffix in RADII:
        names = dict(old_disagreement="normal_dispersion_" + suffix,
            old_fraction="normal_support_fraction_" + suffix,
            new_disagreement="normal_cell_disagreement_" + suffix,
            new_count="normal_accepted_cell_count_" + suffix,
            new_fraction="normal_accepted_cell_fraction_" + suffix)
        require(all(name in (old_names if key.startswith("old_") else new_names) for key, name in names.items()),
                "Required named normal feature is missing")
        result[suffix] = dict(radius=radius, names=names, indices={key: (old_names if key.startswith("old_") else new_names).index(name)
                                                                 for key, name in names.items()})
        replaced.update((names["old_disagreement"], names["old_fraction"]))
    common = [name for name in old_names if name not in replaced]
    require(len(common) == 12 and all(name in new_names for name in common), "Unrelated named columns differ")
    return dict(scales=result, retained=[dict(name=name, old_index=old_names.index(name), new_index=new_names.index(name)) for name in common],
        actual_old_order=list(old_names), actual_new_order=list(new_names),
        placement_caveat="Actual assembly retains twelve outputs then appends six at12..17; the requested5..10 global placement was not realized. Joins use names.")


def _qualified(receipt, job, fixture):
    evidence = receipt.get("computation_evidence", {})
    require(receipt.get("status") == "qualified" and receipt.get("job", {}).get("evaluation_id") == job["evaluation_id"]
            and receipt["fixture"] == fixture and receipt["worker"]["sha256"] == b.file_hash(qualifier.__file__)
            and evidence.get("candidate_id") == job["candidate_id"] and evidence.get("valid") is True
            and evidence.get("label_access") is False and evidence.get("learner_fits") == 0
            and evidence.get("columns") == _mapping_names(b.checked(job["mapping"]))
            and evidence.get("queries") == 192 and evidence.get("per_scene_queries") == [64, 64, 64],
            "Existing qualification does not bind the same192 observation-only queries")


def build_spec(parent_job, candidate_job, parent_receipt, candidate_receipt, source_freeze, output_dir):
    old, new = load(parent_job), load(candidate_job)
    b.verify_job(old); b.verify_job(new)
    require(old["extractor"]["sha256"] == PARENT_SHA, "Original16 source differs")
    program = Path(new["extractor"]["path"]).parent / "delta.py"
    require(b.file_hash(program) == PROGRAM_SHA and b.file_hash(source_freeze) == FREEZE_SHA,
            "R5 program or heapq recovery freeze differs")
    require(any(Path(item["path"]).resolve() == program.resolve() and item["sha256"] == PROGRAM_SHA for item in new["dependencies"]),
            "R5 job does not pin the exact delta program")
    old_receipt, new_receipt = load(parent_receipt), load(candidate_receipt)
    fixture = old_receipt["fixture"]
    b.checked(fixture)
    _qualified(old_receipt, old, fixture); _qualified(new_receipt, new, fixture)
    sources = fixture_sources(fixture["path"])
    require(len(sources["scenes"]) == 3, "Use exactly the three common qualification scenes")
    selections = [dict(queries=len(selected_queries(row)), query_ids_sha256=b._raw(selected_queries(row).astype("<i8")),
                       context_points=row["context_points"]) for row in sources["scenes"]]
    require([row["queries"] for row in selections] == [64, 64, 64], "Qualification query count differs")
    names = [_mapping_names(b.checked(job["mapping"])) for job in (old, new)]
    output = Path(output_dir).resolve()
    require(output.is_relative_to(b.REPO), "Paired output must stay in the improvement checkout")
    body = dict(schema=SCHEMA, parent_job=b.pin(parent_job), candidate_job=b.pin(candidate_job),
        parent_receipt=b.pin(parent_receipt), candidate_receipt=b.pin(candidate_receipt), source_freeze=b.pin(source_freeze),
        fixture=fixture, selections=selections, layout=layout(*names), output_dir=str(output),
        implementation=b.pin(__file__), helpers=[b.pin(b.__file__), b.pin(qualifier.__file__),
            b.pin(semantic_probe.__file__), b.pin(saved_verification.__file__)],
        query_policy="Exact qualifier np.linspace positions across each frozen inventory, max64 per scene",
        researcher_diagnostic=True, llm_chosen_construction_probe=False, feedback_to_feature_api=False)
    return {**body, "spec_id": b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec.get("researcher_diagnostic") is True
            and spec.get("llm_chosen_construction_probe") is False and spec.get("feedback_to_feature_api") is False,
            "Paired diagnostic contract changed")
    require(spec["spec_id"] == b.digest({key: value for key, value in spec.items() if key != "spec_id"}), "Paired spec identity differs")
    for item in [spec["implementation"], *spec["helpers"]]:
        b.checked(item)
    rebuilt = build_spec(*(b.checked(spec[key]) for key in ("parent_job", "candidate_job", "parent_receipt", "candidate_receipt", "source_freeze")),
                         spec["output_dir"])
    require(rebuilt == spec, "Paired diagnostic sources changed")
    return spec


def stats(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float64)
    require(np.isfinite(values).all(), "Nonfinite diagnostic summary")
    result = dict(count=len(values))
    for key, quantile in (("min", 0), ("p05", .05), ("p50", .5), ("p95", .95), ("p99", .99), ("max", 1)):
        result[key] = float(np.quantile(values, quantile)) if len(values) else None
    result["mean"] = float(values.mean()) if len(values) else None
    return result


def summarize(rows):
    import numpy as np
    def vector(key): return np.asarray([row[key] for row in rows])
    n, occupied, old_m, new_m, k = [vector(key).astype(np.int64) for key in ("N", "O", "M_old", "M_new", "K")]
    old_d, new_d = vector("old_disagreement"), vector("new_disagreement")
    old_f, new_f = vector("old_fraction").astype(np.float32), vector("new_fraction").astype(np.float32)
    require(((n > 0) & (occupied > 0) & (occupied <= n) & (k <= occupied) & (k >= 0) & (old_m <= n) & (new_m <= n)).all(),
            "Neighborhood/cardinality invariant differs")
    require(np.array_equal(old_f, (old_m / n).astype(np.float32)) and np.array_equal(new_f, (k / occupied).astype(np.float32)),
            "Named support fractions do not match exact cached status counts")
    old_valid, new_valid = old_d >= 0, new_d >= 0
    require(np.array_equal(old_valid, (old_m >= 6) & (4 * old_m >= n))
            and np.array_equal(new_valid, (k >= 6) & (4 * k >= occupied)), "Availability masks differ from declared gates")
    both = old_valid & new_valid
    difference = np.abs(new_d[both] - old_d[both])
    estimate = old_f.astype(np.float64) * n
    rounded = np.rint(estimate).astype(np.int64)
    # Half an upward float32 ULP is conservative at powers of two too.
    bound = .5 * np.abs(np.spacing(old_f)).astype(np.float64) * n + 8*np.finfo(np.float64).eps*np.maximum(n, 1)
    require((np.abs(estimate-old_m) <= bound).all(), "Old support fraction exceeds float32 reconstruction bound")
    multiple = n != occupied
    return dict(queries=len(rows), availability=dict(old_valid=int(old_valid.sum()), new_valid=int(new_valid.sum()), both_valid=int(both.sum()),
        old_only=int((old_valid & ~new_valid).sum()), new_only=int((new_valid & ~old_valid).sum()), both_unavailable=int((~old_valid & ~new_valid).sum())),
        disagreement_absdiff_both_valid=stats(difference), disagreement_absdiff_multiplicity_zero=stats(np.abs(new_d[both & ~multiple]-old_d[both & ~multiple])),
        disagreement_absdiff_multiplicity_positive=stats(np.abs(new_d[both & multiple]-old_d[both & multiple])),
        changed_both_valid={str(tolerance): int((difference > tolerance).sum()) for tolerance in (0, 1e-7, 1e-6, 1e-4)},
        support_fraction_signed_difference=stats(new_f.astype(np.float64)-old_f.astype(np.float64)),
        support_fraction_absdiff=stats(np.abs(new_f.astype(np.float64)-old_f.astype(np.float64))),
        raw_neighbors_N=stats(n), occupied_cells_O=stats(occupied), multiplicity_fraction=stats((n-occupied)/n),
        queries_with_multiple_rows_in_a_cell=int(multiple.sum()), accepted_raw_rows_old=stats(old_m), accepted_raw_rows_new=stats(new_m),
        old_vs_new_fit_acceptance_count_mismatches=int((old_m != new_m).sum()), accepted_cells_K=stats(k),
        pooled_acceptance_status_mismatch_occurrences=int(sum(row["status_mismatches"] for row in rows)),
        queries_with_acceptance_status_mismatches=int(sum(row["status_mismatches"] > 0 for row in rows)),
        status_count_scope="Query-neighbor occurrences; overlapping neighborhoods may count the same row repeatedly",
        K_minus_old_accepted_rows=stats(k-old_m), K_minus_rounded_oldfraction_times_N=stats(k-rounded),
        float32_reconstruction=dict(unambiguous_queries=int((bound < .5).sum()), ambiguous_queries=int((bound >= .5).sum()),
            rounded_estimate_matches_direct_old_M=int((rounded == old_m).sum()), max_half_ulp_times_N_bound=float(bound.max()),
            max_abs_estimate_minus_direct_M=float(np.abs(estimate-old_m).max())))


def measure_scene(old_extractor, new_extractor, observations, ids, schema):
    """One F0 call; loading a parent from the new hook is explicitly blocked."""
    import numpy as np
    from experiments.semanticurban.data import Scene
    application = old_extractor.for_scene(Scene("paired_diagnostic", *observations))
    old = application.transform(ids)
    original_hash = b._raw(old)
    namespace = new_extractor.function.__globals__
    config, original_loader = namespace["_CONFIG"], namespace["_load"]
    require(config["before"] == list(old_extractor.names) and config["after"] == list(new_extractor.names), "Wrapper schemas differ")
    delta = original_loader("delta.py", "apply_feature_change")
    hook = namespace.get("extract_from_parent")
    require(callable(hook), "Candidate has no qualified cached-parent hook")
    def delta_only(relative, symbol):
        require(relative == "delta.py" and symbol == "apply_feature_change", "Second parent load or undeclared module is forbidden")
        return original_loader(relative, symbol)
    change_cache = {}
    namespace["_load"] = delta_only
    try:
        new = hook(*application.observations, ids, old, cache=change_cache)
    finally:
        namespace["_load"] = original_loader
    require(new.dtype == np.float32 and new.shape == (len(ids), len(new_extractor.names)) and np.isfinite(new).all()
            and b._raw(old) == original_hash, "Paired outputs or parent immutability differ")
    require(all(np.array_equal(old[:, row["old_index"]], new[:, row["new_index"]]) for row in schema["retained"]),
            "An unrelated named output changed")
    state = application.cache["semanticurban.supplementary_geometry.v1"][1]
    new_state = change_cache[config["namespace"]]["delta"][delta.__globals__["_CACHE_KEY"]]
    old_status, new_status = state["normal_fits"][1], new_state["status"]
    xyz, tree = state["xyz"], state["raw_tree"]
    rows = {suffix: [] for _, suffix in RADII}
    margin = 1 + 16*np.finfo(np.float64).eps
    for destination, query in enumerate(ids):
        center = xyz[query]
        count = int(tree.query_ball_point(center, .40*margin, eps=0, workers=1, return_length=True))
        require(count <= MAX_HITS, "Diagnostic neighborhood exceeds the bounded materialization cap")
        hits = np.asarray(tree.query_ball_point(center, .40*margin, eps=0, workers=1, return_sorted=True), dtype=np.intp)
        delta_xyz = xyz[hits] - center
        distance2 = np.einsum("ij,ij->i", delta_xyz, delta_xyz, optimize=False)
        for radius, suffix in RADII:
            selected = hits[distance2 <= radius**2]
            scaled = np.floor(xyz[selected] / .05)
            require(np.isfinite(scaled).all() and ((scaled >= -(2.0**63)) & (scaled < 2.0**63)).all(), "Diagnostic cell-grid range differs")
            cells = scaled.astype(np.int64)
            require((old_status[selected] != 0).all() and (new_status[selected] != 0).all(), "A pooled row lacks its already-computed normal fit")
            old_good, new_good = old_status[selected] == 2, new_status[selected] == 2
            occupied, k = len(np.unique(cells, axis=0)), len(np.unique(cells[new_good], axis=0))
            indices = schema["scales"][suffix]["indices"]
            count_value = float(new[destination, indices["new_count"]])
            require(count_value == k and k <= 2**24, "New accepted-cell output differs from exact cached membership")
            row = dict(N=len(selected), O=occupied, M_old=int(old_good.sum()), M_new=int(new_good.sum()), K=k,
                       status_mismatches=int((old_good != new_good).sum()))
            for name in ("old_disagreement", "old_fraction", "new_disagreement", "new_fraction"):
                row[name] = float((old if name.startswith("old_") else new)[destination, indices[name]])
            rows[suffix].append(row)
    return rows


def run_spec(spec):
    import numpy as np
    verify_spec(spec)
    output = Path(spec["output_dir"])
    require(not output.exists(), "Paired output exists; preserve it")
    old_job, new_job = [load(b.checked(spec[key])) for key in ("parent_job", "candidate_job")]
    b._native(old_job); b._native(new_job)
    old, new = b._load_extractor(old_job), b._load_extractor(new_job)
    require(layout(list(old.names), list(new.names)) == spec["layout"], "Loaded named schemas differ")
    config = new.function.__globals__["_CONFIG"]
    parent_path = (new.source_path.parent / config["parent_entry"]).resolve()
    require(b.file_hash(parent_path) == PARENT_SHA and config["parent_symbol"] == "extract_expert_features"
            and any(Path(row["path"]).resolve() == parent_path and row["sha256"] == PARENT_SHA for row in new_job["dependencies"]),
            "Cached-parent hook does not bind the exact Original16 source")
    sources = fixture_sources(b.checked(spec["fixture"]))
    started = time.monotonic()
    all_rows = {suffix: [] for _, suffix in RADII}
    for index, source in enumerate(sources["scenes"]):
        arrays = [np.load(b.checked(source[key]), mmap_mode="r", allow_pickle=False) for key in ("points", "colors", "intensity")]
        points, colors, intensity = arrays
        require(points.shape == colors.shape and points.ndim == 2 and points.shape[1] == 3
                and intensity.shape in ((len(points),), (len(points), 1)) and len(points) == source["context_points"], "Full observation schema differs")
        ids = selected_queries(source)
        require(b._raw(ids.astype("<i8")) == spec["selections"][index]["query_ids_sha256"] and ids.max() < len(points), "Existing qualification query identity differs")
        observations = (points, colors, intensity.reshape(-1))
        for value in (*observations, ids):
            value.flags.writeable = False
        scene_rows = measure_scene(old, new, observations, ids, spec["layout"])
        for suffix, rows in scene_rows.items(): all_rows[suffix].extend(rows)
        del arrays, observations, scene_rows, points, colors, intensity
        gc.collect()
    report = dict(schema=SCHEMA + ".result", spec_id=spec["spec_id"], status="complete", elapsed_seconds=time.monotonic()-started,
        queries=sum(row["queries"] for row in spec["selections"]), scenes=len(sources["scenes"]),
        full_context_points=sum(row["context_points"] for row in spec["selections"]), scales={key: summarize(rows) for key, rows in all_rows.items()},
        layout=spec["layout"], selections=spec["selections"],
        work=dict(original16_feature_calls=3, new_cached_parent_hook_calls=3, new_standalone_feature_calls=0,
                  label_arrays=0, learner_fits=0, api_requests=0, new_output_queries=0),
        researcher_diagnostic=True, llm_chosen_construction_probe=False, feedback_to_feature_api=False,
        scope="The exact192 prior technical qualification queries with full scene context; no population-frequency or utility claim",
        limits=["Old support-times-N is a float32 reconstruction; direct cached accepted-row counts and explicit ULP bounds are reported.",
                "Both-valid disagreement differences exclude unavailable -1 sentinels; availability mismatches are reported separately.",
                "This bounded feature-execution diagnostic does not establish learner usefulness, physical reliability or cohort-wide prevalence.",
                "The implemented new global order appends six outputs; utility would bundle weighting/support/count changes and actual column placement."])
    output.mkdir(parents=True, exist_ok=False)
    b.write_new(output / "spec.snapshot.json", spec)
    b.write_new(output / "paired_summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--inputs", type=Path, help="JSON object with build_spec keyword inputs; plan only")
    parser.add_argument("--write-spec", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    require(bool(args.spec) != bool(args.inputs), "Provide one frozen spec or input document")
    if args.inputs:
        require(not args.run, "Input mode only plans")
        spec = build_spec(**load(args.inputs))
        if args.write_spec: b.write_new(args.write_spec, spec)
    else:
        require(not args.write_spec, "Frozen spec mode cannot republish")
        spec = verify_spec(load(args.spec))
    if args.run:
        result = run_spec(spec)
        print(json.dumps({key: result[key] for key in ("status", "queries", "full_context_points", "elapsed_seconds", "work")}, indent=2))
    else:
        print(json.dumps(dict(status="plan", spec_id=spec["spec_id"], existing_queries=192, original16_calls=3,
                             cached_parent_hook_calls=3, labels=0, fits=0, api_requests=0, output_dir=spec["output_dir"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
