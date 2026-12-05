"""Target-free cached check of D2's absolute-versus-signed RGB encoding.

No observation extraction, label/model/outcome reader, API or learner exists in
this module. Planning pins complete feature manifests; --run reads their caches.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.semanticurban import development_feedback as b
from experiments.semanticurban.verify_semantic_result import BASE_COLUMNS, _mapping_names


SCHEMA = "semanticurban.cached-RGB-reencoding-check.v1"
MEDIAN_NAMES = tuple("rgb_context_median_" + color + "_0p40m" for color in ("red", "green", "blue"))
SIGNED_NAMES = tuple("rgb_context_signed_delta_" + color + "_0p40m" for color in ("red", "green", "blue"))
CONTRAST = "rgb_context_contrast_0p40m"
SUPPORT = "rgb_context_support_voxels_0p40m"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _source(path):
    job = load(path)
    b.verify_job(job)
    require(job["n_fit"] == 420000 and job["n_dev"] == 247827,
            "Algebra check requires the frozen full development cohort")
    manifest_path = Path(job["output_dir"]) / "feature_manifest.json"
    manifest = load(manifest_path)
    names = tuple(_mapping_names(b.checked(job["mapping"])))
    require(manifest["candidate_id"] == job["candidate_id"]
            and manifest["evaluation_id"] == job["evaluation_id"] and manifest["columns"] == list(names),
            "Feature manifest identifies another frozen program")
    return job, manifest, names, dict(job=b.pin(path), feature_manifest=b.pin(manifest_path))


def build_spec(parent_job_path, median_job_path, signed_job_path, output_dir):
    parent, pm, pn, pp = _source(parent_job_path)
    median, mm, mn, mp = _source(median_job_path)
    signed, sm, sn, sp = _source(signed_job_path)
    require(len(pn) == 29 and CONTRAST in pn and SUPPORT in pn
            and mn == pn + MEDIAN_NAMES and sn == pn + SIGNED_NAMES,
            "Expected unchanged C1 parent29 plus exact median/signed triples")
    require(median["parent_job"] == parent and signed["parent_job"] == parent
            and median["parent_feature_manifest"] == pp["feature_manifest"]
            and signed["parent_feature_manifest"] == pp["feature_manifest"],
            "Both constructions must use the same exact C1 recipient")
    require(parent["protocol_id"] == median["protocol_id"] == signed["protocol_id"]
            and b._reference(parent) == b._reference(median) == b._reference(signed),
            "Source protocols/observation contexts differ")
    scenes = {row["scene_id"] for row in b._reference(parent)["records"]}
    require(len(scenes) == 120 and all(set(m["scenes"]) == scenes for m in (pm, mm, sm)),
            "Both complete120-scene feature manifests are required")
    output = Path(output_dir).resolve()
    require(output.is_relative_to(b.REPO), "Check outputs must stay in the improvement mirror")
    body = dict(schema=SCHEMA, parent=pp, median=mp, signed=sp, output_dir=str(output),
                counts=dict(fit=420000, score=247827), reference_plan=parent["reference_plan"],
                implementation=b.pin(__file__), helper=b.pin(b.__file__),
                labels_opened=False, model_reads=0, learner_fits=0, api_requests=0,
                purpose="Check equal supported color information under absolute and signed coordinates, not utility")
    return {**body, "spec_id": b.digest(body)}


def verify_spec(spec):
    require(spec.get("schema") == SCHEMA and spec["spec_id"] == b.digest({k: v for k, v in spec.items() if k != "spec_id"}),
            "Algebra spec identity differs")
    b.checked(spec["implementation"])
    b.checked(spec["helper"])
    rebuilt = build_spec(b.checked(spec["parent"]["job"]), b.checked(spec["median"]["job"]),
                         b.checked(spec["signed"]["job"]), spec["output_dir"])
    require(rebuilt == spec, "Frozen algebra-check inputs changed")
    return spec


def ulp32(values):
    import numpy as np
    values = np.asarray(values, dtype=np.float32)
    upper = np.nextafter(values, np.float32(np.inf)).astype(np.float64)
    lower = np.nextafter(values, np.float32(-np.inf)).astype(np.float64)
    middle = values.astype(np.float64)
    return np.maximum(upper - middle, middle - lower)


def check_arrays(base, parent, median, signed, *, contrast_index=26, support_index=28):
    import numpy as np
    require(base.ndim == 2 and base.shape[1] == 11 and parent.shape == (len(base), 29)
            and median.shape == signed.shape == (len(base), 32)
            and all(x.dtype == np.float32 and np.isfinite(x).all() for x in (base, parent, median, signed)),
            "Unexpected finite float32 cache schema")
    require(median[:, :29].tobytes() == parent.tobytes() and signed[:, :29].tobytes() == parent.tobytes(),
            "A compared view changed the C1 parent29")
    support = parent[:, support_index]
    require(np.all((support == 0) | ((support >= 8) & (support == np.floor(support)))),
            "Retained C1 support no longer follows its documented availability rule")
    valid = support >= 8
    med, delta = median[:, 29:32], signed[:, 29:32]
    require(np.all(med[~valid] == 0) and np.all(delta[~valid] == 0),
            "Unavailable triple is not the shared zero fallback")
    require(np.all((base[:, :3] >= 0) & (base[:, :3] <= 255))
            and np.all((med >= 0) & (med <= 1)) and np.all((delta >= -1) & (delta <= 1)),
            "Recorded RGB or its normalized encodings lie outside the stated range")
    q = base[valid, :3].astype(np.float64) / 255.0
    m = med[valid].astype(np.float64)
    d = delta[valid].astype(np.float64)
    # m and d each received one float32 conversion. Summing half their local
    # maximum adjacent spacings bounds the two rounding errors. The extra
    # float64 allowance covers division/subtraction/reduction roundoff.
    algebra_bound = .5 * (ulp32(med[valid]) + ulp32(delta[valid])) + 16 * np.finfo(np.float64).eps
    algebra_error = np.abs(d - (q - m))
    require(np.all(algebra_error <= algebra_bound), "Signed triple is not the normalized-query-minus-median view within float32 rounding")
    retained_contrast = parent[valid, contrast_index]
    rms = np.sqrt(np.mean(d * d, axis=1))
    # RMS is 1/sqrt(3)-Lipschitz in Euclidean norm. Bound each signed
    # component's half-ULP, plus the stored contrast's half-ULP and float64 work.
    rms_bound = np.sqrt(np.mean((.5 * ulp32(delta[valid])) ** 2, axis=1)) + .5 * ulp32(retained_contrast) + 32 * np.finfo(np.float64).eps
    rms_error = np.abs(rms - retained_contrast.astype(np.float64))
    require(np.all(rms_error <= rms_bound), "Signed RMS disagrees with retained C1 contrast beyond the stated float32 bound")
    def maximum(value):
        return float(np.max(value)) if value.size else 0.0
    return dict(queries=len(base), supported=int(valid.sum()), unavailable=int((~valid).sum()),
        parent40_bitwise_equal=True, zero_unavailable_triples=True,
        maximum_algebra_error=maximum(algebra_error), maximum_algebra_bound=maximum(algebra_bound),
        maximum_algebra_error_to_local_bound=maximum(algebra_error / algebra_bound),
        maximum_rms_error=maximum(rms_error), maximum_rms_bound=maximum(rms_bound),
        maximum_rms_error_to_local_bound=maximum(rms_error / rms_bound))


def run_spec(spec):
    import numpy as np
    verify_spec(spec)
    sources = {name: _source(b.checked(spec[name]["job"])) for name in ("parent", "median", "signed")}
    parent_job, _, parent_names, _ = sources["parent"]
    ref, query_manifest = b._reference(parent_job), b._manifest(parent_job)
    counts = {role: 0 for role in ("fit", "score")}
    hashes = {role: sha256() for role in ("fit", "score")}
    rows = []
    for index, record in enumerate(ref["records"]):
        ids = b._ids(query_manifest, record)
        matrices = {name: b._saved_features(manifest["scenes"][record["scene_id"]], job, record, ids, names)
                    for name, (job, manifest, names, _) in sources.items()}
        base = b._reference_cache(parent_job, record, "specialist", ids)[:, :11].copy()
        require(record["reference_caches"]["specialist"]["columns"][:11] == list(BASE_COLUMNS),
                "Baseline column order differs")
        result = check_arrays(base, matrices["parent"], matrices["median"], matrices["signed"],
                              contrast_index=parent_names.index(CONTRAST), support_index=parent_names.index(SUPPORT))
        full_parent = np.column_stack((base, matrices["parent"]))
        hashes[record["role"]].update(memoryview(full_parent))
        counts[record["role"]] += len(ids)
        rows.append(dict(scene_index=index, role=record["role"], query_ids_sha256=b._raw(ids),
                         full_parent40_sha256=b._raw(full_parent), **result))
    require(counts == spec["counts"] and len(rows) == 120, "Algebra proof omitted part of the full cohort")
    result = dict(schema=SCHEMA + ".result", status="passed", spec=spec, scenes=rows, counts=counts,
        total_queries=sum(counts.values()), supported=sum(row["supported"] for row in rows),
        unavailable=sum(row["unavailable"] for row in rows),
        common_parent40_sha256={role: h.hexdigest() for role, h in hashes.items()},
        maximum_algebra_error=max(row["maximum_algebra_error"] for row in rows),
        maximum_algebra_error_to_local_bound=max(row["maximum_algebra_error_to_local_bound"] for row in rows),
        maximum_rms_error=max(row["maximum_rms_error"] for row in rows),
        maximum_rms_error_to_local_bound=max(row["maximum_rms_error_to_local_bound"] for row in rows),
        interpretation="Same supported query/context color pair expressed in different coordinates, to the documented float32 tolerance; conditional utility remains a separate question",
        limits=["Real-valued algebraic equivalence is not bitwise invertibility of finite float32 encodings.",
                "This checks existing cohort computation/support, not physical same-object truth or universal predictive value.",
                "Different learned outcomes can reflect accessibility/feature interactions/randomized fitting, not new observations."],
        labels_opened=False, model_reads=0, predictions=0, feature_extractions=0, learner_fits=0, api_requests=0)
    b.write_new(Path(spec["output_dir"]) / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--request", type=Path)
    inputs.add_argument("--spec", type=Path)
    parser.add_argument("--write-spec", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.request:
        require(not args.run, "Freeze the metadata-only check spec before running")
        request = load(args.request)
        spec = build_spec(request["parent_job"], request["median_job"], request["signed_job"], request["output_dir"])
        if args.write_spec:
            b.write_new(args.write_spec, spec)
    else:
        require(args.write_spec is None, "Frozen spec owns its output metadata")
        spec = verify_spec(load(args.spec))
    result = run_spec(spec) if args.run else dict(status="plan", counts=spec["counts"], total_queries=667827,
                                                labels_opened=False, new_learner_fits=0, api_requests=0)
    print(json.dumps({key: result[key] for key in ("status", "labels_opened", "api_requests")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
