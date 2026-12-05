"""Independent tiny RF/qualification integration and task-runtime isolation.

The external worker builds two synthetic 23-point scenes. It never uses study
data or the released 420k cohort. Exactly one actual RF32 fit exercises the
worker; exact-root and completed-result reuse are checked separately.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASE = Path("E:/anaconda3/python.exe")


def _synthetic_worker(directory):
    """Only invoked by the external numerical interpreter, never by discovery."""
    import contextlib
    from hashlib import sha256
    import joblib
    import numpy as np
    import scipy
    import sklearn
    import yaml
    from sklearn.ensemble import RandomForestClassifier
    from experiments.semanticurban import development_feedback as bridge
    from experiments.semanticurban.features import BASE_COLUMNS
    from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, MetricEvidence
    from tests.auto_prompting.aprompt.urban_realization import RealizationSpec, realize_candidate, materialize_candidate

    directory = Path(directory)
    dataset, results = directory / "data", directory / "reference"
    npy = dataset / "npy_05"
    npy.mkdir(parents=True); results.mkdir()
    names = ["root_coordinate"]
    blocks = [{"expert_id": "synthetic", "aspect": "observed coordinate", "feature_names": names,
               "feature_indices": {"start": 0, "end": 1},
               "dimensions": [{"name": names[0], "index": 0, "semantic_meaning": "Observed coordinate", "unit": "metres", "expected_scale": "finite"}]}]
    source = "import numpy as np\ndef extract_expert_features(points, colors, intensity, query_indices, *, cache=None):\n    return points[query_indices,:1].astype(np.float32)\n"
    parent = CandidateArtifact("urban", "synthetic-readiness", ("coordinate",), {}, {"assembled_feature_function.py": source},
        {"blocks": blocks}, provenance={"artifact_dir": str(directory / "root"), "entrypoint": "assembled_feature_function.py"})
    parent_snapshot = materialize_candidate(parent)
    old_mapping = directory / "root_mapping.yaml"
    old_mapping.write_text(yaml.safe_dump(blocks, sort_keys=False))
    manifest = {"fit": [{"scene_id": "syn_fit", "point_indices": list(range(23))}],
                "score": [{"scene_id": "syn_dev", "point_indices": list(range(23))}]}
    manifest_path = results / "samples.json"
    manifest_path.write_text(json.dumps(manifest))
    ids = np.arange(23, dtype="<i8")
    records, fixture_records = [], []
    observations_by_scene = {}
    for role, scene_id in (("fit", "syn_fit"), ("score", "syn_dev")):
        xyz = np.column_stack((np.arange(23), np.ones(23), np.zeros(23))).astype(np.float32)
        rgb = np.repeat(np.arange(23)[:, None], 3, axis=1).astype(np.uint8)
        strength = np.arange(23, dtype=np.float32)
        labels = np.arange(1, 24, dtype=np.uint8)
        for field, values in (("coord", xyz), ("color", rgb), ("strength", strength), ("segment", labels)):
            np.save(npy / f"{scene_id}_{field}.npy", values)
        observations = {name: {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": bridge._raw(array)}
                        for name, array in (("xyz", xyz), ("rgb", rgb), ("intensity", strength))}
        observations_by_scene[scene_id] = xyz.copy()
        record = dict(role=role, role_index=0, scene_id=scene_id, query_count=23, context_points=23,
            query_ids_sha256=bridge._raw(ids), observations=observations,
            label_file=str(npy / f"{scene_id}_segment.npy"), label_file_sha256=bridge.file_hash(npy / f"{scene_id}_segment.npy"),
            selected_labels_sha256=bridge._raw(labels), reference_caches={})
        for key, matrix, columns in (("generated", xyz[:, :1].copy(), names),
                                     ("specialist", np.repeat(xyz[:, :1], len(BASE_COLUMNS), axis=1), list(BASE_COLUMNS))):
            implementation = {"fixture": key}
            metadata = dict(scene=scene_id, block=key, columns=columns, implementation=implementation,
                sample_manifest_sha256=bridge.file_hash(manifest_path), observation_arrays=observations, row_ids_sha256=bridge._raw(ids))
            text = bridge.canonical(metadata)
            path = results / f"{scene_id}_{key}.npz"
            np.savez(path, metadata=text, point_indices=ids, matrix=matrix, matrix_sha256=bridge._raw(matrix))
            record["reference_caches"][key] = dict(path=str(path), file_sha256=bridge.file_hash(path),
                metadata_sha256=sha256(text.encode()).hexdigest(), block=key, columns=columns, implementation=implementation,
                sample_manifest_sha256=metadata["sample_manifest_sha256"], full_width=len(columns), matrix_sha256=bridge._raw(matrix))
        records.append(record)
        fixture_records.append(dict(points=bridge.pin(npy / f"{scene_id}_coord.npy"),
            colors=bridge.pin(npy / f"{scene_id}_color.npy"), intensity=bridge.pin(npy / f"{scene_id}_strength.npy"),
            query_indices=list(range(23)), context_points=23))
    fixture = directory / "observations.json"
    fixture.write_text(json.dumps({"schema_version": "semanticurban.observation_fixture.v1", "scenes": fixture_records,
                                  "scope": "Synthetic integration fixture only"}))
    validation = results / "validation.json"
    validation.write_text(json.dumps({"pooled": {"base_plus_generated": {"confusion_matrix": np.eye(23, dtype=int).tolist()}}}))
    model = results / "reference.joblib"
    model.write_bytes(b"synthetic immutable reference placeholder; never loaded")
    versions = {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__, "joblib": joblib.__version__}
    params = RandomForestClassifier(n_estimators=32, random_state=155, n_jobs=1, max_features="sqrt").get_params()
    reference = dict(plan_id="synthetic-only-23-per-split", checkout=str(ROOT), dataset_root=str(dataset), reference_results=str(results),
        fit_points=23, score_points=23, versions=versions, learner_params=params, records=records, generated_columns=names,
        pinned_files=dict(generated_source=bridge.pin(parent_snapshot.extractor), generated_mapping=bridge.pin(old_mapping),
                          manifest=bridge.pin(manifest_path), validation=bridge.pin(validation)),
        reference_models={"base_plus_generated": bridge.pin(model)})
    ref_path = directory / "reference.json"
    ref_path.write_text(json.dumps(reference))

    def make_job(candidate, snapshot, output, parent_job=None, feature_manifest=None):
        job = dict(schema=bridge.SCHEMA, candidate_id=candidate.candidate_id, extractor=bridge.pin(snapshot.extractor),
            mapping=bridge.pin(snapshot.mapping), dependencies=[bridge.pin(path) for path in snapshot.dependency_files],
            reference_plan=bridge.pin(ref_path), reference_plan_id=reference["plan_id"], dataset_root=str(dataset), reference_results=str(results),
            output_dir=str(output), interpreter=bridge.pin(sys.executable), adapter=bridge.pin(bridge.__file__), versions=versions,
            runtime_sources=[bridge.pin(ROOT / "experiments/semanticurban" / name) for name in ("generated.py", "data.py", "features.py")],
            learner_params=params, n_fit=23, n_dev=23, split="synthetic-development", arm="base_plus_generated", query_chunk=8,
            export_feature_statistics=True, parent_job=parent_job,
            parent_feature_manifest=bridge.pin(feature_manifest) if feature_manifest else None)
        job["protocol_id"] = bridge.digest({k: job[k] for k in ("reference_plan", "reference_plan_id", "versions", "learner_params", "n_fit", "n_dev", "split", "arm", "query_chunk")})
        job["evaluation_id"] = bridge.digest(job)
        return job
    root_job = make_job(parent, parent_snapshot, directory / "root_result")
    extra = deepcopy(blocks)
    extra.append({"expert_id": "delta", "feature_names": ["coordinate_square"], "feature_indices": {"start": 1, "end": 2},
                  "dimensions": [{"name": "coordinate_square", "index": 1}]})
    delta = "import numpy as np\ndef apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):\n    return np.column_stack((parent_features, points[query_indices,0]**2)).astype(np.float32)\n"
    child = realize_candidate(parent, RealizationSpec("add", delta, extra, ("coordinate_square",)), artifact_dir=directory / "child")
    child_snapshot = materialize_candidate(child)
    child_job = make_job(child, child_snapshot, directory / "child_result")
    job_path = directory / "child_job.json"; job_path.write_text(json.dumps(child_job))

    guard = directory / "qualify_guard.py"
    guard.write_text('''import sys,numpy as np,joblib
from sklearn.ensemble import RandomForestClassifier
original=np.load
def guarded(path,*args,**kwargs):
    if "segment" in str(path) or "learner" in str(path):raise AssertionError("Qualifier read private learner data")
    return original(path,*args,**kwargs)
def forbidden(*args,**kwargs):raise AssertionError("Qualifier invoked a learner")
np.load=guarded;joblib.load=forbidden;RandomForestClassifier.fit=forbidden;RandomForestClassifier.predict=forbidden
from experiments.semanticurban.qualify_semantic_candidate import main
raise SystemExit(main())
''')
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    qualification = directory / "qualification"
    process = subprocess.run([sys.executable, str(guard), "--job", str(job_path), "--fixture", str(fixture),
        "--output-dir", str(qualification), "--max-queries-per-scene", "6"], cwd=ROOT, env=environment,
        capture_output=True, text=True, timeout=30)
    if process.returncode:
        raise AssertionError(process.stdout + process.stderr)
    receipt = json.loads((qualification / "qualification_receipt.json").read_text())
    # This is a real RF fit on 23 synthetic training points, not a mocked fit.
    with contextlib.redirect_stdout(sys.stderr):
        outcome = bridge.run_job(child_job)
    metric = MetricEvidence.from_dict(outcome)
    assert metric.metric_name == "pooled_miou" and metric.direction == "maximize" and 0 <= metric.value <= 1
    assert metric.n_fit == metric.n_dev == 23 and metric.costs["physical_new_learner_fits"] == 1
    with patch.object(RandomForestClassifier, "fit", side_effect=AssertionError("Repeated RF fit")):
        replay = bridge.run_job(child_job)
    assert replay == bridge.ingest_result(child_job)
    with contextlib.redirect_stdout(sys.stderr):
        original_outcome = bridge.run_job(root_job)
    assert original_outcome["costs"]["physical_new_learner_fits"] == 0
    assert original_outcome["costs"]["reference_outcome_reused"] == 1
    assert bridge._root_identity(root_job) is True
    changed_mapping = directory / "meaning_changed.json"
    altered = deepcopy(blocks); altered[0]["aspect"] = "different meaning, same column"
    changed_mapping.write_text(json.dumps(altered))
    wrong = deepcopy(root_job); wrong["mapping"] = bridge.pin(changed_mapping)
    assert bridge._root_identity(wrong) is False
    failures = []
    for name, thunk in (
        ("row_order", lambda: bridge._reference_cache(root_job, records[0], "generated", ids[::-1])),
        ("cache_payload", lambda: bridge._reference_cache(root_job, {**records[0], "reference_caches": {**records[0]["reference_caches"],
            "generated": {**records[0]["reference_caches"]["generated"], "matrix_sha256": "wrong"}}}, "generated", ids)),
        ("versions", lambda: bridge._native({**root_job, "versions": {**versions, "numpy": "wrong"}})),
        ("interpreter", lambda: bridge._native({**root_job, "interpreter": bridge.pin(parent_snapshot.extractor)})),
    ):
        try: thunk()
        except ValueError: failures.append(name)
        else: raise AssertionError("Provenance fault accepted: " + name)
    grand_mapping = deepcopy(extra)
    grand_mapping.append({"feature_names": ["recorded_color"], "feature_indices": {"start": 2, "end": 3}})
    grand_delta = "import numpy as np\ndef apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):\n    return np.column_stack((parent_features, colors[query_indices,0])).astype(np.float32)\n"
    grand = realize_candidate(child, RealizationSpec("add", grand_delta, grand_mapping, ("recorded_color",)), artifact_dir=directory / "grand")
    grand_snapshot = materialize_candidate(grand)
    grand_job = make_job(grand, grand_snapshot, directory / "unused_grand_result", child_job, Path(child_job["output_dir"]) / "feature_manifest.json")
    bridge.verify_job(grand_job)
    matrix = bridge._scene_values(grand_job, records[0], ids, bridge._load_extractor(grand_job))
    np.testing.assert_array_equal(matrix[:, :2], np.column_stack((np.arange(23), np.arange(23)**2)).astype(np.float32))
    try: bridge._parent_features(grand_job, records[0], ids[::-1])
    except ValueError: failures.append("changed_parent_row_order")
    else: raise AssertionError("Changed-parent row order was accepted")
    coord = npy / "syn_fit_coord.npy"
    altered_observations = observations_by_scene["syn_fit"].copy(); altered_observations[0, 0] += 1
    np.save(coord, altered_observations)
    try: bridge._scene_values(child_job, records[0], ids, bridge._load_extractor(child_job))
    except ValueError: failures.append("observations")
    else: raise AssertionError("Observation drift accepted")
    np.save(coord, observations_by_scene["syn_fit"])
    statistics = json.loads((Path(child_job["output_dir"]) / "feature_statistics.json").read_text())
    assert set(statistics["columns"]) == {"root_coordinate", "coordinate_square"}
    assert statistics["columns"]["coordinate_square"]["mean"] != statistics["columns"]["root_coordinate"]["mean"]
    assert "syn_fit" not in json.dumps(statistics) and "syn_dev" not in json.dumps(statistics)
    summary = {"qualification_queries": receipt["computation_evidence"]["queries"],
               "qualification_no_labels_or_rf": receipt["computation_evidence"]["label_access"] is False,
               "actual_rf_fits": metric.costs["physical_new_learner_fits"], "actual_fit_points": 23,
               "metric": metric.controller_view(), "exact_root_new_fits": original_outcome["costs"]["physical_new_learner_fits"],
               "yaml_json_root_equivalent": True, "rejected_faults": failures, "changed_parent_reuse": True,
               "candidate_statistics_columns": list(statistics["columns"]), "learner_result_replayed_without_fit": True}
    (directory / "summary.json").write_text(json.dumps(summary))
    return summary


class UrbanExternalBridgeTests(unittest.TestCase):
    def test_external_qualifier_real_tiny_rf_and_strict_provenance(self):
        if not BASE.is_file():
            self.skipTest("Declared numerical interpreter unavailable")
        with tempfile.TemporaryDirectory(prefix="urbanqa-", dir=ROOT / "temp_content") as temporary:
            process = subprocess.run([str(BASE), "-u", __file__, "--synthetic-worker", temporary], cwd=ROOT,
                capture_output=True, text=True, timeout=60,
                env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"})
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            receipt = json.loads((Path(temporary) / "summary.json").read_text())
        self.assertEqual(receipt["qualification_queries"], 12)
        self.assertTrue(receipt["qualification_no_labels_or_rf"])
        self.assertEqual(receipt["actual_rf_fits"], 1)
        self.assertEqual(receipt["actual_fit_points"], 23)
        self.assertEqual(receipt["exact_root_new_fits"], 0)
        self.assertTrue(receipt["changed_parent_reuse"])
        self.assertEqual(set(receipt["rejected_faults"]), {"row_order", "cache_payload", "versions", "interpreter", "changed_parent_row_order", "observations"})
        self.assertEqual((receipt["metric"]["metric_name"], receipt["metric"]["direction"], receipt["metric"]["units"]),
                         ("pooled_miou", "maximize", "fraction"))
        self.assertNotIn("rmsle", receipt["metric"])


class UrbanRuntimeIsolationTests(unittest.TestCase):
    def setUp(self):
        from tests.auto_prompting import run_urban_feature_modules as runtime_module
        from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact
        self.module = runtime_module
        self.temporary = tempfile.TemporaryDirectory(prefix="urbanrt-", dir=ROOT / "temp_content")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.profile = self.root / "profile.yaml"; self.profile.write_text("variables: {}\n")
        self.fixture = self.root / "fixture.json"; self.fixture.write_text("{}\n")
        blocks = [{"expert_id": "fixture", "feature_names": ["observed_measurement"], "feature_indices": {"start": 0, "end": 1},
                   "dimensions": [{"name": "observed_measurement", "index": 0}]}]
        self.candidate = CandidateArtifact("urban", "synthetic-runtime", ("observed role",), {}, {"source.py": "x=1\n"}, {"blocks": blocks})
        self.candidate_path = self.root / "candidate.json"; self.candidate.save(self.candidate_path)
        self.config = dict(root_candidate=str(self.candidate_path), profile=str(self.profile), output_dir=str(self.root / "run"),
            shared_dir=str(self.root / "shared"), construction_fixture=str(self.fixture), python_urban=str(BASE), python_supervisor=str(BASE),
            due_utc="2026-12-03T20:50:00+00:00", start_before_utc="2026-12-03T19:30:00+00:00",
            construction=False, development_revision=True)

    def receipt_runtime(self):
        runtime = self.module.UrbanModuleRuntime.__new__(self.module.UrbanModuleRuntime)
        runtime.config = dict(self.config)
        runtime.shared = Path(self.config["shared_dir"]); runtime.shared.mkdir()
        runtime.directory = Path(self.config["output_dir"]); runtime.directory.mkdir()
        runtime.qualifications, runtime.jobs = {}, {}
        job = {"evaluation_id": "synthetic-qualification", "candidate_id": self.candidate.candidate_id}
        runtime.qualification_job = lambda candidate: job
        folder = runtime.shared / "qual" / self.candidate.candidate_id[:16]
        folder.mkdir(parents=True)
        statistics = {"schema": "semanticurban.feature-distributions.v1", "candidate_id": self.candidate.candidate_id,
            "population": "bounded synthetic observed queries", "n_rows": 4,
            "columns": {"observed_measurement": {"count": 4, "finite": 4, "missing": 0, "mean": 3., "std": 0.5,
                "min": 2., "max": 4., "quantiles": {"0.05": 2., "0.5": 3., "0.95": 4.}}},
            "private_labels": "PRIVATE_LABEL_VECTOR"}
        receipt = {"status": "qualified", "job": {"evaluation_id": job["evaluation_id"]},
            "fixture": self.module.bridge.pin(self.fixture),
            "worker": self.module.bridge.pin(ROOT / "experiments/semanticurban/qualify_semantic_candidate.py"),
            "computation_evidence": {"candidate_id": self.candidate.candidate_id, "columns": ["observed_measurement"],
                "valid": True, "queries": 4, "scenes": 1, "per_scene_queries": [4],
                "checks": [{"finite_float32": True}], "label_access": False, "learner_fits": 0,
                "private_scene_ids": ["PRIVATE_RUNTIME_SCENE"]}, "distribution_evidence": statistics,
            "private_diagnostics": "PRIVATE_RUNTIME_SCENE"}
        (folder / "qualification_receipt.json").write_text(json.dumps(receipt))
        (folder / "supervisor").mkdir()
        (folder / "supervisor" / "progress.json").write_text(json.dumps({"status": "completed", "returncode": 0, "guard": None}))
        return runtime, folder, receipt

    def test_feature_evidence_reads_candidate_observations_without_rf_or_outcome_access(self):
        runtime, _, _ = self.receipt_runtime()
        def forbidden(*args, **kwargs):
            self.fail("Feature evidence crossed into full preparation, outcomes or training")
        with patch.object(runtime, "job", side_effect=forbidden), patch.object(runtime, "evaluate", side_effect=forbidden), \
                patch.object(runtime, "recover", side_effect=forbidden), patch.object(runtime, "_supervised", side_effect=forbidden), \
                patch.object(self.module.bridge, "ingest_result", side_effect=forbidden):
            evidence = runtime.feature_evidence(self.candidate)
        payload = [item.feature_view() for item in evidence]
        self.assertEqual(payload[1]["summary"]["distributions"][0]["mean"], 3.)
        self.assertEqual(evidence[1].provenance["candidate_id"], self.candidate.candidate_id)
        for private in ("PRIVATE_RUNTIME_SCENE", "PRIVATE_LABEL_VECTOR", '"predictions"', '"rmsle"', '"pooled_miou"'):
            self.assertNotIn(private, json.dumps(payload))

    def test_full_stats_override_uses_only_matching_feature_file_without_learner_result(self):
        runtime, _, _ = self.receipt_runtime()
        output = self.root / "eval_result"; output.mkdir()
        record = runtime.shared / "eval" / (self.candidate.candidate_id[:16] + ".job.json")
        record.parent.mkdir()
        job = {"candidate_id": self.candidate.candidate_id, "evaluation_id": "full-fixture", "n_dev": 23, "output_dir": str(output)}
        record.write_text(json.dumps(job))
        full = {"candidate_id": self.candidate.candidate_id, "evaluation_id": job["evaluation_id"], "n_rows": 23,
                "population": "all frozen synthetic development observations", "columns": {"observed_measurement": {"count": 23, "mean": 9.}}}
        (output / "feature_statistics.json").write_text(json.dumps(full))
        (output / "learner_result.json").write_text("MUST_NOT_BE_READ")
        original = self.module.load
        def load(path):
            if Path(path).name == "learner_result.json":
                self.fail("Construction evidence read learner results")
            return original(path)
        with patch.object(self.module, "load", side_effect=load), patch.object(self.module.bridge, "verify_job"), \
                patch.object(runtime, "job", side_effect=AssertionError("Full job prepared as an evidence side effect")):
            evidence = runtime.feature_evidence(self.candidate)
            self.assertEqual(evidence[1].summary["distributions"][0]["mean"], 9.)
            full["candidate_id"] = "other-candidate"
            (output / "feature_statistics.json").write_text(json.dumps(full))
            with self.assertRaises(ValueError):
                runtime.feature_evidence(self.candidate)

    def test_corrupt_qualification_identity_never_becomes_feature_evidence(self):
        runtime, folder, receipt = self.receipt_runtime()
        receipt["computation_evidence"]["label_access"] = True
        (folder / "qualification_receipt.json").write_text(json.dumps(receipt))
        with self.assertRaises(ValueError):
            runtime.feature_evidence(self.candidate)

    def fake_runtime(self, *, stop_immediately):
        from tests.auto_prompting.aprompt.development_revision import RevisionProposal
        from tests.auto_prompting.aprompt.semantic_study_state import FeatureEvidence, MetricEvidence
        runtime = SimpleNamespace(root=self.candidate, config=dict(self.config), directory=Path(self.config["output_dir"]))
        runtime.directory.mkdir()
        runtime.register = lambda candidate: candidate
        runtime.feature_evidence = lambda candidate: (FeatureEvidence("observation", {"observed_support": 4}, {"candidate_id": candidate.candidate_id}),)
        result = MetricEvidence(self.candidate.candidate_id, "synthetic-evaluation", "synthetic-protocol", "development", "base_plus_generated",
            "pooled_miou", "maximize", 0.5, 23, 23, metric_scope="pooled 23-class development", units="fraction", value_bounds=(0, 1))
        runtime.recover = lambda candidate: result
        def no_learning(*args, **kwargs):
            self.fail("Metadata/runtime routing test performed an evaluator or learner call")
        runtime.qualify, runtime.evaluate, runtime.build = no_learning, no_learning, no_learning
        incoming = RevisionProposal(concern="An observed relationship is missing", hypothesis="Complete comparison remains to be obtained",
            competing_explanations=("It may be redundant",), intervention="Realize the named observed relationship",
            controls=("Preserve unrelated outputs",), gain_warrants="Conditional comparison only", no_gain_warrants="Cause unresolved")
        def propose(name, request, **kwargs):
            if stop_immediately or request.opportunity == 2:
                return RevisionProposal(action="stop", reason="No further warranted comparison in this fixture")
            return incoming
        runtime.llm = SimpleNamespace(propose=propose, assess=no_learning)
        return runtime

    def test_three_only_execute_imports_no_construction_module(self):
        runtime = self.fake_runtime(stop_immediately=True)
        original_import = __import__
        def no_construction(name, *args, **kwargs):
            if name.endswith("semantic_construction"):
                self.fail("Three-only recipe imported C")
            return original_import(name, *args, **kwargs)
        with patch.object(self.module, "UrbanModuleRuntime", return_value=runtime), \
                patch("builtins.__import__", side_effect=no_construction), redirect_stdout(io.StringIO()):
            result = self.module.execute(self.config)
        self.assertEqual(result["decisions"][0]["disposition"], "stop")
        self.assertEqual(result["outcome"]["metric_name"], "pooled_miou")

    def test_combined_unrealized_request_is_invalid_without_fit_or_reuse_label(self):
        from tests.auto_prompting.aprompt import semantic_construction
        runtime = self.fake_runtime(stop_immediately=False)
        config = {**self.config, "construction": True, "construction_initial": str(self.candidate_path)}
        runtime.config = config
        with patch.object(self.module, "UrbanModuleRuntime", return_value=runtime), \
                patch.object(semantic_construction, "construct_candidate", return_value=self.candidate), \
                patch.object(semantic_construction, "finalized_construction_receipt", return_value={"classification": "semantic_nonrealization", "disposition": "unresolved"}), \
                redirect_stdout(io.StringIO()):
            result = self.module.execute(config)
        self.assertEqual([entry["disposition"] for entry in result["decisions"]], ["invalid", "stop"])
        self.assertIsNone(result["decisions"][0]["paired_gain"])
        self.assertIn("no representation was evaluated", result["decisions"][0]["explanation"])

    def test_initial_packet_freezes_before_later_full_statistics_and_checks_profile(self):
        from tests.auto_prompting.aprompt.semantic_study_state import FeatureEvidence
        directory = self.root / "packet"; directory.mkdir()
        source_calls = []
        runtime = SimpleNamespace(directory=directory, config={"profile": str(self.profile)})
        runtime.feature_evidence = lambda candidate: source_calls.append(candidate.candidate_id) or (FeatureEvidence("observation", {"mean": len(source_calls)}),)
        original = self.module.frozen_initial_evidence(runtime, self.candidate, "initial")
        replay = self.module.frozen_initial_evidence(runtime, self.candidate, "initial")
        self.assertEqual(original, replay)
        self.assertEqual(len(source_calls), 1)
        self.profile.write_text("variables: {changed: true}\n")
        with self.assertRaises(ValueError):
            self.module.frozen_initial_evidence(runtime, self.candidate, "initial")
        self.assertEqual(len(source_calls), 1)

    def test_clock_and_unfinished_supervisor_guards_run_before_worker(self):
        config_path = self.root / "clock.json"
        config_path.write_text(json.dumps({**self.config, "due_utc": "2026-12-04T20:50:00+00:00"}))
        with patch.dict(os.environ, {"APROMPT_BUDGET_FILE": "synthetic-ledger-no-query"}), \
                patch.object(self.module, "execute", side_effect=AssertionError("Invalid clock launched a recipe")):
            with self.assertRaises(ValueError):
                self.module.main(["--config", str(config_path), "--run"])
        runtime = self.module.UrbanModuleRuntime.__new__(self.module.UrbanModuleRuntime)
        runtime.config = self.config
        folder = self.root / "supervisor"; folder.mkdir()
        (folder / "supervisor.started.json").write_text("{}")
        with patch.object(self.module, "run_small", side_effect=AssertionError("Unfinished worker restarted")):
            with self.assertRaises(RuntimeError):
                runtime._supervised([str(BASE), "-c", "pass"], folder, heavy=False,
                    limits={"wall_seconds": 10}, job_id="synthetic-no-run")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--synthetic-worker":
        print(json.dumps(_synthetic_worker(sys.argv[2])))
    else:
        unittest.main()
