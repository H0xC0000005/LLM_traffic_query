"""Bounded fixtures for unchanged-owner comparison; no dataset, learner or API."""
from pathlib import Path
import contextlib
import importlib.util
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.feature_workflow.laststand_guard import atomic_json

directory = Path(__file__).resolve().parent
script = directory / "qualify_generated.py"
spec = importlib.util.spec_from_file_location("qualifier_fixture", script)
qualifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualifier)
fixture = directory / "partial_preservation_fixtures" / uuid4().hex[:8]
fixture.mkdir(parents=True)
cases = []
for name, kept, renamed in (("changed_owner_allowed", 1.0, False), ("untouched_value_change_rejected", 1.2, False),
                            ("untouched_name_change_rejected", 1.0, True)):
    output = fixture / name
    output.mkdir()
    manifest = output / "fixture_manifest.json"
    manifest.write_text(json.dumps({"fit": [{"scene_id": f"fixture{i}", "point_indices": list(range(64))} for i in range(3)]}), encoding="utf-8")
    old_source, new_source = output / "fixture_old.py", output / "fixture_new.py"
    for path in (old_source, new_source):
        path.write_text("# Fixture only. Numerical functions are mocked; this is not a study extractor.\n", encoding="utf-8")
    def mapping(names):
        return [{"expert_id": "expert_01", "feature_names": [names[0]]},
                {"expert_id": "expert_02", "feature_names": [names[1]]}]
    before_names, after_names = ["kept", "changed"], ["renamed" if renamed else "kept", "changed"]
    before_mapping, after_mapping = output / "fixture_old_mapping.yaml", output / "fixture_new_mapping.yaml"
    before_mapping.write_text(yaml.safe_dump(mapping(before_names)), encoding="utf-8")
    after_mapping.write_text(yaml.safe_dump(mapping(after_names)), encoding="utf-8")
    corrections = output / "fixture_corrections.yaml"
    corrections.write_text(yaml.safe_dump({"expert_01": {"correction_decision": "no_change"},
                                           "expert_02": {"correction_decision": "stats_only_code_update"}}), encoding="utf-8")
    def plan(identity, source, mapping_path, names):
        return {"plan_id": identity, "manifest": evaluate.pin(manifest), "dataset_root": str(output), "stop_file": None,
                "arms": [{"id": "fixture_corrected" if identity == "new" else "fixture_formed", "kind": "generated",
                          "source_record": evaluate.pin(source), "mapping_record": evaluate.pin(mapping_path),
                          "addition_columns": names}]}
    old = plan("old", old_source, before_mapping, before_names)
    new = plan("new", new_source, after_mapping, after_names)
    old_path, new_path = output / "fixture_old_plan.json", output / "fixture_new_plan.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    new_path.write_text(json.dumps(new), encoding="utf-8")
    receipt = output / "fixture_qualification.json"
    old_values = np.tile(np.array([[1.0, 2.0]], dtype=np.float32), (64, 1))
    new_values = np.tile(np.array([[kept, 99.0]], dtype=np.float32), (64, 1))
    scene = SimpleNamespace(xyz=np.zeros((64, 3)))
    argv = [str(script), "--plan", str(new_path), "--arm", "fixture_corrected", "--receipt", str(receipt),
            "--formed-plan", str(old_path), "--corrections", str(corrections)]
    error = None
    with patch.object(sys, "argv", argv), \
         patch.object(evaluate, "load_plan", side_effect=lambda path: old if Path(path) == old_path else new), \
         patch.object(evaluate, "load_scene", return_value=scene), \
         patch.object(evaluate, "compute_generated", return_value=new_values), \
         patch.object(evaluate, "_load_function", return_value=object()), \
         patch.object(evaluate, "_call", return_value=old_values) as old_call, \
         patch.object(evaluate, "resources", return_value={"fixture_only": True}), \
         contextlib.redirect_stdout(io.StringIO()):
        try:
            qualifier.main()
        except ValueError as exc:
            error = str(exc)
    result = json.loads(receipt.read_text())
    expected_pass = name == "changed_owner_allowed"
    assert (error is None) == expected_pass
    assert result["status"] == ("passed" if expected_pass else "failed")
    assert old_call.call_count == 3
    comparison = result["unchanged_owner_comparison"]
    assert set(comparison["owners"]) == {"expert_01"}
    assert comparison["owners"]["expert_01"]["name_mismatch"] == renamed
    if not renamed:
        maximum = max(row["experts"]["expert_01"][0]["max_absolute_difference"] for row in comparison["cases"])
        assert (maximum == 0.0) == expected_pass
    cases.append({"name": name, "check_passed": True, "expected_runtime_status": result["status"],
                  "receipt": evaluate.pin(receipt), "fixture_only": True})
result = {"status": "three_fixture_cases_passed", "script": evaluate.pin(script), "fixture": str(fixture),
          "cases": cases, "dataset_opened": False, "learner_fits": 0, "api_queries": 0}
atomic_json(directory / "PARTIAL_PRESERVATION_FIXTURE.json", result)
print(json.dumps({"status": result["status"], "fixture": str(fixture)}))
