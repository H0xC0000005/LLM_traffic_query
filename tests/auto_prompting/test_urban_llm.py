"""Independent Urban role/metadata QA with synthetic payloads and mocked transport."""
from __future__ import annotations

from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.auto_prompting.aprompt import urban_llm as urban
from tests.auto_prompting.aprompt.contracts import ContractValidationError
from tests.auto_prompting.aprompt.models import LLMResult


PRIVATE_SCENE = "PRIVATE_SCAN_91"
PRIVATE_PATH = "X:/private/observed/scene91.npy"


def plan():
    return dict(operation="add", summary="Add a declared observation-only spatial measurement",
        drop_features=[], declared_changed_features=["new_measurement"], topics=["local support"],
        new_feature_blocks=[dict(expert_id="fixture", aspect="local support", feature_group_name="new",
            feature_names=["new_measurement"], dimensions=[dict(name="new_measurement", semantic_meaning="observed local measurement",
                unit="metres", expected_scale="finite")])],
        feature_plan=dict(responsible_topic_application="Use observed spatial support", computation_strategy="Use scene-only observations",
            expected_outputs=["new_measurement"], required_observables=[
                dict(name="scene_coordinates", meaning="Observed XYZ", unit="metres", source_fields=["points", "query_indices"],
                     availability="provided_scene", state_kind="scene_observation", owner="extractor", fallback_if_missing="Finite documented fallback")]))


VALID_CODE = '''import numpy as np
from scipy.spatial import cKDTree
def apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):
    result = parent_features.copy()
    return np.asarray(result, dtype=np.float32)
'''


def code(source=VALID_CODE):
    return {"change_code": source, "required_inputs": plan()["feature_plan"]["required_observables"],
            "implementation_notes": "Scene-only observation state; unchanged parent outputs."}


def construction_record():
    return dict(schema_version="aprompt.semantic_construction.v1", mode="standalone",
        incoming_question_hash="", question_preserved=True, preservation_rationale="No incoming question",
        contrast={"question": "Which observed spatial support is warranted?", "alternatives": []},
        selection={"action": "select", "reason": "Supported observation, no utility claim"},
        feature_evidence_ids=["feature-evidence-sha"],
        sources={"scene_id": PRIVATE_SCENE, "points_path": PRIVATE_PATH, "source_hash": "private-source-hash"},
        probe_evidence=[dict(kind="observation", evidence_id="probe-evidence-sha",
            summary={"status": "complete", "observations": {"support": {"shape": [4], "statistics": {"count": 4, "mean": 0.5}}}},
            provenance={"scene_id": PRIVATE_SCENE, "path": PRIVATE_PATH}, private_extra=PRIVATE_SCENE)])


class UrbanLLMTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="urban-role-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.profile = self.root / "profile.yaml"
        self.profile.write_text(json.dumps({"variables": {
            "task_name": "urban point-cloud semantic labeling", "general_prior": "23 public semantic classes",
            "scenario_prior": "One complete observed scene; held-out labels stay external",
            "scenario_instance": "points/colors/intensity/query_indices only; 11 baseline columns",
            "feature_plan_prior": "State physical meaning, support and limits",
            "expert_feature_function_contract": "Scene-local numeric observations",
            "assembler_function_contract": "Preserve exact query alignment and unrelated outputs",
            "private_scene_ids": [PRIVATE_SCENE], "private_file_paths": [PRIVATE_PATH],
            "task_specific_phase3_policy": "PRIVATE_POLICY", "learner_outcomes": {"private_metric": 0.9}}}))

    def test_task_facts_project_public_urban_metadata_without_energy_assumptions(self):
        facts = urban.urban_facts(self.profile)
        serialized = json.dumps(facts)
        for private in (PRIVATE_SCENE, PRIVATE_PATH, "PRIVATE_POLICY", "learner_outcomes"):
            self.assertNotIn(private, serialized)
        self.assertEqual(facts["task_name"], "urban point-cloud semantic labeling")
        self.assertIn("23 public", facts["general_prior"])
        self.assertIn("Only the development-revision controller", facts["role_information_boundary"])
        for energy in ("meter_reading", "provided_context", "weather", "fit_transform", "RMSLE"):
            self.assertNotIn(energy, serialized)

    def test_repository_profile_preserves_actual_23_class_scene_contract(self):
        facts = urban.urban_facts(Path(__file__).parent / "templates/semanticurban.yaml")
        self.assertIn("23 classes", facts["general_prior"])
        self.assertIn("11 columns", facts["scenario_instance"])
        self.assertIn("query_indices", facts["scenario_instance"])
        self.assertIn("0.40 m", facts["scenario_instance"])
        self.assertNotIn("meter_reading", json.dumps(facts))
        self.assertNotIn("RMSLE", json.dumps(facts))

    def test_selected_construction_drops_sources_and_probe_provenance_without_mutating_record(self):
        record = construction_record()
        before = deepcopy(record)
        selected = urban.construction_view(record)
        self.assertEqual(record, before)
        self.assertIn("sources", record)
        self.assertNotIn("sources", selected)
        self.assertEqual(set(selected["probe_evidence"][0]), {"kind", "summary", "evidence_id"})
        self.assertEqual(selected["selection"], record["selection"])
        for private in (PRIVATE_SCENE, PRIVATE_PATH, "private-source-hash", "provenance", "private_extra"):
            self.assertNotIn(private, json.dumps(selected))

    def test_role_payload_and_instructions_use_scene_array_contract(self):
        role = urban.UrbanSemanticLLM(self.root / "api", self.profile)
        request = SimpleNamespace(to_dict=lambda: {"incumbent": {"candidate_id": "root"},
            "construction_request": {"intervention": "Use a declared observation-only relationship"}})
        record = construction_record()
        with patch.object(role, "ask", return_value=plan()) as ask:
            role.realization_plan("plan", request, construction_result=record)
            instruction, payload = ask.call_args.args[1:]
            self.assertIn("selected_construction", payload)
            self.assertIn("query_indices", instruction)
            self.assertIn("scene-local", instruction)
            self.assertIn("float32", instruction)
            self.assertNotIn(PRIVATE_SCENE, json.dumps(payload))
            self.assertNotIn(PRIVATE_PATH, json.dumps(payload))
            for energy in ("meter_reading", "provided_context", "calendar", "weather", "fit_transform", "RMSLE"):
                self.assertNotIn(energy, instruction)
        with patch.object(role, "ask", return_value=code()) as ask:
            role.synthesize_delta("code", {"selected_plan": plan(), "final_feature_names": ["new_measurement"]})
            instruction = ask.call_args.args[1]
            self.assertIn("shape(Q,D)", instruction)
            self.assertIn("workers=1", instruction)
            self.assertNotIn("meter_reading", instruction)

    def test_valid_metadata_and_code_do_not_import_scipy(self):
        real_import = __import__
        def no_scipy(name, *args, **kwargs):
            if name == "scipy" or name.startswith("scipy."):
                raise AssertionError("LLM-side static checks imported SciPy")
            return real_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=no_scipy), patch.dict(sys.modules, {"scipy": None}):
            importlib.reload(urban)
            role = urban.UrbanSemanticLLM(self.root / "api", self.profile)
            self.assertTrue(urban.validate_plan(plan())["ok"])
            self.assertTrue(urban.validate_code(code(), plan())["ok"])
            self.assertEqual(role.facts["task_name"], "urban point-cloud semantic labeling")

    def test_invalid_observable_metadata_is_a_trusted_static_error(self):
        cases = ({"source_fields": ["labels"]}, {"source_fields": [["points"]]},
                 {"source_fields": ["points", "points"]}, {"source_fields": []},
                 {"availability": "training_fit_only"}, {"state_kind": "training_fitted"},
                 {"owner": "learner"}, {"fallback_if_missing": None})
        for change in cases:
            with self.subTest(change=change):
                invalid = plan()
                invalid["feature_plan"]["required_observables"][0].update(change)
                with self.assertRaises(ContractValidationError) as failure:
                    urban.validate_plan(invalid)
                self.assertEqual(failure.exception.stage, "feature_plan")
                self.assertTrue(failure.exception.safe_issues)

    def test_code_metadata_and_python_syntax_errors_are_static(self):
        invalid = code()
        invalid["required_inputs"] = []
        with self.assertRaises(ContractValidationError) as failure:
            urban.validate_code(invalid, plan())
        self.assertIn("required_inputs", failure.exception.safe_issues[0])
        with self.assertRaises(ContractValidationError) as failure:
            urban.validate_code(code("def apply_feature_change(:\n    pass\n"), plan())
        self.assertEqual(failure.exception.stage, "expert_code")
        self.assertIn("line", failure.exception.safe_issues[0])

    def test_code_guard_rejects_direct_imported_and_aliased_external_access(self):
        forbidden = (
            "import os", "from pathlib import Path", "from .private import read_scene",
            "np.load('private.npy')", "np.save('private.npy', parent_features)", "open('private.npy')",
            "from numpy import load as reader\nreader('private.npy')",
            "reader = np.load\nreader('private.npy')",
            "np.lib.npyio.DataSource().open('private.npy')", "getattr(np, 'load')('private.npy')",
        )
        for statement in forbidden:
            source = "import numpy as np\n" + statement + "\ndef apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):\n    return parent_features\n"
            with self.subTest(statement=statement), self.assertRaises(ContractValidationError) as failure:
                urban.validate_code(code(source), plan())
            self.assertEqual(failure.exception.stage, "expert_code")

    def test_recorded_response_replays_without_another_api_and_rejects_payload_change(self):
        role = urban.UrbanSemanticLLM(self.root / "api", self.profile)
        client = SimpleNamespace(model="gpt-6.1-sol", reasoning={"effort": "high"}, max_output_tokens=32768,
                                 generate=lambda *args, **kwargs: LLMResult(text="answer: retained", raw=None))
        with patch("tests.auto_prompting.aprompt.semantic_llm.OpenAIResponsesClient", return_value=client) as factory:
            self.assertEqual(role.ask("cached", "public role", {"question": "public"}), {"answer": "retained"})
            self.assertEqual(factory.call_count, 1)
        with patch("tests.auto_prompting.aprompt.semantic_llm.OpenAIResponsesClient", side_effect=AssertionError("Unexpected API construction")):
            self.assertEqual(role.ask("cached", "public role", {"question": "public"}), {"answer": "retained"})
            with self.assertRaises(ValueError):
                role.ask("cached", "public role", {"question": "changed"})


if __name__ == "__main__":
    unittest.main()
