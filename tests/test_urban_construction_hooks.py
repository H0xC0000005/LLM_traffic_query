"""Task-hook isolation with fake scene adapters; no arrays, API or learner used."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.auto_prompting.aprompt import semantic_construction as construction
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, QualificationEvidence, StageStore
from experiments.semanticurban.construction_adapter import UrbanConstructionAdapter


PRIVATE_SCENE = "PRIVATE_SCENE_FIXTURE_19"
PRIVATE_PATH = "X:/private/scene19.npy"


@dataclass(frozen=True)
class FakeProbe:
    name: str
    question: str
    code: str
    max_rows: int = 4
    max_seconds: int = 1
    def to_dict(self):
        return dict(name=self.name, question=self.question, code=self.code, max_rows=self.max_rows, max_seconds=self.max_seconds)


class FakeAdapter:
    probe_instructions = """TASK-SCENE-PROBE: Define observe(points, colors, intensity, query_indices, *, cache).
The complete observed scene supplies context. Return named bounded numeric vectors;
only aggregate summaries return. No labels, private identities or external data.
max_rows<=4096 caps queries; max_seconds<=60 bounds execution."""
    def __init__(self):
        self.version = "source-v1"
        self.sources_calls = 0
        self.execute_calls = 0
        self.validate_calls = 0
    def sources(self, config):
        self.sources_calls += 1
        return {"source_version": self.version, "scenes": [{"scene_id": PRIVATE_SCENE, "path": PRIVATE_PATH}],
                "declared_queries": 4, "declared_context_points": 80}
    def observation_contract(self, sources):
        return {"interface": "observe(points, colors, intensity, query_indices, *, cache)",
                "arrays": ["points", "colors", "intensity", "query_indices"],
                "context_unit": "one complete scene", "query_count": sources["declared_queries"],
                "scope": "Conditional label-free support; no population or utility inference"}
    def validate_probe(self, record):
        self.validate_calls += 1
        if not 1 <= record.get("max_rows", 4) <= 4096:
            raise ValueError("Invalid input-query allowance")
        return FakeProbe(**record)
    def execute(self, spec, sources, output_dir, runtime):
        self.execute_calls += 1
        Path(output_dir).mkdir(parents=True, exist_ok=False)
        return FeatureEvidence("observation", {"status": "complete", "probe_name": spec.name,
            "observations": {"local_support": {"shape": [4], "statistics": {"count": 4, "mean": 0.5}}}},
            {"scene_id": PRIVATE_SCENE, "path": PRIVATE_PATH, "source_version": self.version})


def contrast(payload, probes):
    return dict(question="Which observed spatial support interpretation is warranted?",
        why_consequential="Different supports represent different quantities.", surplus_role="A distinct observed relationship beyond the baseline.",
        alternatives=[dict(id=name, meaning=meaning, realization="Use the admitted observed arrays",
            observation_requirements=["Observed local support"], support_warrants="The realization is available", limits="Physical meaning and usefulness remain limited")
            for name, meaning in (("local", "Local support interpretation"), ("context", "Broader observed support interpretation"))],
        evidence_question="Which declared support is observed?", probes=probes, existing_evidence_sufficient=not bool(probes),
        probe_justification="Only the unresolved observation requires a probe" if probes else "Existing evidence suffices",
        question_preserved=True, preservation_rationale="No incoming question in this standalone fixture", incoming_question_hash=payload["incoming_question_hash"])


def selection(payload, action="select"):
    return dict(action=action, selected_ids=["local"] if action == "select" else [], reason="Observed support warrants this realization only",
        realization_request="Realize the selected observed relationship" if action == "select" else "",
        support_warrants="Availability is observed; learned usefulness remains untested", remaining_uncertainty=["No unique physical interpretation established"],
        question_preserved=True, preservation_rationale="No incoming question in this standalone fixture", incoming_question_hash=payload["incoming_question_hash"])


class FakeRuntime:
    def __init__(self, directory, *, probes=(), action="select"):
        self.directory = directory
        self.config = {"task": "urban"}
        self.construction_adapter = FakeAdapter()
        self.api_calls, self.build_calls, self.qualify_calls = [], [], []
        self.llm = SimpleNamespace(facts={"task_name": "urban point-cloud semantic labeling"}, ask=self.ask)
        self.probes, self.action = list(probes), action
    def ask(self, name, instruction, payload):
        self.api_calls.append((name, instruction, deepcopy(payload)))
        return contrast(payload, self.probes) if name.endswith("contrast") else selection(payload, self.action)
    def build(self, request, *, repair=None, construction_result=None):
        self.build_calls.append((request, repair, deepcopy(construction_result)))
        parent = request.incumbent
        return CandidateArtifact(parent.task_id, parent.profile_id, ("new observed role",), {},
            {"array_delta.py": "value=2\n"}, {}, provenance={"construction": construction_result}, parent_id=parent.candidate_id)
    def qualify(self, candidate, question):
        self.qualify_calls.append(candidate.candidate_id)
        return QualificationEvidence(candidate.candidate_id, True, True)
    def evaluate(self, *args):
        raise AssertionError("Construction accessed a learner")
    def recover(self, *args):
        raise AssertionError("Construction accessed downstream outcomes")


class UrbanConstructionHookTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="urban-hook-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.incumbent = CandidateArtifact("urban", "scene-observations", ("root",), {}, {"array_delta.py": "value=1\n"}, {})
    def construct(self, runtime):
        return construction.construct_candidate(runtime, self.incumbent, (), name="hook")
    def access_traps(self):
        actual_import = __import__
        def no_energy(name, *args, **kwargs):
            if name.startswith("experiments.ashrae") or name == "scipy" or name.startswith("scipy."):
                raise AssertionError("Task hook imported an unavailable or energy-specific implementation")
            return actual_import(name, *args, **kwargs)
        return patch("builtins.__import__", side_effect=no_energy)

    def test_task_adapter_skips_ashrae_sources_imports_and_uses_public_scene_contract(self):
        runtime = FakeRuntime(self.root / "run")
        with patch.object(construction, "_sources", side_effect=AssertionError("Energy sources accessed")), self.access_traps():
            made = self.construct(runtime)
        self.assertNotEqual(made.candidate_id, self.incumbent.candidate_id)
        self.assertEqual(len(runtime.api_calls), 2)
        self.assertEqual(runtime.construction_adapter.execute_calls, 0)
        instruction = runtime.api_calls[0][1]
        self.assertIn("TASK-SCENE-PROBE", instruction)
        for energy in ("observe(frame, context)", "calendar", "weather", "provided_context", "meter_reading"):
            self.assertNotIn(energy, instruction)
        for _, _, payload in runtime.api_calls:
            self.assertNotIn(PRIVATE_SCENE, json.dumps(payload))
            self.assertNotIn(PRIVATE_PATH, json.dumps(payload))
            self.assertIn("query_indices", json.dumps(payload["observation_contract"]))
        self.assertEqual(made.provenance["construction"]["sources"]["scenes"][0]["scene_id"], PRIVATE_SCENE)

    def test_probe_callback_returns_only_public_aggregates_to_selector(self):
        specification = FakeProbe("spatial-support", "Is observed support present?", "def observe(points, colors, intensity, query_indices, *, cache):\n    return {}\n").to_dict()
        runtime = FakeRuntime(self.root / "run", probes=[specification])
        with patch.object(construction, "_sources", side_effect=AssertionError("Energy sources accessed")), self.access_traps():
            made = self.construct(runtime)
        self.assertEqual(runtime.construction_adapter.execute_calls, 1)
        selected_payload = runtime.api_calls[1][2]
        self.assertEqual(selected_payload["probe_evidence"][0]["summary"]["observations"]["local_support"]["statistics"]["mean"], 0.5)
        self.assertNotIn("provenance", selected_payload["probe_evidence"][0])
        self.assertNotIn(PRIVATE_SCENE, json.dumps(selected_payload))
        self.assertNotIn(PRIVATE_PATH, json.dumps(selected_payload))
        self.assertEqual(made.provenance["construction"]["probe_evidence"][0]["provenance"]["scene_id"], PRIVATE_SCENE)

    def test_completed_manifest_resume_repeats_no_probe_api_build_qualification_or_fit(self):
        specification = FakeProbe("spatial-support", "Is observed support present?", "def observe(points, colors, intensity, query_indices, *, cache):\n    return {}\n").to_dict()
        runtime = FakeRuntime(self.root / "run", probes=[specification])
        made = self.construct(runtime)
        counts = (len(runtime.api_calls), len(runtime.build_calls), len(runtime.qualify_calls), runtime.construction_adapter.execute_calls)
        with patch.object(runtime.llm, "ask", side_effect=AssertionError("Repeated API")), \
                patch.object(runtime, "build", side_effect=AssertionError("Repeated realization")), \
                patch.object(runtime, "qualify", side_effect=AssertionError("Repeated qualification")), \
                patch.object(runtime.construction_adapter, "execute", side_effect=AssertionError("Repeated probe")):
            replay = self.construct(runtime)
        self.assertEqual(replay.candidate_id, made.candidate_id)
        self.assertEqual(counts, (len(runtime.api_calls), len(runtime.build_calls), len(runtime.qualify_calls), runtime.construction_adapter.execute_calls))

    def test_changed_adapter_source_identity_refuses_resume_before_any_work(self):
        runtime = FakeRuntime(self.root / "run")
        self.construct(runtime)
        counts = (len(runtime.api_calls), len(runtime.build_calls), runtime.construction_adapter.execute_calls)
        runtime.construction_adapter.version = "source-v2"
        with self.assertRaises(ValueError):
            self.construct(runtime)
        self.assertEqual(counts, (len(runtime.api_calls), len(runtime.build_calls), runtime.construction_adapter.execute_calls))

    def test_untyped_probe_payload_is_rejected_before_selection_or_realization(self):
        specification = FakeProbe("spatial-support", "Is observed support present?", "def observe(points, colors, intensity, query_indices, *, cache):\n    return {}\n").to_dict()
        runtime = FakeRuntime(self.root / "run", probes=[specification])
        with patch.object(runtime.construction_adapter, "execute", return_value={"raw_rows": [[1, 2, 3]]}), \
                self.assertRaises(construction.ConstructionFailure) as failure:
            self.construct(runtime)
        self.assertEqual(len(runtime.api_calls), 1)
        self.assertEqual(runtime.build_calls, [])
        self.assertEqual(failure.exception.receipt["classification"], "technical_failure")
        self.assertNotIn("raw_rows", json.dumps(failure.exception.receipt))

    def test_real_adapter_public_contract_is_a_count_and_schema_projection_without_scene_ids(self):
        sources = {"scenes": [{"scene_id": PRIVATE_SCENE, "points": {"path": PRIVATE_PATH}}],
                   "declared_queries": 4, "declared_context_points": 80}
        contract = UrbanConstructionAdapter().observation_contract(sources)
        self.assertEqual(contract["declared_scene_count"], 1)
        self.assertEqual(contract["query_inventory_count"], 4)
        self.assertIn("points", contract["observed_arrays"])
        self.assertNotIn(PRIVATE_SCENE, json.dumps(contract))
        self.assertNotIn(PRIVATE_PATH, json.dumps(contract))


if __name__ == "__main__":
    unittest.main()
