"""Independent construction integration checks; no API, learner or cohort scan."""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.ashrae.semantic_probe import ProbeSpec
from tests.auto_prompting import run_feature_modules as runner
from tests.auto_prompting.aprompt.development_revision import GenerationRequest
from tests.auto_prompting.aprompt.semantic_llm import SemanticLLM
from tests.auto_prompting.aprompt.semantic_study_state import FeatureEvidence, QualificationEvidence, StageStore, plain
from tests import test_semantic_runner_integration as runner_fixtures


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "temp_content/milestones/semantic_modules_20261203"
ARCHIVE = EVIDENCE / "runtime_archive/module3_initial/tests/auto_prompting/aprompt/semantic_llm.py"
proposal = runner_fixtures.proposal


class ConstructionIntegrationTests(unittest.TestCase):
    def fixture(self):
        fixture = runner_fixtures.SemanticRunnerIntegrationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def construction_runtime(self):
        fixture = self.fixture()
        runtime = fixture.runtime
        runtime.config.update(construction_observations=str(EVIDENCE / "observations_v1/observations.parquet"),
                              construction_observation_manifest=str(EVIDENCE / "observations_v1/manifest.json"))
        alternative = lambda identity, meaning: dict(id=identity, meaning=meaning,
            realization="Use admitted same-row temperature without a task-outcome claim",
            observation_requirements=["Finite admitted temperature"], support_warrants="The values can be represented",
            limits="Usefulness remains untested")
        contrast = dict(question="What temperature relationship should be exposed?", why_consequential="Distinct functions can expose different information",
            surplus_role="A nonlinear relationship", alternatives=[alternative("square", "Squared temperature"), alternative("linear", "Linear temperature")],
            evidence_question="Existing computation evidence is enough for this fixture", probes=[], existing_evidence_sufficient=True,
            probe_justification="No observation query is needed", question_preserved=True,
            preservation_rationale="Standalone has no incoming question", incoming_question_hash="")
        selection = dict(action="select", selected_ids=["square"], reason="Use the squared relationship under a fixture prior",
            realization_request="Add a squared-temperature term and preserve both parent outputs",
            support_warrants="Admitted temperature permits the calculation", remaining_uncertainty=["No learner usefulness is established"],
            question_preserved=True, preservation_rationale="Standalone has no incoming question", incoming_question_hash="")
        return fixture, runtime, contrast, selection

    @unittest.skipUnless((EVIDENCE / "observations_v1/manifest.json").exists(), "Local support manifest is unavailable")
    def test_completed_schema_repair_recovers_after_checkpoint_interruption(self):
        from tests.auto_prompting.aprompt.semantic_construction import construct_candidate
        fixture, runtime, contrast, selection = self.construction_runtime()
        selection.update(action="retain", selected_ids=[], realization_request="")
        invalid = {**contrast, "alternatives": contrast["alternatives"][:1]}
        calls = []
        def ask(name, instruction, payload):
            calls.append(name)
            return deepcopy(contrast if name.endswith("technical-repair") else selection if name.endswith("selection") else invalid)
        runtime.llm.ask = ask
        checkpoint = StageStore.checkpoint
        def interrupt(store, state, stage, *args, **kwargs):
            result = checkpoint(store, state, stage, *args, **kwargs)
            if stage == "api_technical-repair_completed":
                raise KeyboardInterrupt("Synthetic interruption after durable repair response")
            return result
        with patch.object(StageStore, "checkpoint", interrupt), self.assertRaises(KeyboardInterrupt):
            construct_candidate(runtime, fixture.parent, (), name="schema-repair-resume")
        result = construct_candidate(runtime, fixture.parent, (), name="schema-repair-resume")
        self.assertEqual(result.candidate_id, fixture.parent.candidate_id)
        self.assertEqual(len(calls), 3, "Resume must consume the saved repair, not resubmit a role")
        state = json.loads(sorted((runtime.directory / "construction/schema-repair-resume/checkpoints").glob("*.json"))[-1].read_text())["state"]
        self.assertEqual(state["disposition"], "retain")
        self.assertEqual(state["repairs"], 1)

    @unittest.skipUnless((EVIDENCE / "observations_v1/manifest.json").exists(), "Local support manifest is unavailable")
    def test_construction_technical_qualification_repair_preserves_materialized_plan(self):
        from tests.auto_prompting.aprompt.semantic_construction import construct_candidate
        fixture, runtime, contrast, selection = self.construction_runtime()
        runtime.llm.ask = lambda name, instruction, payload: deepcopy(selection if name.endswith("selection") else contrast)
        qualifications = []
        def qualify(candidate, request):
            qualifications.append(candidate)
            return QualificationEvidence(candidate.candidate_id, len(qualifications) > 1, len(qualifications) > 1,
                issues=("Synthetic code execution defect",) if len(qualifications) == 1 else (), technical_failure=len(qualifications) == 1)
        runtime.qualify = qualify
        with patch.object(runtime, "build", wraps=runtime.build) as build, \
                patch.object(runtime.llm, "realization_plan", wraps=runtime.llm.realization_plan) as plan:
            selected = construct_candidate(runtime, fixture.parent, (), name="qualified-code-repair")
        self.assertNotEqual(selected.candidate_id, fixture.parent.candidate_id)
        self.assertEqual(len(qualifications), 2)
        self.assertEqual(plan.call_count, 1, "A code-only repair must preserve the materialized plan")
        self.assertEqual(build.call_args.kwargs["repair"].candidate.candidate_id, qualifications[0].candidate_id)
        self.assertEqual(plain(selected.provenance["construction"])["selection"], selection)
        self.assertEqual(selected.provenance["realization_plan"], qualifications[0].provenance["realization_plan"])

    @unittest.skipUnless((EVIDENCE / "observations_v1/manifest.json").exists(), "Local support manifest is unavailable")
    def test_actual_construction_adapter_delivers_only_real_probe_aggregates_to_selector(self):
        from tests.auto_prompting.aprompt.semantic_construction import construct_candidate
        fixture, runtime, contrast, selection = self.construction_runtime()
        source = 'def observe(frame, context):\n    return {"floor_support": np.isfinite(frame["floor_count"]).astype(float)}\n'
        contrast.update(existing_evidence_sufficient=False,
            probes=[ProbeSpec("floor-support", "Is floor information available within this support fixture?", source).to_dict()],
            probe_justification="Resolve availability before choosing an interpretation")
        selection.update(action="retain", selected_ids=[], realization_request="")
        selection_payloads = []
        def ask(name, instruction, payload):
            if name.endswith("selection"):
                selection_payloads.append(deepcopy(payload))
                return deepcopy(selection)
            return deepcopy(contrast)
        runtime.llm.ask = ask
        actual_import = __import__
        def no_revision_import(name, *args, **kwargs):
            if name.endswith("development_revision"):
                raise AssertionError("Standalone construction imported module 3")
            return actual_import(name, *args, **kwargs)
        with patch.object(runtime, "build", side_effect=AssertionError("Retain unexpectedly materialized features")), \
                patch.object(runtime, "evaluate", side_effect=AssertionError("Construction executed a learner")), \
                patch.object(runtime, "recover", side_effect=AssertionError("Construction read a learner outcome")), \
                patch("builtins.__import__", side_effect=no_revision_import):
            candidate = construct_candidate(runtime, fixture.parent, (), name="obs")
        self.assertEqual(candidate.candidate_id, fixture.parent.candidate_id)
        self.assertEqual(len(selection_payloads), 1)
        observations = selection_payloads[0]["probe_evidence"]
        self.assertEqual(len(observations), 1)
        summary = observations[0]["summary"]
        self.assertEqual(summary["status"], "complete", summary)
        self.assertFalse(summary["selection"]["target_columns_read"])
        self.assertEqual(summary["selection"]["selected_rows"], 4096)
        self.assertEqual(summary["selection"]["stage_rows"]["development_observations"], 687)
        self.assertNotIn("strata", selection_payloads[0]["observation_contract"]["coverage"])
        statistics = summary["observations"]["floor_support"]["statistics"]
        self.assertEqual(statistics["count"], 4096)
        self.assertAlmostEqual(statistics["mean"] * statistics["count"], 632)
        self.assertEqual(set(summary["observations"]["floor_support"]), {"shape", "dtype", "statistics"})
        for forbidden in ('"rmsle"', '"predictions"', '"residuals"', '"meter_reading"', '"building_id"'):
            self.assertNotIn(forbidden, json.dumps(selection_payloads))

    @unittest.skipUnless(ARCHIVE.exists(), "Local recorded M3 source archive is unavailable")
    def test_disabled_role_instructions_and_payloads_match_actual_m3_archive(self):
        spec = importlib.util.spec_from_file_location("tests.auto_prompting.aprompt._construction_audit_archive", ARCHIVE)
        archived = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archived)
        request = SimpleNamespace(to_dict=lambda: {"factual_fixture": True})
        for method in ("propose", "assess", "realization_plan", "synthesize_delta"):
            captures = []
            for cls in (archived.SemanticLLM, SemanticLLM):
                role = cls.__new__(cls)
                calls = []
                answer = proposal().to_dict() if method == "propose" else (
                    {"interpretation": "Fixture only", "next_action": "stop"} if method == "assess" else {"fixture": True})
                role.ask = lambda *args, **kwargs: (calls.append(deepcopy((args, kwargs))) or answer)
                getattr(role, method)("same-purpose", {} if method == "synthesize_delta" else request)
                captures.append(calls)
            self.assertEqual(captures[0], captures[1], method)

    def test_repair_of_materialized_candidate_keeps_selected_construction_and_plan(self):
        fixture = self.fixture()
        runtime = fixture.runtime
        request = GenerationRequest(fixture.parent, proposal())
        selection = {"selected_meaning": "A synthetic square of admitted temperature",
                     "support_conditions": ["Preserve missing temperatures"], "rejected_meaning": "No demand claim"}
        original = runtime.build(request, construction_result=selection)
        repair = SimpleNamespace(candidate=original, generation=request, issues=("Synthetic technical issue",),
                                 to_dict=lambda: {"issues": ["Synthetic technical issue"]})
        with patch.object(runtime.llm, "realization_plan", side_effect=AssertionError("Materialized repair replanned meaning")):
            repaired = runtime.build(request, repair=repair, construction_result=selection)
        self.assertEqual(plain(repaired.provenance["construction"]), selection)
        self.assertEqual(original.provenance["realization_plan"], repaired.provenance["realization_plan"])
        self.assertEqual(original.code, repaired.code)

    def test_combined_wiring_uses_construction_for_initial_and_challenger_without_outer_repair(self):
        fixture = self.fixture()
        runtime = fixture.runtime
        evidence = (FeatureEvidence("computation_checks", {"fixture_only": True}),)
        runtime.feature_evidence = lambda candidate: evidence
        runtime.recover = lambda candidate: None
        calls, controller_settings = [], {}
        construction_module = ModuleType("tests.auto_prompting.aprompt.semantic_construction")
        def construct(runtime_arg, incumbent, feature_evidence, *, name, proposal=None):
            self.assertIs(runtime_arg, runtime)
            self.assertEqual(feature_evidence, evidence)
            calls.append((name, proposal))
            return incumbent
        construction_module.construct_candidate = construct
        construction_module.finalized_construction_receipt = lambda *args: {
            "classification":"constructed", "disposition":"constructed"}
        class Controller:
            def __init__(self, directory, **kwargs):
                controller_settings.update(kwargs)
            def run(self, initial, **kwargs):
                controller_settings["generator"](GenerationRequest(initial, proposal(), evidence))
                return SimpleNamespace(selected=initial, to_dict=lambda: {"selected_id": initial.candidate_id, "fixture_only": True})
        config = {**fixture.config, "construction": True, "development_revision": True}
        with patch.dict(sys.modules, {construction_module.__name__: construction_module}), \
                patch.object(runner, "ModuleRuntime", return_value=runtime), \
                patch("tests.auto_prompting.aprompt.development_revision.RevisionController", Controller), \
                patch.object(runtime, "build", side_effect=AssertionError("Combined path bypassed construction")), \
                redirect_stdout(io.StringIO()):
            runner.execute(config)
        self.assertIsNone(controller_settings["repair"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ("initial-construction", None))
        self.assertEqual(calls[1][1].proposal_id, proposal().proposal_id)

    @unittest.skipUnless((EVIDENCE / "observations_v1/observations.parquet").exists(), "Local representative support sample is unavailable")
    def test_real_target_free_probe_on_representative_support_sample(self):
        fixture = EVIDENCE / "observations_v1/observations.parquet"
        context = ROOT / "temp_content/milestones/m2_improve1/full_supplied_context_20261201T133517Z/context/manifest.json"
        source = '''def observe(frame, context):
    return {"geometry_available": (np.isfinite(frame["square_feet"]) & (frame["square_feet"] > 0) & np.isfinite(frame["floor_count"]) & (frame["floor_count"] >= 1)).astype(float),
            "meter_support": frame["meter"].astype(float)}
'''
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            specification = ProbeSpec("representative-support", "Does the saved target-free fixture expose usable geometry and all meters?", source)
            spec_path = directory / "spec.json"
            spec_path.write_text(json.dumps(specification.to_dict()))
            result = subprocess.run([str(runner_fixtures.ENERGY), "-m", "experiments.ashrae.semantic_probe",
                "--spec", str(spec_path), "--fixture", str(fixture), "--context-artifact", str(context),
                "--output-dir", str(directory / "probe")], cwd=ROOT, capture_output=True, text=True, timeout=75)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            receipt = json.loads((directory / "probe/probe_receipt.json").read_text())
        self.assertEqual(receipt["status"], "complete", receipt)
        self.assertEqual(receipt["new_api_calls"], 0)
        self.assertEqual(receipt["new_model_fits"], 0)
        self.assertEqual(receipt["selection"]["selected_rows"], 4096)
        self.assertFalse(receipt["selection"]["target_columns_read"])
        self.assertTrue(all(receipt["selection"]["stage_rows"].values()))
        geometry = receipt["observations"]["geometry_available"]["statistics"]
        meters = receipt["observations"]["meter_support"]["statistics"]
        self.assertEqual(geometry["count"], 4096)
        self.assertAlmostEqual(geometry["mean"] * geometry["count"], 632)
        self.assertEqual((meters["min"], meters["max"]), (0, 3))
        self.assertNotIn("meter_reading", json.dumps(receipt["selection"]["probe_columns"]))


if __name__ == "__main__":
    unittest.main()
