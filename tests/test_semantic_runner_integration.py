"""Real runner/factory/bridge checks on eight synthetic rows; no API or fit.

The energy interpreter runs actual bounded qualification. Learner outcomes below
are deliberately fake saved fixtures used only to verify the evidence boundary.
"""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ashrae.context_provider import SuppliedContext
from experiments.ashrae.data import PREPARED_COLUMNS, prepare_table
from tests.auto_prompting import run_feature_modules as runner
from tests.auto_prompting.aprompt.candidate_realization import materialize_candidate
from tests.auto_prompting.aprompt.development_revision import (
    GenerationRequest, OutcomeAssessment, RevisionProposal,
)
from tests.auto_prompting.aprompt.semantic_llm import task_facts
from tests.auto_prompting.aprompt.semantic_study_state import (
    CandidateArtifact, EvaluationEvidence, FeatureEvidence, QualificationEvidence,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "tests/auto_prompting/templates/energy_improve1_context.yaml"
ENERGY = Path("E:/anaconda3/envs/energy_pred/python.exe")
PARENT = '''import pandas as pd
def extract_expert_features(frame, *, cache, mode, label_col="meter_reading", exclude_building_id=True):
    assert "building_id" not in frame
    assert "provided_context" in cache
    if mode == "fit_transform":
        assert label_col in frame
        cache["parent_center"] = float(frame["air_temperature"].mean())
    else:
        assert label_col not in frame
    return pd.DataFrame({"fixture_temperature": frame["air_temperature"].astype("float32"),
                         "fixture_departure": frame["air_temperature"] - cache["parent_center"]}, index=frame.index)
'''
DELTA = '''def apply_feature_change(frame, parent_features, *, cache, mode, label_col="meter_reading", exclude_building_id=True):
    parent_features["fixture_temperature_squared"] = frame["air_temperature"] ** 2
    return parent_features
'''


def proposal():
    return RevisionProposal(concern="An admitted temperature relationship may be missing",
        hypothesis="A squared temperature term provides a distinct representation",
        competing_explanations=("The baseline already suffices", "The extra relationship helps"),
        intervention="Add one squared-temperature feature and preserve both old features",
        controls=("All old calculations and the matched learner stay fixed",),
        gain_warrants="This complete synthetic representation improves its fixture outcome",
        no_gain_warrants="The fixture gives no support for this addition", scope="relationship")


def synthetic_frame():
    dates = pd.to_datetime(["2016-08-01", "2016-08-02", "2016-08-03", "2016-09-13",
                            "2016-09-15", "2016-09-27", "2016-10-01", "2016-11-10"])
    frame = pd.DataFrame({name: np.ones(8) for name in PREPARED_COLUMNS})
    frame["timestamp"], frame["building_id"], frame["site_id"] = dates, np.arange(8), 0
    frame["primary_use"] = "Office"
    frame["air_temperature"] = np.arange(8) + 20.0
    frame["meter_reading"] = np.arange(8) * 100.0 + 100.0
    frame["is_holiday_any"] = 0
    return prepare_table(frame)


class FakeRoles:
    def __init__(self):
        self.facts = task_facts(PROFILE)
        self.calls = []
        observable = dict(name="air_temperature", meaning="Outdoor air temperature", unit="degC",
                          source_fields=["air_temperature"], availability="same_row", state_kind="none",
                          owner="extractor", fallback_if_missing="Preserve missing values")
        self.plan = dict(operation="add", summary="Add a single squared-temperature term",
            drop_features=[], declared_changed_features=["fixture_temperature_squared"],
            new_feature_blocks=[dict(expert_id="fixture_delta", aspect="Nonlinear temperature",
                feature_group_name="fixture_quadratic", feature_names=["fixture_temperature_squared"],
                dimensions=[dict(name="fixture_temperature_squared", semantic_meaning="Temperature squared",
                                 unit="degC_squared", expected_scale="Nonnegative")])],
            topics=["Original temperature", "Nonlinear temperature"],
            feature_plan=dict(responsible_topic_application="A new temperature relationship",
                              computation_strategy="Square admitted same-row temperature",
                              expected_outputs=[dict(name="fixture_temperature_squared")],
                              required_observables=[observable]), required_context=[])
        self.code = dict(change_code=DELTA, required_inputs=[observable], implementation_notes="Stateless quadratic")

    def realization_plan(self, name, request, **kwargs):
        self.calls.append(("ordinary_plan", request.to_dict()))
        return deepcopy(self.plan)

    def synthesize_delta(self, name, payload):
        self.calls.append(("ordinary_code", deepcopy(payload)))
        return deepcopy(self.code)

    def propose(self, name, request, **kwargs):
        self.calls.append(("revision_proposal", request.to_dict()))
        return proposal()

    def assess(self, name, request):
        self.calls.append(("revision_assessment", request.to_dict()))
        return OutcomeAssessment("Fixture comparison completed; no scientific result is claimed", next_action="stop")


class SemanticRunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.frame = synthetic_frame()
        binding = dict(schema_version="ashrae.context_bindings.v1", extractor_sha256=sha256(PARENT.encode()).hexdigest(),
                       bindings=[dict(name="common_calendar", kind="calendar", format="dataframe",
                                      columns=["timestamp", "IsHoliday"], cache_path=["provided_context", "calendar"])])
        self.context = SuppliedContext.from_frame(self.frame, binding).save(self.directory / "context")
        self.fixture = self.directory / "fixture.parquet"
        self.frame.to_parquet(self.fixture, index=False)
        mapping = [dict(expert_id="fixture_parent", aspect="Temperature", feature_group_name="parent",
                        feature_names=["fixture_temperature", "fixture_departure"], feature_indices={"start":0,"end":2},
                        dimensions=[dict(index=0, name="fixture_temperature", semantic_meaning="Temperature", expected_scale="degC"),
                                    dict(index=1, name="fixture_departure", semantic_meaning="Centered temperature", expected_scale="degC")])]
        self.parent = CandidateArtifact(task_id="ashrae", profile_id="synthetic-integration-only", topics=("Original temperature",),
            plans={"fixture": "Synthetic parent; no real hypothesis claim"}, code={"assembled_feature_function.py":PARENT},
            feature_mapping={"blocks":mapping}, runtime_bindings=binding,
            observation_provenance={"fixture":"Eight synthetic rows only"},
            provenance={"artifact_dir":str(self.directory / "parent")})
        materialize_candidate(self.parent)
        self.config = dict(output_dir=str(self.directory / "recipe"), shared_dir=str(self.directory / "shared"),
            profile=str(PROFILE), root_candidate=str(self.directory / "parent/candidate.json"),
            python_energy=str(ENERGY), python_supervisor="E:/anaconda3/python.exe",
            context_artifact=str(self.context), data_parquet=str(self.fixture), fixture=str(self.fixture),
            construction=False, development_revision=True,
            due_utc="2026-12-03T20:50:00+00:00", start_before_utc="2026-12-03T19:30:00+00:00")
        self.runtime = runner.ModuleRuntime(self.config)
        self.runtime.llm = FakeRoles()

    def build(self):
        return self.runtime.build(GenerationRequest(self.parent, proposal(), (
            FeatureEvidence("computation_checks", {"synthetic_fixture":True}),)))

    def test_real_runner_build_bridge_qualification_and_saved_outcome_boundary(self):
        candidate = self.build()
        snapshot = materialize_candidate(candidate)
        self.assertEqual(candidate.parent_id, self.parent.candidate_id)
        self.assertEqual(candidate.code["parent/assembled_feature_function.py"], PARENT)
        self.assertEqual(json.loads(snapshot.context_bindings.read_text())["extractor_sha256"], snapshot.extractor_sha256)
        self.assertEqual(self.build().candidate_id, candidate.candidate_id)
        self.assertEqual(len(self.runtime.llm.calls), 2, "Frozen build replay must not call generation again")
        # This invokes only the real energy interpreter's --plan and metadata
        # probe. There is no learner run or full-cohort access in this test.
        build_job = runner.bridge.build_job
        def fixture_job(**kwargs):
            # Use the bridge's explicit fixture contract. Do not manufacture
            # millions of samples in either fake outcomes or real statistics.
            return build_job(**kwargs, expected_rows={"inner_fit":3,"early_stop":2,"fit":5,"score":3})
        with patch.object(runner.bridge, "build_job", side_effect=fixture_job):
            job = self.runtime.job(candidate)
        self.assertEqual(job["plan"]["expected_model_fits"], 2)
        self.assertFalse(Path(job["output_dir"]).exists())
        qualified = self.runtime.qualify(candidate, proposal())
        self.assertTrue(qualified.valid)
        observations = self.runtime.feature_evidence(candidate)
        self.assertEqual([item.kind for item in observations], ["computation_checks", "feature_statistics"])
        for item in observations:
            text = json.dumps(item.to_dict())
            for forbidden in ("rmsle", "predictions", "residuals", "feature_importance"):
                self.assertNotIn(forbidden, text)
        receipt = self.runtime.qualifications[candidate.candidate_id]
        self.assertEqual(receipt["selection"]["selected_rows"], 8)
        self.assertEqual(receipt["new_model_fits"], 0)
        # Deliberately fake saved evaluator output to exercise only projection.
        # The temporary fixture is deleted; these are never experiment results.
        output = Path(job["output_dir"])
        output.mkdir(parents=True)
        settings = deepcopy(job["plan"])
        settings.update(status="complete", elapsed_seconds=12.5, rows=job["expected_rows"],
                        interpreter=str(ENERGY), python=job["environment"]["python"],
                        packages=job["environment"]["packages"], columns=job["environment"]["columns"])
        names = [name for block in json.loads(snapshot.mapping.read_text()) for name in block["feature_names"]]
        metric = dict(rmsle=0.9, n_fit=job["expected_rows"]["fit"], n_score=job["expected_rows"]["score"],
                      columns=[*job["environment"]["columns"]["base"],*names],
                      predictions=[999], targets=[888], residuals=[777], feature_importance={"private":1})
        (output / "evaluation_settings.json").write_text(json.dumps(settings))
        (output / "metrics.json").write_text(json.dumps({"metrics":{"base_plus":metric},"new_model_fits":2}))
        shutil.copyfile(snapshot.mapping, output / "feature_mapping.json")
        statistics = self.runtime.shared / "qual" / candidate.candidate_id[:16] / "statistics"
        for name in ("feature_stats_manifest.json", "baseline_stats.csv", "expert_stats.csv", "baseline_description.json"):
            shutil.copyfile(statistics / name, output / name)
        manifest = json.loads((output / "feature_stats_manifest.json").read_text())
        self.assertEqual(manifest["n_samples"], job["expected_rows"]["score"])
        self.assertEqual(manifest["extractor"]["sha256"], snapshot.extractor_sha256)
        self.assertEqual(manifest["mapping"]["sha256"], sha256(snapshot.mapping.read_bytes()).hexdigest())
        self.assertEqual(manifest["mapping"]["sha256"], sha256((output / "feature_mapping.json").read_bytes()).hexdigest())
        outcome = self.runtime.recover(candidate)
        self.assertEqual(outcome.rmsle, 0.9)
        self.assertNotIn("reused", outcome.costs)
        self.assertTrue(all(type(value) in (int,float) for value in outcome.costs.values()))
        rendered = json.dumps(outcome.controller_view())
        for forbidden in ("predictions", "targets", "residuals", "importance", "columns"):
            self.assertNotIn(forbidden, rendered)

    def test_completed_module3_recipe_resumes_without_hidden_construction_or_new_callbacks(self):
        runtime = self.runtime
        outcomes = {}
        runtime.feature_evidence = lambda candidate: (FeatureEvidence("computation_checks", {"synthetic_fixture":True}),)
        runtime.qualify = lambda candidate, proposal=None: QualificationEvidence(candidate.candidate_id, True, True)
        def evaluate(candidate):
            outcomes[candidate.candidate_id] = EvaluationEvidence(candidate.candidate_id, "eval-"+candidate.candidate_id,
                "fixture-protocol", "development", "base_plus", 1.0 if candidate == self.parent else 0.9, 5, 3,
                costs={"fixture_physical_fits":0})
            return outcomes[candidate.candidate_id]
        runtime.evaluate = evaluate
        runtime.recover = lambda candidate: outcomes.get(candidate.candidate_id)
        actual_import = __import__
        def no_construction_import(name, *args, **kwargs):
            if "semantic_construction" in name:
                raise AssertionError("Module 3-only imported module 2")
            return actual_import(name, *args, **kwargs)
        with patch.object(runner, "ModuleRuntime", return_value=runtime), \
                patch("builtins.__import__", side_effect=no_construction_import), redirect_stdout(io.StringIO()):
            first = runner.execute(self.config)
            call_count = len(runtime.llm.calls)
            second = runner.execute(self.config)
        self.assertEqual(first, second)
        self.assertEqual(len(runtime.llm.calls), call_count)
        self.assertEqual(len(outcomes), 2)
        for role, payload in runtime.llm.calls:
            if role in ("ordinary_plan", "ordinary_code"):
                text = json.dumps(payload)
                self.assertNotIn('"rmsle"', text)
                self.assertNotIn('"development_feedback"', text)

    def test_construction_selection_survives_original_and_failed_plan_repair_builds(self):
        request = GenerationRequest(self.parent, proposal())
        selection = {"question_preserved":True, "selected_meaning":"Synthetic squared-temperature relationship",
                     "support_limit":"Eight-row synthetic integration fixture; no utility claim"}
        original = self.runtime.build(request, construction_result=selection)
        self.assertEqual(dict(original.provenance["construction"]), selection)
        repair = SimpleNamespace(candidate=None, generation=request, issues=("metadata fixture",),
                                 to_dict=lambda: {"technical_issues":["metadata fixture"]})
        with patch.object(self.runtime.llm, "realization_plan", wraps=self.runtime.llm.realization_plan) as plan:
            repaired = self.runtime.build(request, repair=repair, construction_result=selection)
        self.assertEqual(plan.call_args.kwargs["construction_result"], selection)
        self.assertEqual(dict(repaired.provenance["construction"]), selection)
        self.assertEqual(original.code, repaired.code)


if __name__ == "__main__":
    unittest.main()
