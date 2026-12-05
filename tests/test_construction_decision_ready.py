"""Operational construction countercases; no API, RF or production row scan."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import construction_trial as trial
from experiments.semanticurban.generated import load_generated
from experiments.semanticurban.qualify_semantic_candidate import check_application
from tests.auto_prompting import run_urban_feature_modules as urban
from tests.auto_prompting.aprompt import semantic_construction as c
from tests.auto_prompting.aprompt.construction_decision_policy import DecisionPolicyError, DecisionReadyPolicy
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, FeatureEvidence, QualificationEvidence, content_hash, plain
from tests.auto_prompting.aprompt.urban_realization import materialize_candidate

ROOT = Path(__file__).resolve().parents[1]
PARENT = """import numpy as np
def extract_expert_features(points, colors, intensity, query_indices, *, cache=None):
    return points[query_indices,:1].astype(np.float32)
"""
DELTA = """import numpy as np
def apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):
    return np.column_stack((parent_features, intensity[query_indices])).astype(np.float32)
"""


def focus():
    return dict(question="Keep the supplied x measurement alone or supplement it with recorded intensity?",
        controls=["Preserve the supplied x measurement and raw-observation contract."], alternatives=[
            dict(id="existing", meaning="Existing x measurement", realization="Retain the supplied x output",
                 observation_requirements=["Observed query XYZ"]),
            dict(id="additional", meaning="Additional recorded return-strength measurement", realization="Supplement x with admitted intensity",
                 observation_requirements=["Observed aligned intensity"])])


def contrast(payload, *, policy=True):
    view = payload.get("construction_focus") or focus()
    result = dict(question=view["question"], why_consequential="The output can express a distinct admitted measurement.",
        surplus_role="Recorded return strength has a different meaning from x.", alternatives=[
            {**deepcopy(row), "support_warrants":"Admitted inputs can realize this meaning, not prove its utility.",
             "limits":"Utility and unique physical meaning remain unknown."} for row in view["alternatives"]],
        evidence_question="Can this feasible observation support a provisional construction?", probes=[],
        existing_evidence_sufficient=True, probe_justification="A labelled provisional test is possible without a probe.",
        question_preserved=True, preservation_rationale="Keep the exact standalone focus and controls.", incoming_question_hash=payload["incoming_question_hash"])
    if policy:
        ids = [row["evidence_id"] for row in payload["feature_evidence"]]
        result["decision_contract"] = dict(focus_hash=payload["construction_focus_hash"], decision=view["question"],
            fixed_controls=view["controls"], permitted_changes=["Add the one admitted measurement; both/retain remain allowed."],
            uncertainty_class="mixed", decision_scope="executable_choice", evidence_purpose="decide",
            input_status=[dict(requirement="XYZ", alternative_ids=["existing"], availability="available", computation="checked", basis="Existing finite output"),
                dict(requirement="Recorded intensity", alternative_ids=["additional"], availability="derivable", computation="uncomputed", basis="Admitted observations; no new input needed")],
            sufficient_to_act=True, sufficiency_basis="A provisional executable test has a defensible distinct meaning; utility is external.",
            existing_evidence_refs=ids, action_map=[dict(id="test", condition="Feasible admitted measurement with a distinct task meaning",
                basis_kind="provisional_test", action="select", selected_ids=["additional"], expected_difference="executable", rationale="Build then qualify the uncomputed realization"),
                dict(id="weak", condition="Required observations unavailable or scope not defensible", basis_kind="unresolved", action="retain",
                    selected_ids=[], expected_difference="unchanged", rationale="Honest conservative fallback")],
            fallback_entry="weak", remaining_learner_question="Whether the complete representation improves external utility")
    return result


def selection(payload, *, policy=True):
    result = dict(action="select", selected_ids=["additional"], reason="Choose a feasible provisional test without claiming effectiveness.",
        realization_request="Add recorded intensity while preserving the existing x output and fixed controls.",
        support_warrants="Availability and a distinct stated meaning justify this test artifact only.",
        remaining_uncertainty=["Unknown learner utility and physical interpretation"], question_preserved=True,
        preservation_rationale="Keep the exact operative question and alternatives.", incoming_question_hash=payload["incoming_question_hash"])
    if policy:
        result["decision_basis"] = dict(focus_hash=payload["construction_focus_hash"], kind="provisional_test", map_entry="test", evidence_refs=[],
            rationale="The admitted but uncomputed realization is feasible; bounded qualification follows.", unforeseen_limitation="",
            expected_difference="executable", retention_basis="none", remaining_learner_question="External utility is unknown")
    return result


class Roles:
    facts = {"task":"Synthetic admitted observations only"}
    def __init__(self, folder, policy=True):
        self.directory, self.policy, self.calls = folder, policy, []
        self.response_hook = None
    def ask(self, name, instruction, payload):
        self.calls.append((name, instruction, deepcopy(payload)))
        if self.response_hook:
            return self.response_hook(name, payload)
        return contrast(payload, policy=self.policy) if name.endswith("-contrast") else selection(payload, policy=self.policy)
    def realization_plan(self, name, request, **kwargs):
        self.calls.append((name,"plan",request.to_dict()))
        self.last_request = request
        return dict(operation="add", summary="Add synthetic intensity", drop_features=[], declared_changed_features=["fixture_intensity"],
            new_feature_blocks=[dict(expert_id="new", aspect="Fixture", feature_group_name="new", feature_names=["fixture_intensity"],
                dimensions=[dict(name="fixture_intensity", semantic_meaning="Recorded intensity", unit="recorded", expected_scale="finite")])], topics=["fixture"],
            feature_plan=dict(responsible_topic_application="Fixture only", computation_strategy="Read admitted intensity", expected_outputs=[dict(name="fixture_intensity")],
                required_observables=[dict(name="intensity", meaning="Recorded return strength", unit="recorded", source_fields=["intensity"],
                    availability="provided_scene", state_kind="none", owner="extractor", fallback_if_missing="Finite observations required")]))
    def synthesize_delta(self, name, payload):
        self.calls.append((name,"code",deepcopy(payload)))
        return dict(change_code=DELTA, required_inputs=payload["selected_plan"]["feature_plan"]["required_observables"], implementation_notes="Synthetic only")


class FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026,12,3,18,tzinfo=timezone.utc)


class DecisionReadyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="r5-fixture-", dir=ROOT/"temp_content")
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        mapping = {"blocks":[dict(expert_id="root", feature_names=["fixture_x"], feature_indices=dict(start=0,end=1),
            dimensions=[dict(index=0,name="fixture_x",semantic_meaning="Observed x",expected_scale="finite")])]}
        self.root = CandidateArtifact("urban-fixture","fixture",("fixture",),{}, {"assembled_feature_function.py":PARENT},mapping,
            provenance={"artifact_dir":str(self.folder/"root")})
        root_snapshot = materialize_candidate(self.root)
        fixture = dict(schema_version="semanticurban.observation_fixture.v1", scenes=[])
        self.observations=[]
        for number in range(3):
            arrays=(np.arange(240,dtype=np.float32).reshape(80,3),np.ones((80,3),dtype=np.float32),np.arange(80,dtype=np.float32))
            self.observations.append(arrays)
            record=dict(context_points=80, query_indices=list(range(64)))
            for name,array in zip(("points","colors","intensity"), arrays):
                path=self.folder/(name+str(number)+".npy");np.save(path,array,allow_pickle=False);record[name]=trial.bridge.pin(path)
            fixture["scenes"].append(record)
        fixture_path=self.folder/"fixture.json";urban.save_exact(fixture_path,fixture)
        selected_lists=[list(range(64)) for _ in range(3)]
        query_selection=self.folder/"selection.json";urban.save_exact(query_selection,dict(
            method="64 evenly spaced inherited inventory positions per scene, original scene order",
            selection_criteria="position_only_no_labels_classes_or_outcomes",source_fixture=trial.bridge.pin(fixture_path),
            selected_query_indices=selected_lists,canonical_json_query_lists_sha256=content_hash(selected_lists)))
        profile=ROOT/"tests/auto_prompting/templates/semanticurban.yaml"
        self.evidence=(FeatureEvidence("computation_checks",{"queries":192,"finite":True},{"candidate_id":self.root.candidate_id}),)
        packet=self.folder/"packet.json";urban.save_exact(packet,dict(candidate_id=self.root.candidate_id,
            profile_sha256=trial.bridge.file_hash(profile),evidence=[row.to_dict() for row in self.evidence]))
        raw=contrast(dict(construction_focus=focus(),construction_focus_hash=content_hash(focus()),incoming_question_hash="",feature_evidence=[row.to_dict() for row in self.evidence]))
        archived=self.folder/"archived-contrast.json";urban.save_exact(archived,raw)
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(trial,"ROOT_ID",self.root.candidate_id))
        self.stack.enter_context(patch.object(trial,"datetime",FixedClock))
        artifact=self.folder/"focus.json";urban.save_exact(artifact,trial.make_focus(archived,focus()["controls"]))
        freeze=self.folder/"sources.json";urban.save_exact(freeze,dict(schema=trial.SCHEMA+".sources",
            files=[trial.bridge.pin(ROOT/path) for path in trial.REQUIRED_SOURCES]))
        self.config=dict(schema=trial.SCHEMA, construction_policy="decision_ready_v2", construction=True,development_revision=False,
            policy_limits=dict(maximum_probes=1,maximum_probe_queries=192,maximum_probe_seconds=60), source_freeze=str(freeze),
            focus_artifact=trial.bridge.pin(artifact),initial_evidence_packet=trial.bridge.pin(packet),
            root_candidate=str(root_snapshot.candidate_manifest),profile=str(profile),shared_dir=str(self.folder/"shared"),
            output_dir=str(self.folder/"run"), construction_fixture=str(fixture_path),probe_fixture=str(fixture_path),
            probe_selection=trial.bridge.pin(query_selection),
            python_urban="E:/anaconda3/python.exe",due_utc="2026-12-03T20:50:00Z",api_cutoff_utc="2026-12-03T20:30:00Z")
        self.runtime=urban.UrbanModuleRuntime(self.config)
        self.runtime.llm=Roles(self.folder/"api")
        self.qualified=[]
        def qualify(candidate, proposal=None):
            self.qualified.append(candidate.candidate_id)
            snapshot=materialize_candidate(candidate)
            extractor=load_generated(snapshot.extractor,snapshot.mapping,snapshot.extractor_sha256,trial.bridge.file_hash(snapshot.mapping))
            for arrays in self.observations:
                for array in arrays:array.flags.writeable=False
                values,checks=check_application(extractor,arrays,np.arange(64,dtype=np.intp))
                self.assertEqual(values.shape,(64,1 if candidate.candidate_id==self.root.candidate_id else 2))
                self.assertTrue(all(value is True or value=="not_applicable" for value in checks.values()))
            return QualificationEvidence(candidate.candidate_id,True,True,checks=("actual_common_bounded_checks",))
        self.runtime.qualify=qualify
        for name in ("job","evaluate","recover","feature_evidence","_supervised"):
            self.stack.enter_context(patch.object(self.runtime,name,side_effect=AssertionError("Construction used forbidden learner/full-preparation route: "+name)))
        self.stack.enter_context(patch.object(urban,"UrbanModuleRuntime",return_value=self.runtime))
        self.policy=DecisionReadyPolicy()

    def payload(self):
        return dict(construction_focus=focus(),construction_focus_hash=content_hash(focus()),incoming_question_hash="",
                    feature_evidence=[row.to_dict() for row in self.evidence])

    def validate_contrast(self, value):
        return self.policy.validate_contrast(value,focus(),[row.evidence_id for row in self.evidence])

    def test_changed_standalone_builds_real_array_candidate_and_common_qualifies_without_learner(self):
        result=trial.construct(self.config)
        self.assertEqual(result["artifact_status"],"qualified_executable_change")
        selected=CandidateArtifact.load(result["selected_candidate"]["path"])
        self.assertEqual(selected.parent_id,self.root.candidate_id)
        record=plain(selected.provenance["construction"])
        self.assertEqual(record["mode"],"standalone");self.assertEqual(record["incoming_question_hash"],"")
        self.assertEqual(record["construction_focus_hash"],content_hash(focus()))
        self.assertIn(focus()["controls"][0],self.runtime.llm.last_request.proposal.generation_view()["controls"])
        self.assertEqual(self.qualified,[self.root.candidate_id,selected.candidate_id])
        rendered=json.dumps([row[2] for row in self.runtime.llm.calls])
        for excluded in ("pooled_miou","learner_result","old_selection","seed_repeats","fixed_mtry","predictions"):
            self.assertNotIn(excluded,rendered)
        before={path:path.read_bytes() for path in Path(self.config["output_dir"]).rglob("*.json")}
        with patch.object(urban,"UrbanModuleRuntime",side_effect=AssertionError("Completed replay initialized runtime")):
            self.assertEqual(trial.construct(self.config),result)
        self.assertTrue(all(path.read_bytes()==value for path,value in before.items()))

    def test_provisional_uncomputed_legal_but_unavailable_not_silently_derivable(self):
        value=contrast(self.payload());self.validate_contrast(value)
        value["decision_contract"]["input_status"][1]["availability"]="unavailable"
        with self.assertRaisesRegex(DecisionPolicyError,"available or derivable"):
            self.validate_contrast(value)
        value=contrast(self.payload());value["decision_contract"]["input_status"][1]["computation"]="unsupported"
        with self.assertRaisesRegex(DecisionPolicyError,"remain distinct"):
            self.validate_contrast(value)

    def test_sufficiency_must_decide_and_focus_cannot_retopic(self):
        value=contrast(self.payload());value["decision_contract"]["evidence_purpose"]="articulate"
        with self.assertRaisesRegex(DecisionPolicyError,"not articulating"):
            self.validate_contrast(value)
        value=contrast(self.payload());value["alternatives"][1]["realization"]="Another representation"
        with self.assertRaisesRegex(DecisionPolicyError,"operative alternatives changed"):
            self.validate_contrast(value)
        value=contrast(self.payload());value["decision_contract"]["existing_evidence_refs"]=["invented"]
        with self.assertRaisesRegex(DecisionPolicyError,"supplied feature evidence"):
            self.validate_contrast(value)

    def test_fixed_design_and_interpretation_only_cannot_claim_design_credit(self):
        value=contrast(self.payload());contract=value["decision_contract"]
        contract["decision_scope"]="interpretation_only"
        with self.assertRaisesRegex(DecisionPolicyError,"invent an executable"):
            self.validate_contrast(value)
        contract["action_map"][0]["expected_difference"]="interpretation_only"
        self.validate_contrast(value)
        contract["decision_scope"]="fixed_design";contract["uncertainty_class"]="learner_dependent"
        contract["action_map"][0].update(action="passthrough",selected_ids=[],expected_difference="executable")
        # The same fixed design is a legitimate combined passthrough without a probe.
        value["decision_contract"]["focus_hash"]=""
        self.policy.validate_contrast(value,None,[row.evidence_id for row in self.evidence])

    def test_asymmetric_checked_only_retention_rejected_and_both_remains_legal(self):
        value=contrast(self.payload());choice=selection(self.payload())
        choice.update(action="retain",selected_ids=[],realization_request="")
        choice["decision_basis"].update(kind="unresolved",map_entry="weak",expected_difference="unchanged",retention_basis="incumbent_checked_only")
        with self.assertRaisesRegex(DecisionPolicyError,"checked alone"):
            self.policy.validate_selection(choice,value,())
        choice["decision_basis"]["retention_basis"]="cost"
        self.policy.validate_selection(choice,value,())
        value["decision_contract"]["action_map"][0].update(action="both",selected_ids=["existing","additional"])
        choice=selection(self.payload());choice.update(action="both",selected_ids=["existing","additional"])
        self.policy.validate_selection(choice,value,())

    def test_probe_caps_relevance_and_observed_evidence_identity(self):
        value=contrast(self.payload());value["existing_evidence_sufficient"]=False;value["decision_contract"]["sufficient_to_act"]=False
        spec=dict(name="support",question="Admitted support?",code="def observe(points, colors, intensity, query_indices, *, cache):\n    return {'support':intensity[query_indices]}\n",max_rows=192,max_seconds=60)
        value["probes"]=[spec];self.validate_contrast(value)
        self.policy.validate_probe(spec,trial.TrialProbeAdapter().validate_probe)
        for field,limit in (("max_rows",193),("max_seconds",61)):
            with self.assertRaises(ValueError):
                self.policy.validate_probe({**spec,field:limit},trial.TrialProbeAdapter().validate_probe)
        value["probes"]=[spec,spec]
        with self.assertRaisesRegex(DecisionPolicyError,"Too many probes"):
            self.validate_contrast(value)
        value=contrast(self.payload());choice=selection(self.payload())
        value["decision_contract"]["action_map"][0]["basis_kind"]="observation_grounded"
        choice["decision_basis"].update(kind="observation_grounded",evidence_refs=["invented"])
        with self.assertRaisesRegex(DecisionPolicyError,"complete evidence"):
            self.policy.validate_selection(choice,value,())

    def test_every_decision_kind_rejects_invented_evidence_references(self):
        for kind in ("provisional_test","definition_or_domain_prior","unresolved"):
            with self.subTest(kind=kind):
                value=contrast(self.payload());choice=selection(self.payload())
                value["decision_contract"]["action_map"][0]["basis_kind"]=kind
                choice["decision_basis"].update(kind=kind,evidence_refs=["invented"])
                with self.assertRaisesRegex(DecisionPolicyError,"admitted complete evidence"):
                    self.policy.validate_selection(choice,value,())
                choice["decision_basis"]["evidence_refs"]=[]
                self.policy.validate_selection(choice,value,())

    def test_policy_focus_and_limits_are_manifested_schema_repair_bounded(self):
        def malformed(name,payload):
            if name.endswith("-contrast"):return {"bad":True}
            if name.endswith("-technical-repair"):return contrast(payload["original_request"])
            return selection(payload)
        self.runtime.llm.response_hook=malformed
        result=trial.construct(self.config)
        self.assertEqual(result["construction_receipt"]["technical_repairs"],1)
        repair=next(row[2] for row in self.runtime.llm.calls if row[0].endswith("-technical-repair"))
        self.assertIn("technical_issues",repair)
        manifest=trial.load(Path(self.config["output_dir"])/"construction"/trial.EPISODE/"manifest.json")
        self.assertEqual(manifest["maximum_probes"],1)
        self.assertEqual(manifest["decision_policy"]["maximum_probe_queries"],192)
        self.assertEqual(manifest["construction_focus_hash"],content_hash(focus()))
        changed={**self.config,"policy_limits":{**self.config["policy_limits"],"maximum_probes":2}}
        with self.assertRaisesRegex(ValueError,"limits changed"):
            trial.verify_config(changed)

    def test_arbitrary_execution_text_is_not_forwarded_as_static_schema_issue(self):
        class UntrustedError(ValueError):
            safe_issues = ("RAW_PRIVATE_DATA",)
        self.assertEqual(self.policy.repair_issues(UntrustedError("RAW_PRIVATE_DATA")),())
        with patch.object(self.runtime,"build",side_effect=RuntimeError("RAW_PRIVATE_DATA E:/private/path")) as builds:
            with self.assertRaises(c.ConstructionFailure):
                trial.construct(self.config)
        self.assertEqual(builds.call_count,2)
        repaired=builds.call_args_list[1].kwargs["repair"]
        self.assertEqual(repaired.issues,("RuntimeError: technical execution or construction metadata failed",))
        rendered=json.dumps([row[2] for row in self.runtime.llm.calls])
        self.assertNotIn("RAW_PRIVATE_DATA",rendered)
        receipt=c.finalized_construction_receipt(self.runtime,trial.EPISODE)
        self.assertEqual((receipt["technical_repairs"],receipt["classification"]),(1,"technical_failure"))

    def test_interpretation_only_returns_exact_incumbent_without_executable_credit(self):
        def interpretation(name,payload):
            value=contrast(payload) if name.endswith("-contrast") else selection(payload)
            if name.endswith("-contrast"):
                value["decision_contract"]["decision_scope"]="interpretation_only"
                value["decision_contract"]["action_map"][0]["expected_difference"]="interpretation_only"
            else:
                value["decision_basis"]["expected_difference"]="interpretation_only"
            return value
        self.runtime.llm.response_hook=interpretation
        with patch.object(self.runtime,"build",side_effect=AssertionError("Interpretation-only action built code")):
            result=trial.construct(self.config)
        self.assertEqual(result["selected_id"],self.root.candidate_id)
        self.assertEqual(result["artifact_status"],"interpretation_only")
        self.assertEqual(self.qualified,[self.root.candidate_id])

    def test_focused_standalone_false_preservation_stops_before_build(self):
        for role in ("contrast","selection"):
            with self.subTest(role=role):
                config={**self.config,"output_dir":str(self.folder/("not-preserved-"+role))}
                self.runtime.directory=Path(config["output_dir"])
                def not_preserved(name,payload):
                    value=contrast(payload) if name.endswith("-contrast") else selection(payload)
                    if name.endswith("-"+role):value["question_preserved"]=False
                    return value
                self.runtime.llm.response_hook=not_preserved
                with patch.object(self.runtime,"build",side_effect=AssertionError("Unpreserved focus built code")):
                    result=trial.construct(config)
                self.assertEqual(result["selected_id"],self.root.candidate_id)
                self.assertEqual(result["construction_receipt"]["disposition"],"construction_focus_not_preserved")
                self.assertEqual(result["artifact_status"],"semantic_nonrealization")

    def test_action_map_deviation_needs_an_unforeseen_limit_and_probe_must_affect_action(self):
        value=contrast(self.payload());choice=selection(self.payload())
        choice.update(action="retain",selected_ids=[],realization_request="")
        choice["decision_basis"].update(expected_difference="unchanged",retention_basis="cost")
        with self.assertRaisesRegex(DecisionPolicyError,"departed from its action map"):
            self.policy.validate_selection(choice,value,())
        choice["decision_basis"]["unforeseen_limitation"]="A newly discovered implementation cost exceeds the declared budget."
        self.policy.validate_selection(choice,value,())
        value["probes"]=[{"prospective":"bounded validation is composed by the service"}]
        value["existing_evidence_sufficient"]=False;value["decision_contract"]["sufficient_to_act"]=False
        value["decision_contract"]["action_map"]=value["decision_contract"]["action_map"][:1]
        value["decision_contract"]["fallback_entry"]="test"
        with self.assertRaisesRegex(DecisionPolicyError,"capable of changing"):
            self.validate_contrast(value)

    def test_legacy_default_request_bytes_and_completed_replay_match_archived_v2_source(self):
        path=ROOT/"temp_content/milestones/semantic_modules_20261203/urban/source_archive_v2/tests/auto_prompting/aprompt/semantic_construction.py"
        name="tests.auto_prompting.aprompt._r5_legacy_fixture"
        spec=importlib.util.spec_from_file_location(name,path)
        archived=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{name:archived}):spec.loader.exec_module(archived)
        runs=[]
        for index,module in enumerate((archived,c)):
            llm=Roles(self.folder/("legacy-api"+str(index)),policy=False)
            def retain(name,payload):
                value=contrast(payload,policy=False) if name.endswith("-contrast") else selection(payload,policy=False)
                if name.endswith("-selection"):value.update(action="retain",selected_ids=[],realization_request="")
                return value
            llm.response_hook=retain
            runtime=SimpleNamespace(directory=self.folder/("legacy-run"+str(index)),config=self.config,llm=llm,
                construction_adapter=trial.UrbanConstructionAdapter(),build=lambda *a,**k:(_ for _ in ()).throw(AssertionError("Retain built")))
            selected=module.construct_candidate(runtime,self.root,self.evidence,name="legacy")
            self.assertEqual(selected.candidate_id,self.root.candidate_id)
            calls=deepcopy(llm.calls)
            before={p:p.read_bytes() for p in Path(runtime.directory).rglob("*.json")}
            with patch.object(llm,"ask",side_effect=AssertionError("Completed replay asked")):
                self.assertEqual(module.construct_candidate(runtime,self.root,self.evidence,name="legacy"),selected)
            self.assertTrue(all(p.read_bytes()==value for p,value in before.items()))
            manifest=trial.load(Path(runtime.directory)/"construction/legacy/manifest.json")
            self.assertNotIn("decision_policy",manifest)
            runs.append(calls)
        self.assertEqual(runs[0],runs[1])

    def test_plan_and_construct_never_auto_evaluate_release_requires_completed_changed_artifact(self):
        path=self.folder/"config.json";urban.save_exact(path,self.config)
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(trial.main(["--config",str(path)]),0)
        self.assertEqual(json.loads(stream.getvalue())["planned_learner_fits"],0)
        self.assertFalse((Path(self.config["output_dir"])/"construction_result.json").exists())
        trial.construct(self.config)
        release=self.folder/"release.json";urban.save_exact(release,{"approved":False})
        with self.assertRaisesRegex(ValueError,"artifact-bound release"):
            trial.evaluate(self.config,release)

    def test_allowlist_projection_drops_old_selector_outcomes_hints_and_preserves_operative_choice(self):
        raw=contrast(self.payload());raw.update(old_selection={"action":"retain"},pooled_miou=.99,private_diagnostic="Never forward")
        for row in raw["alternatives"]:row["support_warrants"]="OLD numerical/prior reasoning excluded"
        public=trial.project_fork(raw,focus()["controls"])
        self.assertEqual(public,focus())
        self.assertEqual(set(public),{"question","alternatives","controls"})


if __name__ == "__main__":
    unittest.main()
