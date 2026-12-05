"""Bounded input-only pilot fixtures; no provider, RF or production arrays."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.semanticurban import input_coverage as pilot
from tests import test_construction_decision_ready as support
from tests.auto_prompting.aprompt import semantic_study_state as state
ACTUAL_ROLES=pilot.CoverageLLM


def response(payload,action="propose"):
    names=payload["recipient_output_names"]
    return dict(action=action,information_roles=[dict(features=names,distinguishes="The supplied measured quantities",reference="Their declared references",
        support="The admitted observed scene and finite synthetic fixture",limits="This inventory supplies no utility proof")],
        counterexample=dict(condition_a="A permissible configuration with a different admitted return-strength pattern",
            condition_b="The same spatial measurements with another return-strength pattern",held_fixed=["All existing query coordinates and fitted state"],
            collection_check=[dict(features=names,sensitivity="may_respond",reason="Some raw inputs may respond; the current synthetic supplementary output exposes only x")],
            limits="Hypothetical only; it does not establish occurrence or usefulness") if action=="propose" else None,
        relation=dict(name="Synthetic intensity relation",meaning="Recorded intensity at the query",surplus_role="A distinct admitted measurement under the synthetic recipient",
            requirements=[dict(source_fields=["intensity"],availability="provided_scene",support="Aligned observed strength",fallback="Finite admitted fixture required")],
            realization_request="Add the synthetic recorded intensity output and preserve existing x.",controls=["Preserve every parent output and algorithm"],
            computation_cost="Bounded aligned lookup, no external state",remaining_uncertainty=["Utility remains unknown"]) if action=="propose" else None,
        reason="One provisional test of an available relation, without any learner result")


class Roles(support.Roles):
    def ask(self,name,instruction,payload):
        self.calls.append((name,instruction,deepcopy(payload)))
        if self.response_hook:return self.response_hook(name,payload)
        return response(payload)


class InputCoverageTests(unittest.TestCase):
    def setUp(self):
        fixture=support.DecisionReadyTests(methodName="runTest");fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.fixture=fixture;self.folder=fixture.folder;self.root=fixture.root;self.runtime=fixture.runtime
        self.config={**fixture.config,"schema":pilot.SCHEMA,"construction":False,"development_revision":False,
            "maximum_reviews":1,"maximum_ordinary_technical_repairs":1,"output_dir":str(self.folder/"coverage")}
        freeze=self.folder/"coverage-sources.json"
        pilot.urban.save_exact(freeze,dict(schema=pilot.SCHEMA+".sources",files=[pilot.bridge.pin(support.ROOT/p) for p in pilot.REQUIRED_SOURCES]))
        self.config["source_freeze"]=str(freeze)
        self.runtime.directory=Path(self.config["output_dir"])
        self.roles=Roles(self.folder/"coverage-api")
        self.addCleanup(patch.stopall)
        patch.object(pilot,"ROOT_ID",self.root.candidate_id).start()
        patch.object(pilot,"CoverageLLM",return_value=self.roles).start()
        patch.object(state.EvaluationEvidence,"__init__",side_effect=AssertionError("No dummy outcome evidence")).start()
        patch.object(state.MetricEvidence,"__init__",side_effect=AssertionError("No dummy metric evidence")).start()

    def test_changed_ordinary_builder_and_common_qualification_have_no_outcomes_or_c_d(self):
        with patch.dict("sys.modules",{"tests.auto_prompting.aprompt.semantic_construction":None,
                                       "tests.auto_prompting.aprompt.development_revision":None}):
            result=pilot.construct(self.config)
        self.assertEqual(result["status"],"qualified");self.assertNotEqual(result["selected_id"],self.root.candidate_id)
        candidate=state.CandidateArtifact.load(result["selected_candidate"]["path"])
        self.assertEqual(candidate.parent_id,self.root.candidate_id)
        self.assertNotIn("construction",candidate.provenance)
        self.assertEqual(pilot.mapping_columns(candidate.feature_mapping)[:1],("fixture_x",))
        review_call=self.roles.calls[0]
        self.assertEqual(review_call[0],"coverage-review")
        self.assertEqual(set(review_call[2]),{"incumbent","recipient_output_names","feature_evidence","observation_contract"})
        rendered=json.dumps([row[2] for row in self.roles.calls])
        for excluded in ("development_feedback","outcome_history","old_selection","PRIVATE_DIAGNOSTIC","pooled_miou","scene_id"):
            self.assertNotIn(excluded,rendered)
        self.assertIn("input_only_request",self.roles.last_request.to_dict())
        before={p:p.read_bytes() for p in Path(self.config["output_dir"]).rglob("*.json")}
        with patch.object(pilot.urban,"UrbanModuleRuntime",side_effect=AssertionError("Completed replay initialized runtime")):
            self.assertEqual(pilot.construct(self.config),result)
        self.assertTrue(all(p.read_bytes()==value for p,value in before.items()))

    def test_retain_and_unresolved_make_no_build_or_redraw(self):
        for action in ("retain","unresolved"):
            with self.subTest(action=action):
                config={**self.config,"output_dir":str(self.folder/action)};self.runtime.directory=Path(config["output_dir"])
                self.roles.response_hook=lambda name,payload:response(payload,action)
                with patch.object(self.runtime,"build",side_effect=AssertionError("No-change review built")):
                    result=pilot.construct(config)
                self.assertEqual(result["status"],action);self.assertEqual(result["selected_id"],self.root.candidate_id)
                self.assertEqual([row[0] for row in self.roles.calls].count("coverage-review"),1 if action=="retain" else 2)

    def test_unavailable_or_target_inputs_and_multiple_requests_are_refused_without_generation(self):
        def unavailable(name,payload):
            value=response(payload);value["relation"]["requirements"][0]["availability"]="unavailable";return value
        self.roles.response_hook=unavailable
        with patch.object(self.runtime,"build",side_effect=AssertionError("Unavailable proposal built")):
            result=pilot.construct(self.config)
        self.assertEqual(result["status"],"invalid_review");self.assertEqual(len(self.roles.calls),1)
        root,evidence=pilot.verify_config(self.config);payload=pilot.review_payload(self.config,root,evidence)
        value=response(payload);value["relation"]["requirements"][0]["source_fields"]=["labels"]
        with self.assertRaisesRegex(pilot.CoverageError,"inadmitted input"):pilot.validate_review(value,payload["recipient_output_names"])
        value=response(payload);value["relation"]=[value["relation"],value["relation"]]
        with self.assertRaisesRegex(pilot.CoverageError,"one relation"):pilot.validate_review(value,payload["recipient_output_names"])
        value=response(payload);value["scores"]=[1.0]
        with self.assertRaises(ValueError):pilot.validate_review(value,payload["recipient_output_names"])

    def test_whole_recipient_inventory_and_counterexample_check_required(self):
        root,evidence=pilot.verify_config(self.config);payload=pilot.review_payload(self.config,root,evidence)
        value=response(payload);value["counterexample"]["collection_check"][0]["features"]=value["counterexample"]["collection_check"][0]["features"][:-1]
        with self.assertRaisesRegex(pilot.CoverageError,"Every actual"):pilot.validate_review(value,payload["recipient_output_names"])
        value=response(payload);value["information_roles"][0]["features"]=["imagined_topic"]
        with self.assertRaisesRegex(pilot.CoverageError,"unknown"):pilot.validate_review(value,payload["recipient_output_names"])

    def test_one_ordinary_repair_preserves_qualified_plan_and_review(self):
        original=self.runtime.qualify;failed=False
        def once(candidate,proposal=None):
            nonlocal failed
            if candidate.candidate_id!=self.root.candidate_id and not failed:
                failed=True;return state.QualificationEvidence(candidate.candidate_id,False,False,technical_failure=True,issues=("Synthetic technical defect",))
            return original(candidate,proposal)
        self.runtime.qualify=once
        result=pilot.construct(self.config)
        self.assertEqual(result["status"],"qualified")
        audit=pilot.load(result["audit"]["path"]);self.assertEqual(audit["ordinary_technical_repairs"],1)
        self.assertEqual(len([row for row in self.roles.calls if row[1]=="plan"]),1)
        self.assertEqual(len([row for row in self.roles.calls if row[1]=="code"]),2)
        self.assertEqual(len([row for row in self.roles.calls if row[0]=="coverage-review"]),1)

    def test_plan_only_source_identity_and_explicit_evaluation_gate(self):
        path=self.folder/"coverage-config.json";pilot.urban.save_exact(path,self.config)
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(pilot.main(["--config",str(path)]),0)
        self.assertEqual(json.loads(stream.getvalue())["planned_learner_fits"],0)
        self.assertFalse((Path(self.config["output_dir"])/"formation_result.json").exists())
        result=pilot.construct(self.config)
        bad={**self.config,"maximum_reviews":2}
        with self.assertRaisesRegex(pilot.CoverageError,"allowance changed"):pilot.verify_config(bad)
        release=self.folder/"release.json";pilot.urban.save_exact(release,{"approved":False})
        with self.assertRaisesRegex(pilot.CoverageError,"exact formation artifact"):pilot.evaluate(self.config,release)
        # Completed result must not silently change even when the source freeze is still valid.
        changed={**self.config,"api_cutoff_utc":"2026-12-03T20:29:00Z"}
        with self.assertRaisesRegex(pilot.CoverageError,"identity differs"):pilot.construct(changed)

    def test_real_role_adapter_refuses_parent_replacement_before_code(self):
        request=pilot.CoverageRequest(self.root,pilot.CoverageNomination({"intervention":"Add one fixture relation"},"a"*64),self.fixture.evidence)
        plan=self.roles.realization_plan("fixture",request)
        roles=ACTUAL_ROLES.__new__(ACTUAL_ROLES)
        roles.directory=self.folder/"real-role-api"
        roles.ask=lambda *a,**k:deepcopy(plan)
        self.assertEqual(roles.realization_plan("fixture",request)["operation"],"add")
        for edit in (dict(operation="replace"),dict(drop_features=["fixture_x"]),dict(declared_changed_features=["fixture_x","fixture_intensity"])):
            # Each invalid first-plan response has its own clean cache namespace.
            roles.directory=self.folder/("invalid-"+str(len(edit))+"-"+str(len(plan["declared_changed_features"]))+"-"+str(len(plan["drop_features"]))+"-"+plan["operation"])
            plan.update(edit)
            with self.assertRaises(pilot.ContractValidationError) as caught:roles.realization_plan("fixture",request)
            self.assertEqual(caught.exception.stage,"feature_plan")
            self.assertTrue(caught.exception.safe_issues)
            plan=self.roles.realization_plan("fixture",request)

    def test_pre_candidate_code_failure_reuses_valid_plan_without_repair_plan_draw(self):
        request=pilot.CoverageRequest(self.root,pilot.CoverageNomination({"intervention":"Fixture"},"a"*64),self.fixture.evidence)
        plan=self.roles.realization_plan("fixture",request)
        actual=ACTUAL_ROLES(Path(self.config["output_dir"])/"api",self.config["profile"],self.config)
        calls=[];codes=0
        def ask(name,instruction,payload,**kwargs):
            nonlocal codes
            calls.append(name)
            if name=="coverage-review":return response(payload)
            if name.endswith("-repair-plan"):raise AssertionError("A valid initial plan was redrawn")
            if name.endswith("-plan"):return deepcopy(plan)
            if name.endswith("-code"):
                codes+=1
                return dict(change_code=("import os\n" if codes==1 else "")+support.DELTA,
                    required_inputs=payload["selected_plan"]["feature_plan"]["required_observables"],implementation_notes="Synthetic code-guard repair")
            raise AssertionError("Unexpected role")
        actual.ask=ask
        with patch.object(pilot,"CoverageLLM",return_value=actual):result=pilot.construct(self.config)
        self.assertEqual(result["status"],"qualified")
        self.assertEqual(len([name for name in calls if name.endswith("-plan")]),1)
        self.assertEqual(len([name for name in calls if name.endswith("-code")]),2)
        self.assertEqual(pilot.load(result["audit"]["path"])["ordinary_technical_repairs"],1)

    def test_interrupted_review_is_preserved_without_a_second_request(self):
        def interrupted(*args):raise TimeoutError("Synthetic interrupted provider")
        self.roles.response_hook=interrupted
        with self.assertRaises(TimeoutError):pilot.construct(self.config)
        calls=len(self.roles.calls)
        with self.assertRaisesRegex(pilot.CoverageError,"no resubmission"):pilot.construct(self.config)
        self.assertEqual(len(self.roles.calls),calls)
        self.assertFalse((Path(self.config["output_dir"])/"formation_result.json").exists())

    def test_payload_or_source_drift_refuses_before_any_role(self):
        packet=Path(self.config["initial_evidence_packet"]["path"])
        packet.write_text(packet.read_text()+" ",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"Pinned file changed"):pilot.construct(self.config)
        self.assertEqual(self.roles.calls,[])


if __name__=="__main__":unittest.main()
