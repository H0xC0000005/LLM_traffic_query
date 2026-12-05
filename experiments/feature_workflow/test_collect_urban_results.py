"""Read-only metadata fixtures for the Urban collector; no data or learner work."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.feature_workflow import collect_urban_results as c
from tests.auto_prompting.aprompt.candidate_realization import materialize_candidate
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, StageStore


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class UrbanCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="urban-collect-", dir=c.ROOT / "temp_content")
        self.addCleanup(self.temp.cleanup)
        self.study = Path(self.temp.name) / "s"
        self.evidence = Path(self.temp.name) / "e/urban"
        self.stub = Path(self.temp.name) / "pin.txt"
        self.stub.write_text("metadata only; never execute or deserialize", encoding="utf-8")
        self.candidate = self.make_candidate(self.study / "root", None, ["one", "two"])
        self.root_job, self.root_outcome, self.root_path = self.make_job(self.candidate, 0, 0.2)
        self.child = self.make_candidate(self.study / "cand", self.candidate.candidate_id, ["one", "two", "three"])
        self.child_job, self.child_outcome, self.child_path = self.make_job(self.child, 1, 0.25)
        for name, flags in c.RECIPES.items():
            candidate = self.candidate if name == "control" else self.child
            outcome = self.root_outcome if name == "control" else self.child_outcome
            folder = self.study / name
            candidate.save(folder / "selected_candidate.json")
            save(folder / "result.json", dict(selected_id=candidate.candidate_id, outcome=outcome))
            save(self.evidence / (name + "_config.json"), dict(construction=flags[0], development_revision=flags[1],
                output_dir=str(folder), shared_dir=str(self.study / "shared"), root_candidate=str(self.study / "root/candidate.json")))
        save(self.evidence / "SOURCE_FREEZE_v1.json", dict(recorded_utc="2026-12-03T10:00:00+00:00",
             pre_urban_completed_api_requests=40, pre_urban_accounted_usd=14.010015, files=[]))
        save(self.evidence.parent / "api_budget.json", dict(requests=[
            dict(status="completed", response_id="energy-response", accounted_usd=14.010015, reserved_utc="2026-12-03T09:00:00+00:00"),
            dict(status="completed", response_id="urban-response", accounted_usd=0.25, reserved_utc="2026-12-03T11:00:00+00:00"),
            dict(status="reserved", accounted_usd=10.0, reserved_utc="2026-12-03T12:00:00+00:00"),
            dict(status="failed_charge_uncertain_full_reservation_retained", accounted_usd=9.0, reserved_utc="2026-12-03T12:10:00+00:00")]))
        save(self.study / "revision/api/role/transport/00001_response.json", dict(response_id="urban-response", text="PRIVATE NEVER EXPORT"))
        save(self.study / "combined/api/role/transport/00001_response.json", dict(response_id="urban-response"))
        save(self.study / "revision/api/unfinished/request.json", dict(messages="PRIVATE NEVER EXPORT"))

    def make_candidate(self, folder, parent, names):
        candidate = CandidateArtifact(task_id="semanticurban_point_classification", profile_id="profile",
            parent_id=parent, topics=("fixture",), plans={}, code={"assembled_feature_function.py":
            "raise AssertionError('Collector must never execute this feature source')\n"},
            feature_mapping={"blocks":[dict(expert_id="fixture", feature_names=names,
                feature_indices=dict(start=0,end=len(names)))]}, runtime_bindings={}, provenance=dict(artifact_dir=str(folder)))
        materialize_candidate(candidate)
        candidate.save(self.study / "shared/candidates" / (candidate.candidate_id + ".json"))
        return candidate

    def make_job(self, candidate, fits, value, *, complete=True):
        output = self.study / "shared/eval" / candidate.candidate_id[:16] / "result"
        source = Path(candidate.provenance["artifact_dir"])
        pin = c.bridge.pin(self.stub)
        job = dict(schema=c.bridge.SCHEMA, candidate_id=candidate.candidate_id,
            extractor=c.bridge.pin(source / "assembled_feature_function.py"), mapping=c.bridge.pin(source / "feature_mapping.json"),
            dependencies=[], reference_plan=pin, reference_plan_id="reference", dataset_root="PRIVATE SCENE PATH",
            reference_results="PRIVATE SCENE PATH", output_dir=str(output), interpreter=pin, adapter=pin,
            versions=dict(python="fixture"), runtime_sources=[], learner_params=dict(n_estimators=32,random_state=155,n_jobs=1,max_features="sqrt"),
            n_fit=420000,n_dev=247827,split="official-development",arm="base_plus_generated",query_chunk=4096,
            export_feature_statistics=True,parent_job=None,parent_feature_manifest=None)
        protocol = {key:job[key] for key in ("reference_plan","reference_plan_id","versions","learner_params","n_fit","n_dev","split","arm","query_chunk")}
        job["protocol_id"] = c.bridge.digest(protocol)
        job["evaluation_id"] = c.bridge.digest(job)
        path = output.parent.with_suffix(".job.json")
        save(path, job)
        outcome = {**{key:job[key] for key in ("candidate_id","evaluation_id","protocol_id","split","arm","n_fit","n_dev")},
                   **c.OBJECTIVE, "value":value, "status":"complete", "costs":dict(physical_new_learner_fits=fits,
                    reference_outcome_reused=int(fits==0),elapsed_seconds=4.0,fit_seconds=float(fits),preparation_seconds=2.0)}
        if complete:
            save(output / "learner_result.json", dict(private="never read in test adapter"))
            save(output.parent / "progress.json", dict(status="completed", returncode=0, guard=None, worker_pid=1, elapsed_seconds=5.0))
        return job, outcome, path

    def ingest(self, job, path):
        return deepcopy(self.root_outcome if job["candidate_id"] == self.candidate.candidate_id else self.child_outcome)

    def test_completed_dedup_width_named_metric_gain_and_costs(self):
        save(self.child_path.with_name("duplicate.job.json"), self.child_job)
        calls = []
        with patch.object(c, "subprocess") as no_process:
            report = c.collect(self.study, self.evidence, ingest=lambda job,path:
                               (calls.append(job["evaluation_id"]) or self.ingest(job,path)))
        no_process.run.assert_not_called()
        self.assertEqual(len(calls), 2)
        self.assertEqual(report["comparison_status"], "complete")
        self.assertEqual(report["accounting_status"], "pending")
        self.assertEqual(report["physical_accounting"]["unique_jobs"], 2)
        self.assertEqual(report["physical_accounting"]["completed_new_fits"], 1)
        self.assertEqual([r["attributed_new_fits"] for r in report["recipes"]], [0,1,1,1])
        row = report["recipes"][1]
        self.assertEqual((row["supplemental_width"],row["total_width"]), (3,14))
        self.assertAlmostEqual(row["relative_gain"], 0.25)
        self.assertEqual(row["outcome"]["metric_name"], "pooled_miou")
        public = json.dumps(report)
        self.assertNotIn("PRIVATE", public)
        self.assertNotIn("confusion_matrix", public)
        self.assertNotIn("rmsle", public)

    def test_api_exact_response_attribution_does_not_charge_energy_or_pending(self):
        api = c.api_accounting(self.study, self.evidence)
        self.assertEqual(api["urban_exact"]["completed_requests"], 1)
        self.assertEqual(api["urban_exact"]["completed_accounted_usd"], 0.25)
        self.assertEqual(api["urban_exact"]["pending_requests"], 0)
        self.assertEqual(api["recipes"]["revision"]["unfinished_transports"], 1)
        self.assertEqual(api["post_freeze_shared_unattributed"]["pending_accounted_usd"], 10)
        self.assertEqual(api["post_freeze_shared_unattributed"]["uncertain_accounted_usd"], 9)
        self.assertEqual(api["shared_pre_urban_accounted_usd"], 14.010015)

    def test_partial_unknown_fit_ceiling_and_no_ingest_for_unfinished(self):
        (Path(self.child_job["output_dir"]) / "learner_result.json").unlink()
        save(Path(self.child_job["output_dir"]).parent / "progress.json", dict(status="running", worker_pid=2))
        calls=[]
        report=c.collect(self.study,self.evidence,ingest=lambda job,path:(calls.append(job["candidate_id"]) or self.ingest(job,path)))
        self.assertEqual(calls,[self.candidate.candidate_id])
        p=report["physical_accounting"]
        self.assertEqual(p["completed_new_fits"],0)
        self.assertEqual((p["unknown_fit_attempts"],p["unknown_fit_attempt_ceiling"]),(1,1))
        self.assertIsNone(next(job for job in report["physical_jobs"] if job["candidate_id"]==self.child.candidate_id)["physical_completed_fits"])

    def test_failed_pin_verification_keeps_unknown_attempt_and_rejects_recipe(self):
        save(self.child_path.with_name("duplicate.job.json"), self.child_job)
        self.stub.write_text("changed pin",encoding="utf-8")
        report=c.collect(self.study,self.evidence,ingest=self.ingest)
        self.assertEqual(report["status"],"partial")
        self.assertEqual(report["physical_accounting"]["completed_new_fits"],0)
        self.assertEqual(report["physical_accounting"]["unknown_fit_attempt_ceiling"],2)
        self.assertEqual(report["physical_accounting"]["unique_jobs"],2)
        self.assertTrue(all(row["status"]=="verification_failed" for row in report["recipes"]))

    def test_c_technical_failed_state_surfaces_even_when_controller_says_reuse(self):
        folder=self.study/"combined"
        manifest=dict(incoming_proposal_id="proposal",implementation_sha256="frozen")
        store=StageStore(folder/"construction/episode",manifest)
        store.checkpoint(dict(complete=True,disposition="realization_failed",selected_id=self.candidate.candidate_id,
            candidate_id=None,repairs=1,probes=[],qualification=None,attempts=[dict(stage="realization_failed",error_type="ValueError",error="PRIVATE")]),"finished")
        revision=StageStore(folder/"revision",{})
        revision.checkpoint(dict(opportunities=[dict(opportunity=1,phase="done",qualification=dict(valid=False,technical_failure=True),
            attempts=[dict(stage="qualification",error_type="ValueError",error="PRIVATE")])],
            decisions=[dict(opportunity=1,disposition="reuse",proposal_id="proposal",paired_gain=0)]),"done")
        records=c.episode_records(folder)
        self.assertEqual(records["construction"][0]["classification"],"technical_failure")
        self.assertTrue(records["construction"][0]["misleading_reuse"])
        self.assertFalse(records["opportunities"][0]["qualification_valid"])
        self.assertNotIn("PRIVATE",json.dumps(records))
        path=folder/"construction/episode/checkpoints/000001.json"
        changed=c.load(path);changed["state"]["disposition"]="constructed";save(path,changed)
        with self.assertRaisesRegex(ValueError,"Checkpoint"):
            c.episode_records(folder)

    def test_ingest_command_is_saved_only_and_validates_metric_direction(self):
        process=subprocess.CompletedProcess([],0,json.dumps(self.root_outcome),"")
        with patch.object(c.subprocess,"run",return_value=process) as run:
            parsed=c.ingest_completed(self.root_job,self.root_path)
        self.assertEqual(run.call_args.args[0][-1],"--ingest")
        self.assertNotIn("--run",run.call_args.args[0])
        c.verified_metric(parsed,self.root_job)
        parsed["direction"]="minimize"
        with self.assertRaisesRegex(ValueError,"objective"):
            c.verified_metric(parsed,self.root_job)
        (Path(self.root_job["output_dir"])/"learner_result.json").unlink()
        with patch.object(c.subprocess,"run",side_effect=AssertionError("must not start")):
            with self.assertRaisesRegex(ValueError,"No completed"):
                c.ingest_completed(self.root_job,self.root_path)

    def test_fresh_publication_refuses_overwrite_and_import_is_stdlib_only(self):
        report=c.collect(self.study,self.evidence,ingest=self.ingest)
        target=Path(self.temp.name)/"snapshot"
        c.write_collection(report,target)
        self.assertTrue((target/"comparison.md").is_file())
        with self.assertRaises(FileExistsError):c.write_collection(report,target)
        code="""import builtins
old=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in {'numpy','scipy','sklearn','yaml','openai','pandas'}: raise AssertionError(name)
    return old(name,*args,**kwargs)
builtins.__import__=guarded
import experiments.feature_workflow.collect_urban_results
"""
        process=subprocess.run([sys.executable,"-c",code],cwd=c.ROOT,capture_output=True,text=True)
        self.assertEqual(process.returncode,0,process.stderr)

    def test_explicit_version_override_preserves_old_transports_and_guards_paths(self):
        original = {path: path.read_bytes() for path in (self.study / "revision").rglob("*") if path.is_file()}
        replacement = self.study / "revision_v2"
        self.candidate.save(replacement / "selected_candidate.json")
        save(replacement / "result.json", dict(selected_id=self.candidate.candidate_id, outcome=self.root_outcome))
        save(replacement / "api/replay/transport/00001_response.json", dict(response_id="urban-response"))
        save(replacement / "api/cached/request.json", dict(sha256="exact-original-request"))
        save(replacement / "api/cached/parsed_response.json", dict(cached=True))
        save(replacement / "api/new/transport/00001_response.json", dict(response_id="urban-v2-response"))
        ledger_path = self.evidence.parent / "api_budget.json"
        ledger = c.load(ledger_path)
        ledger["requests"].append(dict(status="completed", response_id="urban-v2-response", accounted_usd=0.5,
                                       reserved_utc="2026-12-03T13:00:00+00:00"))
        save(ledger_path, ledger)
        with patch.object(c, "subprocess") as no_process:
            default = c.collect(self.study, self.evidence, ingest=self.ingest)
            override = c.collect(self.study, self.evidence, ingest=self.ingest, recipe_overrides={"revision":"revision_v2"})
            absolute = c.collect(self.study, self.evidence, ingest=self.ingest, recipe_overrides={"revision":str(replacement)})
        no_process.run.assert_not_called()
        self.assertEqual(default["recipes"][1]["candidate_id"], self.child.candidate_id)
        self.assertEqual(override["recipes"][1]["candidate_id"], self.candidate.candidate_id)
        self.assertEqual(override["resolved_active_versions"]["revision"], "revision_v2")
        self.assertEqual(absolute["resolved_active_versions"], override["resolved_active_versions"])
        self.assertIn("revision", [row["directory"] for row in override["preserved_attempts"]])
        self.assertIn("revision_v2", c.markdown(override))
        self.assertEqual(override["physical_accounting"]["completed_new_fits"], 1)
        self.assertEqual(override["api_accounting"]["urban_exact"]["completed_requests"], 2)
        self.assertEqual(override["api_accounting"]["urban_exact"]["completed_accounted_usd"], 0.75)
        self.assertEqual(override["api_accounting"]["recipes"]["revision"]["unfinished_transports"], 1)
        self.assertEqual(override["api_accounting"]["recipes"]["revision"]["cached_completed_roles_without_transport"], 1)
        self.assertEqual(override["api_accounting"]["post_freeze_shared_unattributed"]["pending_accounted_usd"], 10)
        self.assertTrue(all(path.read_bytes() == data for path, data in original.items()))
        for mapping in ({"revision":"../outside"}, {"revision":str(self.study.parent)},
                        {"unknown":"revision_v2"}, {"revision":"."}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                c.resolve_recipe_directories(self.study, self.evidence, mapping)
        overrides_path = Path(self.temp.name) / "overrides.json"
        save(overrides_path, {"revision":"revision_v2"})
        with patch.object(c, "collect", return_value=override) as collect, patch.object(c, "write_collection", return_value=Path("fresh")):
            c.main(["--study-root",str(self.study),"--evidence-root",str(self.evidence),"--recipe-overrides",str(overrides_path),
                    "--output-dir",str(Path(self.temp.name)/"fresh")])
        self.assertEqual(collect.call_args.kwargs["recipe_overrides"], {"revision":"revision_v2"})


if __name__=="__main__":unittest.main()
