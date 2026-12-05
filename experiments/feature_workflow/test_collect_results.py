"""Saved-file collector tests: fake metadata only, no API/model/row execution."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.feature_workflow import collect_results as c
from tests.auto_prompting.aprompt.candidate_realization import materialize_candidate
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.study, self.evidence = self.root / "study", self.root / "evidence"
        mapping = [{"expert_id":"fixture", "feature_indices":{"start":0,"end":2}, "feature_names":["one","two"]}]
        self.candidate = CandidateArtifact(task_id="fixture", profile_id="fixture",
            topics=("fixture",), plans={"fixture":True},
            code={"assembled_feature_function.py":"def extract_expert_features(*a, **k):\n    raise RuntimeError('Never execute collector fixture')\n"},
            feature_mapping={"blocks":mapping}, runtime_bindings={"bindings":[]},
            provenance={"artifact_dir":str(self.study / "root")})
        self.snapshot = materialize_candidate(self.candidate)
        self.data = self.root / "metadata_only.parquet"
        self.data.write_bytes(b"not observations; metadata inventory only")
        self.context = self.root / "context.json"
        save(self.context, {"schema_version":"ashrae.supplied_context.v1","target_values_consumed":False})
        self.output = self.study / "shared/eval" / self.candidate.candidate_id[:16] / "result"
        env = {"python":"fixture", "packages":{}, "columns":{"base":list(c.BASE_COLUMNS)},
               "interpreter":{"path":"fixture"}}
        source, mapping_path, bindings = self.snapshot.extractor, self.snapshot.mapping, self.snapshot.context_bindings
        variant = {"components":[c.bridge._file(source)], "source_mappings":[c.bridge._file(mapping_path)]}
        supplied = {"bindings":c.bridge._file(bindings), "artifact":c.bridge._file(self.context), "entries":[], "policy":"fixture"}
        plan = dict(data_parquet=str(self.data), evaluation="development", stage="fit", arms=["base_plus"],
                    variant=variant, evaluator_fit_target="log1p", expected_addition_features=2,
                    expected_learner_widths={"base_plus":30}, windows=c.WINDOWS, learner=c.LEARNER,
                    provenance={}, supplied_context=supplied, export_correction_stats=True, expected_model_fits=2)
        transform = dict(extractor_sha256=c.bridge._file(source)["sha256"], mapping_sha256=c.bridge._file(mapping_path)["sha256"])
        evaluation_id = c.bridge._digest(dict(protocol_id="fixture-protocol", transform=transform, stage="fit"))
        self.job = dict(schema_version="ashrae.development_job.v1", candidate_id=self.candidate.candidate_id,
            evaluation_id=evaluation_id, protocol_id="fixture-protocol", split="development", arm="base_plus", stage="fit",
            output_dir=str(self.output), plan=plan, transform=transform, environment=env, expected_rows=c.ROWS,
            cohort=c.bridge._cohort_identity(self.data), pins=[c.bridge._file(p) for p in (source,mapping_path,bindings,self.context)])
        self.job_path = self.output.parent.with_suffix(".job.json")
        self.write_job()
        self.environment_patch = patch.object(c.bridge, "_target_environment", return_value=env)
        self.environment_patch.start()
        self.addCleanup(self.environment_patch.stop)
        self.output.mkdir(parents=True)
        settings = deepcopy(plan)
        settings.update(status="complete", elapsed_seconds=1.0, rows=c.ROWS, interpreter="fixture",
                        python=env["python"], packages=env["packages"], columns=env["columns"])
        save(self.output / "evaluation_settings.json", settings)
        metric = dict(rmsle=0.9, n_fit=c.ROWS["fit"], n_score=c.ROWS["score"], columns=[*c.BASE_COLUMNS,"one","two"])
        save(self.output / "metrics.json", {"metrics":{"base_plus":metric},"new_model_fits":2})
        (self.output / "feature_mapping.json").write_bytes(mapping_path.read_bytes())
        groups = {"baseline_features":[dict(idx=i,feature=name,dtype="float64") for i,name in enumerate(c.BASE_COLUMNS)],
                  "expert_features":[dict(idx=i,feature=name,dtype="float64") for i,name in enumerate(("one","two"))]}
        save(self.output / "feature_stats_manifest.json", dict(n_samples=c.ROWS["score"], extractor=c.bridge._file(source),
            mapping=c.bridge._file(self.output / "feature_mapping.json"), **groups))
        for name, count in (("baseline",28),("expert",2)):
            (self.output / (name+"_stats.csv")).write_text("idx,n_samples,mean\n" +
                "".join(f"{i},{c.ROWS['score']},0\n" for i in range(count)), encoding="utf-8")
        save(self.output.parent / "progress.json", dict(status="completed", returncode=0, guard=None,
                                                       elapsed_seconds=1.0, supervisor_pid=1, worker_pid=2))
        outcome = dict(candidate_id=self.candidate.candidate_id, evaluation_id=evaluation_id,
            protocol_id="fixture-protocol", split="development", arm="base_plus", status="complete",
            rmsle=0.9, n_fit=c.ROWS["fit"], n_dev=c.ROWS["score"], costs={"learner_fits":2})
        for recipe, flags in c.RECIPES.items():
            folder = self.study / recipe
            folder.mkdir()
            self.candidate.save(folder / "selected_candidate.json")
            save(folder / "result.json", {"selected_id":self.candidate.candidate_id,"outcome":outcome})
            save(self.evidence / (recipe+"_config.json"), dict(construction=flags[0], development_revision=flags[1],
                output_dir=str(folder), shared_dir=str(self.study / "shared"), root_candidate=str(self.snapshot.candidate_manifest)))
        save(self.evidence / "api_budget.json", dict(limit_usd=50, requests=[
            dict(status="completed", accounted_usd=0.42, usage={"input_tokens":100,"output_tokens":10}),
            dict(status="reserved", accounted_usd=11.0),
            dict(status="failed_charge_uncertain_full_reservation_retained", accounted_usd=12.0)]))

    def write_job(self):
        self.job["job_sha256"] = c.bridge._digest({k:v for k,v in self.job.items() if k != "job_sha256"})
        save(self.job_path, self.job)

    def test_valid_shared_result_is_counted_once_and_api_reservations_separate(self):
        result = c.collect(self.study, self.evidence)
        self.assertEqual(result["comparison_status"], "complete")
        self.assertEqual(result["status"], "partial", "Pending API accounting is not settled expenditure")
        self.assertEqual(result["physical_accounting"]["completed_learner_fits"], 2)
        self.assertEqual(result["physical_jobs"][0]["recipe_attribution_count"], 4)
        self.assertEqual([row["learner_dimensions"] for row in result["recipes"]], [30]*4)
        self.assertEqual([row["gain_vs_common_rmsle"] for row in result["recipes"]], [0.0]*4)
        self.assertEqual(result["api_accounting"]["completed_known_usage_accounted_usd"], 0.42)
        self.assertEqual(result["api_accounting"]["pending_reservations_usd"], 11)
        self.assertEqual(result["api_accounting"]["uncertain_retained_usd"], 12)
        c.write_collection(result, self.root / "collection")
        with self.assertRaises(FileExistsError):
            c.write_collection(result, self.root / "collection")

    def test_wrong_candidate_or_scored_columns_rejected(self):
        self.job["candidate_id"] = "another-candidate"
        self.write_job()
        with self.assertRaisesRegex(ValueError, "candidate identities"):
            c.collect(self.study, self.evidence)
        self.job["candidate_id"] = self.candidate.candidate_id
        self.write_job()
        metrics = c.load(self.output / "metrics.json")
        metrics["metrics"]["base_plus"]["columns"][-1] = "wrong"
        save(self.output / "metrics.json", metrics)
        with self.assertRaisesRegex(ValueError, "representation differs"):
            c.collect(self.study, self.evidence)

    def test_wrong_row_counts_and_selected_protocol_rejected(self):
        metrics = c.load(self.output / "metrics.json")
        metrics["metrics"]["base_plus"]["n_score"] -= 1
        save(self.output / "metrics.json", metrics)
        with self.assertRaisesRegex(ValueError, "counts disagree"):
            c.collect(self.study, self.evidence)
        metrics["metrics"]["base_plus"]["n_score"] += 1
        save(self.output / "metrics.json", metrics)
        result_path = self.study / "revision/result.json"
        result = c.load(result_path)
        result["outcome"]["protocol_id"] = "wrong-protocol"
        save(result_path, result)
        with self.assertRaisesRegex(ValueError, "differs from saved"):
            c.collect(self.study, self.evidence)

    def test_running_job_has_unknown_completed_fits_and_no_fake_score(self):
        for recipe in c.RECIPES:
            (self.study / recipe / "result.json").unlink()
            (self.study / recipe / "selected_candidate.json").unlink()
        settings = c.load(self.output / "evaluation_settings.json")
        settings["status"] = "running"
        save(self.output / "evaluation_settings.json", settings)
        save(self.output.parent / "progress.json", dict(kind="resources", worker_pid=2, elapsed_seconds=0.5))
        result = c.collect(self.study, self.evidence)
        self.assertIsNone(result["recipes"][0]["rmsle"])
        self.assertIsNone(result["physical_jobs"][0]["physical_completed_fits"])
        self.assertEqual(result["physical_jobs"][0]["fit_attempt_ceiling"], 2)
        self.assertEqual(result["physical_accounting"]["completed_learner_fits"], 0)

    def test_common_control_cannot_silently_select_another_candidate(self):
        save(self.study / "control/result.json", dict(selected_id="another-candidate", outcome={}))
        with self.assertRaisesRegex(ValueError, "Common control result selected"):
            c.collect(self.study, self.evidence)


if __name__ == "__main__":
    unittest.main()
