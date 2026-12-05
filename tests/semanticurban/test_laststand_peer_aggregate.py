"""Saved-result accounting tests: no API, data reads or substantial training."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.semanticurban import laststand_peer_aggregate as collection
from experiments.semanticurban import laststand_peer_endpoints as endpoints


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def fitted(root, seed, width, score, seconds, plan_id="fixture"):
    folder = root / f"seed-{seed}"
    columns = [f"f{i}" for i in range(width)]
    fit = write(folder / "fit.json", {"seed": seed, "plan_id": plan_id, "columns": columns, "fit_seconds": seconds})
    scored = write(folder / "score.json", {"seed": seed, "plan_id": plan_id, "columns": columns,
                                          "pooled": {"miou23": score}})
    return collection.pin(fit), collection.pin(scored)


def fixture(root):
    output = root / "search_01"
    common = {"dataset_root": str(root / "public-data"), "manifest": {"path": "cohort.json", "sha256": "cohort"},
              "cache_root": str(root / "cache"), "legacy_plan": None, "settings": {"n_estimators": 32},
              "arms": [{"id": "base11", "kind": "base"}], "output_root": str(root / "references")}
    common_path = write(root / "common.json", common)
    contract = write(root / "contract.json", {"released": True, "output_root": str(output),
                     "report_budgets": [1, 2, 4, 8], "max_generated_attempts": 4,
                     "search_seed": 155, "learner_seed": 155, "max_new_columns": 32,
                     "common_plan": str(common_path), "common_plan_sha256": collection.digest(common_path),
                     "infrastructure_failed_transport_attempts": 8})
    sources, selections = {}, {}
    for name, attempt, width, score in (("base", 0, 0, .2), ("a", 2, 2, .4), ("b", 4, 1, .3)):
        src = root / (name + ".py")
        src.write_text("# frozen " + name, encoding="utf-8")
        sources[name] = src
        candidate_root = (root / "references/learner/base11" if not attempt else
                          output / f"search/attempt-{attempt:04}/evaluation/common/learner/peer")
        fit, scored = fitted(candidate_root, 155, 11 + width, score, .7 if not attempt else attempt / 10)
        candidate = {"id": "peer", "kind": "peer", "source": str(src),
                     "source_sha256": collection.digest(src), "columns": [f"new{i}" for i in range(width)]}
        evaluation = {"score": score, "new_columns": width, "base_only": not attempt, "fit": fit,
                      "score_receipt": scored, "qualified_arm": candidate, "reused_fit_count": int(not attempt),
                      "underlying_fit_seconds": .7 if not attempt else None}
        selections[name] = {"score": score, "function_sha256": name,
                            "source": str(src), "source_sha256": collection.digest(src), "evaluation": evaluation}
    rows = [
        {"attempt": 1, "status": "rejected_by_native_evaluator", "best_after": selections["base"]},
        {"attempt": 2, "status": "passed", "best_after": selections["a"]},
        {"attempt": 3, "status": "passed", "duplicate_reuse": True, "best_after": selections["a"]},
        {"attempt": 4, "status": "passed", "best_after": selections["a"]},
    ]
    curves = {str(b): {"retained": rows[b-1]["best_after"]} for b in (1, 2, 4)}
    summary = {"status": "completed", "attempts_consumed": 4, "attempts": rows, "budget_curves": curves,
               "bootstrap": {"evaluation": selections["base"]["evaluation"]}, "infrastructure_events": []}
    write(output / "search/search.json", summary)
    for attempt in range(1, 5):
        provider = output / f"provider/attempt-{attempt:04}"
        write(provider / "request.json", {"payload": "fixture"})
        write(provider / "response.json", {"output": "fixture"})
        write(provider / "receipt.json", {"accounted_usd": .1, "seconds": 2})
    for attempt, runs in ((2, (1, 2)), (4, (1,))):
        for run in runs:
            write(output / f"search/attempt-{attempt:04}/evaluation/guarded-fit/execution-{run:03}/execution.json",
                  {"elapsed_seconds": float(run), "status": "passed"})
    return contract, output, common, selections, sources


class SavedPeerCollection(unittest.TestCase):
    def test_measured_startup_policy_keeps_worker_cap_and_old_default(self):
        from experiments.semanticurban.llmfe_adapter import resource_guard
        with patch("experiments.semanticurban.llmfe_adapter.psutil.virtual_memory",
                   return_value=SimpleNamespace(available=35 * 2**30)):
            default = resource_guard(28 * 2**30)
            measured = resource_guard(28 * 2**30, startup_available_bytes=32 * 2**30)
        self.assertFalse(default["can_start"])
        self.assertTrue(measured["can_start"])
        self.assertEqual(measured["worker_allowance_bytes"], default["worker_allowance_bytes"])
        self.assertEqual(default["required_memory_bytes"], 36 * 2**30)
        self.assertEqual(measured["required_memory_bytes"], 32 * 2**30)

    def test_prefix_counts_duplicates_failures_and_real_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, output, _, _, _ = fixture(Path(tmp))
            r = collection.aggregate_search(c)
            b = r["budgets"]["4"]
            self.assertEqual((b["valid_attempts"], b["valid_unique_attempts"], b["duplicate_attempts"], b["invalid_attempts"]), (3, 2, 1, 1))
            self.assertEqual(b["work"]["completed_actual_rf_fits"], 2)
            self.assertEqual(b["work"]["guard_executions_by_phase"]["fit"], 3)
            self.assertEqual(b["work"]["guard_seconds_by_phase"]["fit"], 4)
            self.assertAlmostEqual(b["work"]["api_accounted_usd"], .4)
            self.assertEqual(r["infrastructure_attempts_total"], 8)
            self.assertEqual(r["bootstrap"]["underlying_fit_seconds"], .7)
            self.assertEqual(r["budgets"]["8"]["status"], "pending")
            self.assertEqual(r["budgets"]["1"]["work"]["completed_actual_rf_fits"], 0)

    def test_selected_source_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, _, _, _, sources = fixture(Path(tmp))
            sources["a"].write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                collection.aggregate_search(c)

    def test_tool_calls_are_audited_without_assuming_unexpected_tools_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, output, _, _, _ = fixture(Path(tmp))
            first = collection.aggregate_search(c)
            self.assertEqual(first["all_saved_work"]["direct_peer_api_tool_cost_usd"], 0)
            write(output / "provider/attempt-0001/response.json", {"output": [{"type": "web_search_call"}],
                                                                  "usage": {"input_tokens": 10}})
            changed = collection.aggregate_search(c)
            self.assertEqual(changed["all_saved_work"]["api_tool_calls_by_type"]["web_search_call"], 1)
            self.assertIsNone(changed["all_saved_work"]["direct_peer_api_tool_cost_usd"])

    def test_native_reset_events_read_from_saved_states_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, output, _, _, _ = fixture(Path(tmp))
            target = output / "search/checkpoints"
            target.mkdir()
            for clock, attempts in ((100, 0), (100, 2), (20000, 3), (20000, 4)):
                payload = pickle.dumps({"database": SimpleNamespace(_last_reset_time=clock),
                                        "attempts": [None] * attempts, "next_attempt": attempts + 1})
                (target / (sha256(payload).hexdigest() + ".pkl")).write_bytes(payload)
            trace = collection.aggregate_search(c)["native_wall_reset_trace"]
            self.assertEqual(trace["checkpoints_read"], 4)
            self.assertEqual(len(trace["events"]), 1)
            self.assertEqual(trace["events"][0]["completed_attempts"], 3)

    def test_seed155_reused_and_confirmation_means_from_saved_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c, output, _, selected, sources = fixture(root)
            endpoint_root = output / "endpoints"
            target = endpoint_root / "a"
            for seed, score in ((156, .5), (157, .6), (158, .7)):
                fitted(target / "learner/peer", seed, 13, score, 1)
            plan = write(target / "plan.json", {"output_root": str(target), "plan_id": "fixture"})
            index = write(endpoint_root / "index.json", {"representations": {
                collection.digest(sources["a"]): {"plan": collection.pin(plan), "arm": "peer", "baseline": False}}})
            r = collection.aggregate_search(c, endpoint_index=index)
            confirm = r["budgets"]["4"]["confirmation"]
            self.assertTrue(confirm["complete"])
            self.assertAlmostEqual(confirm["mean_miou23"], .55)
            self.assertTrue(confirm["seeds"][0]["primary_reused"])
            self.assertEqual(r["endpoint_work"]["completed_new_rf_fits"], 3)
            self.assertFalse(r["budgets"]["1"]["confirmation"]["complete"])

    def test_endpoint_plan_deduplicates_prefix_winners_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c, output, parent, _, _ = fixture(root)
            value = collection.read(c)
            value["report_budgets"] = [1, 2, 4]
            write(c, value)
            def freeze(dataset, manifest, arms, destination, cache, **kwargs):
                self.assertEqual(kwargs["seeds"], (156, 157, 158))
                plan = {"settings": parent["settings"], "manifest": parent["manifest"],
                        "output_root": str(destination), "arms": arms}
                write(destination / "plan.json", plan)
                return plan
            with patch("experiments.semanticurban.laststand_eval.load_plan", return_value=parent), \
                    patch("experiments.semanticurban.laststand_eval.freeze_plan", side_effect=freeze) as creation, \
                    patch("experiments.semanticurban.laststand_eval.fit_arm") as fit:
                index = endpoints.freeze_endpoints(c)
            self.assertEqual(len(index["representations"]), 2)
            self.assertEqual(index["budgets"]["2"], index["budgets"]["4"])
            self.assertEqual(creation.call_count, 1)
            fit.assert_not_called()

    def test_endpoint_worker_rejects_refitting_primary_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(Path(tmp) / "plan.json", {})
            with patch("experiments.semanticurban.laststand_eval.load_plan", return_value={}), \
                    patch("experiments.semanticurban.laststand_eval.check_stop"), \
                    patch("experiments.semanticurban.laststand_eval.arm_named", return_value={"id": "peer"}), \
                    patch("experiments.semanticurban.laststand_eval.fit_arm") as fit:
                with self.assertRaisesRegex(ValueError, "Primary155"):
                    endpoints.worker({"plan": collection.pin(p), "arm": "peer", "seed": 155, "stage": "fit"})
            fit.assert_not_called()

    def test_tiny_real_confirmation_worker_fits_scores_and_resumes(self):
        import numpy as np
        from experiments.semanticurban import laststand_eval as common
        from experiments.semanticurban import data
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=repo / "temp_content") as tmp:
            root = Path(tmp)
            rows = {"fit": [{"scene_id": "fit", "point_indices": list(range(24))}],
                    "score": [{"scene_id": "val", "point_indices": list(range(16))}]}
            prior = write(root / "prior.json", rows)
            manifest = write(root / "manifest.json", {**rows, "parent_manifest": str(prior),
                                                       "parent_manifest_sha256": collection.digest(prior)})
            xyz = np.random.default_rng(155).normal(size=(40, 3)).astype(np.float32)
            labels = np.where(xyz[:, 2] > 0, 1, 2).astype(np.uint8)
            def scene(_, name):
                return SimpleNamespace(xyz=xyz, rgb=np.ones((40, 3), np.float32),
                                       intensity=np.ones(40, np.float32), scene_id=name)
            source = root / "peer.py"
            source.write_text("import numpy as np\ndef modify_features(xyz,rgb,intensity,query_indices,cache=None):\n    return xyz[query_indices,2:3]-np.mean(xyz[:,2])\n", encoding="utf-8")
            with patch.object(common, "validate_manifest", return_value=True), \
                    patch.object(common, "read_splits", return_value={}), \
                    patch.object(common, "load_scene", side_effect=scene), \
                    patch.object(common, "load_labels", return_value=labels), \
                    patch.object(data, "load_scene", side_effect=scene):
                candidate = {"id": "peer", "kind": "peer", "source": str(source),
                             "source_sha256": collection.digest(source), "function_name": "modify_features", "columns": ["z_offset"]}
                plan = common.freeze_plan(root, manifest, [candidate], root / "endpoint", root / "cache", seeds=(156, 157, 158))
                request = {"plan": collection.pin(root / "endpoint/plan.json"), "arm": "peer", "seed": 156, "stage": "fit"}
                first = endpoints.worker(request)
                repeated = endpoints.worker(request)
                scored = endpoints.worker({**request, "stage": "score"})
                self.assertEqual(first["completed_new_fits"], 1)
                self.assertEqual(repeated["completed_new_fits"], 0)
                receipt = collection.read(collection.checked(scored["score"]))
                self.assertEqual(receipt["plan_id"], plan["plan_id"])
                self.assertEqual(receipt["score_points"], 16)
                self.assertFalse((root / "endpoint/learner/peer/seed-155").exists())


if __name__ == "__main__":
    unittest.main()
