"""Native-engine tests with no paid requests, dataset reads or learner fitting."""
from __future__ import annotations

import json
import pickle
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.semanticurban.features import BASE_COLUMNS
from experiments.semanticurban.laststand_peer import BudgetedNativeProvider, HistoricalPriorProvider, PeerPause, PeerTransportFailure, run_native_search
from experiments.semanticurban.laststand_peer import prompt_examples, reuse_common_base

A = "return rgb[query_indices,0:1].astype(np.float32)"
B = "return intensity[query_indices,None].astype(np.float32)"


class Provider:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def provenance(self):
        return {"kind": "offline-fixed-responses"}

    def __call__(self, prompt, context):
        self.calls.append({"prompt": prompt, "context": context})
        answer = next(self.answers)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def examples():
    return np.arange(22, dtype=float).reshape(2, len(BASE_COLUMNS)).tolist(), [1, 2]


class NativePeer(unittest.TestCase):
    def run_peer(self, path, provider, evaluate, **kwargs):
        x, y = examples()
        return run_native_search(path, examples=x, labels=y, historical_cases={"cases": []},
                                 provider=provider, evaluate_candidate=evaluate,
                                 provenance={"cohort": "offline-fixture", "learner_seed": 155},
                                 max_generated_attempts=4, report_budgets=(1, 2, 4), **kwargs)

    def test_literal_budget_invalid_duplicate_and_native_prompt(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "peer"
            provider = Provider(["this is not valid Python", A, A, B])
            evaluations = []
            def evaluate(source, directory, context):
                evaluations.append(context["attempt"])
                text = source.read_text()
                score = .2 if context["bootstrap"] else .3 if "rgb[" in text else .25
                return {"status": "passed", "score": score, "fit_count": 0 if context["bootstrap"] else 1,
                        "fit_reused": bool(context["bootstrap"])}
            result = self.run_peer(output, provider, evaluate)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["attempts_consumed"], 4)
            self.assertEqual(evaluations, [0, 2, 4])
            self.assertEqual([a["context"]["attempt"] for a in provider.calls], [1, 2, 3, 4])
            self.assertTrue(all("Then Result is" in a["prompt"] for a in provider.calls))
            self.assertEqual(result["budget_curves"]["1"]["retained"]["score"], .2)
            self.assertEqual(result["budget_curves"]["2"]["retained"]["score"], .3)
            self.assertEqual(result["budget_curves"]["4"]["retained"]["score"], .3)
            self.assertEqual(result["budget_curves"]["4"]["new_evaluation_calls"], 2)
            self.assertEqual(result["budget_curves"]["4"]["duplicate_reuses"], 1)
            self.assertEqual(result["contract"]["experience_buffer_settings"]["num_islands"], 3)

    def test_graceful_resume_reuses_completed_state_without_redraw(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "peer"
            stop = Path(scratch) / "STOP"
            provider = Provider([A, B, A, B])
            evaluations = []
            def evaluate(source, directory, context):
                evaluations.append(context["attempt"])
                if context["attempt"] == 1:
                    stop.write_text("pause at completed candidate boundary")
                return {"status": "passed", "score": .1 + .1 * min(context["attempt"], 2)}
            first = self.run_peer(output, provider, evaluate, stop_file=stop)
            self.assertEqual(first["status"], "gracefully_paused")
            self.assertEqual(first["attempts_consumed"], 1)
            stop.unlink()
            final = self.run_peer(output, provider, evaluate, stop_file=stop)
            self.assertEqual(final["status"], "completed")
            self.assertEqual(len(provider.calls), 4)
            self.assertEqual(evaluations.count(0), 1)
            self.assertEqual(final["attempts_consumed"], 4)

    def test_initial_stop_performs_no_evaluation_or_api(self):
        with tempfile.TemporaryDirectory() as scratch:
            stop = Path(scratch) / "STOP"
            stop.write_text("pause")
            provider = Provider([])
            def forbidden(*args):
                raise AssertionError("No work should start after a stop request")
            result = self.run_peer(Path(scratch) / "peer", provider, forbidden, stop_file=stop)
            self.assertEqual(result["status"], "gracefully_paused")
            self.assertEqual(provider.calls, [])

    def test_uncertain_request_is_not_resubmitted_after_interrupt(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "peer"
            provider = Provider([KeyboardInterrupt(), A, B, A])
            def evaluate(source, directory, context):
                return {"status": "passed", "score": .2 if context["bootstrap"] else .3}
            with self.assertRaises(KeyboardInterrupt):
                self.run_peer(output, provider, evaluate)
            result = self.run_peer(output, provider, evaluate)
            self.assertEqual(result["attempts"][0]["status"], "provider_or_program_failure")
            self.assertEqual([a["context"]["attempt"] for a in provider.calls], [1, 2, 3, 4])

    def test_changed_contract_rejected_before_requests(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "peer"
            provider = Provider([A, B, A, B])
            def evaluate(source, directory, context):
                return {"status": "passed", "score": .2}
            self.run_peer(output, provider, evaluate)
            x, y = examples()
            with self.assertRaisesRegex(ValueError, "changed sources"):
                run_native_search(output, examples=x, labels=y,
                                  historical_cases={"cases": ["different prior"]}, provider=provider,
                                  evaluate_candidate=evaluate, provenance={"cohort": "offline-fixture", "learner_seed": 155},
                                  max_generated_attempts=4, report_budgets=(1, 2, 4))
            self.assertEqual(len(provider.calls), 4)

    def test_first_transport_failure_stops_without_budget_loop(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "peer"
            provider = Provider([PeerTransportFailure("APIConnectionError", [{"error_type": "gaierror", "errno": 11001}],
                                                     locally_blocked=True), A, B, A, B])
            def evaluate(source, directory, context):
                return {"status": "passed", "score": .2 if context["bootstrap"] else .3}
            blocked = self.run_peer(output, provider, evaluate)
            self.assertEqual(blocked["status"], "transport_blocked")
            self.assertEqual(blocked["attempts_consumed"], 0)
            self.assertEqual(len(provider.calls), 1)
            self.assertEqual(len(blocked["infrastructure_events"]), 1)
            # Explicit local-failure recovery preserves this same pending prompt.
            recovered = self.run_peer(output, provider, evaluate)
            self.assertEqual(recovered["status"], "completed")
            self.assertEqual([r["context"]["attempt"] for r in provider.calls], [1, 1, 2, 3, 4])

    def test_initial_rng_checkpoint_recovery_recreates_first_prompt(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            failed = Provider([PeerTransportFailure("APIConnectionError", [], locally_blocked=True)])
            def evaluate(source, directory, context):
                return {"status": "passed", "score": .2 if context["bootstrap"] else .3}
            self.run_peer(root / "old", failed, evaluate)
            states = []
            for path in (root / "old/checkpoints").glob("*.pkl"):
                state = pickle.loads(path.read_bytes())
                if state["next_attempt"] == 1 and state.get("pending") is None and not state["attempts"]:
                    states.append(path)
            self.assertEqual(len(states), 1)
            provider = Provider([A, B, A, B])
            result = self.run_peer(root / "recovery", provider, evaluate,
                                   initial_native_state=states[0],
                                   initial_native_state_sha256=sha256(states[0].read_bytes()).hexdigest())
            self.assertEqual(result["status"], "completed")
            self.assertEqual(provider.calls[0]["prompt"], failed.calls[0]["prompt"])

    def test_evaluation_pause_preserves_paid_proposal_for_resume(self):
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "peer"
            provider = Provider([A, B, A, B])
            calls = []
            def evaluate(source, directory, context):
                calls.append(context["attempt"])
                if context["attempt"] == 1 and calls.count(1) == 1:
                    return {"status": "gracefully_paused"}
                return {"status": "passed", "score": .2 if context["bootstrap"] else .3}
            paused = self.run_peer(output, provider, evaluate)
            self.assertEqual(paused["attempts_consumed"], 0)
            self.assertEqual(paused["status"], "gracefully_paused")
            final = self.run_peer(output, provider, evaluate)
            self.assertEqual(final["attempts_consumed"], 4)
            self.assertEqual([r["context"]["attempt"] for r in provider.calls], [1, 2, 3, 4])
            self.assertEqual(calls.count(1), 2)

    def test_common_prior_added_without_altering_native_evolution(self):
        provider = Provider([A])
        wrapped = HistoricalPriorProvider(provider, {"cases": [{"lesson": "context can help"}]})
        self.assertEqual(wrapped("native prompt", {"attempt": 1}), A)
        text = provider.calls[0]["prompt"]
        self.assertIn("context can help", text)
        self.assertTrue(text.endswith("native prompt"))
        self.assertEqual(wrapped.provenance()["provider"], provider.provenance())

    def test_paid_transport_uses_shared_budget_and_preserves_receipts(self):
        from tests.auto_prompting.aprompt.api_budget import initialize_budget
        class Response:
            id = "peer-fixture-response"
            model = "gpt-6.1-sol"
            service_tier = "default"
            status = "completed"
            output_text = A
            output = []
            _request_id = "fixture-request"
            usage = SimpleNamespace(model_dump=lambda mode: {"input_tokens": 20, "output_tokens": 10})
            def model_dump(self, mode):
                return {"id": self.id, "model": self.model, "status": self.status,
                        "output_text": self.output_text, "usage": self.usage.model_dump(mode)}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            budget = root / "budget.json"
            initialize_budget(budget, limit_usd=5, input_token_ceiling=10000)
            sdk_calls = []
            def create(**kwargs):
                sdk_calls.append(kwargs)
                return Response()
            sdk = SimpleNamespace(responses=SimpleNamespace(create=create))
            with patch.dict("os.environ", {"APROMPT_BUDGET_FILE": str(budget),
                                           "APROMPT_USAGE_LOG": str(root / "usage.jsonl"),
                                           "APROMPT_STOP_FILE": str(root / "STOP")}), patch("openai.OpenAI", return_value=sdk):
                provider = BudgetedNativeProvider(root / "provider")
                self.assertEqual(provider("native prompt", {"attempt": 1}), A)
            ledger = json.loads(budget.read_text())
            self.assertEqual(len(ledger["requests"]), 1)
            self.assertEqual(ledger["requests"][0]["status"], "completed")
            self.assertEqual(sdk_calls[0]["service_tier"], "default")
            receipt = json.loads((root / "provider/attempt-0001/receipt.json").read_text())
            self.assertEqual(receipt["global_budget_request_id"], ledger["requests"][0]["request_id"])
            self.assertTrue((root / "provider/attempt-0001/response.json").is_file())

    def test_graceful_stop_before_paid_dispatch_has_no_reservation(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            stop = root / "STOP"
            stop.write_text("pause")
            provider = BudgetedNativeProvider(root / "provider", stop_file=stop)
            with self.assertRaises(PeerPause) as caught:
                provider("native prompt", {"attempt": 1})
            self.assertTrue(caught.exception.not_dispatched)
            self.assertFalse((root / "provider").exists())

    def test_common_evaluator_bridge_and_training_only_prompt_examples(self):
        from experiments.semanticurban import laststand_eval as common
        from experiments.semanticurban import data
        from experiments.semanticurban.laststand_peer_worker import evaluate
        with tempfile.TemporaryDirectory(dir=ROOT / "temp_content") as scratch:
            root = Path(scratch)
            old = {"fit": [{"scene_id": "fixture_fit", "point_indices": list(range(24))}],
                   "score": [{"scene_id": "fixture_val", "point_indices": list(range(16))}]}
            prior = root / "prior.json"
            prior.write_text(json.dumps(old))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({**old, "parent_manifest": str(prior),
                                           "parent_manifest_sha256": common.file_sha256(prior)}))
            xyz = np.random.default_rng(155).normal(size=(40, 3)).astype(np.float32)
            labels = np.where(xyz[:, 2] > 0, 1, 2).astype(np.uint8)
            def scene(_, name):
                return SimpleNamespace(xyz=xyz, rgb=np.ones((40, 3), np.float32),
                                       intensity=np.ones(40, np.float32), scene_id=name)
            target_reads = []
            def targets(_, value):
                target_reads.append(value.scene_id)
                return labels
            with patch.object(common, "validate_manifest", return_value=True), \
                 patch.object(common, "read_splits", return_value={}), \
                 patch.object(common, "load_scene", side_effect=scene), \
                 patch.object(common, "load_labels", side_effect=targets), \
                 patch.object(data, "load_scene", side_effect=scene), \
                 patch.object(data, "load_labels", side_effect=targets):
                parent = common.freeze_plan(root, manifest, [{"id": "base", "kind": "base"}],
                                            root / "controls", root / "cache", seeds=(155,))
                common.fit_arm(parent, parent["arms"][0], 155)
                common.score_arm(parent, parent["arms"][0], 155)
                reused = reuse_common_base(parent, 155)
                self.assertEqual(reused["completed_new_fits"], 0)
                target_reads.clear()
                x, y, receipt = prompt_examples(parent)
                self.assertEqual(len(x), 24)
                self.assertEqual(target_reads, ["fixture_fit"])
                self.assertFalse(receipt["validation_targets_opened"])
                source = root / "peer.py"
                source.write_text("import numpy as np\ndef modify_features(xyz,rgb,intensity,query_indices,cache=None):\n    return xyz[query_indices,2:3]-np.mean(xyz[:,2])\n")
                request = {"common_plan": str(root / "controls/plan.json"),
                           "common_plan_sha256": common.file_sha256(root / "controls/plan.json"),
                           "source": str(source), "source_sha256": common.file_sha256(source),
                           "output_root": str(root / "candidate"), "max_new_columns": 32,
                           "learner_seed": 155, "function_name": "modify_features", "preparation_writer_lock": True}
                result = evaluate(request)
                self.assertEqual(result["status"], "passed")
                self.assertEqual(result["new_columns"], 1)
                self.assertEqual(result["fit_points"], 24)
                self.assertEqual(result["score_points"], 16)
                self.assertEqual(result["learner_settings"]["n_estimators"], 32)
                self.assertEqual(result["learner_settings"]["max_features"], "sqrt")
                self.assertEqual(result["completed_new_fits"], 1)
                prepare = json.loads((root / "candidate/stages/prepare.json").read_text())
                self.assertGreaterEqual(prepare["preparation_lock"]["held_seconds"], 0)
                self.assertIn("released_utc", prepare["preparation_lock"])
                repeated = evaluate(request)
                self.assertEqual(repeated["new_fits_this_execution"], 0)
                self.assertEqual(repeated["completed_new_fits"], 1)


if __name__ == "__main__":
    unittest.main()
