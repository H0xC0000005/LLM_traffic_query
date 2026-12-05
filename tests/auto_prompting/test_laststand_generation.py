"""No-network checks of full formation, information views and one correction."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from aprompt.laststand_generation import (
    ROOT, DurableClient, case_view, describe, phase12, phase3, prepare_inputs,
    validate_mapping_allowance,
)
from aprompt.llm import LLMClient
from aprompt.models import LLMResult, Message


class UrbanFixture(LLMClient):
    model = "fixture"
    reasoning = {"effort": "high"}
    max_output_tokens = 32768

    def __init__(self):
        self.topics = self.plans = self.codes = self.calls = 0

    @staticmethod
    def mapping():
        return [{"expert_id": f"expert_{i + 1:02d}", "aspect": f"fixture role {i}",
                 "feature_group_name": f"fixture_{i}",
                 "feature_names": [f"fixture_{i}_a", f"fixture_{i}_b"],
                 "feature_indices": {"start": 2 * i, "end": 2 * i + 2},
                 "dimensions": [{"index": 2 * i + j, "name": f"fixture_{i}_{'ab'[j]}",
                                 "semantic_meaning": "Fixture normalized observation", "expected_scale": "[0,1]"}
                                for j in range(2)], "source_expert_output": "fixture"}
                for i in range(4)]

    def generate(self, messages, *, tools=None):
        self.calls += 1
        latest = messages[-1].content
        all_text = "\n".join(m.content for m in messages)
        if "Phase-3 evaluator task" in latest:
            output = {"phase3_evaluator_feedback": {"no_issues": True,
                "global_summary": {"expert_feature_dim": 8, "baseline_feature_dim": 11},
                "expert_feedback": [{"expert_id": item["expert_id"], "action": "no_change",
                                     "routed_feature_rows": []} for item in self.mapping()]}}
        elif "assembler agent" in all_text:
            output = {"feature_engineering_function_code":
                      "import numpy as np\n\ndef extract_expert_features(points, colors, intensity, query_indices, *, cache=None):\n"
                      "    q = np.asarray(query_indices, dtype=np.int64)\n"
                      "    x = np.asarray(colors)[q].astype(float) / 255.0\n"
                      "    return np.column_stack([x[:, i % 3] for i in range(8)])\n",
                      "expert_feature_mapping": self.mapping(),
                      "assembly_notes": {"assumptions": ["Offline fixture"], "unresolved_items": []}}
        elif "judge agent" in all_text:
            output = {"no_overlap": True, "clusters": [], "flags": []}
        elif "implementation_status" in latest:
            i = self.codes
            self.codes += 1
            output = {"implementation_status": "implemented",
                "feature_code": f"import numpy as np\ndef fixture_{i}(points, colors, intensity, query_indices, *, cache=None):\n"
                                "    return np.asarray(colors)[query_indices, :2].astype(float) / 255.0\n",
                "feature_outputs": [{"name": f"fixture_{i}_{j}", "semantic_meaning": "Fixture observation",
                                     "output_shape": "scalar", "output_scale": "[0,1]"} for j in range(2)],
                "required_inputs": ["colors", "query_indices"],
                "dependencies": {"imports": ["numpy"], "cache_keys": []}, "unresolved_items": [],
                "scenario_reflection": {"uses_specific_scenario": True,
                    "reflected_scenario_properties": ["Observed query color"], "reason_if_generic": None},
                "alignment_notes": "Order preserved", "assembler_notes": "Two scalar columns"}
        elif "feature_plan:" in latest:
            i = self.plans
            self.plans += 1
            output = {"feature_plan": {"feature_family_name": f"fixture_{i}",
                "responsible_topic_application": "Fixture observed-color role",
                "referenced_approaches": [], "design_rationale": ["Offline fixture"],
                "required_observables": [{"name": "colors", "source": "Supplied input"}],
                "computation_strategy": "Select two query channels",
                "expected_outputs": [{"name": f"fixture_{i}_{j}", "meaning": "Fixture observation",
                                      "shape": "scalar", "expected_scale": "[0,1]"} for j in range(2)]}}
        else:
            i = self.topics
            self.topics += 1
            output = {"aspect": f"fixture role {i}", "aspect_summary": f"Distinct offline fixture {i}"}
        return LLMResult(text=yaml.safe_dump(output, sort_keys=False), provider="fixture", model=self.model)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.directory = Path(self.tmp.name)
        self.task = ROOT / "templates/semanticurban.yaml"
        self.template = ROOT / "templates/template_phase2_dedup.yaml"
        self.bank = {"schema_version": "fixture", "cutoff_utc": "2026-12-04T23:59:59Z", "cases": [
            {"case_id": "matched", "task_family": "fixture", "recipient_meanings": "Raw observations",
             "observation_conditions": "Finite", "proposed_relationship": "Context",
             "realization": "Neighborhood summary", "outcome": {"measured_effect": "SECRET_TEST_GAIN"},
             "private_extra": "SECRET_EXTRA"}]}
        self.bank_path = self.directory / "bank.json"
        self.bank_path.write_text(json.dumps(self.bank), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_matched_case_views_do_not_leak_outcomes(self):
        semantic = case_view(self.bank, outcomes=False)
        outcome = case_view(self.bank, outcomes=True)
        self.assertEqual(semantic["cases"][0], {k: v for k, v in outcome["cases"][0].items() if k != "outcome"})
        self.assertNotIn("SECRET_TEST_GAIN", json.dumps(semantic))
        self.assertNotIn("SECRET_EXTRA", json.dumps(outcome))

    def test_variants_have_same_facts_and_only_declared_decisions(self):
        ordinary, original_templates, _ = prepare_inputs(self.task, self.template, "ordinary")
        contrast, modified_templates, _ = prepare_inputs(self.task, self.template, "contrast")
        self.assertEqual(ordinary, contrast)
        self.assertIn("baseline already supplies these 11", ordinary["variables"]["general_prior"])
        self.assertIn("at most sixteen", ordinary["variables"]["general_prior"])
        self.assertNotIn("Contrast-guided realization", original_templates["templates"]["expert"]["apply_topic_to_scenario"]["messages"][-1]["content"])
        self.assertIn("Contrast-guided realization", modified_templates["templates"]["expert"]["apply_topic_to_scenario"]["messages"][-1]["content"])
        semantic, _, _ = prepare_inputs(self.task, self.template, "semantic_cases", case_bank_path=self.bank_path)
        outcome, _, _ = prepare_inputs(self.task, self.template, "outcome_cases", case_bank_path=self.bank_path)
        self.assertNotIn("SECRET_TEST_GAIN", yaml.safe_dump(semantic))
        self.assertIn("SECRET_TEST_GAIN", yaml.safe_dump(outcome))

    def test_complete_generation_and_no_change_correction(self):
        client = UrbanFixture()
        with redirect_stdout(io.StringIO()):
            phase12(self.directory / "generation", "contrast", self.task, self.template, client=client)
        self.assertEqual(client.calls, 14)
        generation = self.directory / "generation"
        for name in ("final_topics.yaml", "expert_feature_plans.yaml", "expert_code_pieces.yaml",
                     "assembled_feature_function.py", "expert_feature_mapping.yaml", "calls.jsonl"):
            self.assertTrue((generation / name).exists(), name)
        for kind, dim in (("expert", 8), ("base", 11)):
            with (self.directory / f"{kind}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["idx", "mean", "std", "min", "max", "p5", "p50", "p95", "dead_frac", "nan", "inf", "n_samples"])
                writer.writeheader()
                for i in range(dim):
                    writer.writerow({"idx": i, "mean": .5, "std": .2, "min": 0, "max": 1,
                                     "p5": .1, "p50": .5, "p95": .9, "dead_frac": 0,
                                     "nan": 0, "inf": 0, "n_samples": 16})
        description = self.directory / "base.yaml"
        description.write_text("baseline: Eleven declared observed dimensions\n", encoding="utf-8")
        correction_client = UrbanFixture()
        with redirect_stdout(io.StringIO()):
            phase3(self.directory / "correction", generation, self.directory / "expert.csv",
                   self.directory / "base.csv", description, client=correction_client)
        self.assertEqual(correction_client.calls, 1)
        self.assertEqual((generation / "assembled_feature_function.py").read_bytes(),
                         (self.directory / "correction/assembled_feature_function.py").read_bytes())

    def test_exact_transport_replay_avoids_new_calls(self):
        first = UrbanFixture()
        with redirect_stdout(io.StringIO()):
            phase12(self.directory / "first", "ordinary", self.task, self.template, client=first)
        second = UrbanFixture()
        with redirect_stdout(io.StringIO()):
            phase12(self.directory / "second", "ordinary", self.task, self.template, client=second,
                    replay_directory=self.directory / "first/transport")
        self.assertEqual(second.calls, 0)
        completion = json.loads((self.directory / "second/COMPLETION.json").read_text())
        self.assertEqual(completion["replayed_calls"], 14)

    def test_transport_replay_rejects_changed_request(self):
        first = DurableClient(UrbanFixture(), self.directory / "first")
        first.generate([Message("user", "first topic")])
        second = DurableClient(UrbanFixture(), self.directory / "second", replay_directory=self.directory / "first")
        with self.assertRaisesRegex(ValueError, "Replay request differs"):
            second.generate([Message("user", "different topic")])

    def test_planning_is_pure_and_declares_contract(self):
        before = set(self.directory.iterdir())
        plan = describe("ordinary", self.task, self.template)
        self.assertEqual(before, set(self.directory.iterdir()))
        self.assertFalse(plan["current_task_outcomes_admitted"])
        self.assertEqual(plan["base_columns"], 11)

    def test_assembled_allowance_rejects_excess_or_missing_expert(self):
        path = self.directory / "mapping.yaml"
        mapping = UrbanFixture.mapping()
        path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
        self.assertEqual(validate_mapping_allowance(path)["total_supplementary_columns"], 8)
        mapping.pop()
        path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "four experts"):
            validate_mapping_allowance(path)

    def test_uncertain_prior_transport_requires_explicit_retry(self):
        class Broken(UrbanFixture):
            def generate(self, messages, *, tools=None):
                raise TimeoutError("private detail")
        first = DurableClient(Broken(), self.directory / "first")
        with self.assertRaises(TimeoutError):
            first.generate([Message("user", "topic")])
        second = DurableClient(UrbanFixture(), self.directory / "second", replay_directory=self.directory / "first")
        with self.assertRaisesRegex(RuntimeError, "explicit retry decision"):
            second.generate([Message("user", "topic")])

    def test_incomplete_response_cannot_be_replayed_as_success(self):
        class Incomplete(UrbanFixture):
            def generate(self, messages, *, tools=None):
                from types import SimpleNamespace
                return LLMResult("partial", raw=SimpleNamespace(status="incomplete"), provider="fixture", model=self.model)
        first = DurableClient(Incomplete(), self.directory / "first")
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            first.generate([Message("user", "topic")])
        second = DurableClient(UrbanFixture(), self.directory / "second", replay_directory=self.directory / "first")
        with self.assertRaisesRegex(RuntimeError, "cannot be replayed"):
            second.generate([Message("user", "topic")])


if __name__ == "__main__":
    unittest.main()
