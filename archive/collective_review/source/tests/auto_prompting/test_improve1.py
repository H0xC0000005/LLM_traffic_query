"""Bounded, offline checks of the opt-in realization/review path; no API or learner."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from aprompt.contracts import (
    ContractValidationError, validate_assembly_contract, validate_code_contract,
    validate_information_contract, validate_plan_contract,
    runtime_bindings_manifest,
)
from aprompt.io_utils import dump_yaml, load_yaml, write_text, write_yaml
from aprompt.models import ExpertState, LLMResult, Message, TopicRecord
from aprompt.phase3_orchestrator import Phase3Orchestrator
from aprompt.plan_review import PlanReviewError, validate_plan_review
from aprompt.refinement_dry_run import RefinementDryRunClient, RefinementPhase3DryRunClient
from aprompt.template_renderer import TemplateStore
from aprompt.topic_to_code_orchestrator import TopicToCodeOrchestrator


HERE = Path(__file__).parent
TEMPLATES = HERE / "templates"


def contract():
    return {
        "schema_version": "aprompt.information_contract.v1",
        "permitted_inputs": ["temperature", "weather", "y"],
        "fields": {
            "temperature": {"meaning": "Air temperature", "unit": "degC",
                            "allowed_availability": ["same_row", "chronological_history"]},
            "weather": {"meaning": "Supplied weather calendar", "unit": "provided_context",
                        "allowed_availability": ["provided_context"]},
            "y": {"meaning": "Training target", "unit": "log1p(kWh)",
                  "allowed_availability": ["training_fit_only"]},
        },
        "target": {"name": "y", "unit": "log1p(kWh)", "fit_only": True},
    }


def requirement(**updates):
    return {
        "name": "temperature", "meaning": "Air temperature", "unit": "Celsius",
        "availability_class": "dataset_field", "source_fields": ["temperature"],
        "availability": "same_row", "state_kind": "none", "owner": "caller",
        "fallback_if_missing": None,
    } | updates


def plan(name="initial family"):
    return {"feature_plan": {
        "feature_family_name": name,
        "responsible_topic_application": "Task-related mechanism",
        "referenced_approaches": [], "design_rationale": ["Semantic rationale"],
        "required_observables": [requirement()], "computation_strategy": "Use temperature",
        "expected_outputs": [{"name": "feature", "meaning": "A supplementary contrast"}],
    }}


def code():
    return {
        "implementation_status": "executable", "feature_code": "def feature(row):\n    return [row['temperature']]\n",
        "feature_outputs": [{"name": "feature", "semantic_meaning": "Contrast", "output_shape": "scalar"}],
        "required_inputs": [requirement()], "dependencies": {"imports": [], "cache_keys": []},
        "unresolved_items": [], "scenario_reflection": {}, "alignment_notes": "Preserves plan",
        "assembler_notes": "One feature",
    }


def context_contract():
    fields = {
        "timestamp": {"meaning": "Local timestamp", "unit": "timestamp"},
        "IsHoliday": {"meaning": "Supplied holiday union", "unit": "boolean"},
        "site_id": {"meaning": "Weather station grouping", "unit": "category"},
        "air_temperature": {"meaning": "Air temperature", "unit": "degC"},
        "meter": {"meaning": "Meter kind", "unit": "category"},
    }
    for field in fields.values():
        field["allowed_availability"] = ["same_row", "provided_context"]
    fields["y"] = {"meaning": "Training target", "unit": "log1p(kWh)",
                   "allowed_availability": ["training_fit_only"]}
    return {"schema_version": "aprompt.information_contract.v1", "permitted_inputs": list(fields),
            "fields": fields, "target": {"name": "y", "fit_only": True}}


def context_binding(kind="calendar", *, path=None, columns=None):
    return {"kind": kind, "cache_path": path if path is not None else ["expert_01.holiday_adjacent_occupancy.v1", "calendar_context"],
            "format": "dataframe", "columns": list(columns) if columns is not None else ["timestamp", "IsHoliday"]}


def context_requirement(*, binding=True, name="independent_calendar", columns=None):
    item = requirement(name=name, unit="date-to-boolean mapping", availability_class="environment_observable",
                       source_fields=columns or ["timestamp", "IsHoliday"], availability="provided_context",
                       owner="caller", fallback_if_missing="Leave unavailable context unknown.")
    if binding is True:
        item["binding"] = context_binding(columns=item["source_fields"])
    elif binding is not False:
        item["binding"] = binding
    return item


def context_plan(*requirements):
    p = plan()
    p["feature_plan"]["required_observables"] = list(requirements)
    return p


def context_code(*requirements):
    c = code()
    c["required_inputs"] = list(requirements)
    return c


def assembly(ids):
    return {
        "feature_engineering_function_code": "def features(row, cache=None):\n    return " + repr([0.0] * len(ids)) + "\n",
        "expert_feature_mapping": [{"expert_id": expert, "feature_names": ["feature"],
            "feature_indices": {"start": i, "end": i + 1}} for i, expert in enumerate(ids)],
        "information_bindings": [{"expert_id": expert} | requirement() for expert in ids],
    }


def review(ids, revise=(), disjoint=True, gaps=()):
    return {
        "mechanism_inventory": [{"expert_id": expert, "task_mechanism": "Mechanism " + expert,
            "information_sources": "Permitted raw temperature", "expected_complementarity": "Potential context"}
            for expert in ids],
        "decisions": [{"expert_id": expert, "action": "revise" if expert in revise else "keep",
            "reason": "Task-semantic judgment", "feedback": "Use the missing contextual mechanism"}
            for expert in ids],
        "advisory_gaps": list(gaps), "topics_semantically_disjoint": disjoint,
        "overlap_groups": [] if disjoint else [{"expert_ids": list(ids), "reason": "Duplicated mechanism"}],
    }


class ScriptedClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, messages, *, tools=None):
        self.calls.append({"messages": deepcopy(messages), "tools": deepcopy(tools)})
        if not self.outputs:
            raise AssertionError("Unexpected extra LLM call")
        output = self.outputs.pop(0)
        return LLMResult(text=output if isinstance(output, str) else dump_yaml(output),
                         provider="offline_fixture", model="fixture")


class ContractTests(unittest.TestCase):
    def test_valid_units_and_training_state(self):
        self.assertTrue(validate_information_contract(contract())["ok"])
        self.assertTrue(validate_plan_contract(plan(), contract())["ok"])
        p = plan()
        p["feature_plan"]["required_observables"] = [requirement(
            name="training_reference", source_fields=["y"], unit="log1p(kWh)",
            availability="training_fit_only", state_kind="training_fitted", owner="extractor")]
        self.assertTrue(validate_plan_contract(p, contract())["ok"])

    def test_unknown_input_and_transform_target_rejected(self):
        for req in (requirement(source_fields=["not_supplied"]),
                    requirement(name="target", source_fields=["y"], unit="log1p(kWh)")):
            p = plan()
            p["feature_plan"]["required_observables"] = [req]
            self.assertFalse(validate_plan_contract(p, contract())["ok"])

    def test_unit_and_owner_changes_rejected_but_synonyms_pass(self):
        c = code()
        c["required_inputs"][0]["unit"] = "degrees_Celsius"
        self.assertTrue(validate_code_contract(c, plan(), contract())["ok"])
        c["required_inputs"][0]["unit"] = "Fahrenheit"
        self.assertFalse(validate_code_contract(c, plan(), contract())["ok"])
        c = code()
        c["required_inputs"][0]["owner"] = "extractor"
        self.assertFalse(validate_code_contract(c, plan(), contract())["ok"])

    def test_unknown_unit_wording_warns_instead_of_false_failure(self):
        p = plan()
        p["feature_plan"]["required_observables"][0]["unit"] = "custom temperature unit"
        report = validate_plan_contract(p, contract())
        self.assertTrue(report["ok"])
        self.assertTrue(report["warnings"])
        self.assertIn("not proof", report["limits"][0])

    def test_fallback_elaboration_requires_behavioral_qualification_not_text_identity(self):
        p = plan()
        p["feature_plan"]["required_observables"][0]["fallback_if_missing"] = "Retain missing if unavailable."
        for fallback, implementation, expected_pass in (
            ("Unavailable observations remain NaN; do not reconstruct an absent source.", lambda: float("nan"), True),
            ("Fill absent observations with zero.", lambda: 0.0, False),
        ):
            c = code()
            c["required_inputs"][0]["fallback_if_missing"] = fallback
            report = validate_code_contract(c, p, contract())
            self.assertTrue(report["ok"])
            self.assertIn("neither semantic equivalence nor safety", report["warnings"][0])
            # A materially wrong fallback is not proved safe by passing metadata.
            # A task-side missing-value assertion must distinguish the behavior.
            def qualify_missing_behavior():
                observed = implementation()
                assert observed != observed, "Unknown information was replaced by a finite value"
            if expected_pass:
                qualify_missing_behavior()
            else:
                with self.assertRaisesRegex(AssertionError, "Unknown information"):
                    qualify_missing_behavior()

    def test_malformed_contracts_return_reports(self):
        bad = contract()
        bad["fields"]["temperature"]["allowed_availability"] = [[]]
        self.assertFalse(validate_information_contract(bad)["ok"])
        for field in ("availability", "state_kind", "owner", "source_fields"):
            p = plan()
            p["feature_plan"]["required_observables"][0][field] = [[]]
            self.assertFalse(validate_plan_contract(p, contract())["ok"])

    def test_mapping_and_bindings_audit(self):
        ids = ["expert_01", "expert_02"]
        records = {expert: {"response": code()} for expert in ids}
        self.assertTrue(validate_assembly_contract(assembly(ids), records, contract())["ok"])
        for change in ("overlap", "missing_binding", "changed_binding", "syntax"):
            a = assembly(ids)
            if change == "overlap":
                a["expert_feature_mapping"][1]["feature_indices"] = {"start": 0, "end": 1}
            elif change == "missing_binding":
                a["information_bindings"].pop()
            elif change == "changed_binding":
                a["information_bindings"][0]["state_kind"] = "history"
            else:
                a["feature_engineering_function_code"] = "def invalid("
            self.assertFalse(validate_assembly_contract(a, records, contract())["ok"], change)

    def test_assembly_fallback_prose_warns_but_missing_declaration_is_rejected(self):
        ids = ["expert_01"]
        records = {ids[0]: {"response": code()}}
        a = assembly(ids)
        a["information_bindings"][0]["fallback_if_missing"] = "Retain unavailable values as missing."
        report = validate_assembly_contract(a, records, contract())
        self.assertTrue(report["ok"])
        self.assertIn("task-side fallback qualification", report["warnings"][0])
        del a["information_bindings"][0]["fallback_if_missing"]
        self.assertFalse(validate_assembly_contract(a, records, contract())["ok"])


class ContextBindingTests(unittest.TestCase):
    def test_valid_calendar_and_weather_and_literal_namespace(self):
        item = context_requirement()
        original = deepcopy(item)
        report = validate_plan_contract(context_plan(item), context_contract())
        self.assertTrue(report["ok"], report)
        self.assertFalse(report["warnings"])
        self.assertEqual(item, original)
        self.assertEqual(len(item["binding"]["cache_path"]), 2)
        self.assertEqual(item["binding"]["cache_path"][0], "expert_01.holiday_adjacent_occupancy.v1")
        weather = context_requirement(name="weather_table", columns=["timestamp", "site_id", "air_temperature"],
            binding=context_binding("weather", path=["weather_memory", "supplied"],
                                    columns=["timestamp", "site_id", "air_temperature"]))
        self.assertTrue(validate_plan_contract(context_plan(weather), context_contract())["ok"])
        with_site = context_requirement(columns=["timestamp", "IsHoliday", "site_id"])
        self.assertTrue(validate_plan_contract(context_plan(with_site), context_contract())["ok"])

    def test_old_artifact_without_binding_is_unresolved_not_invalid(self):
        item = context_requirement(binding=False)
        report = validate_plan_contract(context_plan(item), context_contract())
        self.assertTrue(report["ok"])
        self.assertIn("runtime provider unresolved", report["warnings"][0])
        newly_bound = context_requirement()
        report = validate_code_contract(context_code(newly_bound), context_plan(item), context_contract())
        self.assertTrue(report["ok"])
        self.assertTrue(any("added after" in warning for warning in report["warnings"]))

    def test_binding_rejects_target_noncanonical_and_out_of_kind_columns(self):
        for columns in (["timestamp", "IsHoliday", "y"], ["timestamp", "IsHoliday", "score"],
                        ["timestamp", "IsHoliday", "meter"]):
            item = context_requirement(columns=columns)
            report = validate_plan_contract(context_plan(item), context_contract())
            self.assertFalse(report["ok"], columns)
        contract_copy = context_contract()
        contract_copy["fields"]["IsHoliday"]["allowed_availability"] = ["same_row"]
        report = validate_plan_contract(context_plan(context_requirement()), contract_copy)
        self.assertFalse(report["ok"])
        item = context_requirement()
        item["binding"]["columns"].append("site_id")
        self.assertFalse(validate_plan_contract(context_plan(item), context_contract())["ok"])

    def test_malformed_paths_and_format_and_owner_fail_cleanly(self):
        for path in ("expert_01.calendar_context", [], [""], ["   "], [1], [["nested"]]):
            item = context_requirement(binding=context_binding(path=path))
            self.assertFalse(validate_plan_contract(context_plan(item), context_contract())["ok"], path)
        for key, value in (("kind", "labels"), ("format", "pickle"), ("columns", ["timestamp", []])):
            item = context_requirement()
            item["binding"][key] = value
            self.assertFalse(validate_plan_contract(context_plan(item), context_contract())["ok"])
        for key, value in (("owner", "extractor"), ("availability", "same_row")):
            item = context_requirement()
            item[key] = value
            self.assertFalse(validate_plan_contract(context_plan(item), context_contract())["ok"])

    def test_declared_plan_binding_cannot_be_lost_changed_or_renamed(self):
        planned = context_requirement()
        for change in ("omit", "path", "rename"):
            realized = deepcopy(planned)
            if change == "omit":
                del realized["binding"]
            elif change == "path":
                realized["binding"]["cache_path"] = ["other", "context"]
            else:
                realized["name"] = "renamed_context"
            report = validate_code_contract(context_code(realized), context_plan(planned), context_contract())
            self.assertFalse(report["ok"], change)
        realized = deepcopy(planned)
        realized["binding"]["columns"].reverse()
        self.assertTrue(validate_code_contract(context_code(realized), context_plan(planned), context_contract())["ok"])

    def test_same_binding_may_share_path_but_prefix_or_schema_collision_fails(self):
        first, second = context_requirement(), context_requirement(name="same_calendar_again")
        self.assertTrue(validate_plan_contract(context_plan(first, second), context_contract())["ok"])
        for path, columns in ((first["binding"]["cache_path"] + ["child"], None),
                              (first["binding"]["cache_path"][:1], None),
                              (first["binding"]["cache_path"], ["timestamp", "IsHoliday", "site_id"])):
            other = context_requirement(name="other", columns=columns,
                binding=context_binding(path=path, columns=columns or ["timestamp", "IsHoliday"]))
            self.assertFalse(validate_plan_contract(context_plan(first, other), context_contract())["ok"])
        second["binding"]["cache_path"] = ["expert_01", "holiday_adjacent_occupancy", "v1", "calendar_context"]
        self.assertTrue(validate_plan_contract(context_plan(first, second), context_contract())["ok"])

    def test_shared_profile_path_requires_its_complete_schema(self):
        contract_copy = context_contract()
        supplied = context_binding(path=["provided_context", "calendar"])
        contract_copy["provided_context_interface"] = {"calendar": supplied}
        exact = context_requirement(binding=deepcopy(supplied))
        self.assertTrue(validate_plan_contract(context_plan(exact), contract_copy)["ok"])
        # The table at this fixed path cannot simultaneously have another schema.
        wider = context_requirement(columns=["timestamp", "IsHoliday", "site_id"],
            binding=context_binding(path=supplied["cache_path"], columns=["timestamp", "IsHoliday", "site_id"]))
        report = validate_plan_contract(context_plan(wider), contract_copy)
        self.assertFalse(report["ok"])
        self.assertTrue(any("supplied common" in error for error in report["errors"]))
        wider["binding"]["cache_path"] = ["expert_specific", "site_calendar"]
        self.assertTrue(validate_plan_contract(context_plan(wider), contract_copy)["ok"])

    def test_assembly_retains_typed_binding_and_checks_cross_expert_paths(self):
        ids = ["expert_01", "expert_02"]
        req = context_requirement()
        records = {expert: {"response": context_code(deepcopy(req))} for expert in ids}
        a = assembly(ids)
        a["information_bindings"] = [{"expert_id": expert} | deepcopy(req) for expert in ids]
        self.assertTrue(validate_assembly_contract(a, records, context_contract())["ok"])
        for change in ("omit", "path"):
            altered = deepcopy(a)
            entry = altered["information_bindings"][0]
            if change == "omit":
                del entry["binding"]
            else:
                entry["binding"]["cache_path"] = ["elsewhere"]
            self.assertFalse(validate_assembly_contract(altered, records, context_contract())["ok"], change)
        other = context_requirement(name="weather", columns=["timestamp", "site_id", "air_temperature"],
            binding=context_binding("weather", columns=["timestamp", "site_id", "air_temperature"]))
        records[ids[1]] = {"response": context_code(other)}
        a["information_bindings"][1] = {"expert_id": ids[1]} | other
        report = validate_assembly_contract(a, records, context_contract())
        self.assertFalse(report["ok"])
        self.assertTrue(any("conflicting runtime" in error for error in report["errors"]))

    def test_template_requires_machine_binding_without_changing_phase1(self):
        store = load_yaml(TEMPLATES / "template_phase2_improve1.yaml")["templates"]
        for group, name in (("expert", "apply_topic_to_scenario"), ("expert", "synthesize_feature_code"),
                            ("expert", "revise_feature_plan"), ("assembler", "assemble_feature_function")):
            text = "\n".join(message["content"] for message in store[group][name]["messages"])
            self.assertIn("binding", text)
            self.assertIn("cache_path", text)

    def test_runtime_manifest_exports_only_explicit_bindings_and_retains_unresolved(self):
        bound = context_requirement()
        legacy = context_requirement(binding=False, name="old_unbound_context")
        legacy["source"] = 'Caller cache["guessed.namespace"]["calendar_context"] in prose only'
        data = {"information_bindings": [{"expert_id": "expert_01"} | bound,
                                         {"expert_id": "expert_02"} | legacy]}
        manifest = runtime_bindings_manifest(data, extractor_sha256="a" * 64)
        self.assertEqual(manifest["schema_version"], "ashrae.context_bindings.v1")
        self.assertEqual(manifest["bindings"], [{"expert_id": "expert_01", "name": bound["name"]} | bound["binding"]])
        self.assertEqual(manifest["unresolved"][0]["expert_id"], "expert_02")
        self.assertNotIn("guessed.namespace", dump_yaml(manifest))
        self.assertEqual(manifest["extractor_sha256"], "a" * 64)
        absent = runtime_bindings_manifest({})
        self.assertFalse(absent["provenance"]["information_bindings_present"])
        self.assertEqual(absent["bindings"], [])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="aprompt_improve1_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ids = ["expert_01", "expert_02"]
        self.experts = []
        for index, expert_id in enumerate(self.ids):
            expert = ExpertState(expert_id=expert_id)
            expert.set_topic(TopicRecord(expert_id=expert_id, round_id=1,
                aspect=f"Aspect {index}", aspect_summary=f"Distinct mechanism {index}"))
            expert.history = [Message("user", "Shared task prior")]
            self.experts.append(expert)
        self.variables = {name: name for name in (
            "task_name", "general_prior", "scenario_prior", "scenario_instance", "feature_plan_prior",
            "expert_code_synthesis_prior", "expert_feature_function_contract", "assembler_prior",
            "assembler_function_contract")}
        self.variables.update(information_contract=contract(), baseline_feature_semantics="Static base formula",
                              private_learner_score="FORBIDDEN_DOWNSTREAM_SENTINEL")

    def run_phase2(self, variant, outputs, *, template=None, preserve_assembler_plans=False):
        self.client = ScriptedClient(outputs)
        template = template or ("template_phase2_dedup.yaml" if variant == "reference" else "template_phase2_improve1.yaml")
        runner = TopicToCodeOrchestrator(self.experts, TemplateStore(load_yaml(TEMPLATES / template)),
            self.variables, self.client, self.root / "phase12", interactive=False, workflow_variant=variant,
            preserve_assembler_plans=preserve_assembler_plans)
        with redirect_stdout(StringIO()):
            result = runner.run()
        self.runner = runner
        return result

    def test_new_template_preserves_phase1(self):
        old = load_yaml(TEMPLATES / "template_phase2_dedup.yaml")["templates"]
        new = load_yaml(TEMPLATES / "template_phase2_improve1.yaml")["templates"]
        for key in ("propose_topic", "refine_topic", "switch_topic"):
            self.assertEqual(old["expert"][key], new["expert"][key])
        self.assertEqual(old["judge"], new["judge"])

    def test_mode_aware_dry_client_exercises_each_opted_in_phase2_recipe(self):
        for mode in ("contract", "b-fixed", "b-full"):
            with self.subTest(mode=mode):
                experts = deepcopy(self.experts)
                client = RefinementDryRunClient(num_experts=len(self.ids), workflow_variant=mode)
                runner = TopicToCodeOrchestrator(experts,
                    TemplateStore(load_yaml(TEMPLATES / "template_phase2_improve1.yaml")),
                    self.variables, client, self.root / mode, interactive=False, workflow_variant=mode)
                with redirect_stdout(StringIO()):
                    runner.run()
                self.assertTrue(load_yaml(self.root / mode / "contract_checks/assembly.yaml")["ok"])
                if mode == "b-full":
                    self.assertEqual(experts[0].current_topic.aspect, "Synthetic revised mechanism")

    def test_legacy_default_accepts_no_extra_metadata_and_same_call_policy(self):
        p = plan()
        p["feature_plan"]["required_observables"] = [{"name": "temperature"}]
        c = code()
        c["required_inputs"] = [{"name": "temperature"}]
        a = assembly(self.ids)
        del a["information_bindings"]
        self.run_phase2("reference", [p, p, c, c, a])
        self.assertEqual(len(self.client.calls), 5)
        self.assertFalse((self.root / "phase12/contract_checks").exists())
        self.assertFalse((self.root / "phase12/workflow_refinement.yaml").exists())
        self.assertFalse((self.root / "phase12/runtime_bindings.json").exists())
        self.assertIn("response: {}", self.client.calls[-1]["messages"][-1].content)

    def test_reference_can_share_plan_plumbing_repair_without_A_metadata(self):
        p = plan("common repaired reference family")
        p["feature_plan"]["required_observables"] = [{"name": "temperature"}]
        c = code()
        c["required_inputs"] = [{"name": "temperature"}]
        a = assembly(self.ids)
        del a["information_bindings"]
        self.run_phase2("reference", [p, p, c, c, a], preserve_assembler_plans=True)
        self.assertEqual(len(self.client.calls), 5)
        self.assertIn("common repaired reference family", self.client.calls[-1]["messages"][-1].content)
        self.assertFalse((self.root / "phase12/contract_checks").exists())
        receipt = load_yaml(self.root / "phase12/assembler_plan_propagation.yaml")
        self.assertTrue(receipt["common_plumbing_repair"])
        self.assertFalse(receipt["contract_metadata_required"])
        manifest = json.loads((self.root / "phase12/runtime_bindings.json").read_text())
        self.assertFalse(manifest["provenance"]["information_bindings_present"])

    def test_phase2_export_preserves_context_binding_and_pins_actual_extractor(self):
        self.variables["information_contract"] = context_contract()
        required = context_requirement()
        a = assembly(self.ids)
        a["information_bindings"] = [{"expert_id": expert} | deepcopy(required) for expert in self.ids]
        self.run_phase2("contract", [context_plan(required), context_plan(required),
            context_code(required), context_code(required), a])
        manifest = json.loads((self.root / "phase12/runtime_bindings.json").read_text())
        self.assertEqual(len(manifest["bindings"]), 2)
        self.assertEqual(manifest["bindings"][0]["cache_path"], required["binding"]["cache_path"])
        self.assertEqual(manifest["unresolved"], [])
        self.assertEqual(manifest["extractor_sha256"], sha256((self.root / "phase12/assembled_feature_function.py").read_bytes()).hexdigest())

    def test_A_adds_no_llm_call_and_records_declaration_limits(self):
        self.run_phase2("contract", [plan(), plan(), code(), code(), assembly(self.ids)])
        self.assertEqual(len(self.client.calls), 5)
        checks = list((self.root / "phase12/contract_checks").glob("*.yaml"))
        self.assertEqual(len(checks), 6)
        self.assertTrue(all(load_yaml(path)["ok"] for path in checks))
        self.assertFalse((self.root / "phase12/plan_review_result.yaml").exists())

    def test_A_invalid_input_stops_before_synthesis_without_repair(self):
        p = plan()
        p["feature_plan"]["required_observables"][0]["source_fields"] = ["not_supplied"]
        with self.assertRaises(ContractValidationError):
            self.run_phase2("contract", [p, plan()])
        self.assertEqual(len(self.client.calls), 2)
        self.assertTrue((self.root / "phase12/expert_feature_plans.yaml").exists())

    def _reviewed_outputs(self, mode, *, final_disjoint=True):
        topic = self.experts[0].current_topic.to_prompt_dict()
        topic.pop("expert_id")
        if mode == "b-full":
            topic = {"aspect": "New mechanism", "aspect_summary": "A distinct new topic"}
        revised = {"topic": topic} | plan("revised family")
        return [plan(), plan(), review(self.ids, revise=[self.ids[0]]), revised,
                review(self.ids, revise=[self.ids[1]], disjoint=final_disjoint,
                       gaps=["Advisory coverage hypothesis remains"]),
                code(), code(), assembly(self.ids)]

    def test_B_fixed_preserves_topics_and_propagates_revised_plan(self):
        before = [deepcopy(e.current_topic) for e in self.experts]
        self.run_phase2("b-fixed", self._reviewed_outputs("b-fixed"))
        self.assertEqual([e.current_topic for e in self.experts], before)
        receipt = load_yaml(self.root / "phase12/plan_review_result.yaml")
        self.assertEqual(receipt["total_calls"], 3)
        self.assertEqual(receipt["expert_revision_calls"], 1)
        self.assertEqual(receipt["qualification"], "passed")
        self.assertTrue(receipt["unresolved_revision_advice"])
        self.assertTrue(receipt["advisory_gaps"])
        self.assertEqual(len(self.client.calls), 8)
        self.assertIn("revised family", self.client.calls[-1]["messages"][-1].content)
        self.assertIn("revised family", self.client.calls[-3]["messages"][-1].content)
        for call in self.client.calls[2:5]:
            self.assertIsNone(call["tools"])
            self.assertNotIn("FORBIDDEN_DOWNSTREAM_SENTINEL", "\n".join(m.content for m in call["messages"]))

    def test_B_full_updates_canonical_topic_plan_history_and_phase3_input(self):
        self.run_phase2("b-full", self._reviewed_outputs("b-full"))
        self.assertEqual(self.experts[0].current_topic.aspect, "New mechanism")
        self.assertEqual(self.experts[0].topic_history[0].status, "replaced")
        self.assertEqual(len(self.experts[0].topic_history), 2)
        self.assertEqual(len(self.experts[1].topic_history), 1)
        topics = load_yaml(self.root / "phase12/final_topics.yaml")
        self.assertEqual(topics[0]["aspect"], "New mechanism")
        plans = load_yaml(self.root / "phase12/expert_feature_plans.yaml")
        self.assertEqual(plans[self.ids[0]]["topic"]["aspect"], "New mechanism")
        self.assertEqual(plans[self.ids[1]], load_yaml(self.root / "phase12/initial_expert_feature_plans.yaml")[self.ids[1]])
        self.assertIn("New mechanism", self.client.calls[-1]["messages"][-1].content)
        phase3 = self.make_phase3([], validate=True, source_exists=True)
        phase3._load_inputs()
        self.assertEqual(phase3.final_topics_by_expert[self.ids[0]]["aspect"], "New mechanism")
        self.assertIn("revised family", dump_yaml(phase3.expert_feature_plans[self.ids[0]]))

    def test_B_fixed_refuses_hidden_topic_change_and_records_raw_failure(self):
        outputs = self._reviewed_outputs("b-full")
        with self.assertRaises(PlanReviewError):
            self.run_phase2("b-fixed", outputs)
        self.assertEqual(len(self.client.calls), 4)
        self.assertTrue((self.root / "phase12/plan_review_failed_call.yaml").exists())

    def test_final_overlap_exhausts_cycle_before_code_generation(self):
        with self.assertRaises(PlanReviewError):
            self.run_phase2("b-full", self._reviewed_outputs("b-full", final_disjoint=False))
        self.assertEqual(len(self.client.calls), 5)
        receipt = load_yaml(self.root / "phase12/plan_review_result.yaml")
        self.assertEqual(receipt["qualification"], "topic_overlap_unresolved")
        self.assertFalse((self.root / "phase12/expert_code_pieces.yaml").exists())

    def test_four_expert_review_maximum_is_two_plus_four_calls(self):
        for index in (2, 3):
            expert_id = f"expert_{index + 1:02d}"
            expert = ExpertState(expert_id=expert_id)
            expert.set_topic(TopicRecord(expert_id=expert_id, round_id=1,
                aspect=f"Aspect {index}", aspect_summary=f"Distinct mechanism {index}"))
            expert.history = [Message("user", "Shared task prior")]
            self.experts.append(expert)
            self.ids.append(expert_id)
        revisions = []
        for expert in self.experts:
            topic = expert.current_topic.to_prompt_dict()
            topic.pop("expert_id")
            revisions.append({"topic": topic} | plan("revised " + expert.expert_id))
        outputs = ([plan() for _ in self.ids] + [review(self.ids, revise=self.ids)] + revisions
                   + [review(self.ids, gaps=["Advisory only"])]
                   + [code() for _ in self.ids] + [assembly(self.ids)])
        self.run_phase2("b-fixed", outputs)
        receipt = load_yaml(self.root / "phase12/plan_review_result.yaml")
        self.assertEqual(receipt["total_calls"], 6)
        self.assertEqual(receipt["review_calls"], 2)
        self.assertEqual(receipt["expert_revision_calls"], 4)
        self.assertEqual(len(self.client.calls), 15)
        self.assertFalse(self.client.outputs)

    def test_unchanged_review_runs_two_reviews_and_no_expert_revision(self):
        self.run_phase2("b-full", [plan(), plan(), review(self.ids), review(self.ids),
                                  code(), code(), assembly(self.ids)])
        receipt = load_yaml(self.root / "phase12/plan_review_result.yaml")
        self.assertEqual(receipt["total_calls"], 2)
        self.assertEqual(receipt["expert_revision_calls"], 0)
        self.assertEqual(len(self.client.calls), 7)

    def test_review_schema_rejects_unknown_and_duplicate_routes(self):
        for field, value in (("action", "switch"), ("expert_id", "missing"), ("action", [])):
            r = review(self.ids)
            r["decisions"][0][field] = value
            with self.assertRaises(PlanReviewError):
                validate_plan_review(r, self.ids)
        r = review(self.ids)
        r["decisions"][1] = deepcopy(r["decisions"][0])
        with self.assertRaises(PlanReviewError):
            validate_plan_review(r, self.ids)

    def make_phase3(self, outputs, *, validate, source_exists=False, bound=False):
        source = self.root / "phase12"
        source.mkdir(exist_ok=True)
        if not source_exists:
            if bound:
                self.variables["information_contract"] = context_contract()
            selected_plan = context_plan(context_requirement()) if bound else plan()
            selected_code = context_code(context_requirement()) if bound else code()
            plans = {e.expert_id: {"expert_id": e.expert_id, "topic": e.current_topic.to_prompt_dict(),
                                  "response": deepcopy(selected_plan)} for e in self.experts}
            codes = {e.expert_id: {"expert_id": e.expert_id, "response": deepcopy(selected_code)} for e in self.experts}
            a = assembly(self.ids)
            if bound:
                a["information_bindings"] = [{"expert_id": expert} | context_requirement() for expert in self.ids]
            if not validate:
                for record in plans.values():
                    record["response"]["feature_plan"]["required_observables"] = []
                for record in codes.values():
                    record["response"]["required_inputs"] = []
                a.pop("information_bindings")
            write_yaml(source / "final_topics.yaml", [asdict(e.current_topic) for e in self.experts])
            write_yaml(source / "expert_feature_plans.yaml", plans)
            write_yaml(source / "expert_code_pieces.yaml", codes)
            write_yaml(source / "expert_feature_mapping.yaml", a["expert_feature_mapping"])
            write_yaml(source / "assembler_result.yaml", a)
            write_text(source / "assembled_feature_function.py", a["feature_engineering_function_code"])
        write_text(self.root / "expert.csv", "idx,mean,std,n_samples\n0,1,1,10\n1,1,1,10\n")
        write_text(self.root / "baseline.csv", "idx,mean,std,n_samples\n0,1,1,10\n")
        write_text(self.root / "baseline.txt", "Static base formula")
        write_yaml(self.root / "task.yaml", {"task_id": "fixture", "variables": self.variables})
        self.phase3client = ScriptedClient(outputs)
        return Phase3Orchestrator(phase12_run_dir=source, expert_stats_csv=self.root / "expert.csv",
            baseline_stats_csv=self.root / "baseline.csv", baseline_feature_description=self.root / "baseline.txt",
            evaluator_template_path=TEMPLATES / "template_phase3_evaluator_general.yaml",
            expert_template_path=TEMPLATES / "template_phase3_expert_correction.yaml",
            assembler_template_path=TEMPLATES / ("template_phase2_improve1.yaml" if validate else "template_phase2_dedup.yaml"),
            task_variables_path=self.root / "task.yaml", llm_client=self.phase3client,
            output_dir=self.root / "phase3", interactive=False, reuse_unchanged_assembly=True,
            validate_contract=validate, workflow_variant="contract" if validate else "reference")

    def evaluator(self, update=False):
        return {"phase3_evaluator_feedback": {"expert_feedback": [
            {"expert_id": expert, "action": "stats_update" if update and index == 0 else "no_change",
             "routed_feature_rows": []} for index, expert in enumerate(self.ids)]}}

    def test_phase3_unchanged_preserves_bytes_and_bindings_without_extra_calls(self):
        runner = self.make_phase3([self.evaluator()], validate=True)
        before = (self.root / "phase12/assembled_feature_function.py").read_bytes()
        with redirect_stdout(StringIO()):
            result = runner.run()
        self.assertEqual(len(self.phase3client.calls), 1)
        self.assertEqual((self.root / "phase3/assembled_feature_function.py").read_bytes(), before)
        self.assertEqual(result["information_bindings"], assembly(self.ids)["information_bindings"])
        self.assertTrue(load_yaml(self.root / "phase3/contract_checks/corrected_assembly.yaml")["ok"])

    def test_mode_aware_phase3_dry_client_preserves_contract_metadata(self):
        runner = self.make_phase3([], validate=True)
        client = RefinementPhase3DryRunClient(self.root / "phase12")
        runner.llm = client
        with redirect_stdout(StringIO()):
            result = runner.run()
        self.assertEqual(client.counter, 3)
        self.assertIn("information_bindings", result)
        self.assertTrue(load_yaml(self.root / "phase3/contract_checks/corrected_assembly.yaml")["ok"])

    def test_phase3_default_reference_needs_no_refinement_metadata(self):
        runner = self.make_phase3([self.evaluator()], validate=False)
        with redirect_stdout(StringIO()):
            result = runner.run()
        self.assertNotIn("information_bindings", result)
        self.assertEqual(len(self.phase3client.calls), 1)
        self.assertFalse((self.root / "phase3/contract_checks").exists())
        self.assertFalse((self.root / "phase3/runtime_bindings.json").exists())

    def test_phase3_common_policy_fallback_and_nominal_category_guidance(self):
        for explicit in (None, "EXPLICIT_STATISTICAL_POLICY", ""):
            with self.subTest(explicit=explicit):
                self.variables["task_specific_phase3_policy"] = "EXISTING_SHARED_CONTEXT_POLICY"
                if explicit is None:
                    self.variables.pop("task_specific_statistical_policy", None)
                else:
                    self.variables["task_specific_statistical_policy"] = explicit
                runner = self.make_phase3([self.evaluator()], validate=False)
                runner._load_inputs()
                runner._preflight_validate()
                runner._call_evaluator()
                prompt = "\n".join(message.content for message in self.phase3client.calls[0]["messages"])
                self.assertIn("Unordered categorical features require nominal interpretation", prompt)
                self.assertIn("Do not impose ordinal rescaling", prompt)
                self.assertEqual("EXISTING_SHARED_CONTEXT_POLICY" in prompt, explicit is None)
                if explicit:
                    self.assertIn(explicit, prompt)
                self.assertEqual(len(self.phase3client.calls), 1)

    def test_phase3_retains_declared_binding_through_exact_reuse_and_exports_manifest(self):
        runner = self.make_phase3([self.evaluator()], validate=True, bound=True)
        with redirect_stdout(StringIO()):
            runner.run()
        manifest = json.loads((self.root / "phase3/runtime_bindings.json").read_text())
        self.assertEqual(manifest["bindings"][0]["cache_path"], context_binding()["cache_path"])
        self.assertEqual(manifest["unresolved"], [])
        self.assertEqual(len(self.phase3client.calls), 1)

    def test_phase3_lost_context_binding_stops_before_assembly_without_an_extra_call(self):
        correction = {"expert_id": self.ids[0], "correction_decision": "stats_only_code_update",
            "reuse_previous_code": False, "updated_feature_plan": None,
            "updated_expert_feature_code": context_code(context_requirement(binding=False))}
        runner = self.make_phase3([self.evaluator(update=True), correction], validate=True, bound=True)
        with redirect_stdout(StringIO()), self.assertRaises(ContractValidationError):
            runner.run()
        self.assertEqual(len(self.phase3client.calls), 2)
        self.assertFalse((self.root / "phase3/runtime_bindings.json").exists())

    def test_phase3_corrected_code_and_assembly_checked_in_same_one_pass(self):
        correction = {"expert_id": self.ids[0], "correction_decision": "stats_only_code_update",
            "reuse_previous_code": False, "updated_feature_plan": None, "updated_expert_feature_code": code()}
        runner = self.make_phase3([self.evaluator(update=True), correction, assembly(self.ids)], validate=True)
        with redirect_stdout(StringIO()):
            runner.run()
        self.assertEqual(len(self.phase3client.calls), 3)
        self.assertIn("Retain the existing faithful-realization metadata",
                      self.phase3client.calls[1]["messages"][-1].content)
        self.assertTrue(load_yaml(self.root / "phase3/contract_checks/corrected_code_expert_01.yaml")["ok"])
        self.assertTrue(load_yaml(self.root / "phase3/contract_checks/corrected_assembly.yaml")["ok"])

    def test_phase3_bad_corrected_contract_stops_without_repair_or_reassembly(self):
        c = code()
        c["required_inputs"][0]["source_fields"] = ["y"]
        correction = {"expert_id": self.ids[0], "correction_decision": "stats_only_code_update",
            "reuse_previous_code": False, "updated_feature_plan": None, "updated_expert_feature_code": c}
        runner = self.make_phase3([self.evaluator(update=True), correction], validate=True)
        with redirect_stdout(StringIO()), self.assertRaises(ContractValidationError):
            runner.run()
        self.assertEqual(len(self.phase3client.calls), 2)
        self.assertTrue((self.root / "phase3/updated_expert_code_pieces.yaml").exists())

    def test_phase3_source_tamper_stops_before_statistics_request(self):
        runner = self.make_phase3([], validate=True)
        write_text(self.root / "phase12/assembled_feature_function.py", "def features(row):\n    return [99]\n")
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "actual source"):
            runner.run()
        self.assertFalse(self.phase3client.calls)


if __name__ == "__main__":
    unittest.main()
