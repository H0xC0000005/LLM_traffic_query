"""Scientific input-description and exact topic-prefix qualification."""

from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests/auto_prompting"))

import numpy as np
import pandas as pd
import yaml

from experiments.ashrae.data import BASE_COLUMNS, EXTRACTOR_COLUMNS
from experiments.ashrae.generation_profile import build_profile, static_baseline_manifest
from aprompt.models import ExpertState, Message, TopicRecord
from aprompt.contracts import validate_plan_contract
from aprompt.io_utils import dump_yaml
from aprompt.template_renderer import TemplateStore
from aprompt.topic_replay import restore_topic_prefix, save_topic_prefix


class ProfileTests(unittest.TestCase):
    def test_profile_cli_receipt_hashes_written_file_bytes(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "context.yaml"
            receipt_path = Path(directory) / "receipt.json"
            result = subprocess.run([sys.executable, str(ROOT / "experiments/ashrae/generation_profile.py"),
                "--with-supplied-context", "--output", str(output), "--receipt", str(receipt_path)],
                cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads(receipt_path.read_text())
            self.assertEqual(receipt["sha256"], sha256(output.read_bytes()).hexdigest())

    def test_context_profile_preserves_v1_and_admitted_information(self):
        v1 = build_profile()
        v2 = build_profile(include_supplied_context=True)
        stored_v1 = yaml.safe_load((ROOT / "tests/auto_prompting/templates/energy_improve1.yaml").read_text(encoding="utf-8"))
        stored_v2 = yaml.safe_load((ROOT / "tests/auto_prompting/templates/energy_improve1_context.yaml").read_text(encoding="utf-8"))
        self.assertEqual(stored_v1, v1)
        self.assertEqual(stored_v2, v2)
        self.assertNotIn("provided_context_interface", v1["variables"])
        left = v1["variables"]["information_contract"]
        right = v2["variables"]["information_contract"]
        for field in ("permitted_inputs", "fields", "target", "context_policy"):
            self.assertEqual(left[field], right[field])
        self.assertEqual(v1["variables"]["general_prior"], v2["variables"]["general_prior"])
        self.assertEqual(v2["variables"]["context_interface_version"], "ashrae.supplied_context.v1")

    def test_same_context_interface_reaches_reference_and_refined_prompts(self):
        values = build_profile(include_supplied_context=True)["variables"]
        interface = values["provided_context_interface"]
        for variant in ("reference", "contract", "b-fixed", "b-full"):
            with self.subTest(variant=variant):
                filename = "template_phase2_dedup.yaml" if variant == "reference" else "template_phase2_improve1.yaml"
                store = TemplateStore(yaml.safe_load((ROOT / "tests/auto_prompting/templates" / filename).read_text(encoding="utf-8")))
                context = values | {"workflow_variant": variant, "current_topic_yaml": "aspect: thermal context",
                    "information_contract_yaml": dump_yaml(values["information_contract"]),
                    "feature_plan_yaml": "{}", "expert_topic_mapping_yaml": "[]",
                    "expert_feature_plans_yaml": "{}", "expert_code_pieces_yaml": "{}"}
                for key in ("expert.apply_topic_to_scenario", "assembler.assemble_feature_function"):
                    rendered = "\n".join(message.content for message in store.render_messages(key, context))
                    self.assertIn(interface, rendered)
                # Synthesis receives the planning messages in the expert history.
                planning = store.render_messages("expert.apply_topic_to_scenario", context)
                synthesis = store.render_messages("expert.synthesize_feature_code", context)
                self.assertIn(interface, "\n".join(message.content for message in planning + synthesis))
                if variant != "reference":
                    context.update(topic_revision_policy="same expert identities", review_stage="initial")
                    review = store.render_messages("coordinator.review_feature_plans", context)
                    self.assertIn(interface, "\n".join(message.content for message in review))
        self.assertNotIn("category_codes_for_summary", interface)
        self.assertNotIn("n_samples", interface)

    def test_common_context_manifest_matches_declared_machine_binding_schema(self):
        variables = build_profile(include_supplied_context=True)["variables"]
        manifest = json.loads((ROOT / "experiments/ashrae/shared_context_bindings.json").read_text())
        declared = variables["information_contract"]["provided_context_interface"]
        self.assertEqual(manifest["schema_version"], "ashrae.context_bindings.v1")
        for row in manifest["bindings"]:
            spec = {key: row[key] for key in ("kind", "cache_path", "format", "columns")}
            self.assertEqual(spec, declared[row["kind"]])
            required = {"name": row["name"], "meaning": "Supplied exogenous table", "unit": "provided_context",
                "source_fields": spec["columns"], "availability": "provided_context", "state_kind": "none",
                "owner": "caller", "fallback_if_missing": "Retain unavailable facts as unknown.", "binding": spec}
            report = validate_plan_contract({"feature_plan": {"required_observables": [required]}}, variables["information_contract"])
            self.assertTrue(report["ok"], report)
            self.assertNotIn("meter_reading", spec["columns"])
            self.assertNotIn("building_id", spec["columns"])

    def test_all_actual_baseline_columns_reach_legacy_planning(self):
        profile = build_profile()
        values = profile["variables"]
        rows = static_baseline_manifest()
        self.assertEqual([row["name"] for row in rows], list(BASE_COLUMNS))
        context = dict(values, current_topic_yaml="aspect: thermal response")
        store = TemplateStore(yaml.safe_load((ROOT / "tests/auto_prompting/templates/template_phase2_dedup.yaml").read_text()))
        prompt = "\n".join(m.content for m in store.render_messages("expert.apply_topic_to_scenario", context))
        for name in BASE_COLUMNS:
            self.assertIn(name, prompt)
        self.assertIn("365.25", prompt)
        self.assertIn("1900", prompt)
        self.assertIn("rather than clipping", prompt)
        self.assertNotIn("category_codes_for_summary", prompt)
        self.assertEqual(set(values["information_contract"]["permitted_inputs"]), set(EXTRACTOR_COLUMNS) | {"meter_reading"})
        self.assertNotIn("building_id", values["information_contract"]["permitted_inputs"])
        self.assertEqual(values["information_contract"]["fields"]["meter_reading"]["allowed_availability"], ["training_fit_only"])

    def test_historical_notebook_boundary_meanings(self):
        notebook = json.loads((ROOT / "tests/energy_prediction/manual_feature_engineering.ipynb").read_text(encoding="utf-8"))
        df = pd.DataFrame({"timestamp": pd.to_datetime(["2016-01-04 08:00", "2016-01-04 18:00", "2016-01-04 19:00", "2016-01-03 12:00"]),
                           "air_temperature": [18., 24., 10., 25.], "dew_temperature": [10., 10., 8., 20.],
                           "square_feet": [0., 99., 999., np.nan], "year_built": [1900., 1899., 2018., 2019.],
                           "is_na_holiday": [0, 0, 0, 0], "is_eu_holiday": [0, 0, 0, 0]})
        with redirect_stdout(io.StringIO()):
            exec("".join(notebook["cells"][5]["source"]), {"df": df})
        self.assertEqual(df["is_business_hours"].tolist(), [1, 1, 0, 0])
        self.assertEqual(df["is_hot_24C"].tolist(), [0, 0, 0, 1])
        self.assertEqual(df["is_cold_10C"].tolist(), [0, 0, 0, 0])
        self.assertEqual(df["year_built_clipped"].isna().tolist(), [False, True, False, True])
        np.testing.assert_allclose(df["CDH_18C"], [0., 6., 0., 7.])
        np.testing.assert_allclose(df["doy_sin"], np.sin(2 * np.pi * df.timestamp.dt.dayofyear / 365.25), atol=1e-7)


class PrefixTests(unittest.TestCase):
    def fixture(self):
        topic = TopicRecord("expert_01", 1, "Thermal response", "Thermal context", "frozen")
        expert = ExpertState("expert_01", True, topic,
                             [Message("system", "Expert task"), Message("user", "Propose"), Message("assistant", "aspect: Thermal response")], [topic])
        return SimpleNamespace(experts=[expert], task_variables={"general_prior": "same task"}, call_index=3,
                               template_path=Path("old.yaml"), task_variables_path=Path("task.yaml"))

    def test_exact_state_and_history_restore(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefix.json"
            source, target = self.fixture(), self.fixture()
            save_topic_prefix(path, source)
            target.experts[0].history.clear()
            receipt = restore_topic_prefix(path, target)
            self.assertEqual(asdict(source.experts[0]), asdict(target.experts[0]))
            self.assertEqual(receipt["kind"], "replayed_topic_prefix_not_new_generation")
            self.assertIs(target.experts[0].current_topic, target.experts[0].topic_history[-1])

    def test_information_change_rejects_prefix(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefix.json"
            source, target = self.fixture(), self.fixture()
            save_topic_prefix(path, source)
            target.task_variables["new_empirical_information"] = 10
            with self.assertRaisesRegex(ValueError, "task information differs"):
                restore_topic_prefix(path, target)

    def test_procedure_selector_can_change_with_facts_unchanged(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefix.json"
            source, target = self.fixture(), self.fixture()
            source.task_variables["workflow_variant"] = "contract"
            target.task_variables["workflow_variant"] = "b-fixed"
            save_topic_prefix(path, source)
            restore_topic_prefix(path, target)
            self.assertEqual(asdict(source.experts[0]), asdict(target.experts[0]))


if __name__ == "__main__":
    unittest.main()
