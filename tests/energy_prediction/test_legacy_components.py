"""Frozen source execution equivalence and BP transfer unit/cache contracts."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from experiments.ashrae.bp_transfer import BPTransferExtractor, transfer_mapping
from experiments.ashrae.legacy_components import FAMILIES, NAMESPACES, execute_legacy_families, execution_record
from experiments.ashrae.refinement_variants import BP_COLUMNS, LEGACY_SOURCE, VariantExtractor, _load
from experiments.ashrae.run_refinement import parse_args, run
from tests.energy_prediction.test_refinement import fixture, extracts


def assert_state_equal(test, left, right):
    if isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for name in left:
            assert_state_equal(test, left[name], right[name])
    elif isinstance(left, pd.DataFrame):
        assert_frame_equal(left, right, check_exact=True)
    elif isinstance(left, pd.Series):
        pd.testing.assert_series_equal(left, right, check_exact=True)
    elif isinstance(left, pd.Index):
        pd.testing.assert_index_equal(left, right, exact=True)
    elif isinstance(left, (tuple, list)):
        test.assertEqual(type(left), type(right))
        test.assertEqual(len(left),len(right))
        for a,b in zip(left,right):
            assert_state_equal(test,a,b)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, (float, np.floating)) and np.isnan(left):
        test.assertTrue(np.isnan(right))
    else:
        test.assertEqual(left, right)


class LegacyComponentTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()
        cls.full_fit, cls.full_score, cls.old_cache, cls.fit, cls.score = extracts(VariantExtractor("L-full"), cls.frame)

    def test_all_scoped_families_preserve_complete_outputs_and_state(self):
        state = {}
        fit = execute_legacy_families(self.fit, cache=state)
        score = execute_legacy_families(self.score, cache=state)
        assert_frame_equal(fit, self.full_fit, check_exact=True)
        assert_frame_equal(score, self.full_score, check_exact=True)
        assert_state_equal(self, state, self.old_cache["improve1_components"]["legacy"])
        warm = execute_legacy_families(self.score, cache=state)
        assert_frame_equal(warm, score, check_exact=True)

    def test_selected_families_preserve_outputs_and_used_state(self):
        full_state = self.old_cache["improve1_components"]["legacy"]["extract_expert_features"]
        for families, columns in ((FAMILIES[:-1], list(self.full_fit.columns[:12])), (("balance_point",), list(BP_COLUMNS))):
            with self.subTest(families=families):
                state = {}
                fit = execute_legacy_families(self.fit, cache=state, families=families)
                score = execute_legacy_families(self.score, cache=state, families=families)
                assert_frame_equal(fit, self.full_fit[columns], check_exact=True)
                assert_frame_equal(score, self.full_score[columns], check_exact=True)
                root = state["extract_expert_features"]
                self.assertEqual(set(root), {NAMESPACES[name] for name in families})
                for name in families:
                    assert_state_equal(self, root[NAMESPACES[name]], full_state[NAMESPACES[name]])

    def test_scoped_variant_is_explicit_and_keeps_default_original(self):
        default = VariantExtractor("L-no-BP")
        scoped = VariantExtractor("L-no-BP", legacy_execution="scoped")
        self.assertIsInstance(default.record["legacy_execution"], str)
        self.assertEqual(scoped.record["legacy_execution"]["families"], list(FAMILIES[:-1]))
        a,b,*_ = extracts(scoped, self.frame)
        assert_frame_equal(a, self.full_fit.iloc[:,:12], check_exact=True)
        assert_frame_equal(b, self.full_score.iloc[:,:12], check_exact=True)

    def test_source_freeze_and_order_checks(self):
        self.assertEqual(execution_record(FAMILIES)["source"]["sha256"], "8ffbc802738b1f7e32c2af8d0327641e3a6c2c951de3cf2a1ef670970b84d9b7")
        for invalid in ((), ("balance_point", "thermal"), ("thermal", "thermal"), ("other",)):
            with self.assertRaises(ValueError):
                execute_legacy_families(self.fit, families=invalid)

    def test_offset_indices_and_missing_unseen_observations(self):
        fit = self.fit.set_axis(self.fit.index + 10000)
        score = self.score.set_axis(self.score.index + 20000).copy()
        score.loc[score.index[:5], ["air_temperature", "dew_temperature", "floor_count"]] = np.nan
        score.loc[score.index[:5], "primary_use"] = "unseen use"
        original_state, scoped_state = {}, {}
        original = _load(LEGACY_SOURCE)
        assert_frame_equal(original(fit, cache=original_state), execute_legacy_families(fit, cache=scoped_state), check_exact=True)
        assert_frame_equal(original(score, cache=original_state), execute_legacy_families(score, cache=scoped_state), check_exact=True)
        assert_state_equal(self, original_state, scoped_state)

    def test_transfer_routes_raw_and_log_units_without_sharing_cache(self):
        calls = []
        mapping = [{"expert_id":"A", "feature_names":["a"]}]
        def frozen(frame, *, cache, mode, **options):
            calls.append((cache, mode, frame.get("meter_reading")))
            cache["fitted"] = True
            return pd.DataFrame({"a":frame["air_temperature"]},index=frame.index)
        transfer = BPTransferExtractor(frozen, mapping)
        state = {}
        fit = transfer(self.fit, cache=state, mode="fit_transform")
        score = transfer(self.score, cache=state, mode="transform")
        np.testing.assert_array_equal(calls[0][2], np.log1p(self.fit["meter_reading"]).astype(np.float32))
        self.assertEqual(calls[0][2].dtype, np.float32)
        self.assertIsNone(calls[1][2])
        self.assertIs(calls[0][0], calls[1][0])
        self.assertIsNot(calls[0][0], state["improve1_components"]["legacy_BP"])
        assert_frame_equal(fit[list(BP_COLUMNS)], self.full_fit[list(BP_COLUMNS)], check_exact=True)
        assert_frame_equal(score[list(BP_COLUMNS)], self.full_score[list(BP_COLUMNS)], check_exact=True)
        self.assertEqual([c for row in transfer.mapping for c in row["feature_names"]], ["a",*BP_COLUMNS])
        with self.assertRaisesRegex(ValueError, "forbids scoring targets"):
            transfer(self.fit, cache=state, mode="transform")

    def test_runner_publishes_composite_mapping_and_never_trains_in_statistics(self):
        from experiments.ashrae.context_provider import SuppliedContext
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "frozen.py"
            source.write_text("import pandas as pd\ndef extract_expert_features(df, *, cache=None, fit=False):\n    return pd.DataFrame({f'a{i}': df['air_temperature'] + i for i in range(14)}, index=df.index)\n", encoding="utf-8")
            mapping = root / "a_mapping.json"
            mapping.write_text(json.dumps([{"expert_id":"A", "feature_names":[f"a{i}" for i in range(14)]}]))
            bindings = {"schema_version":"ashrae.context_bindings.v1", "extractor_sha256":sha256(source.read_bytes()).hexdigest(),
                "bindings":[{"kind":"weather","format":"dataframe","columns":["site_id","timestamp","air_temperature"],"cache_path":["provided_context","weather"]}]}
            binding_path = root / "bindings.json"
            binding_path.write_text(json.dumps(bindings))
            artifact = SuppliedContext.from_frame(self.frame, bindings).save(root / "context")
            data = root / "fixture.txt"
            data.write_text("Injected bounded observations; no cohort read")
            common = ["--condition","A-plus-BP","--legacy-execution","scoped","--extractor",str(source),"--mapping",str(mapping),
                "--context-bindings",str(binding_path),"--context-artifact",str(artifact),"--data-parquet",str(data),"--output-dir",str(root / "run"),"--stage","statistics"]
            plan = run(parse_args([*common,"--plan"]), loader=lambda _: self.fail("Plan loaded observations"))
            self.assertEqual(plan["variant"]["output_width"],18)
            self.assertEqual(plan["expected_learner_widths"],{"base_plus":46})
            self.assertEqual(plan["evaluator_fit_target"],"kwh")
            self.assertIn("composite_adapter",plan["provenance"])
            with patch("lightgbm.train", side_effect=AssertionError("Statistics must not train")):
                result = run(parse_args([*common,"--run"]), loader=lambda _:self.frame)
            saved = json.loads((root / "run/feature_mapping.json").read_text())
            self.assertEqual([name for row in saved for name in row["feature_names"]],[*[f"a{i}" for i in range(14)],*BP_COLUMNS])
            self.assertEqual(result["new_model_fits"],0)
