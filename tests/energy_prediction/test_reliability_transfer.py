"""No-learner checks for frozen legacy reliability subtraction and transfer."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from experiments.ashrae.data import EXTRACTOR_COLUMNS, PREPARED_COLUMNS, fold_masks
from experiments.ashrae.legacy_components import NAMESPACES, execute_legacy_families
from experiments.ashrae.refinement_variants import LEGACY_FAMILIES, VariantExtractor, mapping_for
from experiments.ashrae.reliability_transfer import RELIABILITY_COLUMNS, ReliabilityTransferExtractor, reliability_input
from experiments.ashrae.run_refinement import parse_args, run
from tests.energy_prediction.test_legacy_components import assert_state_equal
from tests.energy_prediction.test_refinement import fixture, extracts


class ReliabilityTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()
        masks = fold_masks(cls.frame, evaluation="development")
        cls.fit = cls.frame.loc[masks["fit"]].reset_index(drop=True)
        cls.score = cls.frame.loc[masks["score"]].reset_index(drop=True).copy()
        # Exercise a known structural change, rather than only constant metadata.
        cls.score["square_feet"] *= 3
        cls.score["year_built"] -= 40
        cls.score["floor_count"] += 5

    def test_calendar_alias_bridge_preserves_all_outputs_and_fitted_state(self):
        old_state, bridge_state = {}, {}
        historical = [c for c in PREPARED_COLUMNS if c not in {"building_id", "meter_reading"}]
        for rows in (self.fit, self.score):
            old = execute_legacy_families(rows[historical], cache=old_state, families=("reliability",))
            bridge = reliability_input(rows[list(EXTRACTOR_COLUMNS)].assign(meter_reading=999999))
            self.assertNotIn("meter_reading", bridge)
            new = execute_legacy_families(bridge, cache=bridge_state, families=("reliability",))
            assert_frame_equal(new, old, check_exact=True)
            self.assertTrue(np.isfinite(new.to_numpy()).all())
        self.assertTrue(new["contextual_structure_anomaly"].gt(0).any())
        assert_state_equal(self, old_state, bridge_state)

    def test_subtraction_preserves_eight_outputs_and_used_state(self):
        full = VariantExtractor("L-no-BP", legacy_execution="scoped")
        dropped = VariantExtractor("L-no-BP-no-reliability", legacy_execution="scoped")
        f0, s0, c0, *_ = extracts(full, self.frame)
        f1, s1, c1, *_ = extracts(dropped, self.frame)
        assert_frame_equal(f1, f0.iloc[:, :8], check_exact=True)
        assert_frame_equal(s1, s0.iloc[:, :8], check_exact=True)
        state0 = c0["improve1_components"]["legacy"]["extract_expert_features"]
        state1 = c1["improve1_components"]["legacy"]["extract_expert_features"]
        self.assertEqual(set(state1), {NAMESPACES[f] for f in ("thermal", "psychrometric")})
        for key in state1:
            assert_state_equal(self, state1[key], state0[key])
        self.assertEqual(sum(len(x["feature_names"]) for x in mapping_for(dropped.condition)), 8)

    def test_new_subtraction_rejects_unqualified_execution_without_changing_old_defaults(self):
        with self.assertRaisesRegex(ValueError, "explicit scoped"):
            VariantExtractor("L-no-BP-no-reliability")
        with self.assertRaisesRegex(ValueError, "historical inputs"):
            VariantExtractor("L-no-BP-no-reliability", legacy_input_view="common", legacy_execution="scoped")
        self.assertEqual(VariantExtractor("L-no-BP").legacy_execution,"original")

    def test_recipient_units_context_and_cache_are_unchanged(self):
        calls = []
        def recipient(frame, *, cache, mode, **kwargs):
            calls.append((cache, mode, frame.get("meter_reading")))
            cache["recipient_only"] = True
            return pd.DataFrame({"frozen": frame["air_temperature"]}, index=frame.index)
        transfer = ReliabilityTransferExtractor(recipient, [{"expert_id":"recipient", "feature_names":["frozen"]}])
        state = {}
        fit = self.fit[list(EXTRACTOR_COLUMNS)].assign(meter_reading=np.log1p(self.fit["meter_reading"]).astype(np.float32))
        score = self.score[list(EXTRACTOR_COLUMNS)]
        transfer(fit, cache=state, mode="fit_transform")
        transfer(score, cache=state, mode="transform")
        np.testing.assert_array_equal(calls[0][2], fit["meter_reading"])
        self.assertEqual(calls[0][2].dtype, np.float32)
        self.assertIsNone(calls[1][2])
        self.assertIs(calls[0][0], calls[1][0])
        self.assertIsNot(calls[0][0], state["improve1_components"]["legacy_reliability"])
        with self.assertRaisesRegex(ValueError, "training-fitted"):
            transfer(score, cache={}, mode="transform")
        with self.assertRaisesRegex(ValueError, "forbids scoring"):
            transfer(fit, cache=state, mode="transform")

    def test_reliability_is_target_free_and_transform_does_not_refit(self):
        a, b = {}, {}
        x = self.fit[list(EXTRACTOR_COLUMNS)].assign(meter_reading=1)
        y = x.assign(meter_reading=1e12)
        out_a = execute_legacy_families(reliability_input(x), cache=a, families=("reliability",))
        out_b = execute_legacy_families(reliability_input(y), cache=b, families=("reliability",))
        assert_frame_equal(out_a, out_b, check_exact=True)
        assert_state_equal(self, a, b)
        frozen = deepcopy(a)
        score = reliability_input(self.score[list(EXTRACTOR_COLUMNS)])
        expected = execute_legacy_families(score, cache=a, families=("reliability",))
        pieces = [execute_legacy_families(score.iloc[ids], cache=a, families=("reliability",)) for ids in np.array_split(np.arange(len(score)),7)]
        assert_frame_equal(pd.concat(pieces), expected, check_exact=True)
        reordered = score.sample(frac=1, random_state=73)
        actual = execute_legacy_families(reordered, cache=a, families=("reliability",)).sort_index()
        assert_frame_equal(actual, expected, check_exact=True)
        assert_state_equal(self, frozen, a)

    def test_plan_widths_and_statistics_mapping_without_learner_or_plan_load(self):
        from experiments.ashrae.context_provider import SuppliedContext
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "frozen.py"
            source.write_text("import pandas as pd\ndef extract_expert_features(df, *, cache=None, fit=False):\n    return pd.DataFrame({f'f{i}': df['air_temperature'] + i for i in range(16)}, index=df.index)\n", encoding="utf-8")
            mapping = root / "mapping.json"
            mapping.write_text(json.dumps([{"expert_id":"frozen", "feature_names":[f"f{i}" for i in range(16)]}]))
            binding = {"schema_version":"ashrae.context_bindings.v1", "extractor_sha256":sha256(source.read_bytes()).hexdigest(),
                       "bindings":[{"kind":"weather", "format":"dataframe", "columns":["site_id","timestamp","air_temperature"], "cache_path":["provided_context","weather"]}]}
            bindings = root / "bindings.json"
            bindings.write_text(json.dumps(binding))
            artifact = SuppliedContext.from_frame(self.frame, binding).save(root / "context")
            data = root / "data.txt"
            data.write_text("Bounded injected fixture; never read by plan")
            common = ["--condition","R0-plus-reliability","--legacy-execution","scoped","--extractor",str(source),"--mapping",str(mapping),
                      "--context-bindings",str(bindings),"--context-artifact",str(artifact),"--data-parquet",str(data),"--output-dir",str(root / "run")]
            plan = run(parse_args([*common,"--plan"]), loader=lambda _: self.fail("Plan read observations"))
            self.assertEqual(plan["expected_learner_widths"], {"base_plus":48})
            self.assertEqual(plan["expected_model_fits"], 2)
            self.assertEqual(plan["evaluator_fit_target"], "log1p")
            self.assertEqual(plan["variant"]["output_width"], 20)
            self.assertFalse((root / "run").exists())
            with patch("lightgbm.train", side_effect=AssertionError("No training allowed")):
                result = run(parse_args([*common,"--statistics-only","--run"]), loader=lambda _: self.frame)
            saved = json.loads((root / "run/feature_mapping.json").read_text())
            self.assertEqual([c for row in saved for c in row["feature_names"]],[*[f"f{i}" for i in range(16)],*RELIABILITY_COLUMNS])
            self.assertEqual(result["new_model_fits"],0)
            ablation = parse_args(["--condition","L-no-BP-no-reliability","--legacy-execution","scoped","--data-parquet",str(data),"--output-dir",str(root / "drop"),"--plan"])
            self.assertEqual(run(ablation)["expected_learner_widths"], {"base_plus":36})


if __name__ == "__main__":
    unittest.main()
