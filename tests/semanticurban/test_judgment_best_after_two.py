"""Arithmetic controls for the secondary best-after-two counterfactual."""
from unittest.mock import patch
import unittest

from experiments.semanticurban import analyze_judgment_best_after_two as a


class BestAfterTwoTests(unittest.TestCase):
    def fixture(self):
        bank = [dict(id=f"B{i}", trial_id=f"trial{i}", candidate_id=str(i)*64,
                     values_by_seed={"155": i/10, "156": (7-i)/10,
                                     "157": (7-i)/10, "158": (7-i)/10}) for i in range(1, 7)]
        return bank, {str(seed): .1 for seed in (155, 156, 157, 158)}

    def test_selects_primary_best_even_when_confirmation_is_worse(self):
        bank, references = self.fixture()
        row = a.retained(["B1", "B6"], {x["id"]: x for x in bank}, references)
        self.assertEqual(row["selected_id"], "B6")
        self.assertAlmostEqual(row["confirmation_mean_miou"], .1)
        self.assertAlmostEqual(row["confirmation_gain_over_paired_rich_points"], 0)

    def test_all_fifteen_pairs_have_uniform_weights_and_no_confirmation_selection(self):
        bank, references = self.fixture()
        result = a.describe(bank, [dict(judge_number=1, selected=["B1", "B6"])], references)
        self.assertEqual(len(result["random_pairs"]), 15)
        self.assertEqual(len({tuple(x["pair"]) for x in result["random_pairs"]}), 15)
        # B_j wins j-1 pairs, and has confirmation value (7-j)/10.
        expected = sum((j-1)*(7-j)/10 for j in range(2, 7))/15
        self.assertAlmostEqual(result["uniform_pair_expected_confirmation_miou"], expected)
        self.assertEqual(result["judge_comparisons"][0]["selected_id"], "B6")

    def test_anonymous_id_breaks_exact_primary_ties_without_confirmation(self):
        bank, references = self.fixture()
        bank[0]["values_by_seed"]["155"] = bank[5]["values_by_seed"]["155"]
        row = a.retained(["B6", "B1"], {x["id"]: x for x in bank}, references)
        self.assertEqual(row["selected_id"], "B1")

    def test_invalid_shortlist_is_rejected_and_abstention_retained(self):
        bank, references = self.fixture()
        with self.assertRaisesRegex(ValueError, "two distinct"):
            a.retained(["B1", "B1"], {x["id"]: x for x in bank}, references)
        self.assertEqual(a.describe(bank, [dict(judge_number=2, selected=[])], references)
                         ["judge_comparisons"][0]["status"], "abstained")

    def test_declaration_is_required_before_outcomes(self):
        with patch.object(a, "load", return_value={}), \
                patch.object(a.mean_analysis, "analyze", side_effect=AssertionError("Premature outcome read")) as outcomes, \
                self.assertRaisesRegex(ValueError, "declaration"):
            a.analyze({}, "primary", "spec", "summary", "declaration")
        outcomes.assert_not_called()


if __name__ == "__main__":
    unittest.main()
