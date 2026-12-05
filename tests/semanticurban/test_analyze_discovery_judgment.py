"""Pure arithmetic and barrier checks for the separate judgment analysis."""
from unittest.mock import patch
import unittest

from experiments.semanticurban import analyze_discovery_judgment as a


class JudgmentAnalysisTests(unittest.TestCase):
    def test_shortlist_is_compared_with_bank_expectation_and_abstention_retained(self):
        bank = [dict(id="B" + str(i), mean_miou=i / 10) for i in range(1, 7)]
        judges = [dict(result=dict(judge_number=1, judgment=dict(selected_for_testing=["B6", "B5"],
            abstain=False, ranking=[], overall_reasoning="Reasoned expectation")), source={}),
            dict(result=dict(judge_number=2, judgment=dict(selected_for_testing=[], abstain=True,
                ranking=[], overall_reasoning="Insufficient evidence")), source={})]
        rows = a.describe_selections(bank, judges)
        self.assertAlmostEqual(rows[0]["selected_mean_miou"], .55)
        self.assertAlmostEqual(rows[0]["bank_mean_miou"], .35)
        self.assertAlmostEqual(rows[0]["selected_minus_bank_points"], 20)
        self.assertIsNone(rows[1]["selected_mean_miou"])
        self.assertIsNone(rows[1]["random_same_size_expected_mean"])

    def test_no_outcome_reader_is_reached_before_all_judgments_are_frozen(self):
        with patch.object(a, "frozen_judgments", side_effect=ValueError("Judge still pending")), \
                patch.object(a, "measured_bank", side_effect=AssertionError("Outcome read before barrier")) as outcomes, \
                self.assertRaisesRegex(ValueError, "pending"):
            a.analyze({}, "primary", "spec", "summary")
        outcomes.assert_not_called()


if __name__ == "__main__":
    unittest.main()
