"""Offline checks for the separately released development-revision adapter."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.semanticurban import discovery_revision as revision
from tests.semanticurban.test_discovery_study import plan
from tests.auto_prompting.aprompt.contracts import ContractValidationError


class RevisionFollowupTests(unittest.TestCase):
    def test_addition_replace_and_large_retirement_are_permitted(self):
        parent = SimpleNamespace(feature_mapping={})
        with patch.object(revision, "mapping_columns", return_value=["old" + str(i) for i in range(10)]):
            self.assertEqual(revision.validate_revision_plan(plan(), parent), plan())
            replacement = plan()
            replacement.update(operation="replace", drop_features=["old0"],
                               declared_changed_features=["old0", "extra"])
            revision.validate_revision_plan(replacement, parent)
            removal = plan()
            removal.update(operation="remove", drop_features=["old" + str(i) for i in range(10)],
                           declared_changed_features=["old" + str(i) for i in range(10)], new_feature_blocks=[])
            revision.validate_revision_plan(removal, parent)

    def test_unknown_removal_or_undeclared_change_is_rejected(self):
        parent = SimpleNamespace(feature_mapping={})
        with patch.object(revision, "mapping_columns", return_value=["old"]):
            for changes in (dict(drop_features=["unknown"], declared_changed_features=["unknown", "extra"]),
                            dict(declared_changed_features=["old", "extra"]), dict(operation="remove")):
                with self.subTest(changes=changes), self.assertRaises(ContractValidationError):
                    revision.validate_revision_plan({**plan(), **changes}, parent)

    def test_more_than_four_added_or_replaced_outputs_is_rejected(self):
        parent = SimpleNamespace(feature_mapping={})
        record = plan()
        template = record["new_feature_blocks"][0]
        record["new_feature_blocks"] = []
        for index in range(5):
            block = deepcopy(template)
            name = "new" + str(index)
            block["feature_names"] = [name]
            block["dimensions"][0]["name"] = name
            record["new_feature_blocks"].append(block)
        record["declared_changed_features"] = ["new" + str(i) for i in range(5)]
        with patch.object(revision, "mapping_columns", return_value=["old"]), self.assertRaises(ContractValidationError):
            revision.validate_revision_plan(record, parent)

    def test_selection_is_fixed_order_and_never_uses_scores(self):
        config = dict(schema=revision.SCHEMA, primary_policy="ordinary", primary_configs=["o1", "o2", "o3"])
        primaries = {key: dict(trial_id=key, policy="ordinary") for key in config["primary_configs"]}
        candidate = SimpleNamespace(candidate_id="candidate")
        def completed(primary):
            return dict(status="realization_failed" if primary["trial_id"] == "o1" else "qualified"), candidate
        with patch.object(revision.discovery, "load", side_effect=lambda path: primaries[path]), \
                patch.object(revision.discovery, "_completed", side_effect=completed), \
                patch.object(revision.bridge, "pin", side_effect=lambda path: {"path": path}), \
                patch.object(revision.discovery.AfternoonRuntime, "recover", side_effect=AssertionError("No score access")):
            primary, record, result, attempts = revision.select_first_qualified(config)
        self.assertEqual(primary["trial_id"], "o2")
        self.assertIs(result, candidate)
        self.assertEqual([row["trial_id"] for row in attempts], ["o1", "o2"])

    def test_selection_does_not_accept_score_ranked_or_reordered_configs(self):
        config = dict(schema=revision.SCHEMA, primary_policy="ordinary", primary_configs=["o2", "o1", "o3"])
        with patch.object(revision.discovery, "load", return_value=dict(trial_id="o2", policy="ordinary")), \
                self.assertRaisesRegex(ValueError, "fixed trial order"):
            revision.select_first_qualified(config)

    def test_explicit_target_can_skip_earlier_qualified_trials_without_reading_scores(self):
        config = dict(schema=revision.SCHEMA, primary_policy="ordinary", primary_configs=["o1", "o2", "o3"],
                      selected_trial="o3")
        with patch.object(revision.discovery, "load", side_effect=lambda path: dict(trial_id=path, policy="ordinary")), \
                patch.object(revision.discovery, "_completed", return_value=(dict(status="qualified"), "candidate")), \
                patch.object(revision.bridge, "pin", side_effect=lambda path: {"path": path}):
            primary, record, candidate, attempts = revision.select_first_qualified(config)
        self.assertEqual(primary["trial_id"], "o3")
        self.assertEqual(len(attempts), 3)
        description = revision.selection_description(config)
        self.assertTrue(description["selection_is_outcome_selected"])
        self.assertIn("not an unbiased", description["selection_rule"])

    def test_explicit_unqualified_target_has_no_fallback(self):
        config = dict(schema=revision.SCHEMA, primary_policy="ordinary", primary_configs=["o1", "o2", "o3"],
                      selected_trial="o3")
        def completed(primary):
            return dict(status="qualified" if primary["trial_id"] != "o3" else "realization_failed"), "candidate"
        with patch.object(revision.discovery, "load", side_effect=lambda path: dict(trial_id=path, policy="ordinary")), \
                patch.object(revision.discovery, "_completed", side_effect=completed), \
                patch.object(revision.bridge, "pin", side_effect=lambda path: {"path": path}):
            primary, record, candidate, attempts = revision.select_first_qualified(config)
        self.assertIsNone(primary)
        self.assertIsNone(candidate)
        self.assertEqual(len(attempts), 3)

    def test_explicit_target_from_another_policy_is_rejected(self):
        config = dict(schema=revision.SCHEMA, primary_policy="ordinary", primary_configs=["o1", "o2", "o3"],
                      selected_trial="c3")
        with patch.object(revision.discovery, "load") as load, self.assertRaisesRegex(ValueError, "declared primary policy"):
            revision.select_first_qualified(config)
        load.assert_not_called()

    def test_initial_scores_are_only_added_to_controller_request(self):
        llm = object.__new__(revision.RevisionLLM)
        llm.config = {}
        llm.initial_comparison = {"aggregate": "controller-only"}
        llm.private_values = set()
        with patch.object(revision.discovery, "deadline"), \
                patch.object(revision.UrbanSemanticLLM, "ask", return_value={}) as ask:
            llm.ask("plan", "ordinary", {"construction_request": {"question": "semantic"}})
            self.assertNotIn("initial_discovery_comparison", ask.call_args.args[2])
            llm.ask("opportunity-1", "controller", {"development_feedback": {"value": .2}})
            self.assertEqual(ask.call_args.args[2]["initial_discovery_comparison"], llm.initial_comparison)

    def test_numeric_feedback_echo_is_blocked_but_physical_scales_are_allowed(self):
        llm = object.__new__(revision.RevisionLLM)
        llm.config = {}
        llm.initial_comparison = {}
        llm.private_values = {.24492778643197505}
        with patch.object(revision.discovery, "deadline"), \
                patch.object(revision.UrbanSemanticLLM, "ask", return_value={}) as ask:
            for text in ("development score: 0.24", "mIoU 24.4", "The measured result was 0.244928"):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    llm.ask("candidate-plan", "ordinary", {"hypothesis": text})
            ask.assert_not_called()
            llm.ask("candidate-plan", "ordinary", {"hypothesis": "Use a 0.40 m sphere and 0.05 m cells"})
            ask.assert_called_once()

    def test_incomplete_primary_collection_is_rejected_before_selection(self):
        config = dict(maximum_new_or_replaced_outputs=4, max_challenger_opportunities=2,
                      primary_collection={"path": "collection.json", "sha256": "x"})
        with patch.object(revision.bridge, "checked", return_value="collection.json"), \
                patch.object(revision.discovery, "load", return_value={"status": "partial"}), \
                patch.object(revision, "select_first_qualified") as select, \
                self.assertRaisesRegex(ValueError, "completed primary"):
            revision.resolve(config)
        select.assert_not_called()


if __name__ == "__main__":
    unittest.main()
