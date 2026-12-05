from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.auto_prompting.aprompt.models import LLMResult
from tests.auto_prompting.aprompt.semantic_llm import SemanticLLM, task_facts


class SemanticLLMTests(unittest.TestCase):
    def test_derived_profile_preserves_facts_and_separates_score_roles(self):
        path = Path(__file__).parent / "templates/energy_improve1_context.yaml"
        facts = task_facts(path)
        self.assertIn("Only the development-revision controller", facts["scenario_prior"])
        self.assertIn("provided_context_interface", facts)
        self.assertIn("baseline_feature_semantics", facts)
        self.assertNotIn("task_specific_phase3_policy", facts)

    def test_completed_request_replays_without_another_query(self):
        path = Path(__file__).parent / "templates/energy_improve1_context.yaml"
        with tempfile.TemporaryDirectory() as directory:
            mock_client = SimpleNamespace(model="gpt-6.1-sol", reasoning={"effort":"high"},
                         max_output_tokens=32768,
                         generate=lambda *a, **k: LLMResult(text="answer: retained",raw=None))
            role = SemanticLLM(directory, path)
            with patch("tests.auto_prompting.aprompt.semantic_llm.OpenAIResponsesClient", return_value=mock_client) as factory:
                self.assertEqual(role.ask("one", "instruction", {"a":1}), {"answer":"retained"})
                self.assertEqual(role.ask("one", "instruction", {"a":1}), {"answer":"retained"})
                self.assertEqual(factory.call_count, 1)
                with self.assertRaises(ValueError):
                    role.ask("one", "instruction", {"a":2})

    def test_combined_role_acknowledges_construction_without_changing_disabled_prompt(self):
        path = Path(__file__).parent / "templates/energy_improve1_context.yaml"
        answer = dict(action="stop", reason="No warranted comparison remains", scope="collection")
        request = SimpleNamespace(to_dict=lambda: {"fixture":True})
        with tempfile.TemporaryDirectory() as directory:
            role = SemanticLLM(directory, path)
            with patch.object(role, "ask", return_value=answer) as ask:
                role.propose("disabled", request)
                ordinary = ask.call_args.args[1]
                role.propose("disabled-explicit", request, construction_enabled=False)
                self.assertEqual(ordinary, ask.call_args.args[1])
                role.propose("combined", request, construction_enabled=True)
                combined = ask.call_args.args[1]
        self.assertIn("construction module is disabled", ordinary)
        self.assertIn("independent explicit-alternatives construction adapter", combined)
        self.assertNotIn("construction module is disabled", combined)
        self.assertIn("must preserve this prospective question and controls", combined)


if __name__ == "__main__":
    unittest.main()
