"""Static-only recovery checks; saved code is never numerically executed."""
from pathlib import Path
import unittest

from tests.auto_prompting.aprompt import urban_llm, urban_realization
from tests.auto_prompting.aprompt.contracts import ContractValidationError
from experiments.semanticurban import construction_trial as trial

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"temp_content/milestones/semantic_modules_20261203/urban/continuation_1705/r5_heapq_recovery_v1"
FAILED=ROOT/"launch_runs/semantic_modules/20261203_urban/continuation_1705/r5_decision_ready_v2_qa2"
ROLE="candidate-e7486c62fff2-5f68d4dc"


class HeapqRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.plan=trial.load(FAILED/"api"/(ROLE+"-plan")/"parsed_response.json")
        self.code=trial.load(FAILED/"api"/(ROLE+"-code")/"parsed_response.json")

    def test_exact_saved_code_is_admitted_by_both_static_guards(self):
        self.assertTrue(urban_llm.validate_code(self.code,self.plan)["ok"])
        urban_realization.validate_change_code(self.code["change_code"])

    def test_only_heapq_allowlist_changes_from_archived_guard_bytes(self):
        for name,needle in (("urban_llm.py",'"functools", "heapq"'),("urban_realization.py",'"typing", "heapq"')):
            before=(BASE/"old_guards"/name).read_text(encoding="utf-8")
            after=(ROOT/"tests/auto_prompting/aprompt"/name).read_text(encoding="utf-8")
            self.assertEqual(after.replace(needle,needle.replace(', "heapq"',"")),before)

    def test_external_and_private_escape_imports_still_fail(self):
        for module in ("os","io","subprocess","pathlib"):
            with self.subTest(module=module):
                source="import "+module+"\n"+self.code["change_code"]
                with self.assertRaises(ContractValidationError):urban_llm.validate_code({**self.code,"change_code":source},self.plan)
                with self.assertRaises(ContractValidationError):urban_realization.validate_change_code(source)
        for addition in ("\nunsafe = np.__dict__\n","\nunsafe = __import__('os')\n","\nfrom heapq import *\n"):
            with self.subTest(addition=addition):
                source=self.code["change_code"]+addition
                with self.assertRaises(ContractValidationError):urban_llm.validate_code({**self.code,"change_code":source},self.plan)
                with self.assertRaises(ContractValidationError):urban_realization.validate_change_code(source)


if __name__=="__main__":unittest.main()
