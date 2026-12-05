"""Optional modules must not be activated merely by importing shared services."""
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]


class OptionalModuleImportTests(unittest.TestCase):
    def test_shared_runner_and_llm_work_without_revision_or_construction_imports(self):
        source = '''
import importlib.abc, sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.endswith('.development_revision') or fullname.endswith('.semantic_construction'):
            raise ImportError('Optional mechanism was imported eagerly: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from tests.auto_prompting.run_feature_modules import ModuleRuntime, merge_mapping
from tests.auto_prompting.aprompt.semantic_llm import SemanticLLM
from tests.auto_prompting.aprompt.semantic_study_state import ModuleFlags
assert ModuleFlags(construction=True,development_revision=False).construction
print('shared-services-independent')
'''
        result = subprocess.run([sys.executable, "-c", source], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("shared-services-independent", result.stdout)


if __name__ == "__main__":
    unittest.main()
