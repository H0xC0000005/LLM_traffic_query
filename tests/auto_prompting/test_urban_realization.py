"""Synthetic ndarray factory checks; no data, API or learner execution."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban.generated import load_generated
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact
from tests.auto_prompting.aprompt.urban_realization import RealizationSpec, realize_candidate, materialize_candidate, validate_change_code
from tests.auto_prompting.aprompt.contracts import ContractValidationError

PARENT = '''import numpy as np
def extract_expert_features(points, colors, intensity, query_indices, *, cache=None):
    assert not points.flags.writeable and not colors.flags.writeable and not intensity.flags.writeable
    assert not query_indices.flags.writeable
    if "mean" not in cache:
        cache["mean"] = float(np.mean(points[:,0]))
    return np.column_stack((points[query_indices,0]-cache["mean"], intensity[query_indices])).astype(np.float32)
'''
DELTA = '''import numpy as np
def apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):
    if "mean_color" not in cache:
        cache["mean_color"] = float(np.mean(colors[:,0]))
    return np.column_stack((parent_features, colors[query_indices,0]-cache["mean_color"])).astype(np.float32)
'''


def mapping(names):
    return {"blocks":[dict(expert_id="fixture", feature_names=list(names), feature_indices={"start":0,"end":len(names)},
        dimensions=[dict(index=i,name=name,semantic_meaning="Synthetic fixture quantity",expected_scale="finite") for i,name in enumerate(names)])]}


class UrbanRealizationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.parent=CandidateArtifact("urban-fixture","fixture",("parent",),{}, {"assembled_feature_function.py":PARENT},mapping(("center_x","strength")),
            provenance={"artifact_dir":str(self.root/"parent")})
        self.points=np.arange(21,dtype=np.float32).reshape(7,3)
        self.colors=np.arange(21,dtype=np.float32).reshape(7,3)+20
        self.intensity=np.arange(7,dtype=np.float32)
        self.ids=np.array([5,1,1,0],dtype=np.int64)

    def build(self, code=DELTA, *, operation="add", names=("center_x","strength","center_color"),changed=("center_color",),drops=(),folder="candidate",parent=None):
        candidate=realize_candidate(parent or self.parent,RealizationSpec(operation,code,mapping(names),changed,drop_features=drops),artifact_dir=self.root/folder)
        snapshot=materialize_candidate(candidate)
        generated=load_generated(snapshot.extractor,snapshot.mapping,snapshot.extractor_sha256,
            __import__('hashlib').sha256(snapshot.mapping.read_bytes()).hexdigest())
        return candidate,snapshot,generated.function

    def test_complete_bundle_and_default_trusted_hook_are_byte_equal(self):
        candidate,snapshot,function=self.build()
        self.assertEqual(candidate.code["parent/assembled_feature_function.py"],PARENT)
        self.assertEqual(candidate.runtime_bindings["extractor_sha256"],snapshot.extractor_sha256)
        expected=function(self.points,self.colors,self.intensity,self.ids,cache={})
        parent=expected[:,:2].copy()
        original=parent.copy()
        hook=function.__globals__["extract_from_parent"]
        loader=function.__globals__["_load"]
        def forbid_parent(relative,symbol):
            if relative.startswith("parent/"):raise AssertionError("Trusted hook recomputed its parent")
            return loader(relative,symbol)
        with patch.dict(function.__globals__,{"_load":forbid_parent}):
            actual=hook(self.points,self.colors,self.intensity,self.ids,parent,cache={})
        self.assertEqual(actual.tobytes(),expected.tobytes())
        np.testing.assert_array_equal(parent,original)
        with self.assertRaises(ValueError):hook(self.points,self.colors,self.intensity,self.ids,parent.astype(np.float64),cache={})
        with self.assertRaises(ValueError):hook(self.points,self.colors,self.intensity,self.ids,parent[:-1],cache={})

    def test_order_duplicates_split_batches_and_fresh_warm_cache(self):
        _,_,function=self.build()
        cache={};args=(self.points,self.colors,self.intensity)
        whole=function(*args,self.ids,cache=cache)
        np.testing.assert_array_equal(function(*args,self.ids[::-1],cache=cache),whole[::-1])
        split=np.vstack([function(*args,self.ids[:2],cache={}),function(*args,self.ids[2:],cache={})])
        self.assertEqual(whole.tobytes(),split.tobytes())
        self.assertEqual(whole.tobytes(),function(*args,self.ids,cache=cache).tobytes())
        self.assertTrue(self.points.flags.writeable,"Wrapper must not change caller flags")
        with self.assertRaises(ValueError):function(self.points.copy(),self.colors,self.intensity,self.ids,cache=cache)

    def test_unrelated_parent_change_nonfinite_and_input_mutation_fail(self):
        bad=DELTA.replace('return np.column_stack', 'parent_features[:,0] += 1\n    return np.column_stack')
        _,_,function=self.build(bad)
        with self.assertRaisesRegex(ValueError,"unrelated"):function(self.points,self.colors,self.intensity,self.ids,cache={})
        nonfinite=DELTA.replace('colors[query_indices,0]-cache["mean_color"]','np.full(len(query_indices),np.nan)')
        _,_,function=self.build(nonfinite,folder="nan")
        with self.assertRaisesRegex(ValueError,"finite"):function(self.points,self.colors,self.intensity,self.ids,cache={})
        mutate=DELTA.replace('if "mean_color" not in cache:', 'points[0,0] = 99\n    if "mean_color" not in cache:')
        _,_,function=self.build(mutate,folder="mutate")
        before=self.points.copy()
        with self.assertRaises(ValueError):function(self.points,self.colors,self.intensity,self.ids,cache={})
        np.testing.assert_array_equal(self.points,before)

    def test_schema_operations_nested_bundle_and_immutable_replay(self):
        first,_,fn=self.build()
        remove='''def apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):
    return parent_features[:,[0,2]]
'''
        second,snapshot,function=self.build(remove,operation="remove",names=("center_x","center_color"),changed=("strength",),drops=("strength",),folder="second",parent=first)
        self.assertEqual(second.code["parent/parent/assembled_feature_function.py"],PARENT)
        expected=fn(self.points,self.colors,self.intensity,self.ids,cache={})[:,[0,2]]
        np.testing.assert_array_equal(function(self.points,self.colors,self.intensity,self.ids,cache={}),expected)
        self.assertEqual(materialize_candidate(second).extractor_sha256,snapshot.extractor_sha256)
        snapshot.extractor.write_text("wrong\n")
        with self.assertRaises(ValueError):materialize_candidate(second)

    def test_undeclared_schema_or_external_delta_access_rejected(self):
        with self.assertRaises(ValueError):self.build(changed=("unknown",))
        with self.assertRaises(ValueError):self.build(code="import os\n"+DELTA)
        with self.assertRaises(ValueError):RealizationSpec("add",DELTA,mapping(("center_x","strength","center_color")),("center_color",),context_bindings=({"kind":"weather"},))

    def test_direct_readonly_setflags_preserves_default_and_trusted_hook(self):
        code=DELTA.replace('if "mean_color" not in cache:',
            'representatives = np.array(parent_features, copy=True)\n    representatives.setflags(write=False)\n    if "mean_color" not in cache:')
        _,_,function=self.build(code)
        result=function(self.points,self.colors,self.intensity,self.ids,cache={})
        hook=function.__globals__['extract_from_parent']
        parent=result[:,:2].copy()
        self.assertEqual(result.tobytes(),hook(self.points,self.colors,self.intensity,self.ids,parent,cache={}).tobytes())
        self.assertTrue(self.points.flags.writeable)
        self.assertEqual(parent.tobytes(),result[:,:2].copy().tobytes())

    def test_setflags_all_other_forms_aliases_and_flags_access_remain_forbidden(self):
        statements=[
            'representatives.setflags(write=True)', 'representatives.setflags(write=0)',
            'representatives.setflags(write=np.bool_(False))', 'representatives.setflags(False)',
            'representatives.setflags(write=False, align=False)', 'representatives.setflags(write=False, uic=False)',
            'representatives.setflags(**{"write":False})', 'representatives.setflags()',
            'setter = representatives.setflags\n    setter(write=False)',
            'getattr(representatives,"setflags")(write=False)',
            'representatives.flags.writeable = True', 'representatives.flags.writeable = False',
            'flag = False\n    representatives.setflags(write=flag)',
            'representatives.setflags(write="PRIVATE_OBSERVATION_SENTINEL")']
        for statement in statements:
            with self.subTest(statement=statement):
                source='import numpy as np\ndef apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):\n    representatives = np.array(parent_features, copy=True)\n    '+statement+'\n    return parent_features\n'
                with self.assertRaises(ContractValidationError) as error:validate_change_code(source)
                self.assertEqual(error.exception.stage,'expert_code')
                self.assertTrue(error.exception.safe_issues)
                self.assertIn('line ',error.exception.safe_issues[0])
                self.assertIn('attribute/name ',error.exception.safe_issues[0])
                self.assertNotIn('PRIVATE_OBSERVATION_SENTINEL',' '.join(error.exception.safe_issues))

    def test_exact_two_saved_v1_deltas_pass_static_admission_without_execution(self):
        repo=Path(__file__).resolve().parents[2]
        directory=repo/'launch_runs/semantic_modules/20261203_urban/revision/api'
        paths=[directory/'candidate-067dfdd4b2a5-5f68d4dc-code/parsed_response.json',
               directory/'candidate-067dfdd4b2a5-5f68d4dc-repair-code/parsed_response.json']
        if any(not path.is_file() for path in paths):self.skipTest('Local saved Urban v1 records unavailable')
        for path in paths:
            with self.subTest(path=path.parent.name):validate_change_code(json.loads(path.read_text())['change_code'])


if __name__=="__main__":unittest.main()
