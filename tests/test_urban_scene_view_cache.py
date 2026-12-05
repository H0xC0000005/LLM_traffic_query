"""Canonical observation identity; synthetic bounded arrays and saved code only."""
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

from tests.auto_prompting import test_urban_realization as support

IDENTITY_DELTA='''import numpy as np
def apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):
    if cache.get("points") is not points or cache.get("colors") is not colors or cache.get("intensity") is not intensity:
        cache["builds"] = cache.get("builds",0)+1
        cache["points"],cache["colors"],cache["intensity"]=points,colors,intensity
    return np.column_stack((parent_features, colors[query_indices,0]-np.mean(colors[:,0]))).astype(np.float32)
'''


class SceneViewCacheTests(unittest.TestCase):
    def setUp(self):
        fixture=support.UrbanRealizationTests(methodName="runTest");fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.fixture=fixture

    def test_identity_cached_once_for_chunks_alias_views_default_and_hook(self):
        f=self.fixture;_,_,fn=f.build(IDENTITY_DELTA)
        args=(f.points,f.colors,f.intensity);cache={}
        first=fn(*args,f.ids[:2],cache=cache);second=fn(*(a.view() for a in args),f.ids[2:],cache=cache)
        namespace=cache[fn.__globals__["_CONFIG"]["namespace"]]
        self.assertEqual(namespace["delta"]["builds"],1)
        whole=fn(*args,f.ids,cache=cache)
        self.assertEqual(np.vstack((first,second)).tobytes(),whole.tobytes())
        parent=whole[:,:2].copy();hook=fn.__globals__["extract_from_parent"]
        self.assertEqual(hook(*args,f.ids,parent,cache=cache).tobytes(),whole.tobytes())
        self.assertEqual(namespace["delta"]["builds"],1)
        self.assertEqual(fn(*args,f.ids[::-1],cache=cache).tobytes(),whole[::-1].tobytes())
        self.assertTrue(all(a.flags.writeable for a in args))
        self.assertTrue(all(not a.flags.writeable for a in namespace["observations"]))
        self.assertEqual(set(namespace),{"scene","storage","observations","parent","delta"})
        # Query and parent data are not stored in the trusted scene namespace.
        self.assertFalse(any(a is f.ids or a is parent for a in namespace["observations"]))

    def test_different_buffer_or_layout_still_rejected_and_fresh_cache_valid(self):
        f=self.fixture;_,_,fn=f.build(IDENTITY_DELTA);cache={};args=(f.points,f.colors,f.intensity)
        expected=fn(*args,f.ids,cache=cache)
        for arrays in ((f.points.copy(),f.colors,f.intensity),(f.points,f.colors[:,::-1],f.intensity),
                       (f.points.view(np.int32),f.colors,f.intensity)):
            with self.subTest(kind=str(arrays[0].dtype)),self.assertRaisesRegex(ValueError,"one immutable full scene"):
                fn(*arrays,f.ids,cache=cache)
        self.assertEqual(fn(f.points.copy(),f.colors.copy(),f.intensity.copy(),f.ids,cache={}).tobytes(),expected.tobytes())
        self.assertEqual(fn(*args,f.ids,cache=None).tobytes(),expected.tobytes())
        ns=cache[fn.__globals__["_CONFIG"]["namespace"]]
        ns["observations"][0].shape=(3,7)
        with self.assertRaisesRegex(ValueError,"read-only layout"):fn(*args,f.ids,cache=cache)

    def test_saved_ic_delta_context_builds_once_and_old_new_outputs_match(self):
        repo=Path(__file__).resolve().parents[1]
        from tests.auto_prompting.aprompt import urban_realization as factory
        from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact
        old=CandidateArtifact.load(repo/"launch_runs/semantic_modules/20261203_urban/ic_v2/selected_candidate.json")
        # Full actual artifact math/equivalence is checked separately by the guarded recovery.
        delta_namespace={};exec(old.code["delta.py"],delta_namespace)
        delta=delta_namespace["apply_feature_change"]
        points=np.column_stack((np.arange(7,dtype=np.float32)*.09,np.zeros((7,2),dtype=np.float32)))
        colors=np.arange(21,dtype=np.float32).reshape(7,3);intensity=np.arange(7,dtype=np.float32)
        # Instrument the actual context builder, without modifying its saved source.
        builders=[k for k,v in delta_namespace.items() if callable(v) and "context" in k and getattr(v,"__module__",None) is None]
        self.assertTrue(builders,"Saved IC context builder must be identified")
        builder=builders[0];original=delta_namespace[builder];calls=[]
        def counted(*a,**k):calls.append(1);return original(*a,**k)
        delta_namespace[builder]=counted
        f=self.fixture
        # A wrapper around the saved delta preserves its fixed16 parent positions.
        cfg=old.code["assembled_feature_function.py"]
        # Directly exercise trusted _inputs and _apply using the actual fixed source.
        old_ns={"__file__":str(f.root/"old.py")};new_ns={"__file__":str(f.root/"new.py")}
        import ast
        tree=ast.parse(cfg);assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_CONFIG" for t in n.targets))
        literal=ast.literal_eval(assignment.value.args[0])
        previous=(repo/"temp_content/milestones/semantic_modules_20261203/urban/continuation_1705/ic_cache_recovery_v1/wrapper.old.txt").read_text()
        exec(previous.replace("__CONFIG_LITERAL__",repr(literal)),old_ns)
        exec(factory._WRAPPER.replace("__CONFIG_LITERAL__",repr(literal)),new_ns)
        for ns in (old_ns,new_ns):ns["_load"]=lambda relative,symbol:delta
        ids=np.array([0,3,6],dtype=np.intp);parents=np.zeros((3,16),dtype=np.float32)
        old_cache={};before=old_ns["extract_from_parent"](points,colors,intensity,ids,parents,cache=old_cache)
        self.assertTrue(np.any(before[:,16:]>0),"The actual delta fixture must exercise supported nonzero arithmetic")
        calls.clear();cache={}
        first=new_ns["extract_from_parent"](points,colors,intensity,ids[:1],parents[:1],cache=cache)
        second=new_ns["extract_from_parent"](points,colors,intensity,ids[1:],parents[1:],cache=cache)
        self.assertEqual(len(calls),1)
        self.assertEqual(np.vstack((first,second)).tobytes(),before.tobytes())


if __name__=="__main__":unittest.main()
