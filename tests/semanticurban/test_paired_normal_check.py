"""Bounded observation-only pairing tests; fake extractors, real neighborhoods."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace, FunctionType
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from experiments.semanticurban import paired_normal_check as check


def names():
    retained = ["retained_" + str(i) for i in range(12)]
    # Deliberately put the old four outputs in another order.
    old = retained[:2] + ["normal_support_fraction_0p40m", "normal_dispersion_0p20m",
        "normal_support_fraction_0p20m", "normal_dispersion_0p40m"] + retained[2:]
    new = retained + ["normal_cell_disagreement_0p20m", "normal_cell_disagreement_0p40m",
        "normal_accepted_cell_count_0p20m", "normal_accepted_cell_count_0p40m",
        "normal_accepted_cell_fraction_0p20m", "normal_accepted_cell_fraction_0p40m"]
    return old, new


class OldFixture:
    def __init__(self, columns):self.names=columns;self.calls=0
    def for_scene(self, scene):
        outer=self
        class Application:
            def __init__(self):
                self.observations=(scene.xyz,scene.rgb,scene.intensity)
                xyz=np.asarray(scene.xyz,dtype=np.float64)
                self.cache={"semanticurban.supplementary_geometry.v1":(scene.xyz,
                    {"xyz":xyz,"raw_tree":cKDTree(xyz),"normal_fits":(np.zeros_like(xyz),np.full(len(xyz),2,dtype=np.uint8))})}
            def transform(self, ids):
                outer.calls+=1
                result=np.empty((len(ids),16),dtype=np.float32)
                for i,name in enumerate(outer.names):
                    result[:,i]=1 if "support_fraction" in name else .25 if "dispersion" in name else 10+int(name.rsplit('_',1)[1])
                return result
        return Application()


def candidate_fixture(old_names, new_names):
    state=SimpleNamespace(calls=0,parent_loads=0,try_parent=False)
    config=dict(before=list(old_names),after=list(new_names),namespace="toy",parent_entry="parent/assembled_feature_function.py",parent_symbol="extract_expert_features")
    delta=SimpleNamespace(__globals__={"_CACHE_KEY":"cells"})
    def loader(relative,symbol):
        if relative.startswith("parent"):
            state.parent_loads+=1;raise AssertionError("Parent must not load twice")
        return delta
    namespace={"_CONFIG":config,"_load":loader}
    def hook(points,colors,intensity,ids,parent,*,cache):
        state.calls+=1
        if state.try_parent:namespace["_load"](config["parent_entry"],config["parent_symbol"])
        namespace["_load"]("delta.py","apply_feature_change")
        cache["toy"]={"delta":{"cells":{"status":np.full(len(points),2,dtype=np.uint8)}}}
        result=np.empty((len(ids),18),dtype=np.float32)
        for i,name in enumerate(new_names):
            result[:,i]=.35 if "disagreement" in name else 6 if "count" in name else 1 if "fraction" in name else parent[:,old_names.index(name)]
        return result
    namespace["extract_from_parent"]=hook
    function=FunctionType((lambda *args,**kwargs:None).__code__,namespace)
    return SimpleNamespace(function=function,names=tuple(new_names)),state,loader


class PairedNormalTests(unittest.TestCase):
    def observations(self):
        x=np.repeat(np.array([-.125,-.075,-.025,.025,.075,.125]),2)
        points=np.column_stack((x,np.zeros_like(x),np.zeros_like(x)))
        return points,np.zeros_like(points),np.zeros(len(points))

    def test_one_parent_one_hook_name_join_and_duplicate_cells(self):
        old_names,new_names=names();old=OldFixture(old_names);new,state,loader=candidate_fixture(old_names,new_names)
        result=check.measure_scene(old,new,self.observations(),np.array([6,7]),check.layout(old_names,new_names))
        self.assertEqual((old.calls,state.calls,state.parent_loads),(1,1,0))
        self.assertIs(new.function.__globals__["_load"],loader)
        for rows in result.values():
            summary=check.summarize(rows)
            self.assertEqual(summary["raw_neighbors_N"]["min"],12)
            self.assertEqual(summary["occupied_cells_O"]["min"],6)
            self.assertEqual(summary["multiplicity_fraction"]["max"],.5)
            self.assertEqual(summary["K_minus_old_accepted_rows"]["mean"],-6)
            self.assertAlmostEqual(summary["disagreement_absdiff_both_valid"]["max"],.1,places=6)
            self.assertEqual(summary["float32_reconstruction"]["rounded_estimate_matches_direct_old_M"],2)

    def test_attempted_duplicate_parent_load_fails_and_restores_loader(self):
        old_names,new_names=names();old=OldFixture(old_names);new,state,loader=candidate_fixture(old_names,new_names);state.try_parent=True
        with self.assertRaisesRegex(ValueError,"Second parent load"):
            check.measure_scene(old,new,self.observations(),np.array([6]),check.layout(old_names,new_names))
        self.assertEqual((old.calls,state.parent_loads),(1,0))
        self.assertIs(new.function.__globals__["_load"],loader)

    def test_availability_separate_from_both_valid_difference_and_precision(self):
        rows=[]
        for n,o,m,k,old_d,new_d in [(8,4,8,4,.2,-1),(12,6,4,3,-1,-1),(17,7,6,6,.1,.125)]:
            rows.append(dict(N=n,O=o,M_old=m,M_new=m,K=k,status_mismatches=0,old_disagreement=old_d,new_disagreement=new_d,
                             old_fraction=float(np.float32(m/n)),new_fraction=float(np.float32(k/o))))
        report=check.summarize(rows)
        self.assertEqual(report["availability"],dict(old_valid=2,new_valid=1,both_valid=1,old_only=1,new_only=0,both_unavailable=1))
        self.assertAlmostEqual(report["disagreement_absdiff_both_valid"]["max"],.025)
        self.assertEqual(report["float32_reconstruction"]["unambiguous_queries"],3)
        huge=dict(N=2**27,O=6,M_old=2**26+1,M_new=2**26+1,K=6,status_mismatches=0,
                  old_disagreement=.2,new_disagreement=.2,old_fraction=float(np.float32((2**26+1)/2**27)),new_fraction=1.)
        self.assertEqual(check.summarize([huge])["float32_reconstruction"]["ambiguous_queries"],1)
        self.assertEqual(check.stats([])["count"],0)

    def test_exact_original_qualification_selection_and_mapping_guards(self):
        record=dict(query_indices=list(range(1365)))
        ids=check.selected_queries(record)
        np.testing.assert_array_equal(ids,np.linspace(0,1364,64,dtype=int))
        self.assertFalse(np.array_equal(ids,np.arange(64)))
        old,new=names();schema=check.layout(old,new)
        self.assertEqual(schema["scales"]["0p20m"]["indices"]["old_disagreement"],old.index("normal_dispersion_0p20m"))
        bad=list(new);bad[12]="wrong-normal"
        with self.assertRaisesRegex(ValueError,"name.*missing"):check.layout(old,bad)

    def test_full_worker_uses_only_three_observations_no_label_model_or_fit(self):
        with tempfile.TemporaryDirectory(prefix="pairedqa-",dir=check.b.REPO/"temp_content") as tmp:
            folder=Path(tmp);old_names,new_names=names();old=OldFixture(old_names);new,state,_=candidate_fixture(old_names,new_names)
            new.source_path=folder/"candidate/assembled_feature_function.py"
            parent=new.source_path.parent/"parent/assembled_feature_function.py";parent.parent.mkdir(parents=True);parent.write_bytes(b"fixture parent")
            parent_pin=check.b.pin(parent)
            old_job=folder/"old.json";new_job=folder/"new.json"
            old_job.write_text("{}");new_job.write_text(json.dumps(dict(dependencies=[parent_pin])))
            sources=[];allowed=set()
            for i in range(3):
                row=dict(query_indices=[6,7]*64,context_points=12)
                for key,array in zip(("points","colors","intensity"),self.observations()):
                    path=folder/(key+str(i)+".npy");np.save(path,array);row[key]=check.b.pin(path);allowed.add(str(path))
                sources.append(row)
            manifest=folder/"fixture.json";manifest.write_text(json.dumps(dict(schema_version="semanticurban.observation_fixture.v1",scenes=sources)))
            spec=dict(spec_id="fixture",parent_job=check.b.pin(old_job),candidate_job=check.b.pin(new_job),fixture=check.b.pin(manifest),
                output_dir=str(folder/"report"),layout=check.layout(old_names,new_names),
                selections=[dict(queries=64,context_points=12,query_ids_sha256=check.b._raw(check.selected_queries(row).astype('<i8'))) for row in sources])
            original=np.load
            def observation_only(path,*args,**kwargs):
                self.assertIn(str(path),allowed);return original(path,*args,**kwargs)
            with patch.object(check,"verify_spec",return_value=spec),patch.object(check.b,"_native"),\
                 patch.object(check.b,"_load_extractor",side_effect=[old,new]),patch.object(check,"PARENT_SHA",parent_pin['sha256']),\
                 patch.object(np,"load",side_effect=observation_only),patch("joblib.load",side_effect=AssertionError("No saved learner")),\
                 patch("sklearn.ensemble.RandomForestClassifier.fit",side_effect=AssertionError("No learner fit")):
                report=check.run_spec(spec)
            self.assertEqual((old.calls,state.calls,state.parent_loads),(3,3,0))
            self.assertEqual((report["queries"],report["full_context_points"]),(192,36))
            self.assertEqual(report["work"]["learner_fits"],0)
            self.assertFalse(report["feedback_to_feature_api"])
            serialized=(folder/'report/paired_summary.json').read_text()
            self.assertNotIn('query_indices',serialized)
            self.assertNotIn('predictions',serialized)
            bad=deepcopy(sources[0]);bad['points']={**bad['points'],'path':str(folder/'segment.npy')};(folder/'segment.npy').write_bytes(b'label forbidden')
            manifest.write_text(json.dumps(dict(schema_version='semanticurban.observation_fixture.v1',scenes=[bad])))
            with self.assertRaisesRegex(ValueError,'observation|metadata'):
                check.fixture_sources(manifest)


if __name__ == '__main__':unittest.main()
