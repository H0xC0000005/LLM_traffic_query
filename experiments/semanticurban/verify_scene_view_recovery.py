"""Bounded saved old/new wrapper equality; no API, labels, RF or new queries."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import time

from experiments.semanticurban import development_feedback as bridge
from experiments.semanticurban.generated import load_generated
from experiments.semanticurban.semantic_probe import fixture_sources
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact,plain
from tests.auto_prompting.aprompt.urban_realization import materialize_candidate


def compare(old_path,new_path,fixture,output):
    import numpy as np
    from experiments.semanticurban.data import Scene
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    old,new=CandidateArtifact.load(old_path),CandidateArtifact.load(new_path)
    if old.code["delta.py"]!=new.code["delta.py"] or plain(old.feature_mapping)!=plain(new.feature_mapping):
        raise ValueError("Recovery changed generated code or mapping")
    if {k:v for k,v in old.code.items() if k!="assembled_feature_function.py"}!={k:v for k,v in new.code.items() if k!="assembled_feature_function.py"}:
        raise ValueError("Recovery changed parent or delta bundle")
    extractors=[]
    for candidate in (old,new):
        snapshot=materialize_candidate(candidate)
        extractors.append(load_generated(snapshot.extractor,snapshot.mapping,snapshot.extractor_sha256,bridge.file_hash(snapshot.mapping)))
    records=fixture_sources(fixture)["scenes"]
    if len(records)!=3:raise ValueError("Use the existing three-scene qualification fixture")
    rows=[];started=time.monotonic()
    for index,record in enumerate(records):
        arrays=[np.load(bridge.checked(record[k]),mmap_mode="r",allow_pickle=False) for k in ("points","colors","intensity")]
        ids=np.asarray(record["query_indices"],dtype=np.intp)[np.linspace(0,len(record["query_indices"])-1,64,dtype=int)]
        scene=Scene("bounded-private-comparison",*arrays)
        original=extractors[0].for_scene(scene).transform(ids)
        function=extractors[1].function
        delta=function.__globals__["_load"]("delta.py","apply_feature_change")
        namespace=delta.__globals__
        names=[name for name,value in namespace.items() if callable(value) and "context" in name and getattr(value,"__module__",None)==delta.__module__]
        if len(names)!=1:raise ValueError("Actual saved IC context builder is not uniquely identifiable")
        name=names[0];builder=namespace[name];count=[]
        def counted(*args,**kwargs):count.append(1);return builder(*args,**kwargs)
        namespace[name]=counted
        try:
            application=extractors[1].for_scene(scene)
            corrected=np.concatenate([application.transform(part) for part in np.array_split(ids,2)])
            if len(count)!=1:raise ValueError("Corrected wrapper rebuilt the actual saved context across chunks")
            if original.tobytes()!=corrected.tobytes():raise ValueError("Old/new generated outputs differ")
            if application.transform(ids[::-1])[::-1].tobytes()!=corrected.tobytes():raise ValueError("Recovery changed query-order behavior")
            if len(count)!=1:raise ValueError("Corrected warm reversal rebuilt full-scene context")
            rows.append(dict(scene_ordinal=index,queries=len(ids),context_builds=len(count),old_new_byte_equal=True,
                reversed_equal=True,output_sha256=bridge._raw(corrected),query_sha256=bridge._raw(ids)))
        finally:namespace[name]=builder
        del application,original,corrected,scene,arrays
        gc.collect()
    result=dict(status="passed",old_candidate=bridge.pin(old_path),new_candidate=bridge.pin(new_path),fixture=bridge.pin(fixture),
        generated_delta_sha256=__import__('hashlib').sha256(new.code["delta.py"].encode()).hexdigest(),
        queries=192,scenes=rows,elapsed_seconds=time.monotonic()-started,labels_read=0,learner_fits=0,api_calls=0,
        scope="Same fixed qualification queries/full observations; byte equality and canonical-cache behavior, not utility")
    bridge.write_new(output/"equality_receipt.json",result);print(json.dumps(result,indent=2));return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("old","new","fixture","output-dir"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args(argv);compare(a.old,a.new,a.fixture,a.output_dir);return 0


if __name__=="__main__":raise SystemExit(main())
