"""Bounded five-arm frozen-artifact diagnostic using verified reference caches.

This entry point never generates LLM features, recomputes reference features,
or evaluates official-test scenes. Both paid pilot programs are retained.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

REPO=Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from experiments.semanticurban.data import CLASS_IDS,load_labels,load_scene,read_splits
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.features import BASE_COLUMNS,THOMAS_COLUMNS
from experiments.semanticurban.generated import _feature_names
from experiments.semanticurban.llmfe_adapter import DATA_SCHEMA,array_hash,execute_worker,resource_guard,write_json
from experiments.semanticurban.run_generated_validation import GENERATED_CHUNK
from experiments.semanticurban.run_specialist_pilot import confusion_metrics
from experiments.semanticurban.run_validation_scale import SETTINGS

CURRENT_SOURCE_SHA='c8ffa563b6a6bea9a785193acb35e4b3d359e25cfda5d32d2a36238cda41cb60'
CURRENT_MAPPING_SHA='287fe175837dc21082a64614e21b810005252ce3ccfa293567bddf50cffbb074'


def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def raw_hash(array): return sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def verified_cache(path,*,scene_id,full_ids,columns,block,implementation,allowed_manifests):
    """Validate the entire saved block before any row selection or copying."""
    path=Path(path).resolve()
    with np.load(path,allow_pickle=False) as archive:
        text=archive['metadata'].item()
        meta=json.loads(text)
        ids=archive['point_indices']
        matrix=archive['matrix']
        expected={'schema':'semanticurban.scene-features.v1','scene':scene_id,'block':block,
                  'columns':list(columns),'columns_sha256':sha256(canonical(list(columns)).encode()).hexdigest(),
                  'implementation':implementation,'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__},
                  'row_ids_sha256':raw_hash(np.asarray(full_ids,dtype='<i8'))}
        if any(meta.get(key)!=value for key,value in expected.items()):
            raise ValueError(f'Reference cache metadata differs: {path}')
        if text!=canonical(meta) or path.name!=f'{block}-{sha256(text.encode()).hexdigest()}.npz':
            raise ValueError('Reference cache key/canonical metadata changed.')
        if meta['sample_manifest_sha256'] not in allowed_manifests:
            raise ValueError('Reference cache belongs to an unapproved sampling manifest.')
        if not np.array_equal(ids,np.asarray(full_ids,dtype='<i8')) or np.any(ids[1:]<=ids[:-1]):
            raise ValueError('Reference full row-ID identity changed.')
        if matrix.shape!=(len(ids),len(columns)) or matrix.dtype!=np.float32 or not np.isfinite(matrix).all():
            raise ValueError('Reference full feature matrix is invalid.')
        if archive['matrix_sha256'].item()!=raw_hash(matrix):
            raise ValueError('Reference full matrix digest changed.')
        return matrix.copy(),meta,{'path':str(path),'file_sha256':file_sha256(path),'metadata_sha256':sha256(text.encode()).hexdigest(),
                                  'matrix_sha256':archive['matrix_sha256'].item(),'full_rows':len(ids),'full_width':len(columns),
                                  'sample_manifest_sha256':meta['sample_manifest_sha256']}


def gather_rows(full_ids,matrix,chosen):
    full_ids=np.asarray(full_ids,dtype=np.int64); chosen=np.asarray(chosen,dtype=np.int64)
    if len(np.unique(full_ids))!=len(full_ids) or np.any(full_ids[1:]<=full_ids[:-1]):
        raise ValueError('Source row IDs must be sorted and unique.')
    positions=np.searchsorted(full_ids,chosen)
    if len(np.unique(chosen))!=len(chosen) or np.any(positions>=len(full_ids)) or not np.array_equal(full_ids[positions],chosen):
        raise ValueError('A selected row is outside the verified source block.')
    return matrix[positions].copy(),positions


def make_plan(args):
    inputs={name:Path(getattr(args,name)).resolve() for name in ['dataset_root','selection_manifest','wide_manifest','reference_results','pilot_search','generated_source','generated_mapping']}
    for name in ['selection_manifest','wide_manifest','pilot_search']:
        if file_sha256(inputs[name])!=getattr(args,name+'_sha256'):
            raise ValueError(f'Pinned {name} changed.')
    if file_sha256(inputs['generated_source'])!=CURRENT_SOURCE_SHA or file_sha256(inputs['generated_mapping'])!=CURRENT_MAPPING_SHA:
        raise ValueError('The current four-expert source/mapping changed.')
    names=_feature_names(inputs['generated_mapping'].read_bytes())
    selected=json.loads(inputs['selection_manifest'].read_text()); wide=json.loads(inputs['wide_manifest'].read_text())
    splits=read_splits(inputs['dataset_root'])
    if len(selected['fit'])!=12 or len(selected['score'])!=15 or {r['scene_id'] for r in selected['score']}!=set(splits['val']):
        raise ValueError('This diagnostic requires the original12 fit and all15 validation scenes.')
    validation_path=inputs['reference_results']/'validation.json'
    if file_sha256(validation_path)!=args.reference_validation_sha256:
        raise ValueError('The reference validation receipt changed.')
    validation=json.loads(validation_path.read_text())
    score_receipts={record['scene_id']:record for record in validation['by_scene']}
    wide_lookup={(role,record['scene_id']):record for role in ['fit','score'] for record in wide[role]}
    allowed={args.selection_manifest_sha256,args.wide_manifest_sha256}
    specialist_impl={'features_sha256':file_sha256(Path(__file__).with_name('features.py'))}
    generated_impl={'source_sha256':CURRENT_SOURCE_SHA,'mapping_sha256':CURRENT_MAPPING_SHA,
                    'adapter_sha256':file_sha256(Path(__file__).with_name('generated.py')),'query_chunk':GENERATED_CHUNK}
    records=[]
    for role,split in [('fit','train'),('score','val')]:
        for record in selected[role]:
            name=record['scene_id']; full_ids=record['point_indices']
            if name not in splits[split] or wide_lookup[(role,name)]['point_indices']!=full_ids:
                raise ValueError('Reference manifests do not preserve the same admitted full IDs.')
            receipt=json.loads((inputs['reference_results']/f'fit_{name}.json').read_text()) if role=='fit' else score_receipts[name]
            specialist_path=Path(receipt['cache']['base_plus_thomas']['path']).resolve()
            generated_path=Path(receipt['cache']['base_plus_generated']['path']).resolve()
            if not all(path.is_relative_to(inputs['dataset_root']) for path in [specialist_path,generated_path]):
                raise ValueError('Reference cache is outside the pinned dataset tree.')
            specialist,meta,cache1=verified_cache(specialist_path,scene_id=name,full_ids=full_ids,columns=BASE_COLUMNS+THOMAS_COLUMNS,block='base-thomas',implementation=specialist_impl,allowed_manifests=allowed)
            generated,meta2,cache2=verified_cache(generated_path,scene_id=name,full_ids=full_ids,columns=names,block='generated',implementation=generated_impl,allowed_manifests=allowed)
            if meta['observation_arrays']!=meta2['observation_arrays']:
                raise ValueError('Reference feature blocks used different observations.')
            scene=load_scene(inputs['dataset_root'],name)
            for field,array in [('xyz',scene.xyz),('rgb',scene.rgb),('intensity',scene.intensity)]:
                if {'shape':list(array.shape),'dtype':array.dtype.str}!={key:meta['observation_arrays'][field][key] for key in ['shape','dtype']}:
                    raise ValueError('Observed array header differs from the verified cache.')
            if len(full_ids)<args.points_per_scene: raise ValueError('Insufficient admitted query IDs.')
            seed=int.from_bytes(sha256(f'{args.seed}:{role}:{name}'.encode()).digest()[:8],'big')
            ids=np.sort(np.random.default_rng(seed).choice(np.asarray(full_ids,dtype=np.int64),args.points_per_scene,replace=False))
            _,positions=gather_rows(full_ids,specialist,ids)
            records.append({'role':role,'scene_id':name,'context_points':len(scene.xyz),
                            'observation_bytes':sum(array.nbytes for array in [scene.xyz,scene.rgb,scene.intensity]),
                            'point_indices':ids.tolist(),'gather_positions':positions.tolist(),'full_point_indices_sha256':raw_hash(np.asarray(full_ids,dtype='<i8')),
                            'observations':meta['observation_arrays'],'specialist_cache':cache1,'generated_cache':cache2})
    pilot=json.loads(inputs['pilot_search'].read_text())
    peers=[]
    for attempt in [2,3]:
        row=next(row for row in pilot['attempts'] if row['attempt']==attempt)
        source=Path(row['source']).resolve()
        if row['status']!='passed' or file_sha256(source)!=row['source_sha256']:
            raise ValueError('A frozen actual paid peer program changed or did not qualify.')
        peers.append({'arm':f'llmfe_proposal_{attempt-1}','pilot_attempt':attempt,'source':str(source),'sha256':row['source_sha256'],'width':row['response']['new_columns']})
    return {'scope':'bounded frozen five-arm diagnostic; no API, reference feature recomputation or official-test use',
            'inputs':{key:str(value) for key,value in inputs.items()},'source_hashes':{name:getattr(args,name+'_sha256') for name in ['selection_manifest','wide_manifest','pilot_search']},
            'seed':args.seed,'points_per_scene':args.points_per_scene,'selection_rule':'all original12 representative fit and all15 validation scenes; seed155 per-role/scene sampling from existing admitted IDs, without target values',
            'records':records,'fit_points':12*args.points_per_scene,'score_points':15*args.points_per_scene,'total_context_points':sum(record['context_points'] for record in records),
            'max_context_working_estimate_bytes':6*max(record['observation_bytes'] for record in records),'peers':peers,
            'generated_columns':list(names),'learner':SETTINGS,'worker_timeout_seconds':args.worker_timeout_seconds,'worker_memory_gib':args.worker_memory_gib,
            'memory_headroom':resource_guard(int(args.worker_memory_gib*2**30)),'expected_bound_seconds':2*args.worker_timeout_seconds+60,
            'source_current_generated':CURRENT_SOURCE_SHA,'source_current_mapping':CURRENT_MAPPING_SHA}


def prepare_cached(plan,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    original=json.loads(Path(plan['inputs']['selection_manifest']).read_text())
    lookup={(role,row['scene_id']):row for role in ['fit','score'] for row in original[role]}
    selection={'schema':'semanticurban.llmfe.selection.v1','dataset_root':plan['inputs']['dataset_root'],'source_manifest':plan['inputs']['selection_manifest'],
               'source_manifest_sha256':plan['source_hashes']['selection_manifest'],'selection_rule':plan['selection_rule'],'seed':plan['seed'],'points_per_scene':plan['points_per_scene'],
               'scenes':[{key:record[key] for key in ['role','scene_id','context_points','observation_bytes','point_indices']} for record in plan['records']],'held_out_test_used':False}
    records=[]
    for index,record in enumerate(plan['records']):
        full_ids=lookup[(record['role'],record['scene_id'])]['point_indices']
        gathered={}
        for block,columns,impl in [('specialist',BASE_COLUMNS+THOMAS_COLUMNS,{'features_sha256':file_sha256(Path(__file__).with_name('features.py'))}),
                                  ('generated',plan['generated_columns'],{'source_sha256':CURRENT_SOURCE_SHA,'mapping_sha256':CURRENT_MAPPING_SHA,'adapter_sha256':file_sha256(Path(__file__).with_name('generated.py')),'query_chunk':GENERATED_CHUNK})]:
            receipt=record[f'{block}_cache']; path=Path(receipt['path'])
            if file_sha256(path)!=receipt['file_sha256']: raise ValueError('Verified reference cache changed after planning.')
            matrix,_,_=verified_cache(path,scene_id=record['scene_id'],full_ids=full_ids,columns=columns,block='base-thomas' if block=='specialist' else 'generated',implementation=impl,allowed_manifests=set(plan['source_hashes'][name] for name in ['selection_manifest','wide_manifest']))
            gathered[block],positions=gather_rows(full_ids,matrix,record['point_indices'])
            if positions.tolist()!=record['gather_positions']: raise ValueError('Explicit row gathering changed.')
        scene=load_scene(plan['inputs']['dataset_root'],record['scene_id'])
        ids=np.asarray(record['point_indices'],dtype=np.int64)
        labels=load_labels(plan['inputs']['dataset_root'],scene)[ids]
        if np.any(labels==0): raise ValueError('An admitted query label became ignored.')
        path=output/f'{index:03d}-{record["scene_id"]}.npz'
        np.savez(path,base=gathered['specialist'][:,:len(BASE_COLUMNS)],thomas=gathered['specialist'],generated=gathered['generated'],query_indices=ids,labels=labels)
        records.append({**record,'prepared_path':str(path.resolve()),'prepared_sha256':file_sha256(path),'selected_label_sha256':array_hash(labels)})
    document={'schema':DATA_SCHEMA,'selection':selection,'selection_sha256':sha256(json.dumps(selection,sort_keys=True).encode()).hexdigest(),
              'records':records,'base_columns':list(BASE_COLUMNS),'base_implementation':{'features_sha256':file_sha256(Path(__file__).with_name('features.py')),'mode':'verified-full-cache-prefix-gather'},'reference_features_recomputed':False}
    path=output/'prepared.json'; write_json(path,document); return path.resolve()


def metrics(truth,predictions):
    result=confusion_metrics(confusion_matrix(truth,predictions,labels=CLASS_IDS))
    info=list(result['per_class'].values()); present=[item['iou'] or 0. for item in info if item['support']>0]
    result['miou23_absent_zero']=float(np.mean([item['iou'] or 0. for item in info]))
    result['miou_positive_gt_classes']=float(np.mean(present))
    result['positive_gt_class_ids']=[class_id for class_id,item in result['per_class'].items() if item['support']>0]
    return result


def score_references(prepared_path,output):
    data=json.loads(Path(prepared_path).read_text()); pages=[]
    for record in data['records']:
        if file_sha256(record['prepared_path'])!=record['prepared_sha256']: raise ValueError('Prepared reference changed.')
        with np.load(record['prepared_path'],allow_pickle=False) as page:
            pages.append((record,{key:page[key].copy() for key in ['base','thomas','generated','labels']}))
    result={}
    for arm in ['base','base_plus_thomas','base_plus_generated']:
        def matrix(page): return page['base'] if arm=='base' else page['thomas'] if arm=='base_plus_thomas' else np.column_stack([page['base'],page['generated']])
        x=np.vstack([matrix(page) for record,page in pages if record['role']=='fit']); y=np.concatenate([page['labels'] for record,page in pages if record['role']=='fit'])
        score_x=np.vstack([matrix(page) for record,page in pages if record['role']=='score']); truth=np.concatenate([page['labels'] for record,page in pages if record['role']=='score'])
        started=perf_counter(); forest=RandomForestClassifier(**SETTINGS).fit(x,y); fit_seconds=perf_counter()-started
        predicted=forest.predict(score_x)
        model=output/f'{arm}.joblib'; prediction=output/f'{arm}-predictions.npy'
        joblib.dump(forest,model,compress=0); np.save(prediction,predicted,allow_pickle=False)
        result[arm]={'metrics':metrics(truth,predicted),'width':x.shape[1],'fit_seconds':fit_seconds,
                     'forest':{'path':str(model),'sha256':file_sha256(model)},'predictions':{'path':str(prediction),'sha256':file_sha256(prediction)}}
    return result


def run(plan,output):
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    started=perf_counter(); write_json(output/'plan.json',plan)
    gate=resource_guard(int(plan['worker_memory_gib']*2**30))
    if not gate['can_start']:
        result={'status':'resource_deferred','stage':'before_prepare','resources':gate}; write_json(output/'result.json',result); return result
    prepared=prepare_cached(plan,output/'prepared'); preparation_seconds=perf_counter()-started
    executions={}
    for peer in plan['peers']:
        request={'prepared':str(prepared),'prepared_sha256':file_sha256(prepared),'candidate_source':peer['source'],'candidate_sha256':peer['sha256'],'max_new_columns':peer['width']}
        executions[peer['arm']]=execute_worker(request,output/peer['arm'],timeout_seconds=plan['worker_timeout_seconds'],memory_limit_bytes=int(plan['worker_memory_gib']*2**30))
        if executions[peer['arm']]['status']!='passed':
            result={'status':'bounded_path_incomplete','prepared':str(prepared),'executions':executions,'elapsed_seconds':perf_counter()-started}
            write_json(output/'result.json',result); return result
    if not resource_guard(int(plan['worker_memory_gib']*2**30))['can_start']:
        result={'status':'resource_deferred','stage':'before_reference_fits','prepared':str(prepared),'executions':executions}; write_json(output/'result.json',result); return result
    arms=score_references(prepared,output)
    document=json.loads(prepared.read_text()); truth=np.concatenate([np.load(record['prepared_path'],allow_pickle=False)['labels'] for record in document['records'] if record['role']=='score'])
    fit_support=np.bincount(np.concatenate([np.load(record['prepared_path'],allow_pickle=False)['labels'] for record in document['records'] if record['role']=='fit']),minlength=24)[1:].tolist()
    for peer in plan['peers']:
        response=executions[peer['arm']]['response']; predicted=np.load(response['predictions']['path'],allow_pickle=False)
        arms[peer['arm']]={'metrics':metrics(truth,predicted),'width':len(BASE_COLUMNS)+peer['width'],'fit_seconds':response['timings']['fit_seconds'],
                           'forest':response['forest'],'predictions':response['predictions'],'frozen_source':peer}
    by_scene=[]; offset=0
    for record in document['records']:
        if record['role']!='score': continue
        count=len(record['point_indices']); labels=truth[offset:offset+count]
        by_scene.append({'scene_id':record['scene_id'],'queries':count,'arms':{name:metrics(labels,np.load(arm['predictions']['path'],allow_pickle=False)[offset:offset+count]) for name,arm in arms.items()}})
        offset+=count
    result={'status':'completed','scope':plan['scope'],'plan':str(output/'plan.json'),'prepared':str(prepared),'prepared_sha256':file_sha256(prepared),
            'fit_points':plan['fit_points'],'score_points':plan['score_points'],'fit_class_support':fit_support,'score_class_support':np.bincount(truth,minlength=24)[1:].tolist(),
            'learner_settings':SETTINGS,'arms':arms,'by_scene':by_scene,'executions':executions,'preparation_seconds':preparation_seconds,'elapsed_seconds':perf_counter()-started,
            'metric_conventions':{'primary':'all23 class IoUs; absent classes contribute zero','sensitivity':'pooled positive-ground-truth class macro; same class set in every arm','per_scene':'same two explicit conventions; no averaging scenes to reproduce pooled macro'},
            'reference_features_recomputed':False,'new_api_calls':0,'official_test_used':False,
            'versions':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'source_sha256':file_sha256(Path(__file__))}
    write_json(output/'result.json',result); return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--selection-manifest',type=Path,required=True)
    parser.add_argument('--wide-manifest',type=Path,required=True)
    parser.add_argument('--reference-results',type=Path,required=True)
    parser.add_argument('--pilot-search',type=Path,required=True)
    parser.add_argument('--generated-source',type=Path,required=True)
    parser.add_argument('--generated-mapping',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--selection-manifest-sha256',required=True)
    parser.add_argument('--wide-manifest-sha256',required=True)
    parser.add_argument('--reference-validation-sha256',required=True)
    parser.add_argument('--pilot-search-sha256',required=True)
    parser.add_argument('--points-per-scene',type=int,default=256); parser.add_argument('--seed',type=int,default=155)
    parser.add_argument('--worker-timeout-seconds',type=float,default=120); parser.add_argument('--worker-memory-gib',type=float,default=3)
    mode=parser.add_mutually_exclusive_group(); mode.add_argument('--plan',action='store_true'); mode.add_argument('--run',action='store_true')
    args=parser.parse_args(); plan=make_plan(args)
    if not args.run: print(json.dumps(plan,indent=2)); return
    result=run(plan,args.output_dir); print(json.dumps({'status':result['status'],'result':str(args.output_dir/'result.json')}))


if __name__=='__main__': main()
