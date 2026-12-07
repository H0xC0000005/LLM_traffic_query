"""Two scheduling-only, bounded feature lanes for immutable corrected programs."""
from pathlib import Path
import argparse
import json
import sys
import time
from datetime import datetime,timezone

import psutil

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json,resolve_spec,resources,run,stamp
from source_preparation_claim import source_claim

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
DIRECTORY=HERE/'canonical_feature'
STOP=STUDY/'STOP_REQUESTED'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def active_lanes():
    result=[]
    for lane in (1,2):
        path=DIRECTORY/f'LANE_{lane}_STATUS.json'
        if not path.exists():continue
        state=read(path)
        guard_path=state.get('active_guard')
        if guard_path and Path(guard_path).exists():
            guard=read(guard_path)
            if guard.get('status')=='running':
                # The guard observes its child in its own process context.
                # Windows sandbox boundaries may deny cross-context psutil
                # inspection; use its fresh durable observation, fail closed
                # for the extra lane when no current RSS observation exists.
                progress_path=Path(guard_path).with_name('progress.json')
                progress=read(progress_path) if progress_path.exists() else None
                fresh=bool(progress and (datetime.now(timezone.utc)-datetime.fromisoformat(progress['observed_utc'])).total_seconds()<=30)
                snapshot=progress if fresh else {'tree_rss_gib':1e9,'observer_pending':True}
                result.append({'lane':lane,'candidate_id':state['candidate_id'],'guard':guard_path,
                               'pid':guard['pid'],'resources':snapshot})
    return result


def permitted(lane,key,snapshot,other_lanes):
    if snapshot['available_gib']<32 or snapshot['free_disk_gib']<20:return False
    if any(row['candidate_id']==key for row in other_lanes):
        raise ValueError('Feature lanes cannot write the same program/page keys.')
    if lane==2 and (snapshot['host_cpu_percent']>=60 or any(row['resources']['tree_rss_gib']>1 for row in other_lanes)):
        return False
    return True


def prepare(key,lane):
    plan_path=ROOT/'launch_runs'/'laststand_urban'/'corrected'/key/'plan.json'
    plan=evaluate.load_plan(plan_path)
    if len(plan['arms'])!=1:raise ValueError('One canonical corrected arm required.')
    arm=plan['arms'][0]
    manifest=read(evaluate.checked(plan['manifest']))
    if len(manifest['fit'])!=105 or sum(len(r['point_indices']) for r in manifest['fit'])!=1680000:
        raise ValueError('Changed training cohort.')
    output=DIRECTORY/key
    (output/'windows').mkdir(parents=True,exist_ok=True)
    (output/'jobs').mkdir(exist_ok=True)
    jobs=[]
    for start in range(0,105,5):
        stop=min(105,start+5)
        label=f'{key}_corrected_window{start:03d}_{stop:03d}_bounded{lane}'
        spec={'cwd':str(ROOT),'stop_file':str(STOP),
              'env':{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'},
              'limits':{'max_tree_rss_gib':4,'min_available_gib':16,'startup_available_gib':32,
                        'min_free_disk_gib':20,'wall_seconds':18000,'poll_seconds':1,'progress_seconds':10},
              'job_id':'urban-'+label.replace('_','-'),
              'output_root':str(ROOT/'launch_runs'/'laststand_urban'/'guards'/label),
              'argv':[sys.executable,str(HERE/'reference_window.py'),'--plan',str(plan_path),'--arm',arm['id'],
                      '--role','fit','--start',str(start),'--stop',str(stop),
                      '--receipt',str(output/'windows'/f'{start:03d}_{stop:03d}.json')]}
        destination=output/'jobs'/f'{start:03d}_{stop:03d}.json'
        write_once(destination,spec);jobs.append(str(destination))
    queue={'schema':'laststand.canonical-feature-queue.v1','candidate_id':key,'lane':lane,
           'plan':evaluate.pin(plan_path),'arm':arm['id'],'source':arm['source_record'],'mapping':arm['mapping_record'],
           'feature_id':arm['feature_id'],'manifest':plan['manifest'],'jobs':jobs,
           'stop_file':str(STOP),'yield_file':str(STUDY/f'FEATURE_LANE_{lane}_YIELD_REQUESTED'),
           'source_pin':evaluate.pin(Path(__file__)),'no_labels':True,'learner_fits':0,'api_calls':0,
           'maximum_general_workers':3,'maximum_feature_only_workers':2,
           'resource_amendment':'Both feature lanes startup32GiB,RSS4GiB,reserve16GiB,disk20GiB; lane2 CPU<60 and existing feature RSS<=1GiB.'}
    path=output/'queue.json';write_once(path,queue)
    print(json.dumps({'queue':str(path),'lane':lane,'candidate_id':key}),flush=True)
    return path


def finalize(queue):
    plan=evaluate.load_plan(evaluate.checked(queue['plan']))
    rows=[];receipts=[];seconds=0
    for path in queue['jobs']:
        spec=read(path);guard_path=Path(spec['output_root'])/'guard.json'
        guard=read(guard_path)
        if guard['status']!='completed' or guard.get('breach') or guard['spec']!=resolve_spec(spec):
            raise ValueError('Canonical feature window is not complete.')
        receipt_path=Path(spec['argv'][spec['argv'].index('--receipt')+1]);receipt=read(receipt_path)
        if receipt['plan_id']!=plan['plan_id'] or receipt['role']!='fit':raise ValueError('Wrong feature window.')
        rows.extend(receipt['scenes']);seconds+=guard['elapsed_seconds']
        receipts.append({'window':evaluate.pin(receipt_path),'guard':evaluate.pin(guard_path)})
    manifest=read(evaluate.checked(plan['manifest']))
    if [(row['scene_id'],row['points']) for row in rows]!=[(r['scene_id'],len(r['point_indices'])) for r in manifest['fit']]:
        raise ValueError('Canonical feature coverage/order does not match the cohort.')
    result={'status':'completed','candidate_id':queue['candidate_id'],'plan':queue['plan'],'arm':queue['arm'],
            'source':queue['source'],'mapping':queue['mapping'],'feature_id':queue['feature_id'],
            'manifest':plan['manifest'],'training_scenes':105,'training_queries':1680000,
            'guard_seconds':seconds,'feature_seconds':sum(r['features']['seconds'] for r in rows),
            'feature_cache_hits':sum(r['features']['hit'] for r in rows),
            'labels_opened':False,'learner_fits':0,'utility_obtained':False,'windows':receipts}
    write_once(DIRECTORY/queue['candidate_id']/'TRAINING_READY.json',result)
    print(json.dumps({'status':'training_ready','candidate_id':queue['candidate_id'],'guard_seconds':seconds}),flush=True)


def execute(queue_path):
    queue=read(queue_path)
    def stop():return STOP.exists() or Path(queue['yield_file']).exists()
    with source_claim(HERE/'PROGRAM_PREPARATION_CLAIMS',queue['candidate_id'],f'bounded-feature-lane-{queue["lane"]}',stop=stop) as claim:
        if claim is None:return 0
        ready=DIRECTORY/queue['candidate_id']/'TRAINING_READY.json'
        if ready.exists():
            proof=read(ready)
            if proof['plan']!=queue['plan'] or proof['arm']!=queue['arm']:raise ValueError('Different ready source.')
            return 0
        return execute_owned(queue_path)


def execute_owned(queue_path):
    queue=read(queue_path);evaluate.checked(queue['plan'])
    source=queue['source_pin']
    if evaluate.file_sha256(Path(__file__))!=source['sha256']:
        amendment=read(DIRECTORY/'HELPER_CLAIM_AMENDMENT_002.json')
        if source['sha256'] not in amendment['compatible_prior_source_sha256s'] or amendment['new_source']!=evaluate.pin(Path(__file__)):
            raise ValueError('Feature scheduling source has an unrecorded change.')
        for archived in amendment['archived_sources']:evaluate.checked(archived)
    lane=queue['lane'];key=queue['candidate_id'];status_path=DIRECTORY/f'LANE_{lane}_STATUS.json'
    state={'schema':'laststand.canonical-feature-lane.v1','status':'starting','candidate_id':key,'lane':lane,
           'queue':evaluate.pin(queue_path),'completed_windows':0,'active_guard':None}
    def save():
        state['observed_utc']=stamp();atomic_json(status_path,state)
        atomic_json(DIRECTORY/key/'STATUS.json',state)
    def stop():return STOP.exists() or Path(queue['yield_file']).exists()
    for index,path in enumerate(queue['jobs']):
        if stop():state['status']='stopped_or_yielded';save();return 0
        spec=read(path);guard_path=Path(spec['output_root'])/'guard.json'
        if guard_path.exists():
            old=read(guard_path)
            if old['status']!='completed' or old['spec']!=resolve_spec(spec):
                raise RuntimeError('Incomplete window guard is retained; explicit recovery required.')
        else:
            while True:
                others=[row for row in active_lanes() if row['lane']!=lane]
                snapshot=resources();snapshot['host_cpu_percent']=psutil.cpu_percent(interval=0.2)
                if permitted(lane,key,snapshot,others):break
                state.update(status='waiting_for_resources',active_guard=None,resources=snapshot,other_lanes=others);save()
                if stop():state['status']='stopped_or_yielded';save();return 0
                time.sleep(5)
            state.update(status='running',active_guard=str(guard_path),resources_at_start=snapshot,other_lanes_at_start=others)
            save();code=run(spec)
            if code:state.update(status='failed',returncode=code);save();return code
        state.update(completed_windows=index+1,active_guard=None);save()
    finalize(queue);state['status']='completed';save();return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run'))
    parser.add_argument('--key',required=True);parser.add_argument('--lane',required=True,type=int,choices=(1,2))
    args=parser.parse_args()
    path=DIRECTORY/args.key/'queue.json'
    if args.stage=='prepare':prepare(args.key,args.lane);return 0
    if read(path)['lane']!=args.lane:raise ValueError('Wrong lane.')
    return execute(path)


if __name__=='__main__':raise SystemExit(main())
