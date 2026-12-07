"""Fill an otherwise idle bounded lane with frozen target-free audit pages."""
from pathlib import Path
import json,sys,time

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json,stamp
import candidate_study_queue as study
import canonical_feature_queue as canonical

DIRECTORY=HERE/'canonical_feature'
STATUS=DIRECTORY/'EARLY_LANE_1_STATUS.json'


def read(path):return json.loads(Path(path).read_text())


def no_unclaimed_primary(pending,claims,bounded_sources):
    return set(pending)<=set(claims)|set(bounded_sources)


def isolated_queue(key):
    """Keep future ordinary lane queues and guard paths independent."""
    original=canonical.DIRECTORY
    try:
        canonical.DIRECTORY=DIRECTORY/'early_lane1'
        prepared=canonical.prepare(key,1)
    finally:canonical.DIRECTORY=original
    queue=read(prepared);jobs=[]
    for source in queue['jobs']:
        spec=read(source)
        spec['job_id']+='-early-audit-lane1'
        spec['output_root']+='_early_audit_lane1'
        destination=Path(source).with_name(Path(source).stem+'_early_audit.json')
        write_once(destination,spec);jobs.append(str(destination))
    queue.update(jobs=jobs,scope='Existing declared nonprimary feature pages, observations only; no RF or utility.')
    path=prepared.with_name('execution_queue.json');write_once(path,queue)
    (DIRECTORY/key).mkdir(parents=True,exist_ok=True)
    return path


def main():
    sealed=study.load_frozen();by_id={item['candidate_id']:item for item in sealed['candidates']}
    source=e.pin(Path(__file__))
    write_once(DIRECTORY/'EARLY_LANE_1_AMENDMENT.json',{
        'source':source,'execution_plan':e.pin(study.SEALED),
        'release':'Parent resource-only release: after lane1 primary chain finishes, prepare frozen audit sources only when every remaining primary is already owned.',
        'keys':['outcome_cases_draw02','contrast_draw03'],'maximum_extra_heavy_workers':0,
        'caps':'Unchanged three general plus two bounded lanes; lane1 uses4GiB RSS,16GiB reserve,32GiB startup,20GiB disk.',
        'nonprimary_RF_or_utility_allowed':False,'sources_policies_seeds_changed':False})
    state={'status':'waiting_for_primary_lane1','completed':[],'source':source}
    def save():state['observed_utc']=stamp();atomic_json(STATUS,state)
    def stopped():return (HERE.parent/'STOP_REQUESTED').exists() or (HERE.parent/'FEATURE_LANE_1_YIELD_REQUESTED').exists()
    save()
    chain=DIRECTORY/'LANE_1_CONTINUATION_STATUS.json'
    while read(chain)['status']!='completed':
        if stopped():state['status']='stopped_or_yielded';save();return 0
        time.sleep(5)
    for key in ('outcome_cases_draw02','contrast_draw03'):
        if study.readiness(by_id[key]) is not None:
            state['completed'].append({'candidate_id':key,'existing_preparation_reused':True});save();continue
        while True:
            if stopped():state['status']='stopped_or_yielded';save();return 0
            pending=[name for name in sealed['primary_order'] if study.readiness(by_id[name]) is None]
            claims=[path.stem for path in (HERE/'PROGRAM_PREPARATION_CLAIMS').glob('*.lock')]
            bounded=[]
            other=DIRECTORY/'LANE_2_STATUS.json'
            if other.exists():
                current=read(other)
                if current['status'] not in ('completed','failed','stopped_or_yielded'):bounded.append(current['candidate_id'])
            if no_unclaimed_primary(pending,claims,bounded):break
            state.update(status='waiting_for_primary_priority',pending_primary=pending,
                         source_claims=claims,bounded_sources=bounded);save();time.sleep(5)
        state.update(status='preparing_frozen_audit_features',candidate_id=key,pending_primary=pending,
                     source_claims=claims,bounded_sources=bounded);save()
        queue=isolated_queue(key)
        code=canonical.execute(queue)
        if code:state.update(status='failed',returncode=code);save();return code
        if stopped():state['status']='stopped_or_yielded';save();return 0
        ready=DIRECTORY/key/'TRAINING_READY.json'
        if not ready.exists():raise RuntimeError('Audit preparation ended without complete coverage.')
        state['completed'].append({'candidate_id':key,'ready':e.pin(ready)});save()
    state['status']='completed';save();return 0


if __name__=='__main__':raise SystemExit(main())
