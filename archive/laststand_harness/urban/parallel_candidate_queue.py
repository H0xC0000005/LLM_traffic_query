"""Lease-bounded parallel execution of the same frozen 48 candidate fits.

Preparation/testing does not activate this queue. Activation requires a saved
serial-supervisor release, and extra workers require a later resource lease.
"""
from pathlib import Path
from contextlib import contextmanager
import argparse,json,os,subprocess,sys,time,uuid

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json,stamp
import candidate_study_queue as serial

DIRECTORY=HERE/'parallel_candidates'
CLAIMS=DIRECTORY/'model_claims'
PLAN=DIRECTORY/'PLAN.json'
LEASE=DIRECTORY/'RESOURCE_LEASE.json'
ACTIVATION=DIRECTORY/'SERIAL_SUPERVISOR_RELEASED.json'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def token_claim(path,owner):
    """Fail closed on a duplicate owner; never infer death from psutil."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    record={'owner':owner,'token':uuid.uuid4().hex,'pid':os.getpid(),'created_utc':stamp()}
    with path.open('x',encoding='utf-8') as stream:
        json.dump(record,stream);stream.flush();os.fsync(stream.fileno())
    return record


def release_claim(path,token):
    path=Path(path)
    if read(path)['token']!=token:raise RuntimeError('Claim token changed; preserve ownership evidence.')
    path.unlink()


def guards_for(item,seed):
    return [ROOT/'launch_runs/laststand_urban/candidate_guards'/item['candidate_id']/f'seed-{seed}'/stage/'guard.json'
            for stage in ('fit','score')]


def reclaim_after_observed_exit(path,token,guard_paths,exit_observed,expected_pid):
    """Reclaim only an observed dead supervisor with no running/failed guard.

    A stale timestamp or invisible PID is insufficient. A child guard marked
    running can outlive a crashed supervisor, so that claim remains blocked.
    Completed fits can resume directly into scoring without another RF fit.
    """
    if not exit_observed:raise RuntimeError('A saved, observed worker exit is required.')
    owner=read(path)
    if owner['token']!=token or owner['pid']!=expected_pid:
        raise RuntimeError('The observed exited process did not own this claim.')
    evidence=[]
    for guard_path in guard_paths:
        guard_path=Path(guard_path)
        if not guard_path.exists():continue
        guard=read(guard_path)
        if guard.get('status')!='completed' or guard.get('breach'):
            raise RuntimeError('A running, failed or breached guard cannot be automatically reclaimed.')
        evidence.append(e.pin(guard_path))
    record={'claim':e.pin(path),'exit_observed_by_parent':True,'completed_guard_evidence':evidence,
            'repeated_RF_fits':0,'reason':'No guard started, or every started guard completed before the observed supervisor exit.'}
    release_claim(path,token)
    return record


def phase_tasks(sealed,schedule,outcomes,ready):
    """One shared scientific barrier for all workers; outcomes keyed by ID/seed."""
    primary=sealed['primary_order']
    if any((key,155) not in outcomes for key in primary):
        return 'primary155',[(key,155) for key in primary if (key,155) not in outcomes and key in ready],None
    primary_scores={key:outcomes[(key,155)] for key in primary}
    winners=serial.select_pairs(schedule,primary_scores)
    selected=sorted({row['selected_candidate_id'] for row in winners})
    missing=[(key,seed) for key in selected for seed in (156,157,158) if (key,seed) not in outcomes]
    if missing:return 'selected_confirmations156-158',missing,winners
    all_pairs=[(item['candidate_id'],seed) for item in sealed['candidates'] for seed in sealed['seeds']]
    missing=[pair for pair in all_pairs if pair not in outcomes]
    if missing:return 'remaining_all_bank_audit',[pair for pair in missing if pair[0] in ready],winners
    return 'completed',[],winners


def prepare():
    sealed=serial.load_frozen()
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    write_once(PLAN,{'schema':'laststand.parallel-candidate-plan.v1','source':e.pin(Path(__file__)),
        'execution_plan':e.pin(serial.SEALED),'serial_helper':e.pin(HERE/'candidate_study_queue.py'),
        'same48fits':True,'phase_order':sealed['phase_order'],'maximum_permitted_owned_general_workers':3,
        'default_owned_general_workers':1,'requires_serial_release':str(ACTIVATION),
        'crash_policy':'No PID/staleness inference. Reclaim only after parent-observed worker exit and all started guards completed; failed/running guards require explicit recovery.'})
    if not LEASE.exists():write_once(LEASE,{'maximum_general_workers':1,'release':'Existing single Urban general slot only; no peer capacity reassigned.'})
    print(json.dumps({'prepared':str(PLAN),'lease':read(LEASE),'activated':ACTIVATION.exists()}))


def model_worker(task_path):
    task=read(task_path);parallel=read(PLAN);sealed=read(e.checked(parallel['execution_plan']))
    e.checked(parallel['serial_helper'])
    item=next(i for i in sealed['candidates'] if i['candidate_id']==task['candidate_id'])
    seed=task['seed']
    if seed not in sealed['seeds']:raise ValueError('Undeclared seed.')
    key=f'{item["candidate_id"]}-seed{seed}'
    claim_path=CLAIMS/(key+'.lock')
    try:claim=token_claim(claim_path,key)
    except FileExistsError:
        atomic_json(Path(task['status']),{'status':'blocked_duplicate_claim','candidate_id':item['candidate_id'],'seed':seed})
        return 87
    try:
        serial.STATE=Path(task['status'])
        state={'schema':'laststand.parallel-candidate-worker.v1','status':'starting','task':e.pin(task_path),
               'candidate_id':item['candidate_id'],'seed':seed,'limits':sealed['guard_limits'],'claim':claim}
        serial.save(state)
        result=serial.execute(item,seed,state)
        if not result:
            state['status']='stopped_or_yielded';serial.save(state);return 75
        state.update(status='completed',outcome=serial.completed_score(item,seed));serial.save(state);return 0
    finally:release_claim(claim_path,claim['token'])


def outcomes_for(sealed):
    result={}
    for item in sealed['candidates']:
        for seed in sealed['seeds']:
            score=serial.completed_score(item,seed)
            if score is not None:
                guards=guards_for(item,seed)
                if not all(path.exists() and read(path).get('status')=='completed' and not read(path).get('breach') for path in guards):
                    continue
                result[(item['candidate_id'],seed)]=score
    return result


def freeze_policy_paths(sealed,schedule,outcomes,winners,phase):
    if winners is None:return
    primary={key:outcomes[(key,155)] for key in sealed['primary_order']}
    winner_path=serial.EXECUTION/'PAIR_WINNERS.json'
    write_once(winner_path,{'schema':'laststand.pair-winners.v1','execution_plan':e.pin(serial.SEALED),
                           'selection_metric':'seed155 pooled.miou23','exact_tie_rule':'lexical candidate_id',
                           'primary_outcomes':list(primary.values()),'winners':winners,
                           'confirmation_outcomes_used':False,'audit_outcomes_used':False})
    if phase in ('remaining_all_bank_audit','completed'):
        selected=sorted({row['selected_candidate_id'] for row in winners})
        write_once(serial.EXECUTION/'POLICY_PATHS_COMPLETE.json',{'status':'completed','winner_freeze':e.pin(winner_path),
                  'confirmations':[outcomes[(key,seed)] for key in selected for seed in (156,157,158)]})


def _lease():
    value=read(LEASE)['maximum_general_workers']
    if type(value) is not int or not 1<=value<=3:raise ValueError('Unapproved general-worker lease.')
    return value


def coordinator():
    plan=read(PLAN);e.checked(plan['source']);e.checked(plan['serial_helper']);e.checked(plan['execution_plan'])
    release=read(ACTIVATION)
    old=read(e.checked(release['old_supervisor_state']))
    if old['status']!='stopped_or_yielded' or not release['all_old_guarded_work_terminal']:
        raise RuntimeError('The serial supervisor has not released its worker at a durable boundary.')
    sealed=serial.load_frozen();schedule=read(e.checked(sealed['schedule']))
    by_id={item['candidate_id']:item for item in sealed['candidates']}
    claim_path=DIRECTORY/'COORDINATOR.lock';claim=token_claim(claim_path,'parallel-candidate-coordinator')
    active={};counter=0;failure=None
    state={'schema':'laststand.parallel-candidate-execution.v1','status':'starting','execution_plan':e.pin(serial.SEALED),
           'parallel_plan':e.pin(PLAN),'completed':[],'limits':sealed['guard_limits'],'active_workers':[]}
    serial.EXECUTION.mkdir(parents=True,exist_ok=True)
    def save():
        state.update(observed_utc=stamp(),active_workers=[{'kind':row['kind'],'candidate_id':row['key'],
                     'seed':row.get('seed'),'pid':row['process'].pid,'task':row['task']} for row in active.values()])
        state['active']=state['active_workers'][0] if state['active_workers'] else None
        atomic_json(serial.STATE,state)
        atomic_json(DIRECTORY/'STATUS.json',state)
    try:
        while True:
            for identity,row in list(active.items()):
                code=row['process'].poll()
                if code is None:continue
                row['stdout'].close();row['stderr'].close()
                if code not in (0,75):
                    if row['kind']=='model':
                        key=f'{row["key"]}-seed{row["seed"]}';path=CLAIMS/(key+'.lock')
                        if path.exists():
                            try:
                                reclaim=reclaim_after_observed_exit(path,read(path)['token'],guards_for(by_id[row['key']],row['seed']),True,row['process'].pid)
                                write_once(Path(row['directory'])/'RECLAIM_AFTER_EXIT.json',reclaim)
                            except RuntimeError as error:failure={'task':row['task'],'returncode':code,'claim_recovery_blocked':str(error)}
                        # No RF is repeated automatically. If no guard started,
                        # or fit completed before the crash, a future explicit
                        # coordinator resume can safely use the same job.
                    failure=failure or {'task':row['task'],'returncode':code,'outputs_preserved':True}
                del active[identity]
            outcomes=outcomes_for(sealed)
            ready={key for key,item in by_id.items() if serial.readiness(item) is not None}
            phase,tasks,winners=phase_tasks(sealed,schedule,outcomes,ready)
            freeze_policy_paths(sealed,schedule,outcomes,winners,phase)
            state.update(phase=phase,completed=list(outcomes.values()),pending_count=48-len(outcomes),
                         maximum_owned_general_workers=_lease())
            if failure:
                state.update(status='waiting_for_active_workers_after_failure',failure=failure)
                save()
                if not active:state['status']='failed';save();return 1
            elif serial.stopped():
                state['status']='graceful_stop_pending';save()
                if not active:state['status']='stopped_or_yielded';save();return 0
            elif phase=='completed':
                if active:
                    state['status']='reaping_completed_workers';save();time.sleep(2);continue
                state['status']='completed';save()
                if not (serial.EXECUTION/'COMPLETION.json').exists():write_once(serial.EXECUTION/'COMPLETION.json',state)
                return 0
            else:
                active_models={(row['key'],row.get('seed')) for row in active.values() if row['kind']=='model'}
                task=next((pair for pair in tasks if pair not in active_models),None)
                if len(active)<_lease() and task is not None:
                    key,seed=task;kind='model'
                elif len(active)<_lease() and phase=='primary155':
                    busy={row['key'] for row in active.values()}
                    for lane in (1,2):
                        path=HERE/'canonical_feature'/f'LANE_{lane}_STATUS.json'
                        if path.exists():
                            row=read(path)
                            if row['status'] not in ('completed','failed','stopped_or_yielded'):busy.add(row['candidate_id'])
                    preferred=['outcome_cases_draw03','semantic_cases_draw03','ordinary_draw03']+sealed['primary_order']
                    key=next((key for key in dict.fromkeys(preferred) if key not in ready and key not in busy
                              and not (HERE/'PROGRAM_PREPARATION_CLAIMS'/(key+'.lock')).exists()),None)
                    kind='prep';seed=None
                else:key=None
                if key is not None:
                    counter+=1;directory=DIRECTORY/'workers'/f'{counter:04d}-{kind}-{key}'
                    while directory.exists():
                        counter+=1;directory=DIRECTORY/'workers'/f'{counter:04d}-{kind}-{key}'
                    directory.mkdir(parents=True)
                    task_path=directory/'task.json'
                    record={'kind':kind,'candidate_id':key,'seed':seed,'status':str(directory/'STATUS.json')}
                    write_once(task_path,record)
                    argv=([sys.executable,str(Path(__file__)),'worker',str(task_path)] if kind=='model'
                          else [sys.executable,str(HERE/'general_feature_window.py'),'--key',key])
                    stdout=(directory/'worker.stdout.log').open('wb');stderr=(directory/'worker.stderr.log').open('wb')
                    flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
                    environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
                    child=subprocess.Popen(argv,cwd=ROOT,env=environment,stdout=stdout,stderr=stderr,creationflags=flags)
                    active[(kind,key,seed)]={'kind':kind,'key':key,'seed':seed,'task':str(task_path),
                        'directory':str(directory),'process':child,'stdout':stdout,'stderr':stderr}
                    write_once(directory/'START.json',{'argv':argv,'pid':child.pid,'started_utc':stamp(),
                                                      'lease':e.pin(LEASE),'lease_snapshot':read(LEASE)})
                    state['status']='running';save();continue
                state['status']='running' if active else 'waiting_for_training_pages';save()
            time.sleep(2)
    finally:
        if not active:release_claim(claim_path,claim['token'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','run','worker'))
    parser.add_argument('task',type=Path,nargs='?');args=parser.parse_args()
    if args.stage=='prepare':prepare();return 0
    if args.stage=='worker':return model_worker(args.task)
    return coordinator()


if __name__=='__main__':raise SystemExit(main())
