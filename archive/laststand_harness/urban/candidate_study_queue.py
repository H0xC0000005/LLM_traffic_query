"""Execute the frozen primary-pair, confirmation, then complete-bank RF study.

This is scheduling only: every source, pair, seed and learner setting comes from
the prospective release. No generated program or selection policy is revised.
"""
from pathlib import Path
import argparse
import json
import math
import sys
import time
import subprocess

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json, resolve_spec, resources, run, stamp

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
EXECUTION = HERE / 'candidate_execution'
STATE = HERE / 'CANDIDATE_EXECUTION_STATUS.json'
SEALED = HERE / 'CANDIDATE_EXECUTION_PLAN.json'
STOP = STUDY / 'STOP_REQUESTED'
YIELD = STUDY / 'CANDIDATE_RF_YIELD_REQUESTED'
INTERPRETER = r'E:\anaconda3\python.exe'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def score_path(plan, arm, seed):
    return Path(plan['output_root']) / 'learner' / arm / f'seed-{seed}' / 'score.json'


def load_frozen(path=SEALED):
    sealed = read(path)
    for key in ('utility_release', 'schedule', 'inventory'):
        evaluate.checked(sealed[key])
    release = read(evaluate.checked(sealed['utility_release']))
    if release['prior_candidate_utility_read'] or release['prior_corrected_candidate_fits']:
        raise ValueError('The prospective study release must precede candidate fits and utility.')
    if release['fit_schedule'] != sealed['schedule']:
        raise ValueError('Execution schedule is not the released schedule.')
    if sealed['total_fits'] != 48 or sealed['seeds'] != [155, 156, 157, 158]:
        raise ValueError('Unexpected study budget or seeds.')
    for item in sealed['candidates']:
        plan = evaluate.load_plan(evaluate.checked(item['plan']))
        if plan['seeds'] != sealed['seeds'] or plan['fit_points'] != 1680000 or plan['score_points'] != 247827:
            raise ValueError('Unmatched candidate cohort or seed set.')
        if plan['settings'] != {'n_estimators': 32, 'max_features': 'sqrt', 'n_jobs': 1}:
            raise ValueError('Changed learner settings.')
        if evaluate.arm_named(plan, item['arm'])['source_sha256'] != item['source_sha256']:
            raise ValueError('Changed candidate source.')
    return sealed


def prepare():
    release_path = STUDY / 'UTILITY_RELEASE.json'
    release = read(release_path)
    schedule = read(evaluate.checked(release['fit_schedule']))
    inventory = read(evaluate.checked(release['corrected_inventory']))
    primaries = [j for row in schedule['paths'] for j in row['primary_jobs']]
    primary_by_id = {j['candidate_id']: j for j in primaries}
    if len(primary_by_id) != 9 or len(primaries) != 9:
        raise ValueError('Expected nine unique primary jobs.')
    candidates = []
    for entry in inventory['candidates']:
        key = entry['candidate_id']
        plan_path = ROOT / 'launch_runs' / 'laststand_urban' / 'corrected' / key / 'plan.json'
        plan = evaluate.load_plan(plan_path)
        if len(plan['arms']) != 1:
            raise ValueError('Each corrected plan must have one immutable arm.')
        arm = plan['arms'][0]
        item = {'candidate_id': key, 'plan': evaluate.pin(plan_path), 'arm': arm['id'],
                'feature_id': arm['feature_id'], 'source_sha256': arm['source_sha256'],
                'mapping_sha256': arm['mapping_sha256']}
        if key in primary_by_id:
            primary = primary_by_id[key]
            if primary['plan'] != item['plan'] or primary['arm'] != item['arm'] or primary['seed'] != 155:
                raise ValueError('Primary job differs from the prospective schedule.')
        candidates.append(item)
    if len(candidates) != 12 or len({x['candidate_id'] for x in candidates}) != 12:
        raise ValueError('Expected twelve unique corrected candidates.')
    result = {'schema': 'laststand.candidate-execution-plan.v1',
              'utility_release': evaluate.pin(release_path), 'schedule': release['fit_schedule'],
              'inventory': release['corrected_inventory'], 'reference_status': str(HERE/'REFERENCE_QUEUE_V3_PARALLEL_STATUS.json'),
              'seeds': [155,156,157,158], 'total_fits': 48,
              'primary_order': [j['candidate_id'] for j in primaries], 'candidates': candidates,
              'pair_winner_rule': 'highest seed155 pooled.miou23; exact ties by lexical candidate_id',
              'phase_order': ['primary155', 'selected_confirmations156-158', 'remaining_all_bank_audit'],
              'general_workers_owned': 1, 'feature_only_workers_owned_separately': 2,
              'guard_limits': {'max_tree_rss_gib':28,'min_available_gib':12,'startup_available_gib':32,
                               'min_free_disk_gib':20,'wall_seconds':14400,'poll_seconds':1,'progress_seconds':10},
              'source': evaluate.pin(Path(__file__))}
    write_once(SEALED, result)
    load_frozen()
    print(json.dumps({'plan':str(SEALED),'candidates':len(candidates),'primary155':9,'total_fits':48}))


def readiness(item):
    """Accept full canonical pages or a proven identical formed-page cohort.

    The fit itself revalidates every page's exact observations, IDs and values;
    this inexpensive check only prevents starting a fit before preparation.
    """
    key = item['candidate_id']
    canonical = HERE / 'canonical_feature' / key / 'TRAINING_READY.json'
    if canonical.exists():
        record = read(canonical)
        if (record.get('status') == 'completed' and record.get('training_scenes') == 105
                and record.get('training_queries') == 1680000 and record.get('plan') == item['plan']
                and record.get('arm') == item['arm']):
            return {'kind':'canonical_ready', 'proof':evaluate.pin(canonical)}
        raise ValueError('Canonical ready marker does not match the frozen candidate.')
    old = HERE / (key + '_formed_prep_receipt.json')
    if not old.exists():
        return None
    record = read(old)
    # Startup and actual workers fully validate the cohort. Poll only these
    # immutable small plan records here, avoiding repeated 53-MB manifest scans.
    formed = read(evaluate.checked(record['formed_plan']))
    current = read(evaluate.checked(item['plan']))
    old_arm = formed['arms'][0]
    if (record['status'] != 'completed' or record['training_scenes'] !=105 or record['training_queries'] !=1680000
            or formed['manifest'] != current['manifest'] or formed['versions'] != current['versions']
            or formed['cache_root'] != current['cache_root'] or old_arm['feature_id'] != item['feature_id']
            or record['source']['sha256'] != item['source_sha256']
            or record['mapping']['sha256'] != item['mapping_sha256']):
        raise ValueError('Formed/corrected training feature equivalence is not established.')
    for window in record['windows']:
        evaluate.checked(window['window'])
        guard = read(evaluate.checked(window['guard']))
        if guard['status'] != 'completed' or guard['breach']:
            raise ValueError('A prior preparation guard did not pass.')
    return {'kind':'exact_formed_source_and_page_reuse', 'proof':evaluate.pin(old),
            'formed_plan':record['formed_plan'], 'corrected_plan':item['plan'],
            'feature_id':item['feature_id'], 'source_sha256':item['source_sha256'],
            'manifest':current['manifest'], 'old_outputs_retained':True}


def completed_score(item, seed):
    plan = read(evaluate.checked(item['plan']))
    path = score_path(plan, item['arm'], seed)
    if not path.exists():
        return None
    score = read(path)
    if (score['status'] != 'completed' or score['plan_id'] != plan['plan_id']
            or score['arm'] != item['arm'] or score['seed'] != seed or score['score_points'] !=247827
            or score['test_used']):
        raise ValueError('Saved candidate score is not the matched declared outcome.')
    value = score['pooled']['miou23']
    if type(value) not in (float,int) or not math.isfinite(value):
        raise ValueError('Invalid selection metric.')
    return {'candidate_id':item['candidate_id'],'seed':seed,'score':evaluate.pin(path),'miou23':value}


def select_pairs(schedule, scores):
    """Pure predeclared pair rule; never inspect confirmation/audit outcomes."""
    rows=[]
    for path in schedule['paths']:
        for policy in ('judge','uniform'):
            pair=path[policy+'_pair']
            if len(pair)!=2 or any(key not in scores for key in pair):
                raise ValueError('Both declared primary outcomes are required.')
            winner=sorted(pair,key=lambda key:(-scores[key]['miou23'],key))[0]
            rows.append({'draw':path['draw'],'policy':policy,'pair':pair,
                         'primary_scores':[scores[key] for key in pair], 'selected_candidate_id':winner})
    return rows


def stopped():
    return STOP.exists() or YIELD.exists()


def idle_primary_preparation(sealed,by_id,state):
    busy=set()
    for lane in (1,2):
        path=HERE/'canonical_feature'/f'LANE_{lane}_STATUS.json'
        if path.exists():
            record=read(path)
            if record['status'] not in ('completed','failed','stopped_or_yielded'):busy.add(record['candidate_id'])
    preferred=['outcome_cases_draw03','semantic_cases_draw03','ordinary_draw03']+sealed['primary_order']
    for key in dict.fromkeys(preferred):
        if (key not in sealed['primary_order'] or key in busy or readiness(by_id[key]) is not None
                or (HERE/'PROGRAM_PREPARATION_CLAIMS'/(key+'.lock')).exists()):continue
        state.update(status='preparing_pending_primary',active={'candidate_id':key,'stage':'one_target_free_5scene_window'})
        save(state)
        code=subprocess.call([INTERPRETER,str(HERE/'general_feature_window.py'),'--key',key],cwd=ROOT)
        if code:raise RuntimeError('General feature preparation stopped; all outputs preserved.')
        return True
    return False


def execute(item, seed, state):
    proof=readiness(item)
    if proof is None:
        return False
    directory=EXECUTION/item['candidate_id']/f'seed-{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    write_once(directory/'TRAINING_INPUT_REUSE.json',proof)
    for stage in ('fit','score'):
        if stopped():
            return False
        spec={'cwd':str(ROOT),'stop_file':str(STOP),
              'env':{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'},
              'limits':state['limits'], 'job_id':f'urban-{item["candidate_id"]}-{stage}-seed{seed}-corrected',
              'argv':[INTERPRETER,'-m','experiments.semanticurban.laststand_eval','--stage',stage,
                      '--plan',item['plan']['path'],'--arm',item['arm'],'--seed',str(seed)],
              'output_root':str(ROOT/'launch_runs'/'laststand_urban'/'candidate_guards'/item['candidate_id']/f'seed-{seed}'/stage)}
        spec_path=directory/(stage+'_job.json')
        write_once(spec_path,spec)
        old=Path(spec['output_root'])/'guard.json'
        if old.exists():
            guard=read(old)
            if guard['status']!='completed' or guard['spec']!=resolve_spec(spec):
                raise RuntimeError('Incomplete/different guard preserved; explicit recovery required.')
            continue
        state.update(status='waiting_for_memory',active={'candidate_id':item['candidate_id'],'seed':seed,'stage':stage,
                                                      'spec':str(spec_path)})
        save(state)
        while resources()['available_gib']<state['limits']['startup_available_gib']:
            if stopped():
                return False
            time.sleep(5)
        state.update(status='running',resources_at_start=resources())
        save(state)
        code=run(spec)
        if code:
            state.update(status='failed',returncode=code)
            save(state)
            raise RuntimeError('Candidate worker failed; saved outputs and all costs are retained.')
    outcome=completed_score(item,seed)
    if outcome is None:
        raise RuntimeError('Completed guards lack a complete matched score.')
    state.pop('active',None)
    save(state)
    print(json.dumps({'event':'candidate_score_complete',**outcome}),flush=True)
    return True


def save(state):
    state['observed_utc']=stamp()
    atomic_json(STATE,state)


def run_study():
    sealed=load_frozen()
    schedule=read(evaluate.checked(sealed['schedule']))
    by_id={item['candidate_id']:item for item in sealed['candidates']}
    state={'schema':'laststand.candidate-execution.v1','status':'waiting_for_reference_slot',
           'execution_plan':evaluate.pin(SEALED),'limits':sealed['guard_limits'], 'completed':[], 'phase':'primary155'}
    save(state)
    while read(sealed['reference_status'])['status']!='completed':
        if stopped():
            state['status']='stopped_or_yielded';save(state);return 0
        time.sleep(10)
    slot=EXECUTION/'GENERAL_SLOT_ACQUIRED.json'
    if not slot.exists():
        write_once(slot,{'status':'acquired','observed_utc':stamp(),
                   'reference_status':evaluate.pin(Path(sealed['reference_status'])),'maximum_owned_general_workers':1})
    elif read(slot)['maximum_owned_general_workers']!=1:
        raise ValueError('Changed general-worker ownership.')
    while True:
        if stopped():
            state['status']='stopped_or_yielded';save(state);return 0
        primary={key:completed_score(by_id[key],155) for key in sealed['primary_order']}
        pending=[key for key,value in primary.items() if value is None]
        if pending:
            state['phase']='primary155'
            runnable=[key for key in pending if readiness(by_id[key]) is not None]
            tasks=[(key,155) for key in runnable]
        else:
            winner_path=EXECUTION/'PAIR_WINNERS.json'
            winners=select_pairs(schedule,primary)
            write_once(winner_path,{'schema':'laststand.pair-winners.v1','execution_plan':evaluate.pin(SEALED),
                                   'selection_metric':'seed155 pooled.miou23', 'exact_tie_rule':'lexical candidate_id',
                                   'primary_outcomes':list(primary.values()),'winners':winners,
                                   'confirmation_outcomes_used':False,'audit_outcomes_used':False})
            selected=sorted({row['selected_candidate_id'] for row in winners})
            confirm=[(key,seed) for key in selected for seed in (156,157,158)
                     if completed_score(by_id[key],seed) is None]
            if confirm:
                state['phase']='selected_confirmations156-158';tasks=confirm
            else:
                write_once(EXECUTION/'POLICY_PATHS_COMPLETE.json',{'status':'completed','winner_freeze':evaluate.pin(winner_path),
                    'confirmations':[completed_score(by_id[key],seed) for key in selected for seed in (156,157,158)]})
                state['phase']='remaining_all_bank_audit'
                tasks=[(key,seed) for key in by_id for seed in sealed['seeds']
                       if completed_score(by_id[key],seed) is None and readiness(by_id[key]) is not None]
                pending=[(key,seed) for key in by_id for seed in sealed['seeds'] if completed_score(by_id[key],seed) is None]
                if not pending:
                    state.update(status='completed',completed=[completed_score(by_id[key],seed) for key in by_id for seed in sealed['seeds']])
                    if len(state['completed'])!=48: raise AssertionError('Unexpected fit budget.')
                    save(state)
                    if not (EXECUTION/'COMPLETION.json').exists():write_once(EXECUTION/'COMPLETION.json',state)
                    return 0
        state['completed']=[completed_score(by_id[key],seed) for key in by_id for seed in sealed['seeds'] if completed_score(by_id[key],seed)]
        state['pending_count']=48-len(state['completed'])
        if tasks:
            key,seed=tasks[0]
            execute(by_id[key],seed,state)
        else:
            if not idle_primary_preparation(sealed,by_id,state):
                state.update(status='waiting_for_training_pages',active=None)
                save(state);time.sleep(10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run'))
    args=parser.parse_args()
    if args.stage=='prepare':prepare();return 0
    EXECUTION.mkdir(parents=True,exist_ok=True)
    return run_study()


if __name__=='__main__':
    raise SystemExit(main())
