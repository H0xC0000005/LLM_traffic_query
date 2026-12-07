"""Transfer serial ownership only after the fixed pair winners are durable."""
from pathlib import Path
import json,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import stamp

HERE=Path(__file__).resolve().parent;STUDY=HERE.parent
DIRECTORY=HERE/'parallel_candidates'
PAIR=HERE/'candidate_execution/PAIR_WINNERS.json'
YIELD=STUDY/'CANDIDATE_RF_YIELD_REQUESTED'
TEXT='Resource-only transfer to the qualified parallel coordinator after pair-winner freeze.\n'


def read(path):return json.loads(Path(path).read_text())


def main():
    while not PAIR.exists():
        if (STUDY/'STOP_REQUESTED').exists():return 0
        time.sleep(0.02)
    if (STUDY/'STOP_REQUESTED').exists():return 0
    pair=read(PAIR)
    if len(pair['primary_outcomes'])!=9 or len(pair['winners'])!=6:
        raise RuntimeError('The complete primary/pair freeze is required before transfer.')
    with YIELD.open('x',encoding='utf-8') as stream:stream.write(TEXT)
    while True:
        state=read(HERE/'CANDIDATE_EXECUTION_STATUS.json')
        if state['status']=='stopped_or_yielded':break
        if (STUDY/'STOP_REQUESTED').exists():return 0
        time.sleep(0.2)
    guards=[]
    for path in (ROOT/'launch_runs/laststand_urban/candidate_guards').rglob('guard.json'):
        record=read(path)
        if record['status']!='completed' or record.get('breach'):
            raise RuntimeError('An old candidate guard is not terminal and complete; preserve ownership.')
        guards.append(e.pin(path))
    old=DIRECTORY/'SERIAL_FINAL_STATE.json';write_once(old,state)
    write_once(DIRECTORY/'SERIAL_SUPERVISOR_RELEASED.json',{
        'schema':'laststand.serial-to-parallel-release.v1','observed_utc':stamp(),
        'old_supervisor_state':e.pin(old),'pair_winner_freeze':e.pin(PAIR),
        'all_old_guarded_work_terminal':True,'completed_guard_receipts':guards,
        'new_parallel_plan':e.pin(DIRECTORY/'PLAN.json'),'source':e.pin(Path(__file__)),
        'RF_interrupted':False,'extra_conditions_or_seeds':0,
        'note':'Any already-started first confirmation was allowed to finish. Completed fit guards resume directly to scoring, with no repeated RF fit.'})
    if YIELD.read_text()!=TEXT:raise RuntimeError('Yield ownership changed; do not remove another request.')
    YIELD.unlink()
    print(json.dumps({'event':'qualified_parallel_coordinator_activated','lease':read(DIRECTORY/'RESOURCE_LEASE.json'),
                      'old_completed_guards':len(guards)}),flush=True)
    return subprocess.call([sys.executable,str(HERE/'parallel_candidate_queue.py'),'run'],cwd=ROOT)


if __name__=='__main__':raise SystemExit(main())
