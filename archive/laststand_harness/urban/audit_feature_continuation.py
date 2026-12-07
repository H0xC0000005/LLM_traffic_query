"""Prepare the two remaining audit sources only after all primary pages exist."""
from pathlib import Path
import argparse,importlib.util,json,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json,stamp
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent
spec=importlib.util.spec_from_file_location('candidate_scheduler',HERE/'candidate_study_queue.py')
scheduler=importlib.util.module_from_spec(spec);spec.loader.exec_module(scheduler)


def read(path):return json.loads(Path(path).read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lane',type=int,choices=(1,2),required=True)
    args=parser.parse_args();lane=args.lane
    key={1:'outcome_cases_draw02',2:'contrast_draw03'}[lane]
    d=HERE/'canonical_feature';helper=HERE/'canonical_feature_queue.py'
    sealed=scheduler.load_frozen();by_id={r['candidate_id']:r for r in sealed['candidates']}
    plan={'lane':lane,'candidate_id':key,'execution_plan':e.pin(HERE/'CANDIDATE_EXECUTION_PLAN.json'),
          'source':e.pin(Path(__file__)),'requirement':'Both primary feature-lane continuations complete, all nine primary sources ready before audit-only preparation.',
          'learner_fits':0,'api_calls':0,'labels_opened':False}
    path=d/f'LANE_{lane}_AUDIT_PREP_PLAN.json';write_once(path,plan)
    state={'status':'waiting_for_all_primary_pages','plan':e.pin(path)}
    status_path=d/f'LANE_{lane}_AUDIT_PREP_STATUS.json'
    def save():state['observed_utc']=stamp();atomic_json(status_path,state)
    def stop():return (STUDY/'STOP_REQUESTED').exists() or (STUDY/f'FEATURE_LANE_{lane}_YIELD_REQUESTED').exists()
    save()
    while True:
        if stop():state['status']='stopped_or_yielded';save();return 0
        lanes_complete=all((d/f'LANE_{other}_CONTINUATION_STATUS.json').exists()
            and read(d/f'LANE_{other}_CONTINUATION_STATUS.json')['status']=='completed' for other in (1,2))
        if lanes_complete and all(scheduler.readiness(by_id[candidate]) is not None for candidate in sealed['primary_order']):break
        time.sleep(15)
    state['status']='preparing_audit_source';save()
    for stage in ('prepare','run'):
        code=subprocess.call([sys.executable,str(helper),stage,'--key',key,'--lane',str(lane)],cwd=ROOT)
        if code:state.update(status='failed',returncode=code);save();return code
        if stop():state['status']='stopped_or_yielded';save();return 0
    ready=d/key/'TRAINING_READY.json'
    if not ready.exists():raise RuntimeError('Missing completed audit-source feature pages.')
    state.update(status='completed',training_ready=e.pin(ready));save();return 0


if __name__=='__main__':raise SystemExit(main())
