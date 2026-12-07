"""Continue one fixed feature-only lane after its already running first key."""
from pathlib import Path
import argparse,json,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json,stamp

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
CHAINS={1:['contrast_draw02','ordinary_draw03','outcome_cases_draw03'],
        2:['contrast_draw01','semantic_cases_draw03']}


def read(path):return json.loads(Path(path).read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lane',type=int,choices=(1,2),required=True)
    args=parser.parse_args();lane=args.lane;keys=CHAINS[lane]
    helper=HERE/'canonical_feature_queue.py';directory=HERE/'canonical_feature'
    plan={'lane':lane,'keys':keys,'helper':e.pin(helper),'source':e.pin(Path(__file__)),
          'label_access':False,'learner_fits':0,'api_calls':0,
          'priority':'Complete all declared primary programs; no nonprimary speculative extension.'}
    plan_path=directory/f'LANE_{lane}_CONTINUATION_PLAN.json';write_once(plan_path,plan)
    status_path=directory/f'LANE_{lane}_CONTINUATION_STATUS.json'
    state={'status':'waiting_for_existing_first_key','plan':e.pin(plan_path),'completed':[]}
    def stop():return (STUDY/'STOP_REQUESTED').exists() or (STUDY/f'FEATURE_LANE_{lane}_YIELD_REQUESTED').exists()
    def save():state['observed_utc']=stamp();atomic_json(status_path,state)
    for index,key in enumerate(keys):
        if stop():state['status']='stopped_or_yielded';save();return 0
        ready=directory/key/'TRAINING_READY.json'
        state.update(candidate_id=key);save()
        if index==0 and not ready.exists():
            while not ready.exists():
                status=read(directory/key/'STATUS.json')
                if status['status'] in ('failed','stopped_or_yielded'):
                    raise RuntimeError('Existing first-key worker stopped; preserve and inspect before continuing.')
                if stop():state['status']='stopped_or_yielded';save();return 0
                time.sleep(10)
        if not ready.exists():
            state['status']='preparing_next_key';save()
            for stage in ('prepare','run'):
                code=subprocess.call([sys.executable,str(helper),stage,'--key',key,'--lane',str(lane)],cwd=ROOT)
                if code:state.update(status='failed',returncode=code);save();return code
                if stop():state['status']='stopped_or_yielded';save();return 0
            if not ready.exists():raise RuntimeError('Worker finished without canonical training coverage.')
        proof=read(ready)
        if proof['training_queries']!=1680000 or proof['candidate_id']!=key:
            raise ValueError('Unexpected canonical ready marker.')
        state['completed'].append(e.pin(ready));save()
    state['status']='completed';save();return 0


if __name__=='__main__':raise SystemExit(main())
