"""Use an idle general slot for one distinct frozen-primary feature window."""
from pathlib import Path
import argparse,json,sys,time

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import atomic_json,resources,resolve_spec,run,stamp
from source_preparation_claim import source_claim
import canonical_feature_queue as canonical

STUDY=HERE.parent


def read(path):return json.loads(Path(path).read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--key',required=True)
    args=parser.parse_args();key=args.key
    frozen=read(HERE/'CANDIDATE_EXECUTION_PLAN.json')
    if key not in frozen['primary_order']:raise ValueError('General preparation is limited to declared primary sources.')
    item=next(i for i in frozen['candidates'] if i['candidate_id']==key)
    plan=e.load_plan(e.checked(item['plan']));arm=e.arm_named(plan,item['arm'])
    directory=HERE/'general_feature'/key
    (directory/'windows').mkdir(parents=True,exist_ok=True);(directory/'jobs').mkdir(exist_ok=True)
    jobs=[]
    for start in range(0,105,5):
        stop=min(105,start+5);label=f'{key}_corrected_window{start:03d}_{stop:03d}_general'
        spec={'cwd':str(ROOT),'stop_file':plan['stop_file'],
              'env':{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'},
              'limits':frozen['guard_limits'],'job_id':'urban-'+label.replace('_','-'),
              'output_root':str(ROOT/'launch_runs/laststand_urban/guards'/label),
              'argv':[sys.executable,str(HERE/'reference_window.py'),'--plan',item['plan']['path'],'--arm',item['arm'],
                      '--role','fit','--start',str(start),'--stop',str(stop),
                      '--receipt',str(directory/'windows'/f'{start:03d}_{stop:03d}.json')]}
        path=directory/'jobs'/f'{start:03d}_{stop:03d}.json';write_once(path,spec);jobs.append(str(path))
    queue={'candidate_id':key,'plan':item['plan'],'arm':item['arm'],'source':arm['source_record'],
           'mapping':arm['mapping_record'],'feature_id':arm['feature_id'],'jobs':jobs,
           'role':'general worker, only when no declared RF fit is ready','source_pin':e.pin(Path(__file__))}
    write_once(directory/'queue.json',queue)
    def stopped():return (STUDY/'STOP_REQUESTED').exists() or (STUDY/'CANDIDATE_RF_YIELD_REQUESTED').exists()
    with source_claim(HERE/'PROGRAM_PREPARATION_CLAIMS',key,'general-5scene-window',stop=stopped) as claim:
        if claim is None:return 0
        if (HERE/'canonical_feature'/key/'TRAINING_READY.json').exists():return 0
        for index,path in enumerate(jobs):
            spec=read(path);guard_path=Path(spec['output_root'])/'guard.json'
            if guard_path.exists():
                old=read(guard_path)
                if old['status']!='completed' or old['spec']!=resolve_spec(spec):
                    raise RuntimeError('Incomplete general-preparation guard preserved for explicit recovery.')
                continue
            state={'status':'waiting_for_memory','candidate_id':key,'window_start':index*5,'claim':claim,
                   'queue':e.pin(directory/'queue.json'),'labels_opened':False,'learner_fits':0}
            status_path=directory/'STATUS.json'
            def save():state['observed_utc']=stamp();atomic_json(status_path,state)
            while resources()['available_gib']<32:
                save()
                if stopped():state['status']='stopped_or_yielded';save();return 0
                time.sleep(5)
            state.update(status='running',guard=str(guard_path));save()
            code=run(spec)
            state.update(status='completed_window' if code==0 else 'failed',returncode=code);save()
            if code:return code
            if index==len(jobs)-1:canonical.finalize(queue)
            return 0  # One window, then RF readiness must be reconsidered.
        canonical.finalize(queue)
    return 0


if __name__=='__main__':raise SystemExit(main())
