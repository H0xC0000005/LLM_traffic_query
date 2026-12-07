"""Replace the serial supervisor after its fourth primary score is durable."""
from pathlib import Path
import json,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from experiments.semanticurban import laststand_eval as e
from experiments.semanticurban.laststand_data import write_once
from experiments.feature_workflow.laststand_guard import stamp
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent
flag=STUDY/'CANDIDATE_RF_YIELD_REQUESTED'
text='Scheduling-only supervisor upgrade after semantic_cases_draw02 seed155 fit and score; no model interruption.\n'
score=ROOT/'launch_runs/laststand_urban/corrected/semantic_cases_draw02/learner/semantic_cases_draw02_corrected/seed-155/score.json'
while not score.exists():
    if (STUDY/'STOP_REQUESTED').exists():raise SystemExit(0)
    time.sleep(5)
with flag.open('x',encoding='utf-8') as stream:stream.write(text)
while True:
    state=json.loads((HERE/'CANDIDATE_EXECUTION_STATUS.json').read_text())
    if state['status']=='stopped_or_yielded':break
    if (STUDY/'STOP_REQUESTED').exists():raise SystemExit(0)
    time.sleep(2)
snapshot=HERE/'CANDIDATE_SUPERVISOR_UPGRADE_002_OLD_STATUS.json';write_once(snapshot,state)
write_once(HERE/'CANDIDATE_SUPERVISOR_UPGRADE_002.json',{'status':'qualified_safe_boundary','observed_utc':stamp(),
    'fourth_primary_score':e.pin(score),'old_supervisor_final_state':e.pin(snapshot),
    'new_source':e.pin(HERE/'candidate_study_queue.py'),'source_amendment':e.pin(HERE/'CANDIDATE_COOPERATIVE_PREP_AMENDMENT_002.json'),
    'RF_interrupted':False,'feature_source_changes':False,'model_refits_for_upgrade':0,'heavy_worker_cap_changed':False})
if flag.read_text()!=text:raise RuntimeError('Yield flag ownership changed; preserve it.')
flag.unlink()
raise SystemExit(subprocess.call([sys.executable,str(HERE/'candidate_study_queue.py'),'run'],cwd=ROOT))
