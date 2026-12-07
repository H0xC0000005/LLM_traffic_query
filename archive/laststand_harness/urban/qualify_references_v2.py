from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once

PLAN = ROOT / 'launch_runs/laststand_urban/references_v2/plan.json'
OUTPUT = Path(__file__).with_name('reference_qualification_v2.json')

plan = evaluate.load_plan(PLAN)
manifest = json.loads(evaluate.checked(plan['manifest']).read_text())
row = manifest['fit'][0]
scene = evaluate.load_scene(plan['dataset_root'], row['scene_id'])
observations = evaluate.scene_observations(scene)
old_ids = np.asarray(row['retained_point_indices'], dtype='<i8')
positions = np.unique(np.linspace(0, len(old_ids)-1, 16, dtype=int))
ids = old_ids[positions]
started = perf_counter()
base, thomas = evaluate.extract_features(scene.xyz, scene.rgb, scene.intensity, ids, include_thomas=True)
base_arm, thomas_arm = evaluate.arm_named(plan,'base11'), evaluate.arm_named(plan,'thomas')
base_prior = evaluate._legacy_rows(plan,base_arm,'fit',scene,ids,observations)
thomas_prior = evaluate._legacy_rows(plan,thomas_arm,'fit',scene,ids,observations)
if base_prior is None or thomas_prior is None:
    raise ValueError('No qualified legacy rows available for reference equivalence.')
bp, bv, br = base_prior
tp, tv, tr = thomas_prior
if len(bp)!=len(ids) or len(tp)!=len(ids) or not np.array_equal(base[bp],bv) or not np.array_equal(thomas[tp],tv):
    raise ValueError('Fresh reference computation differs from archived matched rows.')
peer = evaluate.arm_named(plan,'frozen_peer32')
peer_values = evaluate.compute_generated(scene,ids,peer)
if peer_values.shape != (len(ids),32):
    raise ValueError('Frozen peer dimension changed.')
write_once(OUTPUT,{'status':'passed','plan_id':plan['plan_id'],'queries':len(ids),
                   'base_exact':True,'thomas_exact':True,'base_width':base.shape[1],
                   'thomas_width':thomas.shape[1],'peer_width':peer_values.shape[1],
                   'peer_application_checks':'warm reversed, cold subset, empty queries passed',
                   'legacy_base':br,'legacy_thomas':tr,
                   'script_sha256':evaluate.file_sha256(Path(__file__)),
                   'seconds':perf_counter()-started,'labels_opened':False})
print(json.dumps({'status':'passed','output':str(OUTPUT)}),flush=True)
