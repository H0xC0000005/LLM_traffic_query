"""Bounded observation-only qualification of a frozen complete extractor."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--formed-plan', type=Path)
    parser.add_argument('--corrections', type=Path)
    args = parser.parse_args()
    plan = evaluate.load_plan(args.plan)
    arm = evaluate.arm_named(plan, args.arm)
    manifest = json.loads(evaluate.checked(plan['manifest']).read_text())
    records = manifest['fit']
    results = []
    comparisons = []
    groups = {}
    preservation_ok = True
    old_plan = old_arm = old_function = None
    if bool(args.formed_plan) != bool(args.corrections):
        raise ValueError('An unchanged-owner check requires both formed plan and correction decisions.')
    if args.formed_plan:
        old_plan = evaluate.load_plan(args.formed_plan)
        if old_plan['manifest'] != plan['manifest'] or old_plan['dataset_root'] != plan['dataset_root']:
            raise ValueError('Unchanged-owner comparison must use the same observations and queries.')
        old_arm = old_plan['arms'][0]
        decisions = yaml.safe_load(args.corrections.read_text(encoding='utf-8-sig'))
        unchanged = [owner for owner, record in decisions.items() if record['correction_decision'] == 'no_change']
        def owners(record):
            mapping = yaml.safe_load(evaluate.checked(record['mapping_record']).read_text(encoding='utf-8-sig'))
            return {group['expert_id']: group.get('feature_names') or [item['name'] for item in group.get('dimensions', [])]
                    for group in mapping}
        previous_names, corrected_names = owners(old_arm), owners(arm)
        for owner in unchanged:
            before, after = previous_names.get(owner, []), corrected_names.get(owner, [])
            mismatch = owner not in previous_names or owner not in corrected_names or set(before) != set(after)
            groups[owner] = {'formed_names': before, 'corrected_names': after, 'name_mismatch': mismatch,
                             'matched_names': [name for name in before if name in after]}
            preservation_ok &= not mismatch
        if groups:
            old_function = evaluate._load_function(old_arm)
    for index in (0, len(records)//2, len(records)-1):
        evaluate.check_stop(plan)
        row = records[index]
        ids = np.asarray(row['point_indices'], dtype='<i8')
        take = np.unique(np.linspace(0, len(ids)-1, 64, dtype=int))
        scene = evaluate.load_scene(plan['dataset_root'],row['scene_id'])
        started = perf_counter()
        values = evaluate.compute_generated(scene,ids[take],arm)
        if groups:
            previous = evaluate._call(old_function, scene, ids[take], {}, len(old_arm['addition_columns']))
            per_owner = {}
            for owner, group in groups.items():
                columns = []
                for name in group['matched_names']:
                    left = previous[:, old_arm['addition_columns'].index(name)]
                    right = values[:, arm['addition_columns'].index(name)]
                    close = bool(np.allclose(left, right, rtol=1e-6, atol=1e-7))
                    preservation_ok &= close
                    columns.append({'name': name, 'within_tolerance': close,
                                    'max_absolute_difference': float(np.max(np.abs(left.astype(np.float64)-right.astype(np.float64))))})
                per_owner[owner] = columns
            comparisons.append({'training_scene_index': index, 'queries': len(take), 'experts': per_owner})
        results.append({'training_scene_index':index,'context_points':len(scene.xyz),'queries':len(take),
                        'width':values.shape[1],'output_sha256':evaluate.array_hash(values),
                        'minimum':values.min(axis=0).tolist(),'maximum':values.max(axis=0).tolist(),
                        'seconds':perf_counter()-started,'resources':evaluate.resources()})
        print(f"Qualified training-scene index {index}: {values.shape}",flush=True)
    receipt = {'status':'passed' if preservation_ok else 'failed','plan_id':plan['plan_id'],'arm':arm['id'],
                            'source':arm['source_record'],'mapping':arm.get('mapping_record'),
                            'tests':['finite float32','exact width','warm reversed query order','cold subset','empty query','stable scene objects'],
                            'labels_opened':False,'learner_fits':0,'script_sha256':evaluate.file_sha256(Path(__file__)),
                            'cases':results}
    if args.formed_plan:
        receipt['unchanged_owner_comparison'] = {
            'status': 'passed' if preservation_ok else 'failed',
            'formed_plan': evaluate.pin(args.formed_plan), 'corrections': evaluate.pin(args.corrections),
            'rtol': 1e-6, 'atol': 1e-7, 'owners': groups, 'cases': comparisons,
            'interpretation': 'Implementation-preservation check only; no feature utility inference.',
            'labels_opened': False, 'learner_fits': 0}
    write_once(args.receipt, receipt)
    if not preservation_ok:
        raise ValueError('Unchanged expert names/values differ; preserve evidence and review before bank finalization.')


if __name__=='__main__':
    try:
        main()
    except evaluate.GracefulStop as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(75)
