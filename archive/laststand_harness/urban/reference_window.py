"""One scheduling-only window of frozen reference feature pages."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from experiments.semanticurban import laststand_eval as evaluate
from experiments.semanticurban.laststand_data import write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--role', choices=('fit', 'score'), required=True)
    parser.add_argument('--start', required=True, type=int)
    parser.add_argument('--stop', required=True, type=int)
    parser.add_argument('--receipt', required=True, type=Path)
    args = parser.parse_args()
    plan = evaluate.load_plan(args.plan)
    arm = evaluate.arm_named(plan, args.arm)
    manifest = json.loads(evaluate.checked(plan['manifest']).read_text())
    if not 0 <= args.start < args.stop <= len(manifest[args.role]) or args.stop - args.start > 5:
        raise ValueError('A scheduling window must contain one to five admitted scenes.')
    started = perf_counter()
    results = []
    for index in range(args.start, args.stop):
        evaluate.check_stop(plan)
        row = manifest[args.role][index]
        scene = evaluate.load_scene(plan['dataset_root'], row['scene_id'])
        observations = evaluate.scene_observations(scene)
        _, base = evaluate.materialize_page(plan, evaluate._base_arm(), args.role, row, scene=scene, observations=observations)
        if arm['kind'] == 'base':
            features = base
        else:
            _, features = evaluate.materialize_page(plan, arm, args.role, row, scene=scene, observations=observations)
        record = {'plan_id': plan['plan_id'], 'scene_id': scene.scene_id, 'role': args.role,
                  'points': len(row['point_indices']), 'base': base, 'features': features}
        page_receipt = Path(plan['output_root'])/'materialize'/arm['id']/args.role/(scene.scene_id+'.json')
        if not page_receipt.exists():
            write_once(page_receipt, record)
        results.append(record)
        print(f"Window {arm['id']} {args.role} {index+1}/{len(manifest[args.role])}: {scene.scene_id}", flush=True)
    write_once(args.receipt, {'status': 'completed', 'plan_id': plan['plan_id'], 'arm': arm['id'],
                             'role': args.role, 'start': args.start, 'stop': args.stop,
                             'script_sha256': evaluate.file_sha256(Path(__file__)),
                             'seconds': perf_counter()-started, 'scenes': results})


if __name__ == '__main__':
    try:
        main()
    except evaluate.GracefulStop as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75)
