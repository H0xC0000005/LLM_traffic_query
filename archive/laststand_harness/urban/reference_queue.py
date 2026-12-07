"""Sequential resource-guarded reference jobs with scheduling yield points."""
from pathlib import Path
import argparse
import json
import sys
import time
from hashlib import sha256
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from experiments.feature_workflow.laststand_guard import atomic_json, resolve_spec, resources, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    args = parser.parse_args()
    queue = json.loads(args.queue.read_text())
    status_path = Path(queue['status'])
    state = {'schema': 'laststand.reference-queue.v1', 'status': 'running', 'completed': [], 'remaining': list(queue['jobs']),
             'queue_source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    def save():
        state['observed_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(status_path, state)
    save()
    for index, spec_path in enumerate(queue['jobs']):
        if Path(queue['stop_file']).exists() or Path(queue['yield_file']).exists():
            state['status'] = 'stopped' if Path(queue['stop_file']).exists() else 'yielded'
            state['remaining'] = queue['jobs'][index:]
            save()
            print(json.dumps({'status': state['status'], 'completed': len(state['completed']), 'remaining': len(state['remaining'])}), flush=True)
            return 0
        raw = json.loads(Path(spec_path).read_text(encoding='utf-8-sig'))
        resolved = resolve_spec(raw)
        receipt = Path(resolved['output_root']) / 'guard.json'
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old['status'] != 'completed' or old['spec'] != resolved:
                raise RuntimeError('Existing incomplete/different guard is preserved; choose an explicit recovery job.')
            state['completed'].append({'spec': spec_path, 'resumed_completed': True})
        else:
            state.update(active=spec_path, remaining=queue['jobs'][index:])
            save()
            while resources()['available_gib'] < resolved['limits']['startup_available_gib']:
                state.update(status='waiting_for_memory')
                save()
                if Path(queue['stop_file']).exists() or Path(queue['yield_file']).exists():
                    state['status'] = 'stopped' if Path(queue['stop_file']).exists() else 'yielded'
                    save()
                    return 0
                time.sleep(5)
            state['status'] = 'running'
            code = run(raw)
            if code:
                state.update(status='failed', returncode=code)
                save()
                return code
            state['completed'].append({'spec': spec_path, 'resumed_completed': False})
        state['remaining'] = queue['jobs'][index + 1:]
        state.pop('active', None)
        save()
    state['status'] = 'completed'
    save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
