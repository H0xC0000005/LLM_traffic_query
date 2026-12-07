"""Run explicitly reviewed corrected-artifact checks in one bounded feature lane."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.feature_workflow.laststand_guard import atomic_json
from experiments.semanticurban.laststand_eval import pin
import corrected_jobs
import reference_queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    args = parser.parse_args()
    spec = json.loads(args.batch.read_text())
    state = {'status': 'running', 'batch': pin(args.batch), 'completed': [],
             'script': pin(__file__), 'purpose': 'Target-free canonical corrected qualification/statistics only.'}
    def save():
        state['observed_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(spec['status'], state)
    save()
    try:
        for item in spec['candidates']:
            if Path(spec['stop_file']).exists():
                state['status'] = 'stopped'
                save()
                return 0
            key = corrected_jobs.key_for(item['variant'], item['draw'])
            state['active'] = key
            save()
            prepared = corrected_jobs.prepare(item['variant'], item['draw'], item['correction_dir'])
            previous_argv = sys.argv
            try:
                sys.argv = [str(Path(reference_queue.__file__)), prepared['queue']]
                code = reference_queue.main()
            finally:
                sys.argv = previous_argv
            queue = json.loads(Path(prepared['queue']).read_text())
            queue_status = json.loads(Path(queue['status']).read_text())
            if code or queue_status['status'] != 'completed':
                state.update(status=queue_status['status'], returncode=code)
                save()
                return code
            final = corrected_jobs.finalize(item['variant'], item['draw'])
            state['completed'].append({'candidate_id': key, 'entry': pin(final['entry']),
                                       'reuse_mode': final['reuse_mode']})
            save()
            print(json.dumps({'candidate_id': key, 'status': 'corrected_qualified', 'entry': final['entry']}), flush=True)
        state.pop('active', None)
        state['status'] = 'completed'
        save()
        return 0
    except BaseException as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise


if __name__ == '__main__':
    raise SystemExit(main())
