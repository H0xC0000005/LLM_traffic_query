"""One variable-width proposed extractor, one correction, one matched RF32 fit.

Reference matrices/results are reused. The adapter has no LLM submission path.
Real materialization/statistics/fitting require separately approved named jobs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from importlib.metadata import version as package_version
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.semanticurban import llmfe_scale as reference
from experiments.semanticurban.data import Scene, load_scene
from experiments.semanticurban.generated import _feature_names, load_generated
from experiments.semanticurban.llmfe_adapter import execute_worker, resource_guard, write_json
from experiments.semanticurban.run_generated_validation import GENERATED_CHUNK
from experiments.semanticurban.run_validation_scale import SETTINGS

SCHEMA = 'semanticurban.single-candidate.v1'
CACHE_SCHEMA = 'semanticurban.single-candidate.scene.v1'
ARM = 'base_plus_fresh_generated'
MIRROR = Path('E:/repos/LLM_traffic_query_branching')
COMPARISON_REFERENCE = REPO / 'launch_runs/urban_scale/f05fd74f/comparison.json'
COMPARISON_REFERENCE_SHA = '798609a040b500138731833878b2d974962880e12eafd133bbdd17b96c9621c6'
REUSED_ARMS = (*reference.OLD_ARMS, 'base_plus_peer1', 'base_plus_current_plus_peer1_height')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def check_generation(record, source_sha, mapping_sha):
    if record.get('status') != 'phase12_completed' or record.get('kind') != 'fresh_generation':
        raise ValueError('A completed fresh generation record is required.')
    for key in ['generation_checkout', 'generation_branch', 'evaluation_checkout', 'evaluation_branch',
                'context_sha256', 'template_sha256', 'generator_source_sha256', 'model', 'reasoning_effort']:
        if not record.get(key):
            raise ValueError(f'Generation provenance is missing {key}.')
    if record['source_sha256'] != source_sha or record['mapping_sha256'] != mapping_sha:
        raise ValueError('Formed artifact differs from its generation provenance.')
    if record['evaluation_branch'] != 'rework' or Path(record['evaluation_checkout']) != REPO:
        raise ValueError('Evaluation belongs to the original rework checkout.')
    if record['generation_branch'] != 'rework_improve1' or Path(record['generation_checkout']) != MIRROR:
        raise ValueError('Generation must use the qualified mirror refinement checkout.')


def check_correction(record, generation, source_sha, mapping_sha):
    if record.get('status') != 'completed' or record.get('correction_passes') != 1:
        raise ValueError('Exactly one completed statistical correction is required before fitting.')
    if record.get('formed_source_sha256') != generation['source_sha256'] or record.get('formed_mapping_sha256') != generation['mapping_sha256']:
        raise ValueError('Correction belongs to another formed extractor.')
    if record.get('source_sha256') != source_sha or record.get('mapping_sha256') != mapping_sha:
        raise ValueError('Corrected source/mapping differ from the frozen selection.')
    statistics_path = reference.require_hash(record['statistics_manifest'], record['statistics_manifest_sha256'])
    statistics = json.loads(statistics_path.read_text())
    if (statistics['extractor']['sha256'] != generation['source_sha256']
            or statistics['mapping']['sha256'] != generation['mapping_sha256']
            or statistics['n_samples'] != 247827
            or [r['feature'] for r in statistics['baseline_features']] != list(reference.BASE_COLUMNS)):
        raise ValueError('Correction statistics do not describe the admitted formed source and baseline cohort.')
    formed_path = reference.require_hash(record['formed_plan'], record['formed_plan_sha256'])
    formed = json.loads(formed_path.read_text())
    if (formed['schema'] != SCHEMA or formed['phase'] != 'formed'
            or formed['plan_id'] != sha256(canonical({k: v for k, v in formed.items() if k != 'plan_id'}).encode()).hexdigest()
            or formed['source_sha256'] != generation['source_sha256']
            or formed['mapping_sha256'] != generation['mapping_sha256']
            or formed['reference_plan_id'] != record['reference_plan_id']):
        raise ValueError('Correction does not belong to the frozen formed plan/cohort.')
    if [r['feature'] for r in statistics['expert_features']] != formed['columns']:
        raise ValueError('Correction statistics feature order differs from the formed mapping.')
    reference.require_hash(formed['reference_plan'], formed['reference_plan_sha256'])
    base = reference.load_plan(formed['reference_plan'])
    stats_response_path = reference.require_hash(record['statistics_response'], record['statistics_response_sha256'])
    stats_response = json.loads(stats_response_path.read_text())
    expected_rows = [{'scene': r['scene_id'], 'role': 'score', 'queries': r['query_count'],
                      'query_ids_sha256': r['query_ids_sha256']} for r in base['records'] if r['role'] == 'score']
    if (stats_response.get('status') != 'passed' or stats_response.get('stage') != 'stats'
            or stats_response.get('plan_id') != formed['plan_id']
            or stats_response.get('reference_plan_id') != base['plan_id']
            or stats_response.get('row_keys') != expected_rows):
        raise ValueError('Statistics stage response does not preserve the admitted source cohort/order.')
    if Path(stats_response['statistics']['manifest_path']).resolve() != statistics_path:
        raise ValueError('Correction uses another statistics manifest.')
    for key in ['baseline_stats_csv', 'expert_stats_csv', 'baseline_feature_description']:
        reference.require_hash(statistics[key], stats_response['statistics_artifact_sha256'][key])
    if record.get('model') != generation['model'] or record.get('reasoning_effort') != generation['reasoning_effort']:
        raise ValueError('Correction must use the matched generation model/settings.')
    for setting in ['max_output_tokens', 'request_timeout_seconds', 'api_max_retries']:
        if record.get(setting) != generation.get(setting) or setting not in generation:
            raise ValueError('Correction and generation request settings differ.')


def make_plan(args):
    reference.checkout_guard()
    base = reference.load_plan(args.reference_plan)
    source = reference.require_hash(args.source, args.source_sha256)
    mapping = reference.require_hash(args.mapping, args.mapping_sha256)
    if not source.is_relative_to(REPO) or not mapping.is_relative_to(REPO):
        raise ValueError('Frozen source/mapping must be exported under the original evaluation checkout.')
    comparison_path = reference.require_hash(args.reference_comparison, args.reference_comparison_sha256)
    comparison = json.loads(comparison_path.read_text())
    if comparison['plan_id'] != base['plan_id'] or comparison['score_points'] != base['score_points'] or set(comparison['arms']) != set(REUSED_ARMS):
        raise ValueError('Saved five-arm comparison belongs to another matched cohort.')
    if [r['scene'] for r in comparison['by_scene']] != [r['scene_id'] for r in base['records'] if r['role'] == 'score']:
        raise ValueError('Saved comparison scene order differs from the fixed validation cohort.')
    generation_path = Path(args.generation_record).resolve(strict=True)
    generation = json.loads(generation_path.read_text())
    if args.phase == 'formed':
        check_generation(generation, args.source_sha256, args.mapping_sha256)
    else:
        # The generation record pins the initial source, while the sole correction may change code/width.
        check_generation(generation, generation['source_sha256'], generation['mapping_sha256'])
        if args.correction_record is None:
            raise ValueError('A frozen sole-correction record is required for the corrected phase.')
        correction_path = Path(args.correction_record).resolve(strict=True)
        correction = json.loads(correction_path.read_text())
        check_correction(correction, generation, args.source_sha256, args.mapping_sha256)
        if correction['reference_plan_id'] != base['plan_id']:
            raise ValueError('Correction and evaluation reference cohorts differ.')
    columns = list(_feature_names(mapping.read_bytes()))
    plan = {'schema': SCHEMA, 'phase': args.phase, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'checkout': str(REPO), 'branch': 'rework', 'reference_plan': str(Path(args.reference_plan).resolve()),
            'reference_plan_sha256': reference.file_sha256(args.reference_plan), 'reference_plan_id': base['plan_id'],
            'reference_comparison': str(comparison_path), 'reference_comparison_sha256': args.reference_comparison_sha256,
            'reference_arms_reused': list(REUSED_ARMS),
            'source': str(source), 'source_sha256': args.source_sha256,
            'mapping': str(mapping), 'mapping_sha256': args.mapping_sha256, 'columns': columns,
            'generation_record': str(generation_path), 'generation_record_sha256': reference.file_sha256(generation_path),
            'adapter_sha256': reference.file_sha256(Path(__file__)), 'versions': reference.versions(),
            'statistics_writer_sha256': reference.file_sha256(REPO / 'experiments/ashrae/correction.py'),
            'pandas_version': package_version('pandas'),
            'fit_points': base['fit_points'], 'score_points': base['score_points'], 'new_width': len(columns),
            'learner_width': len(columns) + 11, 'learner_params': base['learner_params'],
            'roles_for_materialization': ['score'] if args.phase == 'formed' else ['fit', 'score'],
            'limits': base['limits'], 'query_chunk': GENERATED_CHUNK,
            'resource_window_policy': 'Separate approved formed/corrected heavy phase windows, each at most7200s; qualify/smoke component windows never start those clocks. No automatic full-phase release.',
            'matrix_bytes_float32': {'fit': 4 * base['fit_points'] * (11 + len(columns)),
                                    'score': 4 * base['score_points'] * (11 + len(columns))},
            'one_correction_required': True, 'reference_refits': 0, 'api_calls_by_adapter': 0,
            'official_test_used': False}
    if args.phase == 'corrected':
        plan.update(correction_record=str(correction_path), correction_record_sha256=reference.file_sha256(correction_path))
    plan['plan_id'] = sha256(canonical(plan).encode()).hexdigest()
    return plan


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan['schema'] != SCHEMA or plan['plan_id'] != sha256(canonical({k: v for k, v in plan.items() if k != 'plan_id'}).encode()).hexdigest():
        raise ValueError('Candidate plan identity changed.')
    if plan['adapter_sha256'] != reference.file_sha256(Path(__file__)) or plan['versions'] != reference.versions():
        raise ValueError('Candidate adapter/environment changed after planning.')
    if plan['statistics_writer_sha256'] != reference.file_sha256(REPO / 'experiments/ashrae/correction.py') or plan['pandas_version'] != package_version('pandas'):
        raise ValueError('Statistics implementation/environment changed after planning.')
    reference.require_hash(plan['reference_plan'], plan['reference_plan_sha256'])
    base = reference.load_plan(plan['reference_plan'])
    reference.require_hash(plan['reference_comparison'], plan['reference_comparison_sha256'])
    for name in ['source', 'mapping', 'generation_record']:
        reference.require_hash(plan[name], plan[name + '_sha256'])
    if not Path(plan['source']).is_relative_to(REPO) or not Path(plan['mapping']).is_relative_to(REPO):
        raise ValueError('Only original-checkout exported code/mapping may execute here.')
    generation = json.loads(Path(plan['generation_record']).read_text())
    if plan['phase'] == 'formed':
        check_generation(generation, plan['source_sha256'], plan['mapping_sha256'])
    else:
        check_generation(generation, generation['source_sha256'], generation['mapping_sha256'])
        reference.require_hash(plan['correction_record'], plan['correction_record_sha256'])
        correction = json.loads(Path(plan['correction_record']).read_text())
        check_correction(correction, generation, plan['source_sha256'], plan['mapping_sha256'])
        if correction['reference_plan_id'] != base['plan_id']:
            raise ValueError('Correction and selected evaluation reference cohorts differ.')
    if base['plan_id'] != plan['reference_plan_id']:
        raise ValueError('Candidate and reference cohorts differ.')
    return plan, base


def metadata(plan, record):
    # Phase/plan labels intentionally do not invalidate identical pre/post-correction feature values.
    return {'schema': CACHE_SCHEMA, 'scene': record['scene_id'], 'role': record['role'],
            'reference_plan_id': plan['reference_plan_id'], 'source_sha256': plan['source_sha256'],
            'mapping_sha256': plan['mapping_sha256'], 'columns': plan['columns'],
            'observations': record['observations'], 'query_ids_sha256': record['query_ids_sha256'],
            'versions': plan['versions'], 'adapter_sha256': plan['adapter_sha256'], 'query_chunk': plan['query_chunk']}


def cache_path(study, meta):
    return Path(study) / 'features' / meta['scene'] / ('c-' + sha256(canonical(meta).encode()).hexdigest() + '.npz')


def read_cache(path, meta, ids):
    path = Path(path)
    if path.name != cache_path('.', meta).name:
        raise ValueError('Candidate cache key differs.')
    with np.load(path, allow_pickle=False) as archive:
        values = archive['matrix']
        if (archive['metadata'].item() != canonical(meta) or not np.array_equal(archive['query_indices'], ids)
                or reference.raw_hash(ids) != meta['query_ids_sha256']
                or values.shape != (len(ids), len(meta['columns'])) or values.dtype != np.float32
                or not np.isfinite(values).all() or archive['matrix_sha256'].item() != reference.raw_hash(values)):
            raise ValueError('Candidate cache provenance/order/values differ; preserve and investigate.')
        checks = json.loads(archive['application_checks'].item())
        if not all(checks.get(k) is True for k in ['warm_reversed_order', 'fresh_cache_chunking', 'warm_repeat', 'empty_queries']):
            raise ValueError('Candidate cache lacks passing application checks.')
        return values.copy(), {'path': str(path.resolve()), 'file_sha256': reference.file_sha256(path),
                               'matrix_sha256': reference.raw_hash(values), 'application_checks': checks}


def save_cache(path, meta, ids, values, checks):
    path = Path(path)
    if path.exists():
        return read_cache(path, meta, ids)[1]
    if values.shape != (len(ids), len(meta['columns'])) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Candidate values violate the mapped finite-width interface.')
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.parent / ('.p-' + uuid4().hex + '.npz')
    with pending.open('xb') as stream:
        np.savez(stream, metadata=canonical(meta), query_indices=ids, matrix=values,
                 matrix_sha256=reference.raw_hash(values), application_checks=canonical(checks))
        stream.flush(); os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError('A completed cache appeared; partial output was preserved.')
    pending.rename(path)
    return read_cache(path, meta, ids)[1]


def application_checks(generated, scene, ids, full, warm):
    take = np.unique(np.linspace(0, len(ids) - 1, min(16, len(ids)), dtype=int))
    query, expected = ids[take], full[take]
    def check(context, rows, expected_values):
        if not np.allclose(context.transform(rows), expected_values, rtol=1e-6, atol=1e-7):
            raise ValueError('Generated values depend on query order/chunking/cache state.')
    check(warm, query[::-1], expected[::-1])
    cold = generated.for_scene(scene)
    for positions in np.array_split(np.arange(len(query)), 2):
        if len(positions):
            check(cold, query[positions], expected[positions])
    check(cold, query, expected)
    if cold.transform(np.array([], dtype=np.int64)).shape != (0, len(generated.names)):
        raise ValueError('Empty-query output shape differs.')
    return {'warm_reversed_order': True, 'fresh_cache_chunking': True, 'warm_repeat': True,
            'empty_queries': True, 'probe_queries': len(take), 'rtol': 1e-6, 'atol': 1e-7}


def scene_worker(plan, base, record, study):
    ids = reference.record_ids(base, record)
    scene = load_scene(base['dataset_root'], record['scene_id'])
    for field, array in [('xyz', scene.xyz), ('rgb', scene.rgb), ('intensity', scene.intensity)]:
        if {'shape': list(array.shape), 'dtype': array.dtype.str, 'sha256': reference.raw_hash(array)} != record['observations'][field]:
            raise ValueError('Current full-scene observations differ from the fixed reference.')
    meta = metadata(plan, record); path = cache_path(study, meta)
    if path.exists():
        return {'status': 'passed', 'cache_hit': True, 'receipt': read_cache(path, meta, ids)[1]}
    generated = load_generated(Path(plan['source']), Path(plan['mapping']), plan['source_sha256'], plan['mapping_sha256'])
    context = generated.for_scene(scene)
    values = np.empty((len(ids), len(generated.names)), dtype=np.float32)
    for lo in range(0, len(ids), plan['query_chunk']):
        values[lo:lo + plan['query_chunk']] = context.transform(ids[lo:lo + plan['query_chunk']])
    checks = application_checks(generated, scene, ids, values, context)
    return {'status': 'passed', 'cache_hit': False, 'receipt': save_cache(path, meta, ids, values, checks)}


def values_for(plan, base, record, study):
    ids = reference.record_ids(base, record)
    candidate = read_cache(cache_path(study, metadata(plan, record)), metadata(plan, record), ids)[0]
    old = reference.reference_values(base, record, 'specialist')
    return np.column_stack([old[:, :11], candidate])


def load_role(plan, base, study, role):
    xs, ys, keys = [], [], []
    for record in base['records']:
        if record['role'] != role:
            continue
        x = values_for(plan, base, record, study)
        ids = reference.record_ids(base, record)
        labels, path = reference.selected_labels(base['dataset_root'], record['scene_id'], ids)
        if reference.file_sha256(path) != record['label_file_sha256'] or reference.raw_hash(labels) != record['selected_labels_sha256']:
            raise ValueError('Native target identity changed.')
        xs.append(x); ys.append(labels)
        keys.append({'scene': record['scene_id'], 'role': role, 'queries': len(ids),
                     'query_ids_sha256': reference.raw_hash(ids), 'target_sha256': reference.raw_hash(labels)})
    return np.vstack(xs), np.concatenate(ys), keys


def stats_worker(plan, base, study, output):
    if plan['phase'] != 'formed':
        raise ValueError('A second statistics/correction cycle is not admitted.')
    import pandas as pd
    from experiments.ashrae.correction import write_development_stats
    chunks = [values_for(plan, base, record, study) for record in base['records'] if record['role'] == 'score']
    matrix = np.vstack(chunks)
    if len(matrix) != base['score_points']:
        raise ValueError('Correction statistics require all admitted validation query rows.')
    result = write_development_stats(Path(output),
        base=pd.DataFrame(matrix[:, :11], columns=reference.BASE_COLUMNS),
        additions=pd.DataFrame(matrix[:, 11:], columns=plan['columns']),
        extractor_path=Path(plan['source']), mapping_path=Path(plan['mapping']))
    return {'status': 'passed', 'stage': 'stats', 'plan_id': plan['plan_id'], 'reference_plan_id': base['plan_id'],
            'statistics_writer_sha256': plan['statistics_writer_sha256'], 'pandas_version': plan['pandas_version'],
            'statistics_rows': len(matrix), 'statistics': result,
            'statistics_artifact_sha256': {key: reference.file_sha256(result[key]) for key in ['baseline_stats_csv', 'expert_stats_csv', 'baseline_feature_description']},
            'row_keys': [{'scene': r['scene_id'], 'role': 'score', 'queries': r['query_count'],
                          'query_ids_sha256': r['query_ids_sha256']} for r in base['records'] if r['role'] == 'score'],
            'contains_labels_rewards_predictions_scores': False, 'learner_fits': 0}


def fit_worker(plan, base, study, output):
    if plan['phase'] != 'corrected':
        raise ValueError('Freeze the sole corrected artifact before fitting; no pre-correction fitting.')
    x, y, keys = load_role(plan, base, study, 'fit')
    if x.shape != (base['fit_points'], plan['learner_width']):
        raise ValueError('Matched full-cohort learner inputs changed.')
    started = perf_counter(); forest = RandomForestClassifier(**SETTINGS).fit(x, y); seconds = perf_counter() - started
    path = Path(output) / 'forest.joblib'; pending = path.with_suffix('.partial')
    joblib.dump(forest, pending, compress=0); pending.rename(path)
    return {'status': 'passed', 'stage': 'fit', 'arm': ARM, 'plan_id': plan['plan_id'], 'fit_seconds': seconds,
            'input_values_sha256': reference.raw_hash(x), 'input_targets_sha256': reference.raw_hash(y), 'row_keys': keys,
            'learner_params': forest.get_params(deep=False), 'model': {'path': str(path.resolve()), 'sha256': reference.file_sha256(path)}}


def receipt_path(study, plan, stage):
    return Path(study) / 'receipts' / f'{plan["phase"]}-{stage}.json'


def checked_response(study, plan, stage):
    receipt = json.loads(receipt_path(study, plan, stage).read_text())
    if receipt['status'] != 'passed' or receipt['plan_id'] != plan['plan_id']:
        raise ValueError('Required stage belongs to another candidate plan or failed.')
    path = reference.require_hash(receipt['response_path'], receipt['response_sha256'])
    result = json.loads(path.read_text())
    if result.get('status') != 'passed' or result.get('plan_id') != plan['plan_id'] or result.get('stage') != stage:
        raise ValueError('Stage response identity differs.')
    return result


def score_worker(plan, base, study, output):
    fitted = checked_response(study, plan, 'fit')
    path = reference.require_hash(fitted['model']['path'], fitted['model']['sha256'])
    forest = joblib.load(path)
    if forest.get_params(deep=False) != base['learner_params'] or forest.n_features_in_ != plan['learner_width']:
        raise ValueError('Matched learner parameters or feature width changed.')
    x, y, keys = load_role(plan, base, study, 'score')
    predicted = forest.predict(x)
    path = Path(output) / 'predictions.npy'
    with path.open('xb') as stream:
        np.save(stream, predicted, allow_pickle=False)
    return {'status': 'passed', 'stage': 'score', 'arm': ARM, 'plan_id': plan['plan_id'], 'fitted_model': fitted['model'],
            'input_values_sha256': reference.raw_hash(x), 'input_targets_sha256': reference.raw_hash(y), 'row_keys': keys,
            'metrics': reference.counts_metrics(confusion_matrix(y, predicted, labels=reference.CLASS_IDS)),
            'predictions': {'path': str(path.resolve()), 'sha256': reference.file_sha256(path)}}


def qualify_worker(plan, base, study, output):
    """Synthetic behavior only; no dataset observations or target access."""
    rng = np.random.default_rng(155)
    xyz = rng.uniform(-2, 2, size=(320, 3)).astype(np.float32)
    rgb = rng.uniform(0, 255, size=xyz.shape).astype(np.float32)
    scene = Scene('synthetic', xyz, rgb, np.ones(len(xyz), dtype=np.float32))
    ids = np.array([0, 12, 40, 81, 120, 199, 251, 319], dtype=np.int64)
    generated = load_generated(Path(plan['source']), Path(plan['mapping']), plan['source_sha256'], plan['mapping_sha256'])
    context = generated.for_scene(scene); values = context.transform(ids)
    checks = application_checks(generated, scene, ids, values, context)
    return {'status': 'passed', 'stage': 'qualify', 'plan_id': plan['plan_id'], 'synthetic_context_points': len(xyz),
            'queries': len(ids), 'width': values.shape[1], 'application_checks': checks,
            'values_sha256': reference.raw_hash(values), 'dataset_observations_used': False, 'learner_fits': 0}


def smoke_worker(plan, base, study, output):
    """Sixteen fixed admitted queries on one full training scene, with no target read."""
    record = next(r for r in base['records'] if r['role'] == 'fit')
    full_ids = reference.record_ids(base, record)
    ids = full_ids[np.unique(np.linspace(0, len(full_ids) - 1, 16, dtype=int))]
    scene = load_scene(base['dataset_root'], record['scene_id'])
    for key, array in [('xyz', scene.xyz), ('rgb', scene.rgb), ('intensity', scene.intensity)]:
        if {'shape': list(array.shape), 'dtype': array.dtype.str, 'sha256': reference.raw_hash(array)} != record['observations'][key]:
            raise ValueError('Training smoke context changed from the reference.')
    generated = load_generated(Path(plan['source']), Path(plan['mapping']), plan['source_sha256'], plan['mapping_sha256'])
    context = generated.for_scene(scene); values = context.transform(ids)
    checks = application_checks(generated, scene, ids, values, context)
    path = Path(output) / 'smoke_values.npy'
    with path.open('xb') as stream:
        np.save(stream, values, allow_pickle=False)
    return {'status': 'passed', 'stage': 'smoke', 'plan_id': plan['plan_id'], 'scene': record['scene_id'],
            'context_points': len(scene.xyz), 'queries': len(ids), 'query_ids_sha256': reference.raw_hash(ids),
            'application_checks': checks, 'values': {'path': str(path.resolve()), 'sha256': reference.file_sha256(path)},
            'learner_fits': 0, 'statistics_exported': False, 'labels_read': False,
            'not_a_timing_trial': True, 'does_not_materialize_full_admitted_query_block': True}


def bind_study(plan, study):
    study = Path(study).resolve()
    if os.name == 'nt' and len(str(study / 'attempts' / ('corrected-scene-' + 'f' * 32) / 'response.json')) > 235:
        raise ValueError('Use a shorter Windows study root.')
    study.mkdir(parents=True, exist_ok=True)
    identity = {'generation_record_sha256': plan['generation_record_sha256'], 'reference_plan_id': plan['reference_plan_id']}
    path = study / 'identity.json'
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError('Study belongs to a different fresh generation or reference cohort.')
    else:
        write_json(path, identity)
    return study


def worker_call(plan, plan_path, study, operation, record=None):
    if not resource_guard(3 * 2**30)['can_start']:
        raise RuntimeError('Three-GiB worker allowance plus 8-GiB reserve is unavailable.')
    # Component checks must not start or consume a later approved heavy phase's clock.
    window_name = plan['phase'] + '-' + operation if operation in {'qualify', 'smoke'} else plan['phase']
    window = Path(study) / 'resources' / window_name
    window.mkdir(parents=True, exist_ok=True)
    budget = window / 'budget.json'
    if not budget.exists():
        write_json(budget, {'started_utc': datetime.now(timezone.utc).isoformat(), 'plan_id': plan['plan_id'], 'seconds': 7200})
    timing = json.loads(budget.read_text())
    if timing['plan_id'] != plan['plan_id']:
        raise ValueError('Resource window belongs to a different candidate variant.')
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(timing['started_utc'])).total_seconds()
    ledger = window / 'executions.jsonl'
    worker_seconds = sum(json.loads(line)['execution'].get('elapsed_seconds', 0)
                         for line in ledger.read_text().splitlines()) if ledger.exists() else 0
    remaining = min(7200 - elapsed, 7200 - worker_seconds)
    if remaining <= 0:
        raise RuntimeError('The existing phase resource window expired; preserve partials and review.')
    seconds = {'qualify': 30, 'smoke': 60, 'scene': 120, 'stats': 600, 'fit': 600, 'score': 600}[operation]
    folder = Path(study) / 'attempts' / (plan['phase'] + '-' + operation + '-' + uuid4().hex)
    request = {'plan': str(Path(plan_path).resolve()), 'plan_id': plan['plan_id'], 'study': str(Path(study).resolve()),
               'operation': operation, 'record': record}
    command = [sys.executable, str(Path(__file__).resolve()), '--stage', 'worker', '--request', str(folder / 'request.json'),
               '--response', str(folder / 'response.json')]
    previous = {key: os.environ.get(key) for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}
    try:
        os.environ.update({key: '1' for key in previous})
        execution = execute_worker(request, folder, timeout_seconds=min(seconds, remaining),
                                   memory_limit_bytes=3 * 2**30, worker_command=command)
    finally:
        for key, value in previous.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
    with (window / 'executions.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(canonical({'operation': operation, 'scene': record['scene_id'] if record else None, 'execution': execution}) + '\n')
    if execution['status'] != 'passed':
        raise RuntimeError(f'{operation} failed or reached its literal bound; preserved {folder}.')
    return {'status': 'passed', 'plan_id': plan['plan_id'], 'response_path': str(folder / 'response.json'),
            'response_sha256': execution['response_sha256'], 'execution_path': str(folder / 'execution.json')}


def materialize(plan, base, plan_path, study):
    receipts = []
    for record in base['records']:
        if record['role'] not in plan['roles_for_materialization']:
            continue
        ids = reference.record_ids(base, record); meta = metadata(plan, record); path = cache_path(study, meta)
        if not path.exists():
            worker_call(plan, plan_path, study, 'scene', record)
        _, receipt = read_cache(path, meta, ids)
        receipts.append({'scene': record['scene_id'], 'role': record['role'], **receipt})
    result = {'status': 'passed', 'stage': 'materialize', 'plan_id': plan['plan_id'], 'records': receipts}
    path = receipt_path(study, plan, 'materialize')
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise ValueError('Completed materialization receipt changed.')
    else: write_json(path, result)
    return result


def checked_materialization(plan, base, study):
    receipt = json.loads(receipt_path(study, plan, 'materialize').read_text())
    expected = [r for r in base['records'] if r['role'] in plan['roles_for_materialization']]
    if receipt['status'] != 'passed' or receipt['plan_id'] != plan['plan_id'] or len(receipt['records']) != len(expected):
        raise ValueError('Required materialization is incomplete or belongs to another plan.')
    for record, cached in zip(expected, receipt['records'], strict=True):
        if (record['scene_id'], record['role']) != (cached['scene'], cached['role']):
            raise ValueError('Materialization scene/role order differs.')
        reference.require_hash(cached['path'], cached['file_sha256'])


def execute_stage(plan, base, plan_path, study, stage):
    if stage not in {'qualify', 'smoke'}:
        checked_materialization(plan, base, study)
    if stage == 'stats' and plan['phase'] != 'formed':
        raise ValueError('Only one pre-correction statistics pass is admitted.')
    if stage in {'fit', 'score'} and plan['phase'] != 'corrected':
        raise ValueError('Freeze the sole corrected selection before learner evaluation.')
    path = receipt_path(study, plan, stage)
    if path.exists():
        result = checked_response(study, plan, stage)
        for name in ['model', 'predictions']:
            if name in result: reference.require_hash(result[name]['path'], result[name]['sha256'])
        return {'status': 'reused', 'response': result}
    result = worker_call(plan, plan_path, study, stage)
    write_json(path, result)
    return result


def aggregate(plan, base, study):
    if plan['phase'] != 'corrected':
        raise ValueError('Only the frozen corrected artifact has an evaluation result.')
    fitted = checked_response(study, plan, 'fit'); scored = checked_response(study, plan, 'score')
    if scored['fitted_model'] != fitted['model']:
        raise ValueError('Saved predictions refer to another fitted model.')
    reference.require_hash(fitted['model']['path'], fitted['model']['sha256'])
    predictions = np.load(reference.require_hash(scored['predictions']['path'], scored['predictions']['sha256']), allow_pickle=False)
    ys, intervals = [], []; lo = 0
    for record in base['records']:
        if record['role'] != 'score': continue
        ids = reference.record_ids(base, record)
        y, path = reference.selected_labels(base['dataset_root'], record['scene_id'], ids)
        if reference.file_sha256(path) != record['label_file_sha256'] or reference.raw_hash(y) != record['selected_labels_sha256']:
            raise ValueError('Native validation targets changed.')
        ys.append(y); intervals.append((record['scene_id'], lo, lo + len(y))); lo += len(y)
    truth = np.concatenate(ys)
    if predictions.shape != truth.shape or not np.isin(predictions, reference.CLASS_IDS).all():
        raise ValueError('Saved predictions violate the matched scoring interface.')
    metrics = reference.counts_metrics(confusion_matrix(truth, predictions, labels=reference.CLASS_IDS))
    if metrics != scored['metrics']:
        raise ValueError('Independent prediction reconstruction differs from the saved score.')
    native = json.loads(reference.require_hash(plan['reference_comparison'], plan['reference_comparison_sha256']).read_text())
    if native['plan_id'] != base['plan_id'] or native['score_points'] != len(truth) or set(native['arms']) != set(REUSED_ARMS):
        raise ValueError('The five reusable references differ from the matched scoring cohort.')
    if [r['scene'] for r in native['by_scene']] != [r[0] for r in intervals]:
        raise ValueError('Reusable reference scene order differs from the fresh scoring order.')
    arms = native['arms'].copy()
    arms[ARM] = {'origin': 'one fresh generation plus one correction', 'metrics': metrics,
                 'model': fitted['model'], 'predictions': scored['predictions'], 'width': plan['learner_width']}
    result = {'status': 'passed', 'plan_id': plan['plan_id'], 'reference_plan_id': base['plan_id'], 'arms': arms,
              'fit_points': base['fit_points'], 'score_points': len(truth), 'new_learner_fits': 1,
              'reference_refits': 0, 'reference_comparison': plan['reference_comparison'],
              'reference_comparison_sha256': plan['reference_comparison_sha256'],
              'correction_passes': 1, 'official_test_used': False, 'api_calls_by_adapter': 0,
              'by_scene': [{'scene': scene, 'arms': {**native['by_scene'][i]['arms'], ARM: reference.counts_metrics(confusion_matrix(truth[a:b], predictions[a:b], labels=reference.CLASS_IDS))}}
                           for i, (scene, a, b) in enumerate(intervals)],
              'scope': 'development-guided candidate qualification; not isolated prompt causality or generation reliability'}
    path = Path(study) / 'comparison.json'
    if path.exists():
        if json.loads(path.read_text()) != result: raise ValueError('Preserve the prior comparison; it differs.')
    else: write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['plan', 'qualify', 'smoke', 'materialize', 'stats', 'fit', 'score', 'aggregate', 'worker'], default='plan')
    parser.add_argument('--phase', choices=['formed', 'corrected'], default='formed')
    parser.add_argument('--reference-plan', type=Path)
    parser.add_argument('--reference-comparison', type=Path, default=COMPARISON_REFERENCE)
    parser.add_argument('--reference-comparison-sha256', default=COMPARISON_REFERENCE_SHA)
    parser.add_argument('--source', type=Path); parser.add_argument('--source-sha256')
    parser.add_argument('--mapping', type=Path); parser.add_argument('--mapping-sha256')
    parser.add_argument('--generation-record', type=Path); parser.add_argument('--correction-record', type=Path)
    parser.add_argument('--save-plan', type=Path); parser.add_argument('--plan-file', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--request', type=Path); parser.add_argument('--response', type=Path)
    parser.add_argument('--run', action='store_true', help='Explicit execution selection; the applicable run still requires its standing release.')
    args = parser.parse_args(); reference.checkout_guard()
    if args.stage == 'plan':
        plan = make_plan(args)
        if args.save_plan: write_json(args.save_plan, plan)
        print(json.dumps(plan, indent=2)); return
    if args.stage == 'worker':
        try:
            request = json.loads(args.request.read_text()); plan, base = load_plan(request['plan'])
            if request['plan_id'] != plan['plan_id']: raise ValueError('Worker plan changed.')
            operation = request['operation']; output = args.response.parent; study = request['study']
            if operation == 'scene': result = scene_worker(plan, base, request['record'], study)
            else:
                operation_fn = {'qualify': qualify_worker, 'smoke': smoke_worker, 'stats': stats_worker,
                                'fit': fit_worker, 'score': score_worker}[operation]
                result = operation_fn(plan, base, study, output)
        except Exception as error:
            result = {'status': 'rejected', 'error_type': type(error).__name__, 'error': str(error)}
        write_json(args.response, result); return
    if not args.run:
        parser.error('Execution stages require explicit --run in addition to the applicable scope release.')
    plan, base = load_plan(args.plan_file); study = bind_study(plan, args.output_dir)
    if args.stage == 'materialize': result = materialize(plan, base, args.plan_file, study)
    elif args.stage == 'aggregate': result = aggregate(plan, base, study)
    else: result = execute_stage(plan, base, args.plan_file, study, args.stage)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
