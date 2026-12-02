"""Resumable frozen-peer qualification on the admitted 420k/247827 cohort.

Stages are separate: plan (read-only unless --save-plan), materialize, fit,
score and aggregate. No API, reference feature recomputation or test scoring.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.semanticurban.data import CLASS_IDS, load_scene, read_splits
from experiments.semanticurban.feature_cache import file_sha256
from experiments.semanticurban.features import BASE_COLUMNS, THOMAS_COLUMNS
from experiments.semanticurban.generated import _feature_names
from experiments.semanticurban.llmfe_adapter import execute_worker, resource_guard, write_json
from experiments.semanticurban.llmfe_matched import (
    CURRENT_MAPPING_SHA, CURRENT_SOURCE_SHA, canonical, metrics, raw_hash, verified_cache,
)
from experiments.semanticurban.llmfe_worker import candidate_additions, qualify_application
from experiments.semanticurban.run_generated_validation import GENERATED_CHUNK
from experiments.semanticurban.run_specialist_pilot import confusion_metrics
from experiments.semanticurban.run_training_scale import validate_selection
from experiments.semanticurban.run_validation_scale import SETTINGS

MANIFEST_SHA = 'ba8b7bc57006a941b0402a03a9af2a0363ae9c1276ee86d037b0368474cad278'
PRIOR_SHA = '0c337451bde517cbd8f5cf0cc2057d31f77c7282a42709b2c74d106596c0937f'
VALIDATION_SHA = '48b48e5b659568c03dc119c0d46c01b238323c00a57f046548ad7fa313d55895'
SELECTION_SHA = '192b5bc6ef5fa3c686cca334c7118e79328ad15885b6369d099b6151b13e4a30'
FIT_SHA = 'db617e1e21f5ee74dd2fc659864d238f979a7d16a00b90f15236bbfb8b998a89'
PEER_SHA = '6429c6b743e29367d85be036b86ca0abe3a72fea8a0612b7a9097aae0dc77428'
ARMS = {'base_plus_peer1': 43, 'base_plus_current_plus_peer1_height': 32}
OLD_ARMS = {'base': 11, 'base_plus_thomas': 196, 'base_plus_generated': 27}
SCHEMA = 'semanticurban.llmfe.full-cohort.v1'
PEER_SCHEMA = 'semanticurban.llmfe.peer-scene.v1'
WORKER_GIB = 3
SCENE_SECONDS = 120
FIT_SECONDS = 600
SCORE_SECONDS = 600
BATCH_SECONDS = 7200


def versions():
    return {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
            'sklearn': sklearn.__version__, 'joblib': joblib.__version__}


def checkout_guard():
    import subprocess
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPO, text=True).strip()
    if REPO != Path('E:/repos/LLM_traffic_query') or branch != 'rework':
        raise ValueError('Urban execution belongs to the original rework checkout.')


def require_hash(path, expected):
    path = Path(path).resolve(strict=True)
    if file_sha256(path) != expected:
        raise ValueError(f'Pinned input changed: {path}')
    return path


def source_versions():
    names = ['llmfe_scale.py', 'llmfe_matched.py', 'llmfe_adapter.py', 'llmfe_worker.py',
             'features.py', 'generated.py', 'data.py', 'feature_cache.py',
             'run_training_scale.py', 'run_validation_scale.py', 'run_specialist_pilot.py']
    return {str(Path(__file__).with_name(name)): file_sha256(Path(__file__).with_name(name)) for name in names}


def source_guard(plan):
    if plan['schema'] != SCHEMA or plan['versions'] != versions():
        raise ValueError('Plan schema or qualified environment changed.')
    if plan['source_versions'] != source_versions():
        raise ValueError('An implementation changed after planning; create a new plan explicitly.')
    for record in plan['pinned_files'].values():
        require_hash(record['path'], record['sha256'])


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = sha256(canonical({k: v for k, v in plan.items() if k != 'plan_id'}).encode()).hexdigest()
    if plan['plan_id'] != expected:
        raise ValueError('Frozen plan identity changed.')
    source_guard(plan)
    return plan


def validate_ids(ids, count=None):
    ids = np.asarray(ids, dtype='<i8')
    if ids.ndim != 1 or not len(ids) or np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError('Query IDs must be nonempty, ascending and unique.')
    if count is not None and len(ids) != count:
        raise ValueError('The frozen query count changed.')
    return ids


def selected_labels(dataset, scene, ids):
    path = Path(dataset) / 'datasets/Univ/npy_05' / f'{scene}_segment.npy'
    raw = np.load(path, mmap_mode='r', allow_pickle=False).reshape(-1)
    labels = np.asarray(raw[ids], dtype=np.uint8)
    if not np.array_equal(labels, raw[ids]) or not np.isin(labels, CLASS_IDS).all():
        raise ValueError('Admitted targets became invalid or ignored.')
    return labels, path


def acquisition_index(dataset):
    result = {}
    for name in ['training420k_acquisition.json', 'validation_scale_acquisition.json']:
        document = json.loads((Path(dataset) / name).read_text())
        for row in document['verified_members']:
            if row['name'].endswith('_segment.npy'):
                if row['name'] in result and result[row['name']] != row['sha256']:
                    raise ValueError('Historical label receipts disagree.')
                result[row['name']] = row['sha256']
    return result


def check_forest(path, width, expected_params):
    forest = joblib.load(path)
    if forest.get_params(deep=False) != expected_params or forest.n_features_in_ != width:
        raise ValueError('Archived learner parameters or feature interface differ.')
    if len(forest.estimators_) != SETTINGS['n_estimators'] or any(t.n_features_in_ != width for t in forest.estimators_):
        raise ValueError('Archived learner members differ.')
    result = {'params': forest.get_params(deep=False), 'features': forest.n_features_in_,
              'trees': len(forest.estimators_), 'classes': forest.classes_.tolist()}
    del forest
    gc.collect()
    return result


def make_plan(args):
    """Read all reference caches, target identity and model params; run no model."""
    checkout_guard()
    dataset = Path(args.dataset_root).resolve(strict=True)
    reference = Path(args.reference_results).resolve(strict=True)
    generated = Path(args.generated_source).resolve(strict=True)
    mapping = Path(args.generated_mapping).resolve(strict=True)
    peer = require_hash(args.peer_source, PEER_SHA)
    pinned = {
        'manifest': (dataset / 'training420k_uniform_samples.json', MANIFEST_SHA),
        'prior_manifest': (dataset / 'validation_scale_samples.json', PRIOR_SHA),
        'validation': (reference / 'validation.json', VALIDATION_SHA),
        'selection': (reference / 'selection.json', SELECTION_SHA),
        'fit': (reference / 'fit.json', FIT_SHA),
        'generated_source': (generated, CURRENT_SOURCE_SHA), 'generated_mapping': (mapping, CURRENT_MAPPING_SHA),
        'peer_source': (peer, PEER_SHA),
    }
    for name in ['training420k_acquisition.json', 'validation_scale_acquisition.json']:
        p = dataset / name
        pinned[name] = (p, file_sha256(p))
    for path, digest in pinned.values():
        require_hash(path, digest)
    manifest = json.loads(pinned['manifest'][0].read_text())
    prior = json.loads(pinned['prior_manifest'][0].read_text())
    splits = read_splits(dataset)
    validate_selection(manifest, prior, splits)
    selection = json.loads(pinned['selection'][0].read_text())
    validation = json.loads(pinned['validation'][0].read_text())
    fit = json.loads(pinned['fit'][0].read_text())
    native_environment = {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
                          'scikit_learn': sklearn.__version__, 'joblib': joblib.__version__}
    if selection['environment'] != native_environment:
        raise ValueError('The archived learner environment differs from the qualified interpreter.')
    if selection['sample_manifest_sha256'] != MANIFEST_SHA or selection['archived_manifest_sha256'] != PRIOR_SHA:
        raise ValueError('Archived reference selection changed.')
    for role, key in [('fit', 'fit_scenes'), ('score', 'score_scenes')]:
        if [r['scene_id'] for r in manifest[role]] != selection[key]:
            raise ValueError('Reference scene order differs from the cohort.')
    names = list(_feature_names(mapping.read_bytes()))
    expected_columns = {'base': list(BASE_COLUMNS), 'base_plus_thomas': list(BASE_COLUMNS + THOMAS_COLUMNS),
                        'base_plus_generated': list(BASE_COLUMNS) + names}
    if selection['columns'] != expected_columns or fit['settings'] != SETTINGS:
        raise ValueError('Reference feature columns or fitting settings changed.')
    params = RandomForestClassifier(**SETTINGS).get_params(deep=False)
    models = {}
    for arm, width in OLD_ARMS.items():
        row = fit['learner'][arm]
        path = require_hash(row['path'], row['sha256'])
        if not path.is_relative_to(reference):
            raise ValueError('Reference model is outside the selected archive.')
        models[arm] = {'path': str(path), 'sha256': row['sha256'], **check_forest(path, width, params)}
    labels_index = acquisition_index(dataset)
    specialist_impl = {'features_sha256': file_sha256(Path(__file__).with_name('features.py'))}
    generated_impl = {'source_sha256': CURRENT_SOURCE_SHA, 'mapping_sha256': CURRENT_MAPPING_SHA,
                      'adapter_sha256': file_sha256(Path(__file__).with_name('generated.py')), 'query_chunk': GENERATED_CHUNK}
    by_scene = {r['scene_id']: r for r in validation['by_scene']}
    records = []
    supports = {'fit': np.zeros(23, dtype=np.int64), 'score': np.zeros(23, dtype=np.int64)}
    for role in ['fit', 'score']:
        for number, row in enumerate(manifest[role]):
            scene_id = row['scene_id']
            ids = validate_ids(row['point_indices'], 4000 if role == 'fit' else None)
            receipt = json.loads((reference / f'fit_{scene_id}.json').read_text()) if role == 'fit' else by_scene[scene_id]
            if receipt['points' if role == 'fit' else 'score_points'] != len(ids):
                raise ValueError('Historical query count differs.')
            blocks = {}
            observation = None
            for key, columns, block, implementation in [
                ('specialist', BASE_COLUMNS + THOMAS_COLUMNS, 'base-thomas', specialist_impl),
                ('generated', names, 'generated', generated_impl),
            ]:
                old_arm = 'base_plus_thomas' if key == 'specialist' else 'base_plus_generated'
                path = Path(receipt['cache'][old_arm]['path']).resolve(strict=True)
                if not path.is_relative_to(dataset):
                    raise ValueError('Reference cache is outside the dataset tree.')
                values, meta, block_receipt = verified_cache(
                    path, scene_id=scene_id, full_ids=ids, columns=columns, block=block,
                    implementation=implementation, allowed_manifests={MANIFEST_SHA, PRIOR_SHA})
                if observation is not None and observation != meta['observation_arrays']:
                    raise ValueError('Reference blocks used different scene observations.')
                observation = meta['observation_arrays']
                blocks[key] = {**block_receipt, 'block': block, 'columns': list(columns), 'implementation': implementation}
                del values
            scene = load_scene(dataset, scene_id)  # Headers only; materialization rehashes complete observations.
            for key, values in [('xyz', scene.xyz), ('rgb', scene.rgb), ('intensity', scene.intensity)]:
                if {'shape': list(values.shape), 'dtype': values.dtype.str} != {k: observation[key][k] for k in ['shape', 'dtype']}:
                    raise ValueError('Observation header differs from the historical block.')
            labels, label_path = selected_labels(dataset, scene_id, ids)
            label_digest = labels_index.get(label_path.name)
            if label_digest is None or file_sha256(label_path) != label_digest:
                raise ValueError('Label file differs from the original acquisition receipt.')
            supports[role] += np.bincount(labels, minlength=24)[1:]
            records.append({'role': role, 'role_index': number, 'scene_id': scene_id, 'query_count': len(ids),
                            'query_ids_sha256': raw_hash(ids), 'selected_labels_sha256': raw_hash(labels),
                            'label_file': str(label_path), 'label_file_sha256': label_digest,
                            'observations': observation, 'context_points': len(scene.xyz),
                            'observation_bytes': sum(a.nbytes for a in [scene.xyz, scene.rgb, scene.intensity]),
                            'reference_caches': blocks})
            print(f'Checked reference caches and target identity: {scene_id}', file=sys.stderr, flush=True)
    if supports['fit'].tolist() != fit['class_support'] or supports['score'].tolist() != np.asarray(validation['pooled']['base']['confusion_matrix']).sum(axis=1).tolist():
        raise ValueError('Current selected targets differ from the native fit/score support.')
    plan = {'schema': SCHEMA, 'scope': 'two frozen new arms; no API, new reference fitting/extraction or official test',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'checkout': str(REPO),
            'dataset_root': str(dataset), 'reference_results': str(reference), 'peer_source': str(peer),
            'pinned_files': {k: {'path': str(p.resolve()), 'sha256': d} for k, (p, d) in pinned.items()},
            'source_versions': source_versions(), 'versions': versions(), 'learner_params': params,
            'reference_models': models, 'generated_columns': names, 'peer_width': 32,
            'arms': ARMS, 'peer_height_addition_indices': list(range(27, 32)),
            'fit_points': int(supports['fit'].sum()), 'score_points': int(supports['score'].sum()),
            'class_support': {k: v.tolist() for k, v in supports.items()}, 'records': records,
            'limits': {'worker_memory_gib': WORKER_GIB, 'memory_reserve_gib': 8, 'scene_seconds': SCENE_SECONDS,
                       'fit_seconds': FIT_SECONDS, 'score_seconds': SCORE_SECONDS, 'batch_seconds': BATCH_SECONDS,
                       'workers': 1, 'learner_threads': 1, 'device': 'cpu'},
            'jobs': [{'stage': 'materialize', 'scene': r['scene_id'], 'role': r['role'], 'queries': r['query_count']} for r in records]
                    + [{'stage': stage, 'arm': arm, 'width': width} for arm, width in ARMS.items() for stage in ['fit', 'score']]
                    + [{'stage': 'aggregate', 'references_reused': list(OLD_ARMS)}],
            'reference_features_recomputed': False, 'reference_models_refitted': False,
            'observation_check': 'historical reference hashes and current headers in plan; full current observation hashes inside scene worker',
            'label_identity': 'full segment.npy SHA256 matches original acquisition receipt; selected targets hashed in admitted row order'}
    if (plan['fit_points'], plan['score_points'], len(records)) != (420000, 247827, 120):
        raise ValueError('The full admitted workload changed.')
    plan['plan_id'] = sha256(canonical(plan).encode()).hexdigest()
    return plan


def record_ids(plan, record):
    manifest = json.loads(Path(plan['pinned_files']['manifest']['path']).read_text())
    row = manifest[record['role']][record['role_index']]
    ids = validate_ids(row['point_indices'], record['query_count'])
    if row['scene_id'] != record['scene_id'] or raw_hash(ids) != record['query_ids_sha256']:
        raise ValueError('Planned scene/query order changed.')
    return ids


def peer_metadata(plan, record):
    return {'schema': PEER_SCHEMA, 'scene': record['scene_id'], 'role': record['role'],
            'source_sha256': PEER_SHA, 'plan_id': plan['plan_id'], 'versions': plan['versions'],
            'observations': record['observations'], 'query_ids_sha256': record['query_ids_sha256'],
            'width': 32, 'contract': 'full-observation-scene; caller-query-order; fresh sequential scene cache'}


def peer_cache_path(root, metadata):
    key = sha256(canonical(metadata).encode()).hexdigest()
    return Path(root) / metadata['scene'] / f'peer1-{key}.npz'


def read_peer_cache(path, metadata, ids):
    path = Path(path)
    if path.name != peer_cache_path(path.parent.parent, metadata).name:
        raise ValueError('Peer cache key differs.')
    with np.load(path, allow_pickle=False) as archive:
        values = archive['matrix']
        if (archive['metadata'].item() != canonical(metadata)
                or not np.array_equal(archive['query_indices'], np.asarray(ids, dtype='<i8'))
                or raw_hash(ids) != metadata['query_ids_sha256']
                or values.shape != (len(ids), 32) or values.dtype != np.float32
                or not np.isfinite(values).all() or archive['matrix_sha256'].item() != raw_hash(values)):
            raise ValueError('Peer cache provenance, order or values differ; preserve and investigate it.')
        checks = json.loads(archive['application_checks'].item())
        if not all(checks.get(k) is True for k in ['warm_reversed_order', 'fresh_cache_chunking', 'warm_repeat']):
            raise ValueError('Peer cache lacks passing application checks.')
        return values.copy(), {'path': str(path.resolve()), 'file_sha256': file_sha256(path),
                               'matrix_sha256': raw_hash(values), 'application_checks': checks}


def save_peer_cache(path, metadata, ids, values, checks):
    path = Path(path)
    if path.exists():
        return read_peer_cache(path, metadata, ids)[1]
    if values.shape != (len(ids), 32) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Peer values do not satisfy the frozen 32-column interface.')
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.parent / f'.pending-{uuid4().hex}.npz'
    with pending.open('xb') as stream:
        np.savez(stream, metadata=canonical(metadata), query_indices=np.asarray(ids, dtype='<i8'), matrix=values,
                 matrix_sha256=raw_hash(values), application_checks=canonical(checks))
        stream.flush()
        os.fsync(stream.fileno())
    # The serial scene scheduler prevents racing writers; never replace an existing completed cache.
    if path.exists():
        raise FileExistsError('Another completed cache appeared; partial output was preserved.')
    pending.rename(path)
    return read_peer_cache(path, metadata, ids)[1]


def worker_scene(plan, record, study):
    ids = record_ids(plan, record)
    scene = load_scene(plan['dataset_root'], record['scene_id'])
    for field, array in [('xyz', scene.xyz), ('rgb', scene.rgb), ('intensity', scene.intensity)]:
        actual = {'shape': list(array.shape), 'dtype': array.dtype.str, 'sha256': raw_hash(array)}
        if actual != record['observations'][field]:
            raise ValueError('Full scene observations changed from the reference; no extraction is allowed.')
    metadata = peer_metadata(plan, record)
    path = peer_cache_path(Path(study) / 'peer-cache', metadata)
    if path.exists():
        _, receipt = read_peer_cache(path, metadata, ids)
        return {'status': 'passed', 'cache_hit': True, 'receipt': receipt}
    source = require_hash(plan['peer_source'], PEER_SHA)
    namespace = {'np': np}
    exec(compile(source.read_text(encoding='utf-8'), str(source), 'exec'), namespace)
    cache = {}
    values = candidate_additions(namespace['modify_features'], scene, ids, max_new_columns=32, expected_width=32, cache=cache)
    checks = qualify_application(namespace['modify_features'], scene, ids, values, cache, max_new_columns=32)
    receipt = save_peer_cache(path, metadata, ids, values, checks)
    return {'status': 'passed', 'cache_hit': False, 'receipt': receipt}


def reference_values(plan, record, kind):
    receipt = record['reference_caches'][kind]
    require_hash(receipt['path'], receipt['file_sha256'])
    values, meta, _ = verified_cache(receipt['path'], scene_id=record['scene_id'], full_ids=record_ids(plan, record),
                                    columns=receipt['columns'], block=receipt['block'], implementation=receipt['implementation'],
                                    allowed_manifests={MANIFEST_SHA, PRIOR_SHA})
    if meta['observation_arrays'] != record['observations']:
        raise ValueError('Reference observation identity differs.')
    return values


def arm_matrix(base, current, peer, arm):
    if base.shape[1] != 11 or peer.shape[1] != 32 or current.shape[1] != 16:
        raise ValueError('An arm input width changed.')
    if not (len(base) == len(current) == len(peer)):
        raise ValueError('Arm row alignment changed.')
    if arm == 'base_plus_peer1':
        return np.column_stack([base, peer])
    if arm == 'base_plus_current_plus_peer1_height':
        return np.column_stack([base, current, peer[:, 27:32]])
    raise ValueError('Only the two agreed new arms may be fitted.')


def counts_metrics(confusion):
    result = confusion_metrics(np.asarray(confusion, dtype=np.int64))
    info = list(result['per_class'].values())
    result['miou23_absent_zero'] = float(np.mean([item['iou'] or 0. for item in info]))
    result['miou_positive_gt_classes'] = float(np.mean([item['iou'] or 0. for item in info if item['support'] > 0]))
    result['positive_gt_class_ids'] = [class_id for class_id, item in result['per_class'].items() if item['support'] > 0]
    return json.loads(json.dumps(result, allow_nan=False))


def peer_values(plan, record, study):
    ids = record_ids(plan, record)
    metadata = peer_metadata(plan, record)
    return read_peer_cache(peer_cache_path(Path(study) / 'peer-cache', metadata), metadata, ids)[0]


def load_role(plan, study, role, arm):
    parts, targets, keys = [], [], []
    for record in plan['records']:
        if record['role'] != role:
            continue
        ids = record_ids(plan, record)
        specialist = reference_values(plan, record, 'specialist')
        current = reference_values(plan, record, 'generated')
        peer = peer_values(plan, record, study)
        labels, label_path = selected_labels(plan['dataset_root'], record['scene_id'], ids)
        if file_sha256(label_path) != record['label_file_sha256'] or raw_hash(labels) != record['selected_labels_sha256']:
            raise ValueError('Native target identity changed after planning.')
        parts.append(arm_matrix(specialist[:, :11], current, peer, arm))
        targets.append(labels)
        keys.append({'scene': record['scene_id'], 'role': role, 'queries': len(ids),
                     'query_ids_sha256': raw_hash(ids), 'selected_labels_sha256': raw_hash(labels)})
    return np.vstack(parts), np.concatenate(targets), keys


def worker_fit(plan, study, arm, output):
    if arm not in ARMS:
        raise ValueError('Refitting an archived reference is prohibited.')
    x, y, keys = load_role(plan, study, 'fit', arm)
    if x.shape != (plan['fit_points'], ARMS[arm]) or np.bincount(y, minlength=24)[1:].tolist() != plan['class_support']['fit']:
        raise ValueError('Fit workload/target support changed.')
    started = perf_counter()
    forest = RandomForestClassifier(**SETTINGS).fit(x, y)
    elapsed = perf_counter() - started
    path = Path(output) / 'forest.joblib'
    pending = path.with_suffix('.partial')
    joblib.dump(forest, pending, compress=0)
    pending.rename(path)
    return {'status': 'passed', 'arm': arm, 'plan_id': plan['plan_id'], 'points': len(y), 'width': x.shape[1],
            'learner_params': forest.get_params(deep=False), 'row_keys': keys, 'fit_seconds': elapsed,
            'input_values_sha256': raw_hash(x), 'input_targets_sha256': raw_hash(y),
            'model': {'path': str(path.resolve()), 'sha256': file_sha256(path)}}


def stage_receipt(study, stage, arm=None):
    return Path(study) / ('receipts' if arm is None else f'arms/{arm}') / f'{stage}.json'


def checked_stage_receipt(plan, study, stage, arm):
    receipt = json.loads(stage_receipt(study, stage, arm).read_text())
    if receipt['status'] != 'passed' or receipt['plan_id'] != plan['plan_id']:
        raise ValueError('Required prior stage is incomplete or belongs to another plan.')
    require_hash(receipt['response_path'], receipt['response_sha256'])
    response = json.loads(Path(receipt['response_path']).read_text())
    if response.get('status') != 'passed' or response.get('plan_id') != plan['plan_id'] or response.get('arm') != arm:
        raise ValueError('Saved response belongs to a different plan/arm or did not pass.')
    return response


def worker_score(plan, study, arm, output):
    fitted = checked_stage_receipt(plan, study, 'fit', arm)
    path = require_hash(fitted['model']['path'], fitted['model']['sha256'])
    forest = joblib.load(path)
    if forest.get_params(deep=False) != plan['learner_params'] or forest.n_features_in_ != ARMS[arm]:
        raise ValueError('New frozen forest changed before scoring.')
    x, y, keys = load_role(plan, study, 'score', arm)
    if x.shape != (plan['score_points'], ARMS[arm]) or np.bincount(y, minlength=24)[1:].tolist() != plan['class_support']['score']:
        raise ValueError('Scoring workload/target support changed.')
    started = perf_counter()
    predicted = forest.predict(x)
    elapsed = perf_counter() - started
    path = Path(output) / 'predictions.npy'
    with path.with_suffix('.partial').open('xb') as stream:
        np.save(stream, predicted, allow_pickle=False)
    path.with_suffix('.partial').rename(path)
    return {'status': 'passed', 'arm': arm, 'plan_id': plan['plan_id'], 'row_keys': keys,
            'fitted_model': fitted['model'],
            'prediction_seconds': elapsed, 'metrics': counts_metrics(confusion_matrix(y, predicted, labels=CLASS_IDS)),
            'input_values_sha256': raw_hash(x), 'input_targets_sha256': raw_hash(y),
            'predictions': {'path': str(path.resolve()), 'sha256': file_sha256(path)}}


def elapsed_budget(study):
    ledger = Path(study) / 'executions.jsonl'
    if not ledger.exists():
        return 0.0
    return sum(json.loads(line)['execution']['elapsed_seconds'] for line in ledger.read_text().splitlines() if line.strip())


def remaining_budget(study):
    budget_path = Path(study) / 'budget.json'
    if not budget_path.exists():
        return BATCH_SECONDS - elapsed_budget(study)
    budget = json.loads(budget_path.read_text())
    elapsed_wall = (datetime.now(timezone.utc) - datetime.fromisoformat(budget['started_utc'])).total_seconds()
    return min(BATCH_SECONDS - elapsed_budget(study), BATCH_SECONDS - elapsed_wall)


def run_child(plan, plan_path, study, operation, *, record=None, arm=None):
    resources = resource_guard(WORKER_GIB * 2**30)
    if not resources['can_start']:
        raise RuntimeError('The worker allowance plus 8-GiB reserve is unavailable; no worker or budget clock was started.')
    remaining = remaining_budget(study)
    seconds = SCENE_SECONDS if operation == 'scene' else FIT_SECONDS if operation == 'fit' else SCORE_SECONDS
    if remaining <= 0:
        raise RuntimeError('The two-hour batch deadline or cumulative worker budget is exhausted; preserve partial work and review.')
    request = {'plan': str(Path(plan_path).resolve()), 'plan_id': plan['plan_id'], 'study': str(Path(study).resolve()),
               'operation': operation, 'record': record, 'arm': arm}
    output = Path(study) / 'attempts' / f'{operation}-{record["scene_id"] if record else arm}-{uuid4().hex}'
    command = [sys.executable, str(Path(__file__).resolve()), '--stage', 'worker', '--request', str(output / 'request.json'),
               '--response', str(output / 'response.json')]
    # This is a CPU-one diagnostic, including NumPy/SciPy pools inherited by children.
    names = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
    previous = {name: os.environ.get(name) for name in names}
    budget = Path(study) / 'budget.json'
    if not budget.exists():
        write_json(budget, {'plan_id': plan['plan_id'], 'started_utc': datetime.now(timezone.utc).isoformat(),
                            'wall_limit_seconds': BATCH_SECONDS, 'worker_limit_seconds': BATCH_SECONDS})
    try:
        os.environ.update({name: '1' for name in names})
        execution = execute_worker(request, output, timeout_seconds=min(seconds, remaining),
                                   memory_limit_bytes=WORKER_GIB * 2**30, worker_command=command)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    entry = {'operation': operation, 'arm': arm, 'scene': record['scene_id'] if record else None,
             'execution': {**execution, 'elapsed_seconds': execution.get('elapsed_seconds', 0)}}
    with (Path(study) / 'executions.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(canonical(entry) + '\n')
    if execution['status'] != 'passed':
        raise RuntimeError(f'{operation} did not pass; retained {output}: {execution["status"]}')
    return {'status': 'passed', 'plan_id': plan['plan_id'], 'response_path': str(output / 'response.json'),
            'response_sha256': execution['response_sha256'], 'execution_path': str(output / 'execution.json')}


def bind_study(plan, study):
    study = Path(study).resolve()
    candidate_paths = [study / 'attempts' / ('score-base_plus_current_plus_peer1_height-' + 'f' * 32) / 'response.json',
                       study / 'peer-cache' / max((r['scene_id'] for r in plan.get('records', [])), key=len, default='fixture') / ('peer1-' + 'f' * 64 + '.npz')]
    if os.name == 'nt' and max(map(lambda path: len(str(path)), candidate_paths)) > 235:
        raise ValueError('Study root is too long for portable Windows paths; use a shorter new run root.')
    study.mkdir(parents=True, exist_ok=True)
    path = study / 'identity.json'
    if path.exists():
        if json.loads(path.read_text()) != {'plan_id': plan['plan_id']}:
            raise ValueError('Output directory belongs to another plan; choose a new directory.')
    else:
        write_json(path, {'plan_id': plan['plan_id']})
    budget = study / 'budget.json'
    if budget.exists() and json.loads(budget.read_text())['plan_id'] != plan['plan_id']:
        raise ValueError('Batch resource allowance belongs to another plan.')
    return study


def materialize(plan, plan_path, study):
    study = bind_study(plan, study)
    receipts = []
    for record in plan['records']:
        ids = record_ids(plan, record)
        metadata = peer_metadata(plan, record)
        path = peer_cache_path(study / 'peer-cache', metadata)
        if not path.exists():
            run_child(plan, plan_path, study, 'scene', record=record)
        _, receipt = read_peer_cache(path, metadata, ids)
        receipts.append({'scene': record['scene_id'], 'role': record['role'], **receipt})
        print(f'Qualified frozen peer cache: {record["scene_id"]}', flush=True)
    final = {'status': 'passed', 'plan_id': plan['plan_id'], 'records': receipts,
             'elapsed_worker_seconds': elapsed_budget(study)}
    path = stage_receipt(study, 'materialize')
    if path.exists():
        if json.loads(path.read_text())['records'] != receipts:
            raise ValueError('Completed materialization receipt changed.')
    else:
        write_json(path, final)
    return final


def checked_materialization(plan, study):
    document = json.loads(stage_receipt(study, 'materialize').read_text())
    if document.get('status') != 'passed' or document.get('plan_id') != plan['plan_id']:
        raise ValueError('Materialization receipt belongs to another plan or is incomplete.')
    if len(document['records']) != len(plan['records']):
        raise ValueError('Materialization scene inventory changed.')
    for record, receipt in zip(plan['records'], document['records'], strict=True):
        metadata = peer_metadata(plan, record)
        path = peer_cache_path(Path(study) / 'peer-cache', metadata)
        if receipt['scene'] != record['scene_id'] or receipt['role'] != record['role'] or Path(receipt['path']) != path:
            raise ValueError('Materialization scene/role/order differs.')
        require_hash(path, receipt['file_sha256'])
    return document


def run_model_stage(plan, plan_path, study, stage, arm):
    study = bind_study(plan, study)
    if arm not in ARMS:
        raise ValueError('Only the two new arms are admitted.')
    checked_materialization(plan, study)
    destination = stage_receipt(study, stage, arm)
    if destination.exists():
        response = checked_stage_receipt(plan, study, stage, arm)
        for artifact in ['model' if stage == 'fit' else 'predictions']:
            require_hash(response[artifact]['path'], response[artifact]['sha256'])
        return {'status': 'reused', 'receipt': str(destination)}
    result = run_child(plan, plan_path, study, stage, arm=arm)
    write_json(destination, result)
    return result


def aggregate(plan, study):
    """Reconstruct new counts from saved predictions; reuse native reference counts."""
    study = bind_study(plan, study)
    truth, scenes = [], []
    offset = 0
    for record in plan['records']:
        if record['role'] != 'score':
            continue
        ids = record_ids(plan, record)
        labels, path = selected_labels(plan['dataset_root'], record['scene_id'], ids)
        if file_sha256(path) != record['label_file_sha256'] or raw_hash(labels) != record['selected_labels_sha256']:
            raise ValueError('Validation targets changed before aggregation.')
        truth.append(labels)
        scenes.append((record, offset, offset + len(labels)))
        offset += len(labels)
    truth = np.concatenate(truth)
    reference = json.loads(Path(plan['pinned_files']['validation']['path']).read_text())
    arms = {name: {'origin': 'reused native result; no refit/re-extraction', 'metrics': counts_metrics(reference['pooled'][name]['confusion_matrix']),
                   'model': plan['reference_models'][name]} for name in OLD_ARMS}
    by_scene = {r['scene_id']: {'scene': r['scene_id'], 'arms': {name: counts_metrics(value['confusion_matrix']) for name, value in r['arms'].items()}} for r in reference['by_scene']}
    for arm in ARMS:
        fitted = checked_stage_receipt(plan, study, 'fit', arm)
        scored = checked_stage_receipt(plan, study, 'score', arm)
        if scored['fitted_model'] != fitted['model']:
            raise ValueError('Saved predictions were produced by another fitted model.')
        require_hash(fitted['model']['path'], fitted['model']['sha256'])
        path = require_hash(scored['predictions']['path'], scored['predictions']['sha256'])
        predicted = np.load(path, allow_pickle=False)
        if predicted.shape != truth.shape or not np.isin(predicted, CLASS_IDS).all():
            raise ValueError('Saved predictions differ from the admitted scoring interface.')
        recovered = counts_metrics(confusion_matrix(truth, predicted, labels=CLASS_IDS))
        if recovered != scored['metrics']:
            raise ValueError('Independent saved-prediction reconstruction differs from worker score.')
        arms[arm] = {'origin': 'new frozen-artifact diagnostic fit', 'metrics': recovered,
                     'model': fitted['model'], 'predictions': scored['predictions'], 'fit_seconds': fitted['fit_seconds']}
        for record, lo, hi in scenes:
            by_scene[record['scene_id']]['arms'][arm] = counts_metrics(confusion_matrix(truth[lo:hi], predicted[lo:hi], labels=CLASS_IDS))
    result = {'status': 'passed', 'plan_id': plan['plan_id'], 'arms': arms,
              'by_scene': list(by_scene.values()), 'score_points': len(truth),
              'score_support': np.bincount(truth, minlength=24)[1:].tolist(),
              'metric_conventions': {'primary': '23 class IoUs, absent classes zero; counts pooled before macro averaging',
                                     'sensitivity': 'positive ground-truth classes only; same IDs in every arm'},
              'manual_combination': 'current plus peer height is a manual diagnostic, not refined pipeline output',
              'reference_models_refitted': False, 'reference_features_recomputed': False,
              'new_api_calls': 0, 'official_test_used': False, 'elapsed_worker_seconds': elapsed_budget(study)}
    path = study / 'comparison.json'
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise ValueError('Saved aggregate differs; preserve the prior artifact.')
    else:
        write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['plan', 'materialize', 'fit', 'score', 'aggregate', 'worker'], default='plan')
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--reference-results', type=Path)
    parser.add_argument('--peer-source', type=Path)
    parser.add_argument('--generated-source', type=Path)
    parser.add_argument('--generated-mapping', type=Path)
    parser.add_argument('--save-plan', type=Path)
    parser.add_argument('--plan-file', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--arm', choices=list(ARMS))
    parser.add_argument('--request', type=Path)
    parser.add_argument('--response', type=Path)
    args = parser.parse_args()
    checkout_guard()
    if args.stage == 'plan':
        plan = make_plan(args)
        if args.save_plan:
            write_json(args.save_plan, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return
    if args.stage == 'worker':
        try:
            request = json.loads(args.request.read_text())
            plan = load_plan(request['plan'])
            if plan['plan_id'] != request['plan_id']:
                raise ValueError('Worker received a different plan.')
            operation = request['operation']
            if operation == 'scene':
                result = worker_scene(plan, request['record'], request['study'])
            elif operation == 'fit':
                result = worker_fit(plan, request['study'], request['arm'], args.response.parent)
            elif operation == 'score':
                result = worker_score(plan, request['study'], request['arm'], args.response.parent)
            else:
                raise ValueError('Unknown worker operation.')
        except Exception as error:
            result = {'status': 'rejected', 'error_type': type(error).__name__, 'error': str(error)}
        write_json(args.response, result)
        return
    plan = load_plan(args.plan_file)
    if args.stage == 'materialize':
        result = materialize(plan, args.plan_file, args.output_dir)
    elif args.stage in ['fit', 'score']:
        result = run_model_stage(plan, args.plan_file, args.output_dir, args.stage, args.arm)
    else:
        result = aggregate(plan, args.output_dir)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
