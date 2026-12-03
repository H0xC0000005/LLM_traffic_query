"""Completed-episode recovery snapshots, separate from evaluation checkpoints.

Only load checkpoints produced by this trainer: recovery payloads contain the
trainer's Python/NumPy diagnostic state as well as Torch tensors.
"""
from __future__ import annotations

from dataclasses import fields
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch


FORMAT = 'tsc_completed_episode_v1'
_NON_SCIENTIFIC_ARGUMENTS = {
    'tb_logdir', 'save_dir', 'log_tag', 'checkpoint_every', 'resume_from',
    'sumocfg',
}


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported configuration value: {type(value).__name__}')


def _file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path.read_bytes()).hexdigest()}


def run_configuration(arguments: dict) -> dict:
    """Record all supplied settings and content identities of actual inputs."""
    here = Path(__file__).resolve().parent
    sources = {name: _file_record(here / name) for name in (
        'run_ppo_tsc.py', 'episode_checkpoint.py', 'ppo_agent.py', 'utility.py',
        'scene_encoder.py', 'encoder_registry.py', 'reward_registry.py')}
    extractor = sys.modules.get('expert_feature_extractor')
    if extractor is not None and getattr(extractor, '__file__', None):
        sources['active_extractor'] = _file_record(extractor.__file__)
        for name in ('mapping.yaml', 'expert_feature_mapping.yaml'):
            mapping = Path(extractor.__file__).parent / name
            if mapping.is_file():
                sources['active_extractor_mapping'] = _file_record(mapping)
                break
    scenario = Path(arguments['sumocfg']).resolve()
    sources['sumocfg'] = _file_record(scenario)
    tree = ET.parse(scenario)
    for role in ('net-file', 'route-files', 'additional-files'):
        for item in tree.findall(f'.//{role}'):
            for index, value in enumerate(item.attrib.get('value', '').split(',')):
                value = value.strip()
                if value:
                    sources[f'{role}:{index}'] = _file_record(scenario.parent / value)
    sumo = sys.modules.get('libsumo')
    sumo_version = list(sumo.getVersion()) if sumo is not None else None
    return {'arguments': _jsonable(arguments), 'sources': sources,
            'interpreter': sys.executable, 'python': sys.version,
            'torch': torch.__version__, 'numpy': np.__version__,
            'SUMO': sumo_version,
            'argv': list(sys.argv), 'checkpoint_format': FORMAT}


def validate_resume(payload: dict, configuration: dict) -> None:
    if payload.get('format') != FORMAT:
        raise ValueError('Not a completed-episode TSC recovery checkpoint')
    saved = payload['configuration']
    left = {k: v for k, v in saved['arguments'].items() if k not in _NON_SCIENTIFIC_ARGUMENTS}
    right = {k: v for k, v in configuration['arguments'].items() if k not in _NON_SCIENTIFIC_ARGUMENTS}
    if left != right:
        differences = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
        raise ValueError(f'Resume training settings differ: {differences}')
    left_sources = {k: v['sha256'] for k, v in saved['sources'].items()}
    right_sources = {k: v['sha256'] for k, v in configuration['sources'].items()}
    if left_sources != right_sources:
        differences = sorted(k for k in left_sources.keys() | right_sources.keys()
                             if left_sources.get(k) != right_sources.get(k))
        raise ValueError(f'Resume source/scenario contents differ: {differences}')
    if int(configuration['arguments']['episodes']) < int(payload['next_episode']):
        raise ValueError('Requested total episodes precede saved completed progress')
    if any(saved.get(k) != configuration.get(k) for k in ('python', 'torch', 'numpy', 'SUMO')):
        raise ValueError('Resume requires the recorded Python, Torch, NumPy and SUMO versions')


def capture_rng() -> dict:
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA devices differ from the recovery checkpoint')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def capture_agents(agents: dict) -> dict:
    return {tls_id: {'constructor': {f.name: getattr(agent, f.name) for f in fields(agent)},
                     'model': agent.model.state_dict(), 'optimizer': agent.opt.state_dict(),
                     'update_index': int(agent._update_idx)}
            for tls_id, agent in agents.items()}


def restore_agents(records: dict, agent_class) -> dict:
    result = {}
    for tls_id, record in records.items():
        agent = agent_class(**record['constructor'])
        agent.model.load_state_dict(record['model'], strict=True)
        agent.opt.load_state_dict(record['optimizer'])
        agent._update_idx = int(record['update_index'])
        result[tls_id] = agent
    return result


def _publish(path: Path, writer, *, attempts=40, interval=0.05) -> None:
    """Keep the prior valid destination until a fully flushed file is ready."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f'.{path.name}.pending.{os.getpid()}.{time.time_ns()}')
    writer(pending)
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    for attempt in range(attempts):
        try:
            os.replace(pending, path)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(interval)


def save_configuration(directory: Path, configuration: dict, *, resumed=False) -> Path:
    directory = Path(directory)
    name = f'resume_config_{time.time_ns()}.json' if resumed else 'run_config.json'
    target = directory / name
    if target.exists():
        raise FileExistsError(f'Preserve existing run configuration: {target}')
    data = json.dumps(configuration, indent=2, allow_nan=False) + '\n'
    _publish(target, lambda p: p.write_text(data, encoding='utf-8'))
    return target


def save_checkpoint(path: Path, payload: dict) -> None:
    _publish(Path(path), lambda p: torch.save(payload, p))


def load_checkpoint(path: Path) -> dict:
    # Explicitly trusted local recovery payload, not an inference-only weight file.
    path = Path(path).resolve()
    # Hash and deserialize the same open file, even if another publisher later
    # replaces its pathname. The lineage must identify the bytes actually loaded.
    with path.open('rb') as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
        handle.seek(0)
        value = torch.load(handle, map_location='cpu', weights_only=False)
    if not isinstance(value, dict) or value.get('format') != FORMAT:
        raise ValueError('Unsupported recovery checkpoint format')
    value['_loaded_from'] = {'path': str(path), 'sha256': digest.hexdigest()}
    return value


def save_resume_lineage(directory: Path, checkpoint_path: Path, payload: dict,
                        configuration: dict) -> Path:
    """Expose restored prefix evidence without fabricating new training logs."""
    directory, checkpoint_path = Path(directory).resolve(), Path(checkpoint_path).resolve()
    if directory.exists():
        raise FileExistsError('Resume requires a fresh recovery run directory; preserve existing output')
    target_log = Path(configuration['arguments']['tb_logdir']) / payload['run_name']
    if target_log.exists():
        raise FileExistsError('Resume requires a fresh TensorBoard run directory; preserve existing events')
    history = payload['training_state']['episode_history']
    completed = int(payload['next_episode'])
    if [int(x['episode']) for x in history] != list(range(completed)):
        raise ValueError('Recovery episode history does not match its completed prefix')
    original = payload['configuration']['arguments']
    loaded_from = payload.get('_loaded_from')
    if loaded_from is None:
        loaded_from = _file_record(checkpoint_path)
    if Path(loaded_from['path']).resolve() != checkpoint_path:
        raise ValueError('Resume lineage path differs from the loaded checkpoint')
    value = {'format': 'tsc_resume_lineage_v1', 'source_checkpoint': loaded_from,
             'completed_prefix_count': completed, 'completed_prefix_history': history,
             'source_run_name': payload['run_name'],
             'source_TensorBoard_directory': str(Path(original['tb_logdir']) / payload['run_name']),
             'new_TensorBoard_directory': str(target_log),
             'new_episode_start': completed,
             'new_episode_stop_exclusive': int(configuration['arguments']['episodes']),
             'historical_events_reemitted': False,
             'source_configuration': payload['configuration'],
             'new_configuration': configuration}
    target = directory / 'resume_lineage.json'
    if target.exists():
        raise FileExistsError(f'Preserve existing resume lineage: {target}')
    data = json.dumps(value, indent=2, allow_nan=False) + '\n'
    _publish(target, lambda p: p.write_text(data, encoding='utf-8'))
    return target
