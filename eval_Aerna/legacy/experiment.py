from pathlib import Path
import hashlib

import yaml

from eval_Aerna.rgb_input import protocol

root = Path(__file__).resolve().parent
unload = 'container_unload_task'
pickup = ('staging_load_task', 'container_load_exit_task')
tasks = (unload, *pickup)


def experiment(task):
    if task not in tasks:
        raise ValueError(f'Unsupported legacy ACT evaluation task: {task}')
    path = root / 'eval_config' / f'{task}.yaml'
    config = yaml.safe_load(path.read_text())
    if config['task'] != task or config['protocol'] != protocol:
        raise ValueError(f'Invalid task identity or protocol in {path}')
    if config['model_port'] == config['arena_port']:
        raise ValueError(f'Model and Arena ports must differ: {path}')
    if config['kind'] not in ('unload', 'pickup'):
        raise ValueError(f'Invalid task kind in {path}: {config["kind"]}')
    smoothing = config['temporal_ensemble']
    if set(smoothing) != {'enabled', 'window', 'decay'}:
        raise ValueError('temporal_ensemble must contain exactly enabled, window and decay')
    if type(smoothing['enabled']) is not bool:
        raise ValueError('temporal_ensemble.enabled must be boolean')
    if type(smoothing['window']) is not int or not 1 <= smoothing['window'] <= config['horizon']:
        raise ValueError('temporal_ensemble.window must be between one and horizon')
    if type(smoothing['decay']) not in (int, float) or not 0 < smoothing['decay'] <= 1:
        raise ValueError('temporal_ensemble.decay must be in (0, 1]')
    return config


def verify_checkpoint(path, task=unload):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected_digest = experiment(task).get('sha256')
    if expected_digest and digest != expected_digest:
        raise ValueError(f'Checkpoint SHA-256 mismatch: {path}')
    return digest
