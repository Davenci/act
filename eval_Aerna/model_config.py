from pathlib import Path
import hashlib

import yaml

root = Path(__file__).resolve().parent
unload = 'container_unload_task'
pickup = ('staging_load_task', 'container_load_exit_task')
tasks = (unload, *pickup)
model_fields = {'checkpoint', 'port', 'temporal_ensemble'}


def model_config(task):
    if task not in tasks:
        raise ValueError(f'Unsupported ACT model task: {task}')
    models = yaml.safe_load((root / 'models.yaml').read_text())
    if set(models) != set(tasks):
        raise ValueError('models.yaml must define each supported task exactly once')
    config = models[task]
    if set(config) != model_fields:
        raise ValueError(f'Invalid model settings for {task}: {set(config)}')
    if not Path(config['checkpoint']).is_absolute():
        raise ValueError(f'Checkpoint path must be absolute: {config["checkpoint"]}')
    if type(config['port']) is not int or not 1 <= config['port'] <= 65535:
        raise ValueError(f'Invalid model port for {task}: {config["port"]}')
    if type(config['temporal_ensemble']) is not bool:
        raise ValueError(f'temporal_ensemble must be boolean for {task}')
    return config


def verify_checkpoint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
