"""Launch the collection version of Arena for a single pickup, without switching Git branches."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

from eval_Aerna.legacy.client import wait_ready
from eval_Aerna.legacy.experiment import root


def revision(repo):
    return subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()


def export_arena(runtime, directory):
    lab = Path(runtime['isaaclab_arena_root'])
    if (revision(lab) != runtime['isaaclab_arena_revision'] or
            revision(lab / 'submodules/IsaacLab') != runtime['isaaclab_revision']):
        raise ValueError('IsaacLab runtime does not match the pinned revisions')
    paths = ['forklift_arena/forklift_arena', 'forklift_arena/pyproject.toml']
    archive = subprocess.check_output(['git', '-C', runtime['arena_root'], 'archive',
                                       runtime['arena_revision'], '--', *paths])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(directory, filter='data')
    return Path(directory) / 'forklift_arena'


def start_arena(output, launch, package, lock):
    lab = Path(launch['isaaclab_arena_root'])
    source = lab / 'submodules/IsaacLab/source'
    paths = [package, lab, source / 'isaaclab', source / 'isaaclab_physx', source / 'isaaclab_ov']
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), ISAACLAB_ARENA_ROOT=str(lab),
               FORKLIFT_ARENA_USD_DIR=launch['usd_dir'], ACT_RUN_DIR=str(output),
               OMNI_KIT_ACCEPT_EULA='YES', ACCEPT_EULA='Y', JAX_PLATFORMS='cpu',
               OMP_NUM_THREADS='1', TQDM_DISABLE='1',
               ACT_COLLISION_MODE=launch['collision_mode'])
    config = package / 'forklift_arena/configuration/runs' / launch['run_config']
    command = [lab / '.venv/bin/python', '-u', root / 'arena_pickup.py', '--run_config', config,
               '--task', launch['task'], '--num_envs', str(launch['num_envs']), '--seed', str(launch['seed']),
               '--max_steps', str(launch['steps']), '--viz', launch['viz'], '--eval-port', str(launch['port']),
               '--eval-timeout-s', str(launch['timeout_s']), '--device', launch['device']]
    if launch['eval_occ']:
        command.append('--eval-occ')
    if launch['kit_args']:
        command.append('--kit_args=' + ' '.join(launch['kit_args']))
    evidence = dict(checkout=revision(launch['arena_root']), runtime=launch['arena_revision'],
                    command=list(map(str, command)), act_revision=revision(root),
                    act_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')})
    with (output / 'arena_runtime.json').open('x') as stream:
        json.dump(evidence, stream, indent=2)
    with (output / 'arena.log').open('xb') as log:
        return subprocess.Popen(command, cwd=package.parent, env=env, stdout=log,
                                stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))


def simulate(output, launch, lock, evaluate):
    with tempfile.TemporaryDirectory(prefix='act-pickup-') as directory:
        package = export_arena(launch, directory)
        proc = start_arena(output, launch, package, lock)
        log = output / 'arena.log'
        wait_ready(proc, log, launch['timeout_s'])
        try:
            evaluate(output, launch)
        finally:
            status = proc.wait(timeout=90)
        if status:
            raise RuntimeError(f'Arena exited with code {status}. See {log}')
