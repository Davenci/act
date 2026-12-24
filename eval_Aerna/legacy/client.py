"""Run the unified task-selected ACT evaluation client."""
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

from eval_Aerna.legacy.closed_loop import connect_model, run
from eval_Aerna.legacy.experiment import experiment, root, unload

adapter = Path(experiment(unload)['arena_root']) / 'forklift_arena/scripts/act_eval'

def prepare_run(args, profile, parent, config):
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    client, info = connect_model(args.model_host, args.model_port, args.task)
    client.close()
    print(f"ACT connected {args.model_host}:{args.model_port} step={info['checkpoint_step']} device={info['device']}")
    args.model = info
    args.device = info['device']
    args.act_revision = subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip()
    args.act_sha256 = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in root.glob('*.py')}
    slot = args.slots[0]
    ref, = [item for item in profile['openings'] if item['slot'] == slot]
    output = parent / time.strftime(f'near_slot_{slot}_{args.collision_mode}_%Y%m%d_%H%M%S')
    output.mkdir()
    snapshots = {'launch': vars(args), 'openings': [ref], 'near_slot': profile, 'experiment': config}
    for name, value in snapshots.items():
        with (output / f'{name}.json').open('x') as stream:
            json.dump(value, stream, indent=2)
    print('OUTPUT', output, flush=True)
    print('RUN', args.task, args.unload_mode, args.control, slot, args.viz, args.steps, flush=True)
    print('COLLISION MODE', args.collision_mode, '| physics enabled', flush=True)
    return output

def wait_ready(proc, path, timeout):
    deadline = time.monotonic() + timeout
    with path.open('rb') as log:
        pending = b''
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f'Arena exited; see {path}\n' + path.read_text(errors='replace')[-2000:])
            pending += log.read()
            if b'ARENA_EVAL_READY' in pending:
                return
            pending = pending[-20:]
            time.sleep(0.5)
    raise TimeoutError(f'Arena did not become ready. See {path}')

def run_unload(config):
    profile = config['arena_profile']
    args = SimpleNamespace(
        slots=[config['slot']], viz=config['viz'], steps=config['max_steps'],
        port=config['arena_port'], model_port=config['model_port'],
        collision_mode=config['collision_mode'], model_host=config['model_host'],
        task=config['task'], unload_mode=config['unload_mode'], control=config['control'],
        lerobot_record=config['lerobot_record'], device=config['device'],
    )
    parent = Path(config['output_root'])
    parent.mkdir(exist_ok=True)
    with (parent / '.simulation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = prepare_run(args, profile, parent, config)
        log_path = output / 'arena.log'
        with log_path.open('xb') as log:
            command = [sys.executable, '-u', adapter / 'launch.py', output]
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            wait_ready(proc, log_path, config['timeout_s'])
            try:
                run(output)
            finally:
                status = proc.wait(timeout=90)
        if status:
            raise RuntimeError(f'Arena did not exit normally. See {log_path}')
    return output, json.loads((output / 'launch.json').read_text())

def main():
    from eval_Aerna.legacy.pickup_client import main as unified_main
    unified_main()

if __name__ == '__main__':
    main()
