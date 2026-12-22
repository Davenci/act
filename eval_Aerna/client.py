"""Start one near-slot Arena client. ACT must already be serving in another terminal."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from eval_Aerna.closed_loop import connect_model, run
from eval_Aerna.experiment import root, settings

adapter = Path(settings['arena_root']) / 'forklift_arena/scripts/act_eval'


def parse_args(profile):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slots', nargs=1, choices=[r['slot'] for r in profile['openings']], default=['p05'])
    parser.add_argument('--viz', choices=['none', 'kit'], default='none')
    parser.add_argument('--steps', type=int, default=profile['max_steps'])
    parser.add_argument('--port', type=int, default=profile['port'], help='Local Arena TCP port')
    parser.add_argument('--model-port', type=int, default=settings['model_port'], help='ACT ZMQ port')
    parser.add_argument('--collision-mode', choices=['observe', 'strict'], default=profile['collision_mode'])
    args = parser.parse_args()
    if not 12 <= args.steps <= profile['max_steps']:
        parser.error(f"Expected 12 to {profile['max_steps']} control steps")
    if not all(1 <= p <= 65535 for p in (args.port, args.model_port)) or args.port == args.model_port:
        parser.error('Expected two different valid ports')
    if args.collision_mode not in ('observe', 'strict'):
        parser.error('Invalid collision mode in the Arena profile')
    args.model_host = settings['model_host']
    args.task = profile['task']
    args.unload_mode = profile['unload_mode']
    args.control = profile['control']
    return args


def prepare_run(args, profile, parent):
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    client, info = connect_model(args.model_host, args.model_port)
    client.close()
    print(f"ACT connected {args.model_host}:{args.model_port} step={info['checkpoint_step']} device={info['device']}")
    args.model = info
    args.device = info['device']
    args.act_revision = subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip()
    args.act_sha256 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')}
    slot, = args.slots
    ref, = [r for r in profile['openings'] if r['slot'] == slot]
    output = parent / time.strftime(f'near_slot_{slot}_{args.collision_mode}_%Y%m%d_%H%M%S')
    output.mkdir()
    snapshots = {'launch': vars(args), 'openings': [ref], 'near_slot': profile, 'experiment': settings}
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


def main():
    # Load the simulation profile from Arena and validate the independent model first.
    profile = json.loads((adapter / 'near_slot.json').read_text())
    args = parse_args(profile)
    parent = Path(settings['output_root'])
    parent.mkdir(exist_ok=True)
    with (parent / '.simulation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = prepare_run(args, profile, parent)
        # Start only the local simulation. Closing the Arena connection ends this episode.
        log_path = output / 'arena.log'
        with log_path.open('xb') as log:
            command = [sys.executable, '-u', adapter / 'launch.py', output]
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            wait_ready(proc, log_path, profile['timeout_s'])
            run(output)
            if proc.wait(timeout=90):
                raise RuntimeError(f'Arena did not exit normally. See {log_path}')


if __name__ == '__main__':
    main()
