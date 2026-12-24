"""Run the configured ACT Arena task selected by --task."""
import argparse
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from eval_Aerna.legacy.closed_loop import connect_model, drive
from eval_Aerna.legacy.experiment import experiment, tasks
from eval_Aerna.legacy.pickup_runtime import simulate
from eval_Aerna.legacy.transport import ArenaConnection

def prepare_pickup(config, parent):
    references = json.loads(Path(config['opening_file']).read_text())
    ref = references[config['task']]
    initial = json.loads(ref['initial'])
    if ref['task'] != config['task'] or initial['sha256'] != config['initial_sha256']:
        raise ValueError('Wrong dataset opening')
    if ref['episode'] != config['expected_episode'] or ref['first_step'] != config['expected_first_step']:
        raise ValueError('Pickup opening does not match the configured episode and settling interval')
    if initial['logic']['target_slot_id'] != ref['slot']:
        raise ValueError('Pickup opening slot does not match its initial snapshot')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', config['arena_port']))
    client, info = connect_model(config['model_host'], config['model_port'], config['task'])
    client.close()
    launch = dict(config, model=info, port=config['arena_port'], steps=config['max_steps'],
                  seed=initial['provenance']['seed'], control=config['control'])
    output = parent / time.strftime(f"{config['task']}_ep{ref['episode']:04d}_%Y%m%d_%H%M%S")
    output.mkdir()
    for name, data in [('launch', launch), ('openings', [ref])]:
        with (output / f'{name}.json').open('x') as stream:
            json.dump(data, stream, indent=2)
    print('OUTPUT', output, flush=True)
    print('RUN', config['task'], ref['slot'], 'step', info['checkpoint_step'],
          config['collision_mode'], config['viz'], flush=True)
    return output, launch

def log_pickup(state, row, item, ref):
    slot, step = item['slot'], item['step']
    done = item['terminated'] or item['truncated'] or step + 1 == state.steps
    progress = item['quality']['subtasks']
    if item['contacts']:
        state.collision_steps.append(step)
        if len(state.collision_steps) == 1:
            print('CONTACT observed; physics remains enabled', item['contacts'][0], flush=True)
    if progress and progress[0] and state.pickup_step is None:
        state.pickup_step = step + 1
        print('PICKUP', state.pickup_step, flush=True)
    if step == ref['first_step']:
        delta = np.subtract(item['pose'], ref['pose'])
        state.audit[slot].update(frame0_actual=item['pose'], frame0_ref=ref['pose'],
                                 frame0_xy_error_cm=np.linalg.norm(delta[:2]) * 100,
                                 frame0_heading_error_deg=np.rad2deg(delta[2]),
                                 frame0_fork_error=np.subtract(item['fork'], ref['fork']).tolist())
        (state.path / 'alignment.json').write_text(json.dumps(state.audit, indent=2))
        print('ALIGNMENT cm', state.audit[slot]['frame0_xy_error_cm'], flush=True)
    if step % 50 == 0 or step in (ref['first_step']-1, ref['first_step']) or done:
        Image.fromarray(row['cameras']['front_rgb']).save(state.path / f'{slot}_{step:04d}.png')
        print(slot, step, item['phase'], 'pose', np.round(item['pose'], 4), 'fork', np.round(item['fork'], 4),
              'x15', round(item['prediction'][-1][0], 4), 'effective', np.round(item['applied'], 4), flush=True)
    if not done:
        return False
    passed = item['terminated'] and not item['truncated'] and 'success' in item['terms']
    verified_pickup = None if item['quality']['subtasks'] is None else bool(item['quality']['subtasks'][0])
    completed_exit = passed if state.task == 'container_load_exit_task' else None
    state.result = dict(slot=slot, episode=ref['episode'], success=passed,
                        success_meaning='approach_pose_reached' if state.task == 'staging_load_task' else 'picked_up_and_exited',
                        verified_pickup=verified_pickup, completed_exit=completed_exit, steps=step+1,
                        pickup_step=state.pickup_step, collision_steps=state.collision_steps, terms=item['terms'], reward=item['reward'],
                        truncated=item['truncated'], terminated=item['terminated'], quality=item['quality'],
                        truncation_reason=item['truncation_reason'], final_pose=item['next_pose'])
    return True


def evaluate(output, launch):
    ref, = json.loads((output / 'openings.json').read_text())
    state = SimpleNamespace(path=output, steps=launch['steps'], audit={}, pickup_step=None, log_frame=log_pickup)
    # Capture step 11 is the first idle observation; its action takes effect on the next step.
    state.first_control_step = ref['first_step']
    state.task = launch['task']
    state.lerobot_record = launch['lerobot_record']
    state.collision_steps = []
    conn = ArenaConnection(launch['port'])
    try:
        description = conn.exchange('describe')
        if description['num_envs'] != 1 or description['restore_frames'] is not None:
            raise ValueError('Expected one seed-initialized pickup environment')
        model, info = connect_model(launch['model_host'], launch['model_port'], launch['task'])
        try:
            if info['instance'] != launch['model']['instance']:
                raise RuntimeError('ACT server changed before reset')
            drive(conn, state, model, ref)
            if model.info()['instance'] != info['instance']:
                raise RuntimeError('ACT server changed during this episode')
        finally:
            model.close()
    finally:
        conn.close()
    summary = dict(task=launch['task'], arena=launch['arena_revision'], model=info, checkpoint=info['checkpoint'],
                   control='arena_mpc', collision_mode=launch['collision_mode'], physics_contacts='enabled',
                   episodes=[state.result], passed=int(state.result['success']))
    with (output / 'summary.json').open('x') as stream:
        json.dump(summary, stream, indent=2)
    print('DONE', json.dumps(state.result), flush=True)


def export_dataset(output, launch):
    if not launch['lerobot_record']:
        return
    project = Path(launch['simulator_client_root'])
    python = project / '.venv/bin/python'
    exporter = Path(__file__).resolve().parent / 'export_lerobot.py'
    if not python.is_file() or not exporter.is_file():
        raise FileNotFoundError('Simulator client LeRobot exporter environment is unavailable')
    subprocess.run([str(python), str(exporter), str(output)], cwd=project, check=True)
    dataset = output / 'lerobot_dataset'
    summary_path = output / 'summary.json'
    summary = json.loads(summary_path.read_text())
    summary['lerobot_dataset'] = str(dataset)
    summary['lerobot_format'] = 'v3.0'
    summary_path.write_text(json.dumps(summary, indent=2))
    command = (f'cd {project} && {python} run_lerobot_dataset_explorer.py '
               f'--browse-root {dataset} --port {launch["explorer_port"]}')
    print('EXPLORER_COMMAND', command, flush=True)

def run_pickup(config):
    parent = Path(config['output_root'])
    parent.mkdir(exist_ok=True)
    with (parent / '.simulation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output, launch = prepare_pickup(config, parent)
        simulate(output, launch, lock, evaluate)
    return output, launch

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=tasks)
    args = parser.parse_args()
    config = experiment(args.task)
    if config['kind'] == 'pickup':
        output, launch = run_pickup(config)
    else:
        from eval_Aerna.legacy.client import run_unload
        output, launch = run_unload(config)
    export_dataset(output, launch)

if __name__ == '__main__':
    main()
