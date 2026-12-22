"""Check archived near-slot observations, model output and native Arena requests offline."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

from eval_Aerna.experiment import settings, verify_checkpoint
from eval_Aerna.rgb_input import sample_rgb
from eval_Aerna.inference import load_model


def verify_reset(entry, profile, ref):
    digest = hashlib.sha256(json.dumps(entry['camera'], sort_keys=True).encode()).hexdigest()
    hashes = {r['role']: r['sha256'] for r in entry['config']}
    if digest != profile['camera_sha256'] or hashes != profile['config_sha256']:
        raise ValueError('Sensor, vehicle, scene or simulation differs from capture')
    if entry['layout']['mode'] != 'near_slot' or entry['pending_fork_steps'] != 6:
        raise ValueError('Wrong opening or fork queue length')
    if entry['layout']['target_slot'] != ref['slot'] or entry['layout']['seed'] != ref['seed']:
        raise ValueError('Wrong slot or layout seed')


def verify_command(row, ref, env_id):
    request = row['command']
    expected = dict(episode=0, env_id=env_id, step=row['step'])
    if row['step'] < ref['first_step'] - 1:
        if request != expected or row['phase'] != 'settle':
            raise ValueError('Unexpected actuator target during settling')
        return
    pred = np.asarray(row['prediction'], dtype=np.float32)
    body = np.column_stack((pred[:, :2], np.arctan2(pred[:, 2], pred[:, 3])))
    body[0] = 0
    if np.any(np.linalg.norm(body[:, :2], axis=1) > 1e-8):
        expected['trajectory'] = dict(frame='body', trajectory_pose=body.tolist(), stop_at_goal=False,
                                      fork_joint_trajectory=pred[:, 4:].tolist())
    else:
        expected['fork_target'] = pred[0, 4:].tolist()
    if request != expected or row['phase'] != 'act':
        raise ValueError(f"Unexpected request at {row['slot']} step {row['step']}")


def verify_episode(rows, ref, env_id):
    for step, item in enumerate(rows):
        if item['step'] != step or item['slot'] != ref['slot']:
            raise ValueError('Nonconsecutive frame sequence')
        if step and (item['pose'] != rows[step-1]['next_pose'] or item['fork'] != rows[step-1]['next_fork']):
            raise ValueError('Physical state mismatch between consecutive frames')
        verify_command(item, ref, env_id)
    active = [r for r in rows if r['phase'] == 'act']
    result = dict(steps=len(rows), settling=len(rows) - len(active), model_commands=len(active),
                  trajectories=sum('trajectory' in r['command'] for r in active))
    if active:
        fork0 = np.asarray([r['prediction'][0][4:] for r in active])
        requested = np.asarray([r['mpc_action'][2:] for r in active])
        result['max_abs_fork0_to_mpc'] = np.abs(fork0 - requested).max(axis=0).tolist()
        if len(active) > 6:
            effective = np.asarray([r['applied'][2:] for r in active])
            result['max_abs_mpc_to_effective_after_6'] = np.abs(requested[:-6] - effective[6:]).max(axis=0).tolist()
    return result


@torch.inference_mode()
def replay(path, rows, device, checkpoint):
    verify_checkpoint(checkpoint)
    bundle, step = load_model(checkpoint, torch.device(device))
    if step != settings['checkpoint_step']:
        raise ValueError('Wrong checkpoint step')
    slot = rows[0]['slot']
    images = np.load(path / f'{slot}_rgb224.npy', mmap_mode='r')
    # Batch size one has a nonstandard first stride after camera indexing. Preserve it for CUDA replay.
    rgb = sample_rgb(np.zeros((1, 480, 640, 3), dtype=np.uint8))
    error = 0.0
    samples = 0
    for t, row in enumerate(rows):
        raw = path / f'{slot}_{t:04d}.png'
        if raw.exists():
            with Image.open(raw) as frame:
                np.testing.assert_array_equal(sample_rgb(np.asarray(frame)[None])[0], images[t])
            samples += 1
        rgb[0] = images[t]
        data = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device, torch.float32) / 255
        pred = bundle.model(data).cpu().numpy() * bundle.target_std + bundle.target_mean
        logged = np.asarray(row['prediction'], dtype=np.float32)
        np.testing.assert_allclose(pred[0], logged, rtol=0, atol=1e-6, equal_nan=False)
        error = max(error, float(np.max(np.abs(pred[0] - logged))))
    return error, samples


def main():
    # Check the recorded configuration, physical continuity and every command.
    path = Path(sys.argv[1])
    launch = json.loads((path / 'launch.json').read_text())
    profile = json.loads((path / 'near_slot.json').read_text())
    ref, = json.loads((path / 'openings.json').read_text())
    alignment = json.loads((path / 'alignment.json').read_text())
    summary = json.loads((path / 'summary.json').read_text())
    episode, = summary['episodes']
    rows = [json.loads(line) for line in (path / 'steps.jsonl').read_text().splitlines()]
    if (launch['task'], launch['unload_mode'], launch['control']) != ('container_unload_task', 'near_slot', 'mpc'):
        raise ValueError('Unexpected evaluation settings')
    if summary['arena'] != profile['arena_revision'] or summary['model']['sha256'] != settings['sha256']:
        raise ValueError('Unexpected simulation or checkpoint')
    if not rows or len(rows) != episode['steps'] or ref not in profile['openings'] or episode['slot'] != ref['slot']:
        raise ValueError('Incomplete or inconsistent trace')
    verify_reset(alignment[ref['slot']], profile, ref)
    result = verify_episode(rows, ref, 0)
    # Recompute predictions on the saved network inputs and cross-check raw frame samples.
    torch.set_num_threads(3)
    error, samples = replay(path, rows, launch['device'], Path(summary['checkpoint']))
    report = dict(rgb_frames=len(rows), raw_rgb_samples=samples, max_abs_replay_error=error,
                  camera_digest=profile['camera_sha256'], config_hashes=profile['config_sha256'],
                  episodes={ref['slot']: result})
    print(json.dumps(report, indent=2))
    if not (path / 'audit.json').exists():
        with (path / 'audit.json').open('x') as stream:
            json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
