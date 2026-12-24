"""Drive using only current RGB, record the measured motion and Arena task evidence."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import zmq

from eval_Aerna.legacy.experiment import experiment, unload
from eval_Aerna.rgb_input import protocol, sample_rgb
from eval_Aerna.legacy.transport import ArenaConnection, ModelClient


def connect_model(host, port, task=unload):
    config = experiment(task)
    client = ModelClient(host, port, timeout_ms=5000)
    try:
        info = client.info()
        if info.get('protocol') != protocol:
            raise ValueError('Wrong service: expected eval_Aerna.server with training RGB sampling')
        if (info['image_size'], info['horizon'], info['output_dim']) != (224, 16, 7):
            raise ValueError('Unexpected ACT input or output shape')
        if info['task'] != task:
            raise ValueError('Wrong ACT task')
        expected_step = config.get('checkpoint_step')
        expected_digest = config.get('sha256')
        if ((expected_step is not None and info['checkpoint_step'] != expected_step) or
                (expected_digest and info['sha256'] != expected_digest)):
            raise ValueError('Model step or SHA-256 does not match this task')
        return client, info
    except zmq.ZMQError as exc:
        client.close()
        raise ConnectionError(f'ACT 服务端 {host}:{port} 无响应，请先启动 eval_Aerna.server') from exc
    except Exception:
        client.close()
        raise


def choose(row, pred, first_control_step):
    # Replay only the recorded settling interval, without actuator targets.
    command = {key: row[key] for key in ('env_id', 'episode', 'step')}
    if row['step'] < first_control_step:
        return command
    pose = np.column_stack((pred[:, :2], np.arctan2(pred[:, 2], pred[:, 3])))
    pose[0] = 0.0  # Body-frame trajectory starts at the current vehicle origin.
    if np.any(np.linalg.norm(pose[:, :2], axis=1) > 1e-8):
        command['trajectory'] = dict(frame='body', trajectory_pose=pose.tolist(), stop_at_goal=False,
                                     fork_joint_trajectory=pred[:, 4:].tolist())
    else:
        command['fork_target'] = pred[0, 4:].tolist()
    return command


def record(row, outcome, pred, ref):
    info = row['info']
    if outcome['step'] != row['step'] + 1 or outcome['env_id'] != row['env_id']:
        raise ValueError('Out-of-order observation')
    after = outcome['info']
    return dict(step=row['step'], slot=ref['slot'], pose=info['robot_pose_in_container'],
                pallet=info['pallet_pose_in_container'], fork=info['fork_joint_state'],
                odom=info['odom_velocity'], prediction=pred.tolist(),
                mpc_action=after['mpc_action'], next_pose=after['robot_pose_in_container'],
                next_fork=after['fork_joint_state'], applied=after['effective_action'], quality=after['quality'],
                terminated=outcome['terminated'], truncated=outcome['truncated'],
                reward=outcome['reward'], terms=after['terms'], contacts=after['contacts'],
                truncation_reason=after['err'] if outcome['truncated'] else None)


def log_frame(state, row, item, ref):
    slot, step = item['slot'], item['step']
    first_hit = bool(item['contacts']) and state.first_contact is None
    if item['contacts']:
        state.contact_steps += 1
        if first_hit:
            state.first_contact = dict(step=step + 1, event=item['contacts'][0])
            print('CONTACT | continuing', slot, 'step', step + 1, item['contacts'][0]['reason'], flush=True)
    if first_hit or step in (0, ref['first_step'] - 1, ref['first_step']) or step % 50 == 0:
        Image.fromarray(row['cameras']['front_rgb']).save(state.path / f'{slot}_{step:04d}.png')
        pred = np.array(item['prediction'])
        print(slot, step, item['phase'], 'pose', np.round(item['pose'], 4), 'fork', np.round(item['fork'], 4),
              'pred[x1,x15,lift0]', np.round([pred[1,0], pred[-1,0], pred[0,5]], 4),
              'mpc', np.round(item['mpc_action'], 4), 'effective', np.round(item['applied'], 4), flush=True)
    if step == ref['first_step']:
        delta = np.subtract(item['pose'], ref['pose'])
        state.audit[slot].update(frame0_actual=item['pose'], frame0_ref=ref['pose'],
                                 frame0_xy_error_cm=np.linalg.norm(delta[:2]) * 100,
                                 frame0_heading_error_deg=np.rad2deg(delta[2]))
        (state.path / 'alignment.json').write_text(json.dumps(state.audit, indent=2))
    if not (item['terminated'] or item['truncated'] or step + 1 == state.steps):
        return False
    quality = item['quality']
    passed = (item['terminated'] and not item['truncated'] and item['reward'] >= 1.0
              and 'success' in item['terms'] and quality['failure'] is None
              and quality['final'] is not None and quality['released'])
    result = dict(slot=slot, episode=ref['episode'], success=passed, steps=step+1,
                  collision_mode=state.mode, ignored_contact_steps=state.contact_steps,
                  first_ignored_contact=state.first_contact, truncation_reason=item['truncation_reason'],
                  reward=item['reward'], terms=item['terms'], quality=quality,
                  truncated=item['truncated'], terminated=item['terminated'])
    state.results.append(result)
    print('END', slot, step+1, passed, item['terms'], quality['failure'], flush=True)
    (state.path / 'episodes.json').write_text(json.dumps(state.results, indent=2))
    return True


def drive(conn, state, model, ref):
    row, = conn.exchange('reset', env_ids=[0])['rows']
    slot = ref['slot']
    state.audit[slot] = row['info']['audit']
    (state.path / 'alignment.json').write_text(json.dumps(state.audit, indent=2))
    rgb = np.lib.format.open_memmap(state.path / f'{slot}_rgb224.npy', mode='w+',
                                    dtype=np.uint8, shape=(state.steps, 224, 224, 3))
    front = None
    if getattr(state, 'lerobot_record', False):
        front = np.lib.format.open_memmap(state.path / f'{slot}_front_rgb.npy', mode='w+',
                                          dtype=np.uint8, shape=(state.steps, 480, 640, 3))
    overview = None
    if 'overview_rgb' in row['cameras']:
        sample = row['cameras']['overview_rgb']
        if sample.dtype != np.uint8 or sample.ndim != 3 or sample.shape[2] != 3:
            raise ValueError('Expected the Arena overview camera in RGB24')
        overview = np.lib.format.open_memmap(state.path / f'{slot}_overview_rgb.npy', mode='w+',
                                             dtype=np.uint8, shape=(state.steps, *sample.shape))
    with (state.path / 'steps.jsonl').open('x') as trace:
        for step in range(state.steps):
            if (row['env_id'], row['episode'], row['step']) != (0, 0, step):
                raise ValueError('Unexpected Arena frame or episode')
            image = row['cameras']['front_rgb']
            if front is not None:
                if image.dtype != np.uint8 or image.shape != (480, 640, 3):
                    raise ValueError('Expected the ACT front camera in RGB24')
                front[step] = image
            pred, elapsed_ms = model.infer(image)
            command = choose(row, pred, state.first_control_step)
            outcome, = conn.exchange('advance', commands=[command])['rows']
            # The sampled input is only for offline verification. Inference receives raw RGB.
            rgb[step] = sample_rgb(image[None])[0]
            if overview is not None:
                overview[step] = row['cameras']['overview_rgb']
            item = record(row, outcome, pred, ref)
            item['inference_ms'] = elapsed_ms
            item['command'] = command
            item['phase'] = 'settle' if step < state.first_control_step else 'act'
            trace.write(json.dumps(item, allow_nan=False) + '\n')
            trace.flush()
            if state.log_frame(state, row, item, ref):
                rgb.flush()
                if front is not None:
                    front.flush()
                if overview is not None:
                    overview.flush()
                conn.exchange('retire', env_ids=[0])
                return
            row = outcome


def print_results(summary):
    print('Slot   EP   Steps   Pass     X(cm)    Y(cm)   Z(cm)   Yaw(deg)  Result')
    for ep in sorted(summary['episodes'], key=lambda item: item['slot']):
        quality = ep['quality']
        status = 'pass' if ep['success'] else 'fail'
        line = f"{ep['slot']:4} {ep['episode']:4} {ep['steps']:7} {status:>6}"
        if quality['final'] is None:
            line += '        -        -       -          -'
        else:
            err = quality['final']['slot_error']
            line += f" {100 * err['longitudinal_m']:8.3f} {100 * err['lateral_m']:8.3f}"
            line += f" {100 * err['height_m']:7.3f} {err['yaw_deg']:10.3f}"
        reason = ep['truncation_reason'] or ','.join(ep['terms']) or 'step_limit'
        if quality['failure'] is not None:
            reason = quality['failure']['reason']
        print(line, reason)
    print('COLLISION MODE', summary['collision_mode'], '| ignored contact steps', summary['episodes'][0]['ignored_contact_steps'])
    print('DONE', summary['passed'], '/', len(summary['episodes']), flush=True)


def run(output):
    # Confirm that Kit reached the expected episode and the same server is still running.
    launch = json.loads((output / 'launch.json').read_text())
    runtime = json.loads((output / 'arena_runtime.json').read_text())
    state = SimpleNamespace(path=output, steps=launch['steps'], results=[], audit={}, log_frame=log_frame,
                            mode=launch['collision_mode'], contact_steps=0, first_contact=None,
                            lerobot_record=launch['lerobot_record'])
    ref, = json.loads((output / 'openings.json').read_text())
    state.first_control_step = ref['first_step'] - 1
    conn = ArenaConnection(launch['port'])
    try:
        if conn.exchange('describe')['num_envs'] != 1:
            raise ValueError('Expected one Arena environment')
        model, info = connect_model(launch['model_host'], launch['model_port'], launch['task'])
        try:
            if info['instance'] != launch['model']['instance']:
                raise RuntimeError('Model server changed during Arena startup')
            drive(conn, state, model, ref)
            if model.info()['instance'] != info['instance']:
                raise RuntimeError('ACT server changed during the episode')
        finally:
            model.close()
    finally:
        conn.close()
    # Keep diagnostics separate from strict task verdicts.
    summary = dict(checkpoint=info['checkpoint'], model=info, arena=runtime['runtime'], task=launch['task'],
                   mode=launch['unload_mode'], control='arena_mpc', collision_mode=state.mode,
                   diagnostic=state.mode == 'observe', episodes=state.results,
                   passed=sum(r['success'] for r in state.results))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print_results(summary)
