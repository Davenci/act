"""Restore one recorded pickup opening and observe Arena's native evaluation session."""
from copy import copy
import hashlib
import json
import os
from pathlib import Path

from forklift_arena.scripts import collect_expert_rollouts as entry
from forklift_arena.runtime.types.collision import collision_source_names


def map_assets(manifest):
    local = Path(os.environ['FORKLIFT_ARENA_USD_DIR']).resolve(strict=True)
    catalog = (local / 'original_assets.json').read_bytes()
    digest = hashlib.sha256(catalog).hexdigest()
    source = Path('/mnt/usr/why/arena-assets') / f'usd-{digest[:12]}'
    hashes = {row['path']: row['sha256'] for row in json.loads(catalog)['files']}
    mapping = {}
    for asset in manifest['assets']:
        uri = asset['uri']
        relative = Path(uri).relative_to(source)
        target = (local / relative).resolve(strict=True)
        if not target.is_relative_to(local) or asset['id'] != uri:
            raise ValueError(f'Unexpected asset: {uri}')
        if hashlib.sha256(target.read_bytes()).hexdigest() != hashes[str(relative)]:
            raise ValueError(f'USD content mismatch: {relative}')
        mapping[uri] = str(target)
        asset['id'] = asset['uri'] = str(target)
    for entity in manifest['entities']:
        entity['asset_id'] = mapping[entity['asset_id']]
    background = manifest['background']
    background['scene_asset_id'] = mapping[background['scene_asset_id']]
    return digest


def prepare_opening(output, launch):
    from forklift_arena.recording.replay import ResumeFrame
    from forklift_arena.recording.snapshot.codec import decode_resume_pose, encode_resume_pose

    ref, = json.loads((output / 'openings.json').read_text())
    source = decode_resume_pose(ref['initial'])
    if source['sha256'] != launch['initial_sha256'] or source['capture']['episode_step'] != 0:
        raise ValueError('Expected the pinned initial snapshot before any controls')
    if source['provenance']['commit'] != launch['arena_revision'] or ref['task'] != launch['task']:
        raise ValueError('Capture revision or task mismatch')
    # Relocate only the USD root in the comparison reference, never in the simulator state.
    catalog = map_assets(source['manifest'])
    encoded = encode_resume_pose(source)
    frame = ResumeFrame(ref['episode'], 0, encoded, decode_resume_pose(encoded)['sha256'])
    return frame, dict(source_sha256=source['sha256'], mapped_sha256=frame.sha256, assets_sha256=catalog)


def configure_layout(arena, frame):
    import torch
    from isaaclab_arena.utils.random import derive_seed
    from isaaclab_arena.variations.variation_base import get_enabled_variations_by_key
    from forklift_arena.variations.episode_layout import SEED_LIMIT

    # Episode zero of each dataset came from the first reset of a 96-vehicle batch.
    source = json.loads(frame.pose_json)
    capture = source['capture']
    if capture['env_episode_id'] != 0 or capture['simulation_time_s'] != 0:
        raise ValueError('Only first-batch capture slots support this seed reconstruction')
    count = source['provenance']['effective_config']['num_envs']
    key = 'site.episode_layout'
    generator = torch.Generator(device='cpu').manual_seed(derive_seed(source['provenance']['seed'], key))
    layout = int(torch.randint(SEED_LIMIT, (count,), generator=generator)[capture['env_id']])
    if 'staging_layout' in source['logic'] and layout != source['logic']['staging_layout']['seed']:
        raise ValueError('Recorded staging seed differs from the variation sampler')
    variations = get_enabled_variations_by_key(arena.scene.get_asset_variations())
    variations[key].set_replay_sampler(lambda size, ids: [layout] * size)
    print('ACT_LAYOUT_SEED', layout, flush=True)
    return layout


def compare_layout(snapshot, reference, audit):
    from forklift_arena.recording.snapshot.manifest import restoration_manifest
    from forklift_arena.recording.snapshot.restore import assert_restored
    import numpy as np

    if restoration_manifest(snapshot['manifest']) != restoration_manifest(reference['manifest']):
        raise ValueError('USD assets or simulator entities differ from capture')
    if snapshot['provenance']['versions'] != reference['provenance']['versions']:
        raise ValueError('Engine versions differ from capture')
    assert_restored(snapshot['controller'], reference['controller'], 'controller')
    state, expected = snapshot['state'], reference['state']
    assert_restored(state['cameras'], expected['cameras'], 'cameras')
    assert_restored(state['robot']['joints'], expected['robot']['joints'], 'joints')
    # Local coordinates pass through different float32 world origins in a 96-way vs single scene.
    for key in ('robot', 'objects', 'cargo'):
        items = [state[key]] if key == 'robot' else state[key]
        refs = [expected[key]] if key == 'robot' else expected[key]
        errors = []
        for current, target in zip(items, refs, strict=True):
            if current['id'] != target['id']:
                raise ValueError(f'Unexpected {key} identifier')
            a, b = current['root'], target['root']
            assert_restored(a['quaternion_wxyz'], b['quaternion_wxyz'], 'quaternion_wxyz')
            errors.append(float(np.linalg.norm(np.subtract(a['translation_m'], b['translation_m']))))
        audit[key + '_max_error_mm'] = max(errors, default=0.0) * 1000
        if audit[key + '_max_error_mm'] > 0.1:
            raise ValueError(f'Wrong initial {key} layout: {audit}')


def check_reset(row, frame, audit):
    snapshot = json.loads(row['info']['resume_pose'])
    reference = json.loads(frame.pose_json)
    capture = snapshot['capture']
    if capture['reset_source'] != 'sampled' or capture['episode_step'] != 0:
        raise ValueError('Expected an initial layout generated by Arena')
    compare_layout(snapshot, reference, audit)
    actual = snapshot['provenance']['effective_config']
    expected = reference['provenance']['effective_config']
    for key in ('enable_occ_camera', 'heli_eu_target_location', 'reset_camera_renders'):
        if actual[key] != expected[key]:
            raise ValueError(f'Wrong capture setting: {key}')
    hashes = [{r['role']: r['sha256'] for r in cfg['configuration_sources'] if r['role'] != 'run'}
              for cfg in (actual, expected)]
    if hashes[0] != hashes[1] or snapshot['logic'] != reference['logic']:
        raise ValueError('Capture configuration or scene mismatch')
    audit.update(config=hashes[0], slot=snapshot['logic']['target_slot_id'],
                 container=snapshot['logic']['target_container_id'], reset_source=capture['reset_source'],
                 capture_policy=expected['evaluation_policy'], eval_policy=actual['evaluation_policy'],
                 pending_fork_steps=len(snapshot['controller']['pending']['fork']))
    if audit['pending_fork_steps'] != 6:
        raise ValueError('Expected six pending fork commands')
    row['info']['audit'] = audit


class CollisionObservation:
    def __init__(self, session, mask_collisions):
        self.manager = session.base.termination_manager
        self.evaluator = session.runtime.components.task_evaluator
        self.monitor = session.runtime.components.collision_monitor
        self.events = []
        if mask_collisions:
            self.config = copy(self.manager.get_term_cfg('collision'))
            self.config.func = self.observe_failure
            self.manager.set_term_cfg('collision', self.config)

    def observe_failure(self, env):
        # Keep PhysX contacts and all measurements, but remove only collision-based termination.
        self.events.extend(self.read_contacts())
        collision = self.evaluator.collision_batch().collision
        return collision.new_zeros(collision.shape)

    def read_contacts(self):
        batch = self.evaluator.collision_batch()
        source = int(batch.collision_source_mask[0])
        pairs = self.monitor.terminal_contact_pairs(0) if source else []
        if not source and not bool(batch.collision[0]):
            return []
        return [dict(collision=bool(batch.collision[0]), sources=collision_source_names(source),
                     pairs=[dict(force_n=float(force), link=link, body=body) for force, link, body in pairs])]

    def take_events(self):
        result, self.events = self.events, []
        return result


def add_evidence(session, row, observer):
    info = row['info']
    terms = session.base.termination_manager
    info['terms'] = [name for name in terms.active_terms if bool(terms.get_term(name)[0])]
    info['mpc_action'] = session.base.action_manager.action[0].tolist()
    info['effective_action'] = session.base.action_manager.get_term('drive').processed_actions[0].tolist()
    progress = session.runtime.pickup_exit_progress()
    info['quality'] = dict(subtasks=None if progress is None else progress[0].tolist(),
                           pallet_in_robot=info['pallet_pose_in_robot'])
    contacts = observer.take_events()
    info['contacts'] = contacts if contacts else observer.read_contacts()


def evaluate(args):
    from forklift_arena.rollouts.collection import build_arena, make_env
    from forklift_arena.rollouts.evaluation import EvaluationSession, serve

    # Check the simulator and recorded identity before allocating the environment.
    if not Path(entry.__file__).resolve().is_relative_to(Path.cwd() / 'forklift_arena'):
        raise RuntimeError(f'Unexpected Arena source: {entry.__file__}')
    output = Path(os.environ['ACT_RUN_DIR'])
    launch = json.loads((output / 'launch.json').read_text())
    frame, audit = prepare_opening(output, launch)
    arena = build_arena(args, enable_occ=args.eval_occ)
    if type(arena.task).__name__ != launch['task_class'] or args.num_envs != 1:
        raise ValueError('Expected the selected single-vehicle pickup task')
    audit['layout_seed'] = configure_layout(arena, frame)
    env = make_env(args, arena, explicit_reset=True, record_trajectories=False)
    try:
        session = EvaluationSession(env, None)
        mode = os.environ['ACT_COLLISION_MODE']
        if mode not in ('strict', 'observe'):
            raise ValueError('Invalid collision mode')
        observer = CollisionObservation(session, mode == 'observe')
        if abs(session.base.step_dt - 0.1) > 1e-6:
            raise ValueError('Expected 10 Hz control')
        original = session.dispatch

        def dispatch(request):
            # Native reset, action tracking, collisions and task decisions run first.
            packet, rows = original(request)
            if request['operation'] == 'reset':
                if session.runtime.components.reset_coordinator.reset_seed(0) != audit['layout_seed']:
                    raise ValueError('Arena used a different layout seed')
                check_reset(rows[0], frame, audit)
            if request['operation'] in ('reset', 'advance'):
                from forklift_arena.runtime.heli.telemetry import read_camera_batch

                overview = read_camera_batch(session.runtime).get('overview_rgb')
                if overview is None:
                    raise ValueError('Container overview camera is not enabled')
                rows[0]['cameras']['overview_rgb'] = overview[0].cpu().numpy()
            if request['operation'] == 'advance':
                add_evidence(session, rows[0], observer)
            return packet, rows

        session.dispatch = dispatch
        serve(session, args.eval_port, args.eval_timeout_s)
    finally:
        env.close()


if __name__ == '__main__':
    entry._evaluate = evaluate
    entry.main()
