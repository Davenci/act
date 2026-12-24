"""Verify single-vehicle pickup evidence and recompute every network prediction offline."""
import json
from pathlib import Path
import sys

import torch

from eval_Aerna.legacy.audit_near_slot import replay, verify_episode
from eval_Aerna.legacy.experiment import experiment, pickup, verify_checkpoint


def verify_run(path):
    launch = json.loads((path / 'launch.json').read_text())
    summary = json.loads((path / 'summary.json').read_text())
    ref, = json.loads((path / 'openings.json').read_text())
    episode, = summary['episodes']
    task = summary['task']
    if task not in pickup or launch['task'] != task or ref['task'] != task:
        raise ValueError('Unexpected pickup task')
    config = experiment(task)
    runtime = config
    collision_mode = launch['collision_mode']
    if (summary['arena'] != runtime['arena_revision'] or
            collision_mode not in ('strict', 'observe') or summary['collision_mode'] != collision_mode):
        raise ValueError('Unexpected Arena version or collision mode')
    if collision_mode == 'observe' and summary['physics_contacts'] != 'enabled':
        raise ValueError('Observe mode must retain physics contacts')
    checkpoint = Path(summary['checkpoint'])
    if summary['model']['task'] != task or summary['model']['sha256'] != verify_checkpoint(checkpoint, task):
        raise ValueError('Unexpected ACT checkpoint')
    alignment = json.loads((path / 'alignment.json').read_text())[ref['slot']]
    if alignment['source_sha256'] != config['initial_sha256'] or alignment['reset_source'] != 'sampled':
        raise ValueError('Expected the pinned initial layout sampled from its seed')
    rows = [json.loads(line) for line in (path / 'steps.jsonl').read_text().splitlines()]
    if not rows or len(rows) != episode['steps'] or ref['first_step'] != 11:
        raise ValueError('Missing frames or unexpected first observation')
    if rows[ref['first_step']]['pose'] != alignment['frame0_actual']:
        raise ValueError('Mismatch between measured and archived first observation')
    end = rows[-1]
    passed = end['terminated'] and not end['truncated'] and 'success' in end['terms']
    if passed != episode['success'] or end['terms'] != episode['terms']:
        raise ValueError('Inconsistent verdict')
    report = verify_episode(rows, ref, 0, ref['first_step'])
    return task, rows, report, summary['model']['device'], checkpoint


def main():
    # Check task identity, each command, physical continuity and the native verdict.
    path = Path(sys.argv[1])
    task, rows, report, device, checkpoint = verify_run(path)
    # Run the exact logged observations through the pinned model again.
    torch.set_num_threads(experiment(task)['num_threads'])
    error, samples = replay(path, rows, device, checkpoint)
    report.update(task=task, raw_rgb_samples=samples, max_abs_replay_error=error)
    print(json.dumps(report, indent=2))
    if not (path / 'audit.json').exists():
        with (path / 'audit.json').open('x') as stream:
            json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
