"""Serve one RGB ACT model over the task-specific local ZMQ endpoint."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import uuid

import numpy as np
import torch
import zmq

from eval_Aerna.inference import ModelBundle, load_model, predict
from eval_Aerna.model_config import model_config, tasks, verify_checkpoint
from eval_Aerna.rgb_input import protocol, sample_rgb
from eval_Aerna.temporal_ensemble import TemporalEnsembler

model_host = '127.0.0.1'
model_device = 'cuda:0'
model_threads = 3
image_size = 224
horizon = 16
output_dim = 7
temporal_window = 4
temporal_decay = 1.0


class TemporalState:
    """Keep one ACT prediction history and align it to the current vehicle frame."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.ensemble = TemporalEnsembler(horizon, temporal_window, temporal_decay) if enabled else None
        self.episode = None

    def apply(self, header, prediction):
        source_counts = [1] * horizon
        if not self.enabled:
            return prediction, source_counts
        required = ('episode', 'step', 'phase', 'vehicle_pose', 'history_reset')
        missing = [key for key in required if key not in header]
        if missing:
            raise ValueError(f'Missing temporal request fields: {missing}')
        episode, step = header['episode'], header['step']
        phase, history_reset = header['phase'], header['history_reset']
        if type(episode) is not int or type(step) is not int:
            raise ValueError('episode and step must be integers')
        if phase not in ('settle', 'policy') or type(history_reset) is not bool:
            raise ValueError('Expected phase settle/policy and boolean history_reset')
        if self.episode != episode or history_reset:
            self.ensemble.reset()
        self.episode = episode
        if phase == 'settle':
            return prediction, source_counts
        vehicle_pose = np.asarray(header['vehicle_pose'], dtype=np.float64)
        fused, source_counts = self.ensemble.update(step, vehicle_pose, prediction[0])
        return fused[None, ...], source_counts


@dataclass
class ModelService:
    bundle: ModelBundle
    info: dict
    temporal: TemporalState


def respond(service, header, payload):
    command = header['cmd']
    if command in ('info', 'ping') and payload:
        raise ValueError('Control requests must contain only the JSON header')
    if command == 'ping':
        return {'pong': True}, b''
    if command == 'info':
        return service.info, b''
    if command != 'infer' or len(payload) != 1:
        raise ValueError('Expected ping, info or infer with one RGB frame')
    if header['dtype'] != 'uint8' or header['shape'] != [1, 480, 640, 3]:
        raise ValueError('Expected one raw 480x640 front RGB observation')
    images = np.frombuffer(payload[0], dtype=np.uint8).reshape(1, 480, 640, 3)
    start = time.perf_counter()
    raw_prediction = predict(service.bundle, sample_rgb(images))
    prediction, sources = service.temporal.apply(header, raw_prediction)
    elapsed = (time.perf_counter() - start) * 1000
    result = dict(shape=list(prediction.shape), dtype='float32', inference_ms=elapsed,
                  temporal_enabled=service.temporal.enabled, temporal_sources=sources)
    return result, prediction.tobytes()


def handle_request(frames, service):
    request_id = None
    try:
        header = json.loads(frames[0])
        request_id = header['request_id']
        result, data = respond(service, header, frames[1:])
        return dict(request_id=request_id, ok=True, **result), data
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return dict(request_id=request_id, ok=False, error=str(exc)), b''


def serve(sock, service):
    requests = 0
    while True:
        reply, data = handle_request(sock.recv_multipart(), service)
        if 'inference_ms' in reply:
            requests += 1
            if requests == 1 or requests % 100 == 0:
                print(f"ACT | frames={requests} inference={reply['inference_ms']:.2f} ms "
                      f"temporal={reply['temporal_enabled']}", flush=True)
        sock.send_multipart([json.dumps(reply).encode(), data])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=tasks)
    parser.add_argument('--checkpoint', type=Path, help='Override the task model checkpoint')
    return parser.parse_args()


def main():
    # Resolve the selected model and load its checkpoint on the configured service device.
    args = parse_args()
    config = model_config(args.task)
    torch.set_num_threads(model_threads)
    checkpoint = (args.checkpoint or Path(config['checkpoint'])).resolve(strict=True)
    digest = verify_checkpoint(checkpoint)
    bundle, step = load_model(checkpoint, torch.device(model_device))
    temporal = TemporalState(config['temporal_ensemble'])
    info = dict(task=args.task, protocol=protocol, checkpoint=str(checkpoint), checkpoint_step=step,
                sha256=digest, device=model_device, image_size=image_size, horizon=horizon,
                output_dim=output_dim, temporal_ensemble=temporal.enabled, instance=uuid.uuid4().hex)
    service = ModelService(bundle, info, temporal)
    # Bind only the model endpoint assigned to this task and serve requests until interrupted.
    with zmq.Context() as context, context.socket(zmq.REP) as sock:
        sock.setsockopt(zmq.LINGER, 0)
        endpoint = f'tcp://{model_host}:{config["port"]}'
        sock.bind(endpoint)
        print(f'ACT_ZMQ_READY {endpoint} task={args.task} step={step} device={model_device} '
              f'checkpoint={checkpoint} temporal={temporal.enabled}', flush=True)
        try:
            serve(sock, service)
        except KeyboardInterrupt:
            print('ACT model server stopped.')


if __name__ == '__main__':
    main()
