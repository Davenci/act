"""Standalone ACT RGB request/reply server. No Arena or simulation process is started."""
import argparse
import json
from pathlib import Path
import time
import uuid

import numpy as np
import torch
import zmq

from eval_Aerna.experiment import settings, verify_checkpoint
from eval_Aerna.rgb_input import protocol, sample_rgb
from eval_Aerna.inference import load_model, predict


def respond(bundle, info, header, payload):
    command = header['cmd']
    if command in ('info', 'ping') and payload:
        raise ValueError('Control requests must contain only the JSON header')
    if command == 'ping':
        return {'pong': True}, b''
    if command == 'info':
        return info, b''
    if command != 'infer' or len(payload) != 1:
        raise ValueError('Expected ping, info or infer with one RGB frame')
    if header['dtype'] != 'uint8' or header['shape'] != [1, 480, 640, 3]:
        raise ValueError('Expected one raw 480x640 front RGB observation')
    images = np.frombuffer(payload[0], dtype=np.uint8).reshape(1, 480, 640, 3)
    start = time.perf_counter()
    prediction = predict(bundle, sample_rgb(images))
    elapsed = (time.perf_counter() - start) * 1000
    return dict(shape=list(prediction.shape), dtype='float32', inference_ms=elapsed), prediction.tobytes()


def handle_request(frames, bundle, info):
    request_id = None
    try:
        header = json.loads(frames[0])
        request_id = header['request_id']
        result, data = respond(bundle, info, header, frames[1:])
        return dict(request_id=request_id, ok=True, **result), data
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return dict(request_id=request_id, ok=False, error=str(exc)), b''


def serve(sock, bundle, info, idle_timeout):
    requests = 0
    last = time.monotonic()
    while True:
        if not sock.poll(500):
            if idle_timeout and time.monotonic() - last >= idle_timeout:
                print('Idle timeout reached. Closing test listener.', flush=True)
                return
            continue
        reply, data = handle_request(sock.recv_multipart(), bundle, info)
        if 'inference_ms' in reply:
            requests += 1
            if requests == 1 or requests % 100 == 0:
                print(f"ACT | frames={requests} inference={reply['inference_ms']:.2f} ms", flush=True)
        sock.send_multipart([json.dumps(reply).encode(), data])
        last = time.monotonic()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=['127.0.0.1'], default=settings['model_host'])
    parser.add_argument('--port', type=int, default=settings['model_port'])
    parser.add_argument('--device', choices=['cuda:0', 'cpu'], default=settings['device'])
    parser.add_argument('--idle-timeout', type=int, default=0, help='Idle seconds before exit; 0 keeps serving')
    args = parser.parse_args()
    if args.idle_timeout < 0 or not 1 <= args.port <= 65535:
        parser.error('Invalid idle timeout or port')
    if args.host != '127.0.0.1' or args.device not in ('cpu', 'cuda:0'):
        parser.error('Expected localhost and a supported device')
    return args


def main():
    # Load the configured RGB checkpoint once and verify its identity before serving.
    args = parse_args()
    torch.set_num_threads(3)
    checkpoint = Path(settings['checkpoint']).resolve(strict=True)
    digest = verify_checkpoint(checkpoint)
    bundle, step = load_model(checkpoint, torch.device(args.device))
    if step != settings['checkpoint_step']:
        raise ValueError(f'Unexpected checkpoint step: {step}')
    info = dict(protocol=protocol, checkpoint=str(checkpoint), checkpoint_step=step, sha256=digest,
                device=args.device, image_size=224, horizon=16, output_dim=7, instance=uuid.uuid4().hex)
    # Serve independent client sessions on a single local request/reply socket.
    with zmq.Context() as context, context.socket(zmq.REP) as sock:
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(f'tcp://{args.host}:{args.port}')
        print(f'ACT_ZMQ_READY {args.host}:{args.port} step={step} device={args.device} checkpoint={checkpoint}', flush=True)
        try:
            serve(sock, bundle, info, args.idle_timeout)
        except KeyboardInterrupt:
            print('ACT model server stopped.')


if __name__ == '__main__':
    main()
