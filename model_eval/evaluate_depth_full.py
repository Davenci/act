"""Evaluate every processed test frame with the training input contract."""
import csv
import io
import os

import av
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, '/mnt/data/usr/yuanyh/act')
from forklift_model import ForkliftACT
from forklift_processed import ProcessedForklift, cache_path, cache_rows, video_keys


def decode_buffered(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(f'.{os.getpid()}.tmp')
    with av.open(io.BytesIO(source.read_bytes())) as container:
        stream = container.streams.video[0]
        expected = stream.frames * 224 * 224 * 2
        if expected and dest.exists() and dest.stat().st_size == expected:
            return
        with temporary.open('wb', buffering=16 * 1024 * 1024) as output:
            for frame in container.decode(stream):
                if (frame.format.name, frame.width, frame.height) != ('gray12le', 224, 224):
                    raise ValueError(f'Unexpected video format in {source}')
                plane = frame.planes[0]
                pixels = np.frombuffer(plane, '<u2').reshape(224, plane.line_size // 2)[:, :224]
                output.write(pixels.tobytes())
        if not expected or temporary.stat().st_size != expected:
            raise ValueError(f'Incomplete video {source}')
        os.replace(temporary, dest)


def main():
    # Resolve immutable checkpoint and complete test split.
    root = Path('/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/process/261126_test')
    checkpoint = Path('/mnt/data/usr/yuanyh/runs/act-depth-c-b256-500k-20261208-112404/step_000490000.pt')
    output = checkpoint.parent / 'eval_test_step490000_cm'
    output.mkdir(exist_ok=True)
    cache = '/mnt/data/usr/yuanyh/cache/act_depth_eval'
    started = time.time()
    torch.set_num_threads(4)
    # Decode lossless video codes once and preserve the dataset row alignment.
    jobs = [(source, cache_path(cache, root, source)) for key in video_keys
            for source in sorted((root / 'videos' / key).glob('*/*.mp4'))]
    def prepare(job):
        decode_buffered(*job)
        print(f'decoded {job[0]}', flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(prepare, jobs))
    for source in sorted((root / 'data').glob('*/*.parquet')):
        cache_rows(source, cache_path(cache, root, source).with_suffix('.npy'))
    dataset = ProcessedForklift(root, cache)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = ForkliftACT(input_channels=2)
    model.load_state_dict(saved['model'], strict=True)
    model.cuda().eval()
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=8, pin_memory=True)
    # Accumulate physical-scale errors in float64 over all 16 predictions.
    squared = np.zeros(7, dtype=np.float64)
    absolute = np.zeros(7, dtype=np.float64)
    scale = torch.tensor([100, 100, 1, 1, 1, 100, 100], device='cuda')
    count = frames = 0
    with torch.inference_mode():
        for image, state, target in loader:
            prediction = model(image.cuda(non_blocking=True), state.cuda(non_blocking=True))
            if prediction.shape != target.shape or prediction.shape[1:] != (16, 7):
                raise ValueError(f'Unexpected output {prediction.shape} target {target.shape}')
            error = ((prediction - target.cuda(non_blocking=True)) * scale).double()
            if not torch.isfinite(error).all():
                raise ValueError('Non-finite prediction or target')
            squared += error.square().sum((0, 1)).cpu().numpy()
            absolute += error.abs().sum((0, 1)).cpu().numpy()
            count += error.shape[0] * error.shape[1]
            frames += error.shape[0]
            if frames % 12800 == 0 or frames == len(dataset):
                print(f'evaluated {frames}/{len(dataset)} elapsed={time.time()-started:.1f}s', flush=True)
    if frames != len(dataset):
        raise ValueError('Incomplete test evaluation')
    names = ['x', 'y', 'sin_yaw', 'cos_yaw', 'mast_tilt', 'lift', 'sideshift']
    units = ['cm', 'cm', 'dimensionless', 'dimensionless', 'unsupervised', 'cm', 'cm']
    rows = []
    def add(name, indices, unit):
        mse = float(squared[indices].sum() / (count * len(indices)))
        mae = float(absolute[indices].sum() / (count * len(indices)))
        rows.append(dict(dimension=name, unit=unit, mse=mse, mae=mae, rmse=mse**0.5))
    for index, (name, unit) in enumerate(zip(names, units)):
        add(name, [index], unit)
    add('body_xy', [0, 1], 'cm')
    add('fork_lift_sideshift', [5, 6], 'cm')
    add('all_positions', [0, 1, 5, 6], 'cm')
    add('yaw_components', [2, 3], 'dimensionless')
    result = dict(checkpoint=str(checkpoint), step=saved['steps'], dataset=str(root),
                  episodes=len(dataset.episodes), frames=frames, horizon=16,
                  predictions_per_dimension=count, rows=rows,
                  supervised_dimensions=[0, 1, 2, 3, 5, 6],
                  normalization='none, same physical-scale targets as training',
                  protocol='all frames, all 16 target steps, same stored targets as training, no augmentation',
                  elapsed_seconds=time.time()-started, torch_version=torch.__version__,
                  device=torch.cuda.get_device_name(), python=sys.executable)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2))
    with (output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['dimension', 'unit', 'mse', 'mae', 'rmse'])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
