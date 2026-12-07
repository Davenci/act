"""Read the processed AGN split using its per-episode video offsets and row indices."""
import argparse
import json
import os
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset


video_keys = ('undistorted_depth', 'undistorted_segment_map')
row_keys = ('index', 'episode_index', 'frame_index', 'fork_joint_state',
            'robot_pose_in_current', 'fork_joint_trajectory')


def cache_path(cache, root, source):
    return Path(cache) / root.name / source.relative_to(root).with_suffix('.raw')


def decode_video(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(f'.{os.getpid()}.tmp')
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        expected = stream.frames * 224 * 224 * 2
        if expected and dest.exists() and dest.stat().st_size == expected:
            return
        with temporary.open('wb') as out:
            for frame in container.decode(stream):
                if (frame.format.name, frame.width, frame.height) != ('gray12le', 224, 224):
                    raise ValueError(f'Unexpected video format in {source}')
                plane = frame.planes[0]
                np.frombuffer(plane, '<u2').reshape(224, plane.line_size // 2)[:, :224].tofile(out)
        if not expected or temporary.stat().st_size != expected:
            raise ValueError(f'Incomplete video {source}')
        os.replace(temporary, dest)


@lru_cache(maxsize=8)
def video_frames(path):
    return np.memmap(path, dtype='<u2', mode='r').reshape(-1, 224, 224)


def cache_rows(source, dest):
    table = pq.read_table(source, columns=list(row_keys))
    schema = [('index', '<i8'), ('episode_index', '<i8'), ('frame_index', '<i8'),
              ('fork_joint_state', '<f4', (3,)), ('robot_pose_in_current', '<f4', (16, 4)),
              ('fork_joint_trajectory', '<f4', (16, 3))]
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(f'.{os.getpid()}.tmp')
    rows = np.empty(len(table), dtype=schema)
    for key in row_keys:
        rows[key] = np.asarray(table[key].to_pylist()).reshape(rows[key].shape)
    with temporary.open('wb') as out:
        np.save(out, rows, allow_pickle=False)
    os.replace(temporary, dest)


@lru_cache(maxsize=256)
def data_rows(path):
    return np.load(path, mmap_mode='r', allow_pickle=False)


class ProcessedForklift(Dataset):
    def __init__(self, data, cache):
        self.root = Path(data)
        self.cache = cache
        self.info = json.loads((self.root / 'meta/info.json').read_text())
        self.episodes = []
        columns = ['episode_index', 'dataset_from_index', 'dataset_to_index', 'data/chunk_index', 'data/file_index']
        columns += [f'videos/{key}/{field}' for key in video_keys for field in ('chunk_index', 'file_index', 'from_timestamp')]
        for path in sorted(self.root.glob('meta/episodes/*/*.parquet')):
            self.episodes.extend(pq.read_table(path, columns=columns).to_pylist())
        self.episodes.sort(key=lambda ep: ep['dataset_from_index'])
        self.starts = [ep['dataset_from_index'] for ep in self.episodes]
        self.lookup = []
        for key in video_keys:
            cfg = self.info['features'][key]['info']
            lo, hi, shift = (cfg[f'video.{k}'] for k in ('depth_min', 'depth_max', 'shift'))
            code = np.arange(4096, dtype=np.float32) / 4095
            values = np.exp(np.log(lo + shift) + code * np.log((hi + shift)/(lo + shift))) - shift if cfg['video.use_log'] else lo + code * (hi-lo)
            values = values.clip(lo, hi)
            self.lookup.append(np.where(values <= 4.5, values, 0) if key == video_keys[0] else (values.round() == 2).astype('float32'))

    def __len__(self):
        return self.info['total_frames']

    def __getitem__(self, index):
        ep = self.episodes[bisect_right(self.starts, index) - 1]
        local = index - ep['dataset_from_index']
        path = self.info['data_path'].format(chunk_index=ep['data/chunk_index'], file_index=ep['data/file_index'])
        table = data_rows(cache_path(self.cache, self.root, self.root/path).with_suffix('.npy'))
        row = table[index-int(table[0]['index'])]
        if (row['index'], row['frame_index'], row['episode_index']) != (index, local, ep['episode_index']):
            raise ValueError(f'Misaligned row {index}')
        image = []
        for key, lookup in zip(video_keys, self.lookup):
            prefix = f'videos/{key}/'
            path = self.info['video_path'].format(video_key=key, chunk_index=ep[prefix+'chunk_index'], file_index=ep[prefix+'file_index'])
            offset = round(ep[prefix+'from_timestamp'] * self.info['fps'])
            codes = video_frames(cache_path(self.cache, self.root, self.root/path))[offset+local]
            image.append(lookup[codes])
        state = np.asarray(row['fork_joint_state'], np.float32).reshape(3).copy()
        pose = np.asarray(row['robot_pose_in_current'], np.float32).reshape(16, 4)
        fork = np.asarray(row['fork_joint_trajectory'], np.float32).reshape(16, 3).copy()
        state[0] = fork[:, 0] = -1
        return np.stack(image).astype('float32'), state, np.concatenate((pose, fork), axis=1)


if __name__ == '__main__':
    # Materialize native 12-bit planes once before launching distributed training.
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--cache', required=True)
    args = parser.parse_args()
    for key in video_keys:
        for source in sorted((args.data/'videos'/key).glob('*/*.mp4')):
            decode_video(source, cache_path(args.cache, args.data, source))

    for source in sorted((args.data/'data').glob('*/*.parquet')):
        cache_rows(source, cache_path(args.cache, args.data, source).with_suffix('.npy'))
