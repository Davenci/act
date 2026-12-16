"""ACT experiment C, consuming existing AGN shards via the shared rolling pool."""
from functools import partial
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / 'rolling_cache'))
from rolling_cache.reader import DiskDecodedCacheReader, MergedCacheReader
from rolling_cache.rolling_dataset import RollingShardedDataset


class ExistingGroups:
    def __init__(self, args, source):
        self.cache_dir = Path(args.cache)
        self.source = source

    def is_ready(self):
        return (self.cache_dir / 'READY').is_file()

    def load(self):
        manifest = json.loads((self.cache_dir / 'cache_manifest.json').read_text())
        groups = self.cache_dir.parents[1] / 'groups'
        readers = {key: DiskDecodedCacheReader.from_cache(groups / value['digest'], 8)
                   for key, value in manifest['groups'].items()}
        for reader in readers.values():
            path = Path(reader.manifest['dataset_path'].replace('/mnt/cfs/', '/mnt/data/', 1))
            if path != self.source.root or reader.num_frames != len(self.source):
                raise ValueError(f'Cache does not match {self.source.root}')
        if not self.is_ready():
            raise ValueError(f'Incomplete cache: {self.cache_dir}')
        return MergedCacheReader(readers)

    build = load


def slot_input(sample, global_step):
    return sample


def tensors(sample, lookup):
    depth = lookup[sample['undistorted_depth'][0, 0]]
    mask = sample['undistorted_segment_map'][0, 0] == 2
    state = sample['fork_joint_state'].copy()
    target = np.concatenate((sample['robot_pose_in_current'], sample['fork_joint_trajectory']), axis=1)
    state[0] = target[:, 4] = -1
    return np.stack((depth, mask)).astype(np.float32), state, target


def rolling_loader(args, source):
    cfg = SimpleNamespace(rolling_num_loaders=args.workers, rolling_window_size=2048, wait_timeout_s=600)
    dataset = RollingShardedDataset(source, ExistingGroups(args, source), partial(tensors, lookup=source.lookup[0]),
                                   step_to_processor_inputs=slot_input, decoded_cache_cfg=cfg,
                                   batch_size=args.batch_size, seed=42, shm_root='/dev/shm/act_depth_c',
                                   namespace=args.output.name)
    print(f'rolling_cache ready: {args.cache}, /dev/shm/act_depth_c, window=2048', flush=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=True, persistent_workers=True, drop_last=True)
    return dataset, loader
