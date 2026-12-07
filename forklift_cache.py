import hashlib
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from rolling_cache import SampleSource, StepSampleCache


IMAGE_FIELD = "image"
TARGET_FIELD = "target"
POSE_KEY = "robot_pose_in_current"
FORK_KEY = "fork_joint_trajectory"
HORIZON = 16
OUTPUT_DIM = 7


class ForkliftSampleSource(SampleSource):
    def __init__(self, dataset_root, max_episodes, image_size):
        self.dataset_root = Path(dataset_root)
        self.max_episodes = int(max_episodes)
        self.image_size = int(image_size)
        if self.max_episodes < 1 or self.image_size < 1:
            raise ValueError("max_episodes and image_size must be positive")
        self.episodes = self.load_episode_metadata()
        self.episode_starts = np.asarray(
            [int(row["dataset_from_index"]) for row in self.episodes],
            dtype=np.int64,
        )
        self.num_steps = int(self.episodes[-1]["dataset_to_index"])
        if self.num_steps != sum(int(row["length"]) for row in self.episodes):
            raise ValueError("episode index ranges do not form one contiguous dataset")
        self.episode_by_index = {
            int(row["episode_index"]): row for row in self.episodes
        }
        self.video_by_episode = {
            int(row["episode_index"]): (
                int(row["videos/undistorted_image/chunk_index"]),
                int(row["videos/undistorted_image/file_index"]),
                float(row["videos/undistorted_image/from_timestamp"]),
            )
            for row in self.episodes
        }
        self.episodes_by_data_file = defaultdict(set)
        for row in self.episodes:
            key = (int(row["data/chunk_index"]), int(row["data/file_index"]))
            self.episodes_by_data_file[key].add(int(row["episode_index"]))
        self.episode_targets = {}

    def load_episode_metadata(self):
        columns = [
            "episode_index", "length", "dataset_from_index", "dataset_to_index",
            "data/chunk_index", "data/file_index",
            "videos/undistorted_image/chunk_index",
            "videos/undistorted_image/file_index",
            "videos/undistorted_image/from_timestamp",
        ]
        episodes = []
        episode_root = self.dataset_root / "meta/episodes"
        for path in sorted(episode_root.glob("chunk-*/file-*.parquet")):
            episodes.extend(pq.read_table(path, columns=columns).to_pylist())
            if len(episodes) >= self.max_episodes:
                break
        episodes.sort(key=lambda row: int(row["episode_index"]))
        episodes = episodes[:self.max_episodes]
        if len(episodes) != self.max_episodes:
            raise ValueError(f"requested {self.max_episodes} episodes, found {len(episodes)}")
        return episodes

    @property
    def num_steps(self):
        return self._num_steps

    @num_steps.setter
    def num_steps(self, value):
        self._num_steps = int(value)

    def field_specs(self):
        return {
            IMAGE_FIELD: {
                "frame_shape": [self.image_size, self.image_size, 3],
                "dtype": "uint8",
            },
            TARGET_FIELD: {
                "frame_shape": [HORIZON, OUTPUT_DIM],
                "dtype": "float32",
            },
        }

    def episode_of(self, global_step):
        index = int(global_step)
        if index < 0 or index >= self.num_steps:
            raise IndexError(index)
        slot = int(np.searchsorted(self.episode_starts, index, side="right") - 1)
        episode = self.episodes[slot]
        return int(episode["episode_index"]), index - int(episode["dataset_from_index"])

    def sample_mapping_digest(self):
        mapping = [
            (
                int(row["episode_index"]),
                int(row["length"]),
                int(row["dataset_from_index"]),
                int(row["data/chunk_index"]),
                int(row["data/file_index"]),
                int(row["videos/undistorted_image/chunk_index"]),
                int(row["videos/undistorted_image/file_index"]),
                float(row["videos/undistorted_image/from_timestamp"]),
            )
            for row in self.episodes
        ]
        encoded = json.dumps(
            {"mapping": mapping, "image_size": self.image_size, "horizon": HORIZON},
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def compute_target_statistics(self):
        total = 0
        sums = np.zeros(OUTPUT_DIM, dtype=np.float64)
        sums_squared = np.zeros(OUTPUT_DIM, dtype=np.float64)
        for (chunk, file_index), selected_episodes in self.episodes_by_data_file.items():
            path = self.dataset_root / f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet"
            columns = pq.read_table(
                path,
                columns=["episode_index", POSE_KEY, FORK_KEY],
            ).to_pydict()
            selected_rows = [
                index for index, episode in enumerate(columns["episode_index"])
                if int(episode) in selected_episodes
            ]
            pose = np.asarray(
                [columns[POSE_KEY][index] for index in selected_rows],
                dtype=np.float64,
            )
            fork = np.asarray(
                [columns[FORK_KEY][index] for index in selected_rows],
                dtype=np.float64,
            )
            targets = np.concatenate((pose, fork), axis=-1).reshape(-1, OUTPUT_DIM)
            sums += targets.sum(axis=0)
            sums_squared += np.square(targets).sum(axis=0)
            total += targets.shape[0]
        if total == 0:
            raise ValueError("no target values found while calculating normalization")
        mean = sums / total
        variance = np.maximum(sums_squared / total - np.square(mean), 1e-12)
        return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)

    def load_episode_targets(self, episode_ids):
        missing = set(int(value) for value in episode_ids) - self.episode_targets.keys()
        if not missing:
            return
        groups = defaultdict(set)
        for episode_id in missing:
            episode = self.episode_by_index[episode_id]
            key = (int(episode["data/chunk_index"]), int(episode["data/file_index"]))
            groups[key].add(episode_id)
        for (chunk, file_index), selected_episodes in groups.items():
            path = self.dataset_root / f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet"
            columns = pq.read_table(
                path,
                columns=[
                    "episode_index", "frame_index", "timestamp",
                    POSE_KEY, FORK_KEY,
                ],
            ).to_pydict()
            rows_by_episode = defaultdict(list)
            for row_index, episode_id in enumerate(columns["episode_index"]):
                episode_id = int(episode_id)
                if episode_id in selected_episodes:
                    rows_by_episode[episode_id].append(row_index)
            for episode_id in selected_episodes:
                rows = sorted(
                    rows_by_episode[episode_id],
                    key=lambda row_index: int(columns["frame_index"][row_index]),
                )
                pose = np.asarray(
                    [columns[POSE_KEY][row_index] for row_index in rows],
                    dtype=np.float32,
                )
                fork = np.asarray(
                    [columns[FORK_KEY][row_index] for row_index in rows],
                    dtype=np.float32,
                )
                targets = np.concatenate((pose, fork), axis=-1)
                expected = int(self.episode_by_index[episode_id]["length"])
                if targets.shape != (expected, HORIZON, OUTPUT_DIM):
                    raise ValueError(
                        f"episode {episode_id} targets {targets.shape}, "
                        f"expected {(expected, HORIZON, OUTPUT_DIM)}"
                    )
                timestamps = np.asarray(
                    [columns["timestamp"][row_index] for row_index in rows],
                    dtype=np.float64,
                )
                self.episode_targets[episode_id] = (timestamps, targets)

    def decode_step(self, global_step, *, fields=None):
        batch = self.decode_steps(np.asarray([global_step], dtype=np.int64), fields=fields)
        return {name: value[0] for name, value in batch.items()}

    def decode_steps(self, global_steps, *, fields=None):
        indices = np.asarray(global_steps, dtype=np.int64).reshape(-1)
        if indices.size == 0:
            raise ValueError("decode_steps requires at least one index")
        if np.any(indices < 0) or np.any(indices >= self.num_steps):
            raise IndexError("global step is outside the selected episode range")
        requested = set(fields or (IMAGE_FIELD, TARGET_FIELD))
        episode_slots = np.searchsorted(self.episode_starts, indices, side="right") - 1
        episode_ids = [int(self.episodes[slot]["episode_index"]) for slot in episode_slots]
        if TARGET_FIELD in requested:
            self.load_episode_targets(episode_ids)
        targets = np.empty((len(indices), HORIZON, OUTPUT_DIM), dtype=np.float32)
        image_specs = defaultdict(list)
        for output_index, (global_index, episode_slot, episode_id) in enumerate(
            zip(indices, episode_slots, episode_ids)
        ):
            episode = self.episodes[int(episode_slot)]
            local_index = int(global_index) - int(episode["dataset_from_index"])
            if TARGET_FIELD in requested:
                targets[output_index] = self.episode_targets[episode_id][1][local_index]
            if IMAGE_FIELD in requested:
                video_chunk, video_file, time_offset = self.video_by_episode[episode_id]
                timestamp = self.episode_targets[episode_id][0][local_index]
                image_specs[(video_chunk, video_file)].append(
                    (output_index, time_offset + float(timestamp))
                )
        result = {}
        if IMAGE_FIELD in requested:
            images = np.empty(
                (len(indices), self.image_size, self.image_size, 3),
                dtype=np.uint8,
            )
            for (chunk, file_index), samples in image_specs.items():
                self.decode_video_group(chunk, file_index, samples, images)
            result[IMAGE_FIELD] = images
        if TARGET_FIELD in requested:
            result[TARGET_FIELD] = targets
        return result

    def decode_video_group(self, chunk, file_index, samples, destination):
        path = (
            self.dataset_root / f"videos/undistorted_image/chunk-{chunk:03d}"
            / f"file-{file_index:03d}.mp4"
        )
        ordered = sorted(samples, key=lambda sample: sample[1])
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            first_time = ordered[0][1]
            container.seek(int(first_time / time_base), stream=stream, backward=True)
            frames = iter(container.decode(stream))
            previous = None
            current = next(frames, None)
            for output_index, desired_time in ordered:
                while current is not None and current.pts * time_base < desired_time:
                    previous = current
                    current = next(frames, None)
                selected = self.nearest_frame(previous, current, desired_time, time_base)
                image = Image.fromarray(selected.to_ndarray(format="rgb24"))
                image = image.resize(
                    (self.image_size, self.image_size),
                    Image.Resampling.BILINEAR,
                )
                destination[output_index] = np.asarray(image, dtype=np.uint8)

    @staticmethod
    def nearest_frame(previous, current, desired_time, time_base):
        if current is None:
            if previous is None:
                raise RuntimeError(f"no decoded frame near timestamp {desired_time:.3f}")
            return previous
        if previous is None:
            return current
        previous_time = previous.pts * time_base
        current_time = current.pts * time_base
        return previous if desired_time - previous_time < current_time - desired_time else current


def create_source_factory(dataset_root, max_episodes, image_size):
    return partial(
        ForkliftSampleSource,
        dataset_root=dataset_root,
        max_episodes=max_episodes,
        image_size=image_size,
    )


def pass_sample_through(sample, global_step):
    return sample


def tensorize_sample(sample, target_mean, target_std):
    import torch

    image = torch.from_numpy(np.array(sample[IMAGE_FIELD], copy=True))
    image = image.permute(2, 0, 1).float().div_(255.0)
    target = (sample[TARGET_FIELD] - target_mean) / target_std
    return {
        IMAGE_FIELD: image,
        TARGET_FIELD: torch.from_numpy(np.asarray(target, dtype=np.float32)),
    }


def create_sample_cache(source, args):
    source_factory = create_source_factory(args.data, args.episodes, args.image_size)
    config = {
        "target_fields": [POSE_KEY, FORK_KEY],
        "target_horizon": HORIZON,
        "image_key": "undistorted_image",
        "image_size": args.image_size,
        "cache_version": 1,
    }
    return StepSampleCache(
        source,
        dataset_path=args.data,
        source_config=config,
        root=args.cache_root,
        source_factory=source_factory,
        frames_per_shard=args.frames_per_shard,
        cache_build_workers=args.cache_build_workers,
        write_concurrency=3,
    )
