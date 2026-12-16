import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "rolling_cache"))
sys.path.insert(0, str(PROJECT_ROOT / "model_eval"))

from forklift_cache import (
    ForkliftSampleSource,
    IMAGE_FIELD,
    TARGET_FIELD,
    create_sample_cache,
    pass_sample_through,
)
from model_eval import Dataset, Episode, evaluate
from model_eval.io import load_episode
from train_forklift import ForkliftACT


TEST_ROOT = Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/test")
DEFAULT_CHECKPOINT = Path(
    "/mnt/data/usr/yuanyh/runs/20261202-110754-act-act-forklift-b128-1m-resume/latest.pt"
)
DEFAULT_CACHE_ROOT = Path("/mnt/data/usr/yuanyh/cache/act_forklift_eval")
DIM_LABELS = [
    "pose component 1", "pose component 2", "pose component 3", "pose component 4",
    "fork joint 1", "fork joint 2", "fork joint 3",
]


class CheckpointPolicy:
    chunk_size = 16

    def __init__(self, checkpoint_path):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        if checkpoint.get("horizon") != self.chunk_size or checkpoint.get("output_dim") != 7:
            raise ValueError("checkpoint must contain a 16x7 ACT model")
        self.target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
        self.target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)
        self.model = ForkliftACT().to(self.device)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval()
        print(
            f"loaded checkpoint: {self.checkpoint_path} "
            f"step={checkpoint.get('steps')} device={self.device}",
            flush=True,
        )

    @torch.inference_mode()
    def predict(self, observation):
        image = np.asarray(observation["image"], dtype=np.uint8)
        if image.shape != (224, 224, 3):
            raise ValueError(f"expected RGB image (224,224,3), got {image.shape}")
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1)
        tensor = tensor.unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)
        normalized = self.model(tensor)[0].float().cpu().numpy()
        return normalized * self.target_std[None, :] + self.target_mean[None, :]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--sample-count", type=int, default=20)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--frames-per-shard", type=int, default=32768)
    parser.add_argument("--cache-build-workers", type=int, default=8)
    return parser.parse_args()


def build_test_reader(args):
    source = ForkliftSampleSource(TEST_ROOT, args.episodes, 224)
    if source.num_steps != 32551 or len(source.episodes) != 200:
        raise ValueError(
            f"unexpected test split: episodes={len(source.episodes)} "
            f"frames={source.num_steps}"
        )
    cache_args = argparse.Namespace(
        data=str(TEST_ROOT),
        episodes=args.episodes,
        image_size=224,
        cache_root=str(args.cache_root),
        frames_per_shard=args.frames_per_shard,
        cache_build_workers=args.cache_build_workers,
    )
    cache = create_sample_cache(source, cache_args)
    reader = cache.build()
    if reader.num_frames != source.num_steps:
        raise ValueError(
            f"decoded cache has {reader.num_frames} frames, expected {source.num_steps}"
        )
    return source, cache, reader


def make_observation(reader, global_index):
    sample = reader.get_item(int(global_index))
    return {"image": sample[IMAGE_FIELD]}


def make_sample_dataset(source, reader, count, seed):
    if count < 1 or count > source.num_steps:
        raise ValueError(f"sample-count must be in [1,{source.num_steps}]")
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(source.num_steps, count, replace=False))
    episodes = []
    records = []
    for global_index in selected:
        episode_id, local_index = source.episode_of(int(global_index))
        sample = reader.get_item(int(global_index))
        ground_truth = np.asarray(sample[TARGET_FIELD][0], dtype=np.float32)[None, :]
        observation = {"image": sample[IMAGE_FIELD]}
        frame_episode = Episode(
            episode_id=f"frame_{int(global_index):06d}",
            length=1,
            ground_truth=ground_truth,
            observe=lambda frame, value=observation: value,
            prompt=f"episode {episode_id}, frame {local_index}",
        )
        episodes.append(frame_episode)
        records.append({
            "global_index": int(global_index),
            "episode_id": int(episode_id),
            "frame_index": int(local_index),
        })
    return Dataset(episodes, name="IsaacSim forklift test random frames"), records


def read_episode_targets(reader, start, end, shard_size):
    chunks = []
    cursor = int(start)
    while cursor < end:
        shard_end = min(end, ((cursor // shard_size) + 1) * shard_size)
        fields = reader.read_range(cursor, shard_end)
        chunks.append(np.asarray(fields[TARGET_FIELD][:, 0, :], dtype=np.float32))
        cursor = shard_end
    return np.concatenate(chunks, axis=0)


def make_full_dataset(source, reader, shard_size):
    episodes = []
    for metadata in source.episodes:
        start = int(metadata["dataset_from_index"])
        end = int(metadata["dataset_to_index"])
        targets = read_episode_targets(reader, start, end, shard_size)
        episode_id = int(metadata["episode_index"])
        episodes.append(
            Episode(
                episode_id=f"episode_{episode_id:04d}",
                length=end - start,
                ground_truth=targets,
                observe=lambda frame, base=start: make_observation(reader, base + frame),
                prompt=f"forklift episode {episode_id}",
            )
        )
    return Dataset(episodes, name=str(TEST_ROOT))


def plot_single_frame_artifacts(artifacts, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(artifacts.glob("frame_*.npz")):
        episode = load_episode(path)
        prediction = episode.prediction[0]
        target = episode.ground_truth[0]
        figure, axis = plt.subplots(figsize=(12, 5))
        positions = np.arange(len(DIM_LABELS))
        width = 0.38
        axis.bar(positions - width / 2, target, width, label="ground truth")
        axis.bar(positions + width / 2, prediction, width, label="prediction")
        axis.set_xticks(positions, DIM_LABELS, rotation=20, ha="right")
        axis.set_ylabel("target value")
        axis.set_title(f"{episode.episode_id}: {episode.prompt}")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / f"{episode.episode_id}.png", dpi=160)
        plt.close(figure)


def aggregate_full_metrics(artifacts, output_path, checkpoint_path):
    per_episode = []
    all_predictions, all_targets = [], []
    for path in sorted(artifacts.glob("episode_*.npz")):
        episode = load_episode(path)
        error = episode.prediction - episode.ground_truth
        per_episode.append({
            "episode_id": episode.episode_id,
            "frames": episode.episode_length,
            "decision_points": len(episode.decision_points),
            "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
            "rmse_by_dim": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
        })
        all_predictions.append(episode.prediction)
        all_targets.append(episode.ground_truth)
    if len(per_episode) != 200:
        raise ValueError(f"expected 200 evaluated episodes, found {len(per_episode)}")
    prediction = np.concatenate(all_predictions, axis=0)
    target = np.concatenate(all_targets, axis=0)
    error = prediction - target
    payload = {
        "checkpoint": str(checkpoint_path),
        "test_root": str(TEST_ROOT),
        "episodes": len(per_episode),
        "decision_points": int(len(prediction)),
        "stride_frames": 16,
        "prediction_semantics": "absolute target; compare each chunk first step to matching ground truth",
        "overall": {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
            "rmse_by_dim": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
        },
        "episode_summary": {
            "mean_mae": float(np.mean([row["mae"] for row in per_episode])),
            "median_mae": float(np.median([row["mae"] for row in per_episode])),
            "max_mae": float(np.max([row["mae"] for row in per_episode])),
            "mean_rmse": float(np.mean([row["rmse"] for row in per_episode])),
        },
        "dimensions": DIM_LABELS,
        "per_episode": per_episode,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main():
    args = parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.out_dir}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    source, cache, reader = build_test_reader(args)
    args.out_dir.mkdir(parents=True)
    policy = CheckpointPolicy(args.checkpoint)

    sample_dataset, selected = make_sample_dataset(
        source, reader, args.sample_count, args.seed
    )
    sample_artifacts = args.out_dir / "random20_artifacts"
    evaluate(policy, sample_dataset, sample_artifacts, stride=1)
    plot_single_frame_artifacts(sample_artifacts, args.out_dir / "random20_plots")
    (args.out_dir / "random20_selection.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sample_errors = []
    for path in sorted(sample_artifacts.glob("frame_*.npz")):
        episode = load_episode(path)
        sample_errors.append(np.abs(episode.prediction[0] - episode.ground_truth[0]))
    (args.out_dir / "random20_metrics.json").write_text(
        json.dumps({
            "sample_count": len(sample_errors),
            "seed": args.seed,
            "mae": float(np.mean(sample_errors)),
            "mae_by_dim": np.mean(sample_errors, axis=0).tolist(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    full_dataset = make_full_dataset(source, reader, args.frames_per_shard)
    full_artifacts = args.out_dir / "all_episode_artifacts"
    evaluate(policy, full_dataset, full_artifacts, stride=args.stride)
    metrics = aggregate_full_metrics(
        full_artifacts,
        args.out_dir / "all_200_metrics.json",
        args.checkpoint,
    )
    print(json.dumps({
        "output": str(args.out_dir),
        "random_plots": len(list((args.out_dir / "random20_plots").glob("*.png"))),
        "episodes": metrics["episodes"],
        "decision_points": metrics["decision_points"],
        "overall": metrics["overall"],
        "episode_summary": metrics["episode_summary"],
    }, ensure_ascii=False, indent=2), flush=True)
    del reader, cache


if __name__ == "__main__":
    main()
