import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ACT_ROOT))
sys.path.insert(0, str(ACT_ROOT / "rolling_cache"))

from forklift_cache import ForkliftSampleSource, create_sample_cache
from run_act_forklift_eval import CheckpointPolicy

TRAIN_ROOT = Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train")
TEST_ROOT = Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/test")
TRAIN_CACHE = Path("/mnt/data/usr/yuanyh/cache/act_forklift_decoded")
TEST_CACHE = Path("/mnt/data/usr/yuanyh/cache/act_forklift_eval")
CHECKPOINT = Path(
    "/mnt/data/usr/yuanyh/runs/model-eval/checkpoints/act-forklift-current-latest.pt"
)
HORIZON = 16
OUTPUT_DIM = 7
TRAIN_FRAMES_PER_SHARD = 32768
TEST_FRAMES_PER_SHARD = 8192
DIM_LABELS = [
    "pose component 1", "pose component 2", "pose component 3",
    "pose component 4", "fork joint 1", "fork joint 2", "fork joint 3",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--stride", type=int, default=16)
    return parser.parse_args()


def load_split_cache(data_root, cache_root, episode_count, frames_per_shard):
    source = ForkliftSampleSource(data_root, episode_count, 224)
    cache_args = argparse.Namespace(
        data=str(data_root),
        episodes=episode_count,
        image_size=224,
        cache_root=str(cache_root),
        frames_per_shard=frames_per_shard,
        cache_build_workers=8,
    )
    if len(source.episodes) != episode_count:
        raise ValueError(f"{data_root}: expected {episode_count} episodes, got {len(source.episodes)}")
    reader = create_sample_cache(source, cache_args).build()
    if reader.num_frames != source.num_steps:
        raise ValueError(
            f"{data_root}: cache frames {reader.num_frames} != source {source.num_steps}"
        )
    return source, reader


def predict_chunk(policy, sample):
    prediction = np.asarray(policy.predict({"image": sample["image"]}), dtype=np.float32)
    target = np.asarray(sample["target"], dtype=np.float32)
    if prediction.shape != (HORIZON, OUTPUT_DIM):
        raise ValueError(f"unexpected prediction shape {prediction.shape}")
    if target.shape != (HORIZON, OUTPUT_DIM):
        raise ValueError(f"unexpected target shape {target.shape}")
    return prediction, target


def plot_horizon_curve(split, episode_id, frame_index, prediction, target, path):
    steps = np.arange(HORIZON)
    figure, axes = plt.subplots(OUTPUT_DIM, 1, figsize=(12, 15), sharex=True)
    for dimension, axis in enumerate(axes):
        axis.plot(
            steps, target[:, dimension], marker="o", markersize=3.5,
            linewidth=1.5, label="ground truth",
        )
        axis.plot(
            steps, prediction[:, dimension], marker="x", markersize=4,
            linewidth=1.5, label="prediction",
        )
        axis.set_ylabel(DIM_LABELS[dimension])
        axis.grid(alpha=0.25)
        if dimension == 0:
            axis.legend(loc="best")
    axes[-1].set_xlabel("prediction horizon step")
    figure.suptitle(
        f"{split}: episode {episode_id}, random frame {frame_index}, horizon 16",
        y=0.995,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def evaluate_random_episode_frames(
    split, source, reader, policy, rng, out_dir, sample_count
):
    selected_slots = np.sort(
        rng.choice(len(source.episodes), sample_count, replace=False)
    )
    plot_dir = out_dir / f"{split}_random_episode_frames"
    arrays_dir = out_dir / f"{split}_random_episode_horizon_arrays"
    plot_dir.mkdir(parents=True)
    arrays_dir.mkdir()
    errors = []
    selected = []
    for slot in selected_slots:
        metadata = source.episodes[int(slot)]
        episode_id = int(metadata["episode_index"])
        length = int(metadata["length"])
        frame_index = int(rng.integers(length))
        global_index = int(metadata["dataset_from_index"]) + frame_index
        sample = reader.get_item(global_index)
        prediction, target = predict_chunk(policy, sample)
        stem = f"episode_{episode_id:04d}_frame_{frame_index:04d}"
        plot_horizon_curve(
            split, episode_id, frame_index, prediction, target,
            plot_dir / f"{stem}.png",
        )
        np.savez_compressed(
            arrays_dir / f"{stem}.npz",
            prediction=prediction,
            ground_truth=target,
            episode_id=episode_id,
            frame_index=frame_index,
            global_index=global_index,
        )
        errors.append(prediction - target)
        selected.append({
            "episode_id": episode_id,
            "frame_index": frame_index,
            "global_index": global_index,
            "plot": f"{split}_random_episode_frames/{stem}.png",
        })
    error = np.concatenate(errors, axis=0)
    return {
        "sampling": "uniform episode without replacement, then uniform frame within each episode",
        "episodes": sample_count,
        "horizon_points": int(error.shape[0]),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
        "selected": selected,
    }


def evaluate_full_test(source, reader, policy, out_dir, stride):
    arrays_dir = out_dir / "test_all_episode_horizon_arrays"
    arrays_dir.mkdir()
    all_errors = []
    episode_mae = []
    episode_rmse = []
    decision_points = 0
    for metadata in source.episodes:
        episode_id = int(metadata["episode_index"])
        start = int(metadata["dataset_from_index"])
        length = int(metadata["length"])
        frames = list(range(0, length, stride))
        predictions, targets = [], []
        for frame_index in frames:
            sample = reader.get_item(start + frame_index)
            prediction, target = predict_chunk(policy, sample)
            predictions.append(prediction)
            targets.append(target)
        prediction_array = np.stack(predictions)
        target_array = np.stack(targets)
        error = prediction_array - target_array
        decision_points += len(frames)
        all_errors.append(error.reshape(-1, OUTPUT_DIM))
        episode_mae.append(float(np.mean(np.abs(error))))
        episode_rmse.append(float(np.sqrt(np.mean(np.square(error)))))
        np.savez_compressed(
            arrays_dir / f"episode_{episode_id:04d}.npz",
            prediction=prediction_array,
            ground_truth=target_array,
            decision_frames=np.asarray(frames, dtype=np.int64),
            episode_id=episode_id,
            episode_length=length,
            stride=stride,
        )
    error = np.concatenate(all_errors, axis=0)
    return {
        "episodes": len(source.episodes),
        "decision_points": decision_points,
        "stride_frames": stride,
        "scored_horizon_points": int(error.shape[0]),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mean_episode_mae": float(np.mean(episode_mae)),
        "median_episode_mae": float(np.median(episode_mae)),
        "max_episode_mae": float(np.max(episode_mae)),
        "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
        "rmse_by_dim": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
    }


def main():
    args = parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    if args.sample_episodes > 200 or args.stride < 1:
        raise ValueError("sample-episodes must be <=200 and stride must be positive")
    train_source, train_reader = load_split_cache(TRAIN_ROOT, TRAIN_CACHE, 3487, TRAIN_FRAMES_PER_SHARD)
    test_source, test_reader = load_split_cache(TEST_ROOT, TEST_CACHE, 200, TEST_FRAMES_PER_SHARD)
    policy = CheckpointPolicy(CHECKPOINT)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("horizon") != HORIZON or checkpoint.get("output_dim") != OUTPUT_DIM:
        raise ValueError("checkpoint does not match the expected 16x7 model")

    args.out_dir.mkdir(parents=True)
    train_metrics = evaluate_random_episode_frames(
        "train", train_source, train_reader, policy,
        np.random.default_rng(args.seed), args.out_dir, args.sample_episodes,
    )
    test_metrics = evaluate_random_episode_frames(
        "test", test_source, test_reader, policy,
        np.random.default_rng(args.seed + 1), args.out_dir, args.sample_episodes,
    )
    full_test_metrics = evaluate_full_test(
        test_source, test_reader, policy, args.out_dir, args.stride
    )
    payload = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_steps": checkpoint["steps"],
        "target_normalization": "checkpoint training target_mean/target_std, shared by both splits",
        "target": "[robot_pose_in_current 4D, fork_joint_trajectory 3D]",
        "train_random_episodes": train_metrics,
        "test_random_episodes": test_metrics,
        "full_test_horizon": full_test_metrics,
        "random_train_minus_test_mae": train_metrics["mae"] - test_metrics["mae"],
    }
    (args.out_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "checkpoint_steps": checkpoint["steps"],
        "train_random_episodes": {
            key: train_metrics[key] for key in ("episodes", "horizon_points", "mae", "rmse")
        },
        "test_random_episodes": {
            key: test_metrics[key] for key in ("episodes", "horizon_points", "mae", "rmse")
        },
        "full_test_horizon": full_test_metrics,
        "random_train_minus_test_mae": payload["random_train_minus_test_mae"],
        "output": str(args.out_dir),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
