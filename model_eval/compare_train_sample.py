import argparse
import json
import sys
from pathlib import Path

import numpy as np

ACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ACT_ROOT))
sys.path.insert(0, str(ACT_ROOT / "rolling_cache"))

from forklift_cache import ForkliftSampleSource, create_sample_cache
from model_eval import Dataset, Episode, evaluate
from model_eval.io import load_episode
from run_act_forklift_eval import CheckpointPolicy


DATA_ROOT = Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train")
CACHE_ROOT = Path("/mnt/data/usr/yuanyh/cache/act_forklift_decoded")
CHECKPOINT = Path(
    "/mnt/data/usr/yuanyh/runs/model-eval/checkpoints/act-forklift-current-latest.pt"
)
TEST_METRICS = Path(
    "/mnt/data/usr/yuanyh/runs/model-eval/act-forklift-step119000-test-20261202/all_200_metrics.json"
)
FRAMES_PER_SHARD = 32768


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--stride", type=int, default=16)
    return parser.parse_args()


def build_reader(source):
    cache_args = argparse.Namespace(
        data=str(DATA_ROOT),
        episodes=len(source.episodes),
        image_size=224,
        cache_root=str(CACHE_ROOT),
        frames_per_shard=FRAMES_PER_SHARD,
        cache_build_workers=8,
    )
    return create_sample_cache(source, cache_args).build()


def read_episode_targets(reader, start, end):
    pieces = []
    cursor = int(start)
    while cursor < end:
        shard_end = min(
            end, ((cursor // FRAMES_PER_SHARD) + 1) * FRAMES_PER_SHARD
        )
        fields = reader.read_range(cursor, shard_end)
        pieces.append(np.asarray(fields["target"][:, 0, :], dtype=np.float32))
        cursor = shard_end
    return np.concatenate(pieces, axis=0)


def create_episode(source, reader, metadata):
    start = int(metadata["dataset_from_index"])
    end = int(metadata["dataset_to_index"])
    episode_id = int(metadata["episode_index"])
    targets = read_episode_targets(reader, start, end)
    return Episode(
        episode_id=f"train_episode_{episode_id:04d}",
        length=end - start,
        ground_truth=targets,
        observe=lambda frame, base=start: {"image": reader.get_item(base + frame)["image"]},
        prompt=f"forklift training episode {episode_id}",
    )


def summarize_artifacts(artifact_dir):
    episodes = []
    all_prediction = []
    all_truth = []
    for path in sorted(artifact_dir.glob("*.npz")):
        item = load_episode(path)
        error = item.prediction - item.ground_truth
        episodes.append({
            "episode_id": item.episode_id,
            "decision_points": len(item.decision_points),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
        })
        all_prediction.append(item.prediction)
        all_truth.append(item.ground_truth)
    prediction = np.concatenate(all_prediction, axis=0)
    truth = np.concatenate(all_truth, axis=0)
    error = prediction - truth
    return {
        "episodes": len(episodes),
        "decision_points": len(prediction),
        "overall_mae": float(np.mean(np.abs(error))),
        "overall_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mean_episode_mae": float(np.mean([row["mae"] for row in episodes])),
        "median_episode_mae": float(np.median([row["mae"] for row in episodes])),
        "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
        "per_episode": episodes,
    }


def main():
    args = parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    if args.episodes < 1 or args.episodes > 3487:
        raise ValueError("episodes must be between 1 and 3487")
    if not TEST_METRICS.is_file():
        raise FileNotFoundError(TEST_METRICS)
    source = ForkliftSampleSource(DATA_ROOT, 3487, 224)
    reader = build_reader(source)
    rng = np.random.default_rng(args.seed)
    selected = np.sort(rng.choice(len(source.episodes), args.episodes, replace=False))
    episodes = [create_episode(source, reader, source.episodes[i]) for i in selected]
    policy = CheckpointPolicy(CHECKPOINT)
    dataset = Dataset(episodes, name="ACT forklift train random episodes")
    args.out_dir.mkdir(parents=True)
    artifact_dir = args.out_dir / "artifacts"
    evaluate(policy, dataset, artifact_dir, stride=args.stride)

    train_summary = summarize_artifacts(artifact_dir)
    test_payload = json.loads(TEST_METRICS.read_text(encoding="utf-8"))
    test_summary = test_payload["episode_summary"]
    test_overall = test_payload["overall"]
    comparison = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_steps": 119000,
        "train_data": str(DATA_ROOT),
        "test_data": test_payload["test_root"],
        "sampled_train_episode_ids": [int(source.episodes[i]["episode_index"]) for i in selected],
        "stride_frames": args.stride,
        "train_sample": train_summary,
        "test_200_episodes": {
            "episodes": test_payload["episodes"],
            "decision_points": test_payload["decision_points"],
            "overall_mae": test_overall["mae"],
            "overall_rmse": test_overall["rmse"],
            "mean_episode_mae": test_summary["mean_mae"],
            "median_episode_mae": test_summary["median_mae"],
            "mae_by_dim": test_overall["mae_by_dim"],
        },
        "train_minus_test": {
            "overall_mae": train_summary["overall_mae"] - test_overall["mae"],
            "overall_rmse": train_summary["overall_rmse"] - test_overall["rmse"],
            "mean_episode_mae": train_summary["mean_episode_mae"] - test_summary["mean_mae"],
        },
        "target_normalization": "checkpoint target_mean/target_std; same values used for train and test inference",
    }
    (args.out_dir / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "sampled_train_episode_ids": comparison["sampled_train_episode_ids"],
        "train": {
            key: train_summary[key] for key in (
                "episodes", "decision_points", "overall_mae",
                "overall_rmse", "mean_episode_mae", "median_episode_mae",
            )
        },
        "test": comparison["test_200_episodes"],
        "train_minus_test": comparison["train_minus_test"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
