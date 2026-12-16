import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "rolling_cache"))
sys.path.insert(0, str(PROJECT_ROOT / "model_eval"))

from forklift_cache import ForkliftSampleSource, IMAGE_FIELD, TARGET_FIELD, create_sample_cache
from model_eval.builders import build_from_arrays
from model_eval.shadow_report import measure_episode, render_episode_visualizations, write_html
from train_forklift import ForkliftACT

TEST_ROOT = Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/test")
DEFAULT_CHECKPOINT = Path(
    "/mnt/data/usr/yuanyh/runs/20261202-121625-act-act-forklift-b128-1m-rollcache/latest.pt"
)
DEFAULT_CACHE_ROOT = Path("/mnt/data/usr/yuanyh/cache/act_forklift_eval")
TOTAL_EPISODES = 200
TOTAL_FRAMES = 32551
HORIZON = 16
OUTPUT_DIM = 7
DIMENSION_NAMES = [
    "pose_x_m", "pose_y_m", "pose_sin_yaw", "pose_cos_yaw",
    "fork_joint_0_rad", "fork_joint_1_rad", "fork_joint_2_rad",
]


class CheckpointPolicy:
    chunk_size = HORIZON

    def __init__(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("horizon") != HORIZON or checkpoint.get("output_dim") != OUTPUT_DIM:
            raise ValueError("checkpoint must contain a 16x7 ACT model")
        if checkpoint.get("image_size") != 224:
            raise ValueError(
                f"expected 224-pixel checkpoint input, got {checkpoint.get('image_size')}"
            )
        self.steps = int(checkpoint["steps"])
        self.target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
        self.target_std = np.asarray(checkpoint["target_std"], dtype=np.float32)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ForkliftACT().to(self.device)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.eval()
        del checkpoint
        print(
            f"loaded checkpoint: {checkpoint_path} step={self.steps} device={self.device}",
            flush=True,
        )

    @torch.inference_mode()
    def predict(self, image):
        image = np.asarray(image, dtype=np.uint8)
        if image.shape != (224, 224, 3):
            raise ValueError(f"expected RGB image (224,224,3), got {image.shape}")
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1)
        tensor = tensor.unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)
        normalized = self.model(tensor)[0].float().cpu().numpy()
        prediction = normalized * self.target_std[None, :] + self.target_mean[None, :]
        if prediction.shape != (HORIZON, OUTPUT_DIM) or not np.isfinite(prediction).all():
            raise ValueError(f"invalid prediction output: {prediction.shape}")
        return prediction


def parse_args():
    parser = argparse.ArgumentParser(description="ACT forklift offline shadow evaluation")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--frames-per-shard", type=int, default=8192)
    parser.add_argument("--cache-build-workers", type=int, default=8)
    return parser.parse_args()


def build_test_reader(args):
    source = ForkliftSampleSource(TEST_ROOT, TOTAL_EPISODES, 224)
    if len(source.episodes) != TOTAL_EPISODES or source.num_steps != TOTAL_FRAMES:
        raise ValueError(
            f"unexpected test split: episodes={len(source.episodes)} frames={source.num_steps}"
        )
    cache_args = SimpleNamespace(
        data=str(TEST_ROOT), episodes=TOTAL_EPISODES, image_size=224,
        cache_root=str(args.cache_root), frames_per_shard=args.frames_per_shard,
        cache_build_workers=args.cache_build_workers,
    )
    cache = create_sample_cache(source, cache_args)
    reader = cache.build()
    if reader.num_frames != TOTAL_FRAMES:
        raise ValueError(f"decoded cache has {reader.num_frames} frames, expected {TOTAL_FRAMES}")
    return source, cache, reader


def load_auxiliary_rows(episode_metadata):
    columns_needed = [
        "episode_index", "frame_index", "timestamp", "pallet_pose_in_robot",
        "fork_joint_state", "reward",
    ]
    wanted = {int(row["episode_index"]): row for row in episode_metadata}
    rows_by_episode = {episode_id: [] for episode_id in wanted}
    files = {
        (int(row["data/chunk_index"]), int(row["data/file_index"]))
        for row in episode_metadata
    }
    for chunk, file_index in sorted(files):
        path = TEST_ROOT / f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet"
        columns = pq.read_table(path, columns=columns_needed).to_pydict()
        for index, raw_episode_id in enumerate(columns["episode_index"]):
            episode_id = int(raw_episode_id)
            if episode_id not in rows_by_episode:
                continue
            rows_by_episode[episode_id].append({
                "frame_index": int(columns["frame_index"][index]),
                "timestamp": float(columns["timestamp"][index]),
                "pallet_pose_in_robot": columns["pallet_pose_in_robot"][index],
                "fork_joint_state": columns["fork_joint_state"][index],
                "reward": float(columns["reward"][index]),
            })
    result = {}
    for episode_id, metadata in wanted.items():
        rows = sorted(rows_by_episode[episode_id], key=lambda row: row["frame_index"])
        length = int(metadata["length"])
        if len(rows) != length:
            raise ValueError(f"episode {episode_id}: found {len(rows)} aux rows, expected {length}")
        frame_index = np.asarray([row["frame_index"] for row in rows], dtype=np.int64)
        if not np.array_equal(frame_index, np.arange(length, dtype=np.int64)):
            raise ValueError(f"episode {episode_id}: frame indices are not contiguous from zero")
        result[episode_id] = {
            "frame_index": frame_index,
            "timestamp": np.asarray([row["timestamp"] for row in rows], dtype=np.float64),
            "pallet_pose_in_robot": np.asarray(
                [row["pallet_pose_in_robot"] for row in rows], dtype=np.float64
            ),
            "fork_joint_state": np.asarray(
                [row["fork_joint_state"] for row in rows], dtype=np.float32
            ),
            "reward": np.asarray([row["reward"] for row in rows], dtype=np.float32),
        }
    return result


def infer_episode(reader, policy, metadata, auxiliary):
    start = int(metadata["dataset_from_index"])
    end = int(metadata["dataset_to_index"])
    length = end - start
    prediction = np.empty((length, HORIZON, OUTPUT_DIM), dtype=np.float32)
    ground_truth = np.empty_like(prediction)
    for frame in range(length):
        sample = reader.get_item(start + frame)
        prediction[frame] = policy.predict(sample[IMAGE_FIELD])
        ground_truth[frame] = np.asarray(sample[TARGET_FIELD], dtype=np.float32)
        if frame % 50 == 0 or frame + 1 == length:
            print(
                f"episode {int(metadata['episode_index'])}: frame {frame + 1}/{length}",
                flush=True,
            )
    if auxiliary["pallet_pose_in_robot"].shape != (length, 3):
        raise ValueError(f"invalid pallet pose shape: {auxiliary['pallet_pose_in_robot'].shape}")
    data = dict(auxiliary)
    data.update({
        "episode_id": int(metadata["episode_index"]),
        "global_start_index": start,
        "prediction": prediction,
        "ground_truth": ground_truth,
    })
    return data


def save_episode_outputs(data, metrics, output_dir, checkpoint_path):
    episode_id = int(data["episode_id"])
    name = f"episode_{episode_id:04d}"
    raw_path = output_dir / "horizon_arrays" / f"{name}.npz"
    np.savez_compressed(
        raw_path,
        episode_id=np.asarray(episode_id), frame_index=data["frame_index"],
        timestamp=data["timestamp"], reward=data["reward"],
        pallet_pose_in_robot=data["pallet_pose_in_robot"],
        fork_joint_state=data["fork_joint_state"],
        prediction=data["prediction"], ground_truth=data["ground_truth"],
        predicted_common_pose=data["predicted_common_pose"],
        target_common_pose=data["target_common_pose"],
        global_start_index=np.asarray(data["global_start_index"]),
    )
    first_prediction = data["prediction"][:, 0, :]
    first_target = data["ground_truth"][:, 0, :]
    state_base = np.concatenate((first_target[:1], first_target[:-1]), axis=0)
    build_from_arrays(
        first_prediction, first_target, output_dir / "artifacts" / f"{name}.npz",
        decision_points=data["frame_index"], chunk_size=HORIZON,
        episode_length=len(data["frame_index"]), state_base=state_base,
        prompt="ACT forklift offline shadow evaluation",
        episode_id=name,
        metadata={"checkpoint": str(checkpoint_path), "metric_scope": "first horizon point"},
    )


def log_line(path, message):
    print(message, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def prepare_run(args):
    if not 1 <= args.num_episodes <= TOTAL_EPISODES:
        raise ValueError(f"num-episodes must be in [1,{TOTAL_EPISODES}]")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.out_dir is None:
        stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
        args.out_dir = Path(
            f"/mnt/data/usr/yuanyh/runs/model-eval/act-shadow-{args.num_episodes}ep-{stamp}"
        )
    args.out_dir = args.out_dir.resolve()
    if args.out_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.out_dir}")
    source, cache, reader = build_test_reader(args)
    selected = source.episodes[:args.num_episodes]
    auxiliary_rows = load_auxiliary_rows(selected)
    policy = CheckpointPolicy(args.checkpoint)
    args.out_dir.mkdir(parents=True)
    output_directories = ["horizon_arrays", "artifacts"]
    if not args.metrics_only:
        output_directories.extend(("pose_visualizations", "fork_visualizations"))
    for name in output_directories:
        (args.out_dir / name).mkdir()
    log_path = args.out_dir / "run.log"
    log_line(log_path, f"started_at={datetime.now().astimezone().isoformat()}")
    return {
        "args": args, "source": source, "cache": cache, "reader": reader,
        "selected": selected, "auxiliary_rows": auxiliary_rows,
        "policy": policy, "log_path": log_path,
    }


def evaluate_episodes(run):
    per_episode, prediction_blocks, target_blocks = [], [], []
    for metadata in run["selected"]:
        episode_id = int(metadata["episode_index"])
        log_line(
            run["log_path"],
            f"episode={episode_id} status=started frames={metadata['length']}",
        )
        data = infer_episode(
            run["reader"], run["policy"], metadata,
            run["auxiliary_rows"][episode_id],
        )
        metrics = measure_episode(data)
        save_episode_outputs(data, metrics, run["args"].out_dir, run["args"].checkpoint)
        if not run["args"].metrics_only:
            render_episode_visualizations(data, run["args"].out_dir)
        per_episode.append(metrics)
        prediction_blocks.append(data["prediction"].reshape(-1, OUTPUT_DIM))
        target_blocks.append(data["ground_truth"].reshape(-1, OUTPUT_DIM))
        log_line(
            run["log_path"],
            f"episode={episode_id} status=completed frames={metrics['frames']} "
            f"endpoint_sigma_mm={metrics['predicted_endpoint_sigma_total_mm']:.3f} "
            f"target_sigma_mm={metrics['target_endpoint_sigma_total_mm']:.6f}",
        )
    return per_episode, prediction_blocks, target_blocks


def build_summary(run, per_episode, prediction_blocks, target_blocks):
    prediction = np.concatenate(prediction_blocks)
    target = np.concatenate(target_blocks)
    error = prediction - target
    summary = {
        "checkpoint": str(run["args"].checkpoint.resolve()),
        "checkpoint_steps": run["policy"].steps,
        "checkpoint_sha256": checkpoint_sha256(run["args"].checkpoint),
        "test_root": str(TEST_ROOT),
        "evaluation_mode": "offline shadow; per-frame image inference; no prediction feedback",
        "episode_selection": "first N episodes ordered by episode_index",
        "episodes": len(per_episode),
        "frames": int(sum(row["frames"] for row in per_episode)),
        "horizon": HORIZON,
        "output_dim": OUTPUT_DIM,
        "pose_endpoint_transform": (
            "T_robot0_robot_t = pallet_pose_in_robot[0] @ "
            "inverse(pallet_pose_in_robot[t]); apply to predicted pose in robot_t frame"
        ),
        "endpoint_index": HORIZON - 1,
        "units": {"pose_xy": "m", "endpoint_dispersion_and_xy_error": "mm", "fork_joint": "rad"},
        "pooled_horizon_metrics": {
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "mae_by_dim": np.mean(np.abs(error), axis=0).tolist(),
            "rmse_by_dim": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
        },
        "dimension_names": DIMENSION_NAMES,
        "episode_macro_metrics": summarize_episode_metrics(per_episode),
        "per_episode": per_episode,
        "artifacts": evaluation_artifacts(run["args"].metrics_only),
    }
    summary["endpoint_error_aggregation"] = (
        "For each episode, compute endpoint errors across its frames after "
        "transforming to that episode's first-robot frame; then take the "
        "unweighted mean of the episode-level metrics."
    )
    summary["endpoint_error_table"] = build_endpoint_error_table(
        summary["episode_macro_metrics"]
    )
    return summary


def checkpoint_sha256(checkpoint_path):
    digest = hashlib.sha256()
    with Path(checkpoint_path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_episode_metrics(per_episode):
    metric_names = (
        "mae", "rmse", "predicted_endpoint_sigma_total_mm",
        "target_endpoint_sigma_total_mm", "endpoint_xy_mae_mm",
        "endpoint_xy_rmse_mm", "predicted_heading_dispersion_deg",
        "endpoint_x_mae_m", "endpoint_x_rmse_m",
        "endpoint_y_mae_m", "endpoint_y_rmse_m",
        "endpoint_xy_distance_mae_m", "endpoint_xy_distance_rmse_m",
    )
    return {
        name: float(np.mean([episode[name] for episode in per_episode]))
        for name in metric_names
    }


def build_endpoint_error_table(macro):
    return [
        {
            "axis": "X 方向", "mae_m": macro["endpoint_x_mae_m"],
            "rmse_m": macro["endpoint_x_rmse_m"],
        },
        {
            "axis": "Y 方向", "mae_m": macro["endpoint_y_mae_m"],
            "rmse_m": macro["endpoint_y_rmse_m"],
        },
        {
            "axis": "XY 平面距离",
            "mae_m": macro["endpoint_xy_distance_mae_m"],
            "rmse_m": macro["endpoint_xy_distance_rmse_m"],
        },
    ]


def evaluation_artifacts(metrics_only):
    artifacts = {
        "horizon_arrays": "horizon_arrays/episode_XXXX.npz",
        "model_eval_first_point_arrays": "artifacts/episode_XXXX.npz",
    }
    if not metrics_only:
        artifacts.update({
            "pose_visualizations": "pose_visualizations/dataset_sample_*.png",
            "pose_rollout_frames": "fork_visualizations/epXXX_pose_rollout_frames/frame_XXXX.png",
            "pose_endpoint": "fork_visualizations/epXXX_pose_endpoint.png",
            "pose_summary": "fork_visualizations/epXXX_pose_summary.txt",
            "dashboard": "index.html",
        })
    return artifacts


def save_endpoint_error_table(summary, output_path):
    fields = ("axis", "mae_m", "rmse_m")
    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary["endpoint_error_table"])


def main():
    args = parse_args()
    run = prepare_run(args)
    per_episode, prediction_blocks, target_blocks = evaluate_episodes(run)
    summary = build_summary(run, per_episode, prediction_blocks, target_blocks)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_endpoint_error_table(summary, args.out_dir / "endpoint_error_table.csv")
    if not args.metrics_only:
        write_html(summary, args.out_dir)
    log_line(
        run["log_path"],
        f"completed episodes={summary['episodes']} frames={summary['frames']}",
    )
    print(json.dumps({
        "output": str(args.out_dir), "checkpoint": summary["checkpoint"],
        "checkpoint_steps": run["policy"].steps, "episodes": summary["episodes"],
        "frames": summary["frames"], "episode_macro_metrics": summary["episode_macro_metrics"],
    }, ensure_ascii=False, indent=2), flush=True)
    del run["reader"], run["cache"]


if __name__ == "__main__":
    main()
