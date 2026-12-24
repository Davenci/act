"""Export one completed ACT Arena task as a LeRobot v3 dataset."""
import json
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

fps = 10
horizon = 16
image_shape = (480, 640, 3)


def relative_trajectory(current, future):
    x0, y0, yaw0 = current
    dx = future[:, 0] - x0
    dy = future[:, 1] - y0
    cosine = np.cos(yaw0)
    sine = np.sin(yaw0)
    x = cosine * dx + sine * dy
    y = -sine * dx + cosine * dy
    yaw = future[:, 2] - yaw0
    return np.column_stack((x, y, np.sin(yaw), np.cos(yaw)))


def pallet_pose_in_robot(row, task):
    if task in ("staging_load_task", "container_load_exit_task"):
        return np.asarray(row["quality"]["pallet_in_robot"], dtype=np.float32)
    if task != "container_unload_task":
        raise ValueError(f"Unsupported LeRobot task: {task}")
    robot = np.asarray(row["pose"], dtype=np.float32)
    pallet = np.asarray(row["pallet"], dtype=np.float32)
    dx, dy = pallet[:2] - robot[:2]
    cosine = np.cos(robot[2])
    sine = np.sin(robot[2])
    yaw = pallet[2] - robot[2]
    return np.asarray([
        cosine * dx + sine * dy,
        -sine * dx + cosine * dy,
        np.arctan2(np.sin(yaw), np.cos(yaw)),
    ], dtype=np.float32)


def measured_horizon(rows, index):
    frame = rows[index]
    future = rows[index:index + horizon]
    poses = np.asarray([row["next_pose"] for row in future], dtype=np.float32)
    forks = np.asarray([row["next_fork"] for row in future], dtype=np.float32)
    count = len(future)
    if count < horizon:
        poses = np.concatenate((poses, np.repeat(poses[-1:], horizon - count, axis=0)))
        forks = np.concatenate((forks, np.repeat(forks[-1:], horizon - count, axis=0)))
    return relative_trajectory(np.asarray(frame["pose"], dtype=np.float32), poses), forks, count


def features():
    return {
        "undistorted_image": {
            "dtype": "video", "shape": image_shape,
            "names": ["height", "width", "channel"],
        },
        "overview_image": {
            "dtype": "video", "shape": image_shape,
            "names": ["height", "width", "channel"],
        },
        "robot_pose_in_current": {"dtype": "float32", "shape": (horizon, 4)},
        "fork_joint_trajectory": {"dtype": "float32", "shape": (horizon, 3)},
        "agn.robot_pose_in_current": {"dtype": "float32", "shape": (horizon, 4)},
        "agn.fork_joint_trajectory": {"dtype": "float32", "shape": (horizon, 3)},
        "robot_pose_in_container": {
            "dtype": "float32", "shape": (3,), "names": ["x", "y", "yaw"],
        },
        "pallet_pose_in_robot": {
            "dtype": "float32", "shape": (3,), "names": ["x", "y", "yaw"],
        },
        "fork_joint_state": {
            "dtype": "float32", "shape": (3,), "names": ["pitch", "lift", "sideshift"],
        },
        "odom_velocity": {"dtype": "float32", "shape": (3,)},
        "valid_horizon": {"dtype": "int64", "shape": (1,)},
        "sim_step": {"dtype": "int64", "shape": (1,)},
        "reward": {"dtype": "float32", "shape": (1,)},
        "terminated": {"dtype": "bool", "shape": (1,)},
        "truncated": {"dtype": "bool", "shape": (1,)},
        "collision_contact": {"dtype": "bool", "shape": (1,)},
    }


@dataclass
class RunData:
    summary: dict
    episode: dict
    rows: list[dict]
    front: np.ndarray
    overview: np.ndarray


def load_run(run):
    summary = json.loads((run / "summary.json").read_text())
    episode, = summary["episodes"]
    slot = episode["slot"]
    rows = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
    front = np.load(run / f"{slot}_front_rgb.npy", mmap_mode="r")
    overview = np.load(run / f"{slot}_overview_rgb.npy", mmap_mode="r")
    expected_shape = (len(rows), *image_shape)
    if len(rows) != episode["steps"] or front.shape[1:] != image_shape or front.shape[0] < len(rows):
        raise ValueError("ACT front RGB and episode length do not match")
    if overview.shape[1:] != image_shape or overview.shape[0] < len(rows):
        raise ValueError("Arena overview RGB and episode length do not match")
    return RunData(summary, episode, rows, front[:expected_shape[0]], overview[:expected_shape[0]])


def add_episode(dataset, data):
    task = f"ACT {data.summary['task']} collision_mode={data.summary['collision_mode']}"
    for index, row in enumerate(data.rows):
        prediction = np.asarray(row["prediction"], dtype=np.float32)
        if prediction.shape != (horizon, 7) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid ACT prediction at step {index}")
        robot_future, fork_future, valid = measured_horizon(data.rows, index)
        pallet = pallet_pose_in_robot(row, data.summary["task"])
        if pallet.shape != (3,) or not np.isfinite(pallet).all():
            raise ValueError(f"Invalid pallet pose at step {index}")
        image = np.asarray(data.front[index])
        overview_image = np.asarray(data.overview[index])
        if image.dtype != np.uint8 or overview_image.dtype != np.uint8:
            raise ValueError(f"Expected RGB24 cameras at step {index}")
        dataset.add_frame({
            "task": task,
            "undistorted_image": image,
            "overview_image": overview_image,
            "robot_pose_in_current": robot_future,
            "fork_joint_trajectory": fork_future,
            "agn.robot_pose_in_current": prediction[:, :4],
            "agn.fork_joint_trajectory": prediction[:, 4:],
            "robot_pose_in_container": np.asarray(row["pose"], dtype=np.float32),
            "pallet_pose_in_robot": np.asarray(pallet, dtype=np.float32),
            "fork_joint_state": np.asarray(row["fork"], dtype=np.float32),
            "odom_velocity": np.asarray(row["odom"], dtype=np.float32),
            "valid_horizon": np.asarray([valid], dtype=np.int64),
            "sim_step": np.asarray([row["step"]], dtype=np.int64),
            "reward": np.asarray([row["reward"]], dtype=np.float32),
            "terminated": np.asarray([row["terminated"]], dtype=np.bool_),
            "truncated": np.asarray([row["truncated"]], dtype=np.bool_),
            "collision_contact": np.asarray([bool(row["contacts"])], dtype=np.bool_),
        })
    dataset.save_episode(parallel_encoding=False)
    dataset.finalize()


def export(run):
    run = run.resolve(strict=True)
    target = run / "lerobot_dataset"
    building = run / ".lerobot_dataset_building"
    if target.exists() or building.exists():
        raise FileExistsError(f"LeRobot output already exists: {target}")
    data = load_run(run)
    dataset = LeRobotDataset.create(
        repo_id=f"local/{run.name}",
        root=building,
        robot_type="forklift",
        fps=fps,
        features=features(),
        use_videos=True,
        video_backend="pyav",
        image_writer_threads=4,
        image_writer_processes=0,
    )
    add_episode(dataset, data)
    metadata = json.loads((building / "meta" / "info.json").read_text())
    if metadata.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0, got {metadata.get('codebase_version')}")
    manifest = {
        "format": metadata["codebase_version"],
        "task": data.summary["task"],
        "collision_mode": data.summary["collision_mode"],
        "checkpoint": data.summary["checkpoint"],
        "checkpoint_step": data.summary["model"]["checkpoint_step"],
        "arena_revision": data.summary["arena"],
        "episode": data.episode["episode"],
        "slot": data.episode["slot"],
        "frames": len(data.rows),
        "fps": fps,
        "prediction_fields": [
            "agn.robot_pose_in_current",
            "agn.fork_joint_trajectory",
        ],
        "actual_horizon_padding": "repeat_last_observed_state; see valid_horizon",
    }
    (building / "act_run.json").write_text(json.dumps(manifest, indent=2))
    building.rename(target)
    return target, metadata["codebase_version"], len(data.rows)


def main():
    # Validate run records before creating the dataset and report its browse path.
    if len(sys.argv) != 2:
        raise ValueError("Usage: export_lerobot.py RUN_DIRECTORY")
    target, version, frames = export(Path(sys.argv[1]))
    print(f"LEROBOT_DATASET {target}", flush=True)
    print(f"LEROBOT_FORMAT {version} frames={frames} fps={fps}", flush=True)


if __name__ == "__main__":
    main()
