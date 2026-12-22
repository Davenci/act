"""Execute one bounded ACT motion test inside the Isaac Sim environment."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zmq

from eval_Aerna.inference import load_model
from eval_isaac.infer_from_sim import default_checkpoint, extract_camera_rgb, infer, request


@dataclass(frozen=True)
class MotionConfig:
    points: int
    max_translation_m: float
    max_yaw_rad: float
    advance_ticks: int


@dataclass(frozen=True)
class MotionPlan:
    world_trajectory: list[list[float]]
    fork_trajectory: list[list[float]]
    current_pose: list[float]
    max_relative_distance_m: float


def decode_single_batch(payload: object) -> tuple[dict, dict]:
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError("motion test requires exactly one simulation environment")
    row = payload[0]
    if not isinstance(row, list) or len(row) != 5:
        raise ValueError("dummy_batch returned an invalid step payload")
    state, info = row[0], row[4]
    if not isinstance(state, dict) or not isinstance(info, dict):
        raise ValueError("dummy_batch state and info must be objects")
    return state, info


def make_motion_plan(
    predictions: np.ndarray,
    current_pose: list[float],
    robot_model: dict,
    config: MotionConfig,
) -> MotionPlan:
    if len(current_pose) != 3 or not np.isfinite(current_pose).all():
        raise ValueError("robot_pose_in_world must contain finite [x, y, yaw]")
    if config.points < 2 or config.points > 16:
        raise ValueError("motion test points must be between 2 and 16")
    if predictions.shape != (16, 7) or not np.isfinite(predictions).all():
        raise ValueError("ACT output must be finite with shape (16, 7)")

    tilt_limits = robot_model["MAST_TILT_MOTOR_POSITION"]
    lift_limits = robot_model["LIFT_RANGE"]
    side_limits = robot_model["SIDESHIFT_RANGE"]
    limits = (tilt_limits, lift_limits, side_limits)
    if any(len(limit) != 2 or not np.isfinite(limit).all() for limit in limits):
        raise ValueError("simulation returned invalid fork limits")

    x0, y0, yaw0 = map(float, current_pose)
    cos_yaw, sin_yaw = math.cos(yaw0), math.sin(yaw0)
    world_trajectory = []
    fork_trajectory = []
    max_distance = 0.0
    for row in predictions[: config.points]:
        x_rel, y_rel, sin_rel, cos_rel, tilt, lift, sideshift = map(float, row)
        distance = math.hypot(x_rel, y_rel)
        relative_yaw = math.atan2(sin_rel, cos_rel)
        if distance > config.max_translation_m:
            raise ValueError(
                f"predicted point is {distance:.3f} m from current pose; "
                f"limit is {config.max_translation_m:.3f} m"
            )
        if abs(relative_yaw) > config.max_yaw_rad:
            raise ValueError(
                f"predicted yaw {relative_yaw:.3f} rad exceeds "
                f"{config.max_yaw_rad:.3f} rad limit"
            )
        fork = (tilt, lift, sideshift)
        if any(
            value < float(limit[0]) or value > float(limit[1])
            for value, limit in zip(fork, limits)
        ):
            raise ValueError(
                f"predicted fork target {fork} is outside simulation limits"
            )
        world_trajectory.append([
            x0 + x_rel * cos_yaw - y_rel * sin_yaw,
            y0 + x_rel * sin_yaw + y_rel * cos_yaw,
            yaw0 + relative_yaw,
        ])
        fork_trajectory.append(list(fork))
        max_distance = max(max_distance, distance)
    return MotionPlan(world_trajectory, fork_trajectory, list(current_pose), max_distance)


def response_pose(payload: object) -> list[float]:
    _state, info = decode_single_batch(payload)
    pose = info["robot_pose_in_world"]
    if not isinstance(pose, list) or len(pose) != 3:
        raise ValueError("simulation response lacks robot_pose_in_world")
    return [float(value) for value in pose]


def run_motion_test(socket, request_id: int, plan: MotionPlan, advance_ticks: int):
    request_id += 1
    header, _ = request(socket, request_id, {
        "cmd": "take_control",
        "payload_schema_version": 2,
        "env_ids": [0],
    })
    claim = header["payload"]
    if claim.get("controlled_env_ids") != [0]:
        raise RuntimeError(f"simulation did not grant control: {claim}")

    request_id += 1
    step_request = {
        "cmd": "step_batch",
        "control_method": "trajectory_world",
        "trajectory_world_pose": [plan.world_trajectory],
        "fork_joint_trajectory": [plan.fork_trajectory],
    }
    header, _ = request(socket, request_id, step_request)
    final_pose = response_pose(header["payload"])
    for _ in range(advance_ticks):
        request_id += 1
        header, _ = request(socket, request_id, {
            "cmd": "step_batch",
            "actions": [[0.0, 0.0]],
            "dummy_mask": [True],
        })
        final_pose = response_pose(header["payload"])

    request_id += 1
    request(socket, request_id, {"cmd": "set_trajectory_batch", "clear_env_ids": [0]})
    for _ in range(8):
        request_id += 1
        header, _ = request(socket, request_id, {
            "cmd": "step_batch",
            "control_method": "action",
            "actions": [[0.0, 0.0]],
        })
        final_pose = response_pose(header["payload"])
    displacement = math.hypot(
        final_pose[0] - plan.current_pose[0], final_pose[1] - plan.current_pose[1]
    )
    return request_id, final_pose, displacement


def run(args) -> None:
    device = torch.device("cpu")
    bundle, checkpoint_step = load_model(args.checkpoint, device)
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
    socket.connect(f"tcp://{args.host}:{args.port}")
    request_id = 1
    try:
        header, _ = request(socket, request_id, {"cmd": "dummy_batch"})
        _state, info = decode_single_batch(header["payload"])
        current_pose = [float(value) for value in info["robot_pose_in_world"]]
        request_id += 1
        header, _ = request(socket, request_id, {"cmd": "get_robot_model"})
        robot_model = header["payload"]
        request_id += 1
        header, frames = request(socket, request_id, {"cmd": "camera_grid", "max_cols": 1})
        image = extract_camera_rgb(header, frames)
        _input_shape, predictions = infer(bundle, image)
        config = MotionConfig(
            args.motion_points,
            args.max_translation_m,
            args.max_yaw_rad,
            args.advance_ticks,
        )
        plan = make_motion_plan(predictions, current_pose, robot_model, config)
        request_id, final_pose, displacement = run_motion_test(
            socket, request_id, plan, config.advance_ticks
        )
        print(json.dumps({
            "checkpoint_step": checkpoint_step,
            "camera_shape": list(image.shape),
            "executed_points": len(plan.world_trajectory),
            "max_relative_distance_m": plan.max_relative_distance_m,
            "advance_ticks": config.advance_ticks,
            "start_pose_world": plan.current_pose,
            "final_pose_world": final_pose,
            "observed_displacement_m": displacement,
            "trajectory_cleared": True,
        }, ensure_ascii=False), flush=True)
    finally:
        socket.close(linger=0)
        context.term()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12355)
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument("--motion-points", type=int, default=2)
    parser.add_argument("--max-translation-m", type=float, default=0.15)
    parser.add_argument("--max-yaw-rad", type=float, default=0.15)
    parser.add_argument("--advance-ticks", type=int, default=4)
    parser.add_argument("--timeout-ms", type=int, default=20000)
    args = parser.parse_args()
    if args.max_translation_m <= 0 or args.max_yaw_rad <= 0:
        parser.error("motion limits must be positive")
    if args.advance_ticks < 0 or args.timeout_ms < 1:
        parser.error("advance ticks must be non-negative and timeout must be positive")
    return args


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
