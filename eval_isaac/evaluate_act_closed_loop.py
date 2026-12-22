"""Run closed-loop ACT evaluation against the IsaacLab parallel server."""

# ============================================================================
# Imports and runtime dependencies
# ============================================================================
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time
from pathlib import Path

import numpy as np
import zmq


# ============================================================================
# ZMQ protocol and response decoding
# ============================================================================


def decode_reply(frames: list[bytes]) -> tuple[dict, object, list[bytes]]:
    header = json.loads(frames[0])
    if "error" in header.get("payload", {}):
        raise RuntimeError(header["payload"]["error"])
    return header, header["payload"], frames


def send_request(socket, request_id: int, body: dict) -> tuple[dict, object, list[bytes]]:
    socket.send_json({**body, "request_id": request_id})
    return decode_reply(socket.recv_multipart())


def batch_row(payload: object) -> tuple[dict, dict, bool, bool, float]:
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError("evaluation requires exactly one environment")
    row = payload[0]
    if not isinstance(row, list) or len(row) != 5:
        raise ValueError("server response row must contain five values")
    state, reward, terminated, truncated, info = row
    return state, info, bool(terminated), bool(truncated), float(reward)


def observation_rgb(state, header, frames):
    """Read the training camera from the same batch and env as the pose."""
    ref = state["undistorted_image"]
    index = ref["$frame"]
    meta = header["frames"][index]
    batch = np.frombuffer(frames[index + 1], dtype=meta["dtype"]).reshape(meta["shape"])
    image = batch[ref["env"]]
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"invalid undistorted_image {image.dtype} {image.shape}")
    return image


# ============================================================================
# ACT prediction to simulator trajectory conversion
# ============================================================================


def world_trajectory(prediction: np.ndarray, pose: list[float], robot_model: dict):
    if prediction.shape != (16, 7) or not np.isfinite(prediction).all():
        raise ValueError("ACT output must be finite with shape (16, 7)")
    x0, y0, yaw0 = map(float, pose)
    cos_yaw, sin_yaw = math.cos(yaw0), math.sin(yaw0)
    world = []
    forks = []
    limits = (
        robot_model["MAST_TILT_RANGE"],
        robot_model["LIFT_RANGE"],
        robot_model["SIDESHIFT_RANGE"],
    )
    limited_points = 0
    for index, row in enumerate(prediction):
        x_rel, y_rel, sin_rel, cos_rel, tilt, lift, sideshift = map(float, row)
        yaw_rel = math.atan2(sin_rel, cos_rel)
        if index == 0:
            x_rel = y_rel = yaw_rel = 0.0
        fork = (tilt, lift, sideshift)
        bounded = [max(float(low), min(value, float(high)))
                   for value, (low, high) in zip(fork, limits)]
        limited_points += int(any(actual != target for actual, target in zip(bounded, fork)))
        world.append([
            x0 + x_rel * cos_yaw - y_rel * sin_yaw,
            y0 + x_rel * sin_yaw + y_rel * cos_yaw,
            math.atan2(math.sin(yaw0 + yaw_rel), math.cos(yaw0 + yaw_rel)),
        ])
        forks.append(bounded)
    return world, forks, limited_points


# ============================================================================
# Closed-loop episode evaluation
# ============================================================================


@dataclass(frozen=True)
class EvaluatorSession:
    socket: object
    bundle: object
    infer_fn: object
    robot_model: dict
    max_steps: int
    recording: object = None


class ClosedLoopEvaluator:
    def __init__(self, session: EvaluatorSession):
        self.session = session

    def run_episode(self, request_id: int, episode: int) -> tuple[int, dict]:
        request_id += 1
        header, rows, frames = send_request(self.session.socket, request_id, {
            "cmd": "reset_batch", "refresh_cameras": True, "include_images": True,
        })
        (state, info), = rows
        initial_pose = info["robot_pose_in_world"]
        started = time.monotonic()
        last_distance = math.inf
        last_yaw_deg = math.inf
        result = "max_steps"
        steps = 0
        limited_points = 0
        reward = None
        for steps in range(1, self.session.max_steps + 1):
            image = observation_rgb(state, header, frames)
            capture = self.session.recording
            if capture:
                observation = capture.observation(state, header, frames, info)
            infer_start = time.monotonic()
            _shape, prediction = self.session.infer_fn(self.session.bundle, image)
            inference_s = time.monotonic() - infer_start
            pose = info["robot_pose_in_world"]
            trajectory, fork_trajectory, limited = world_trajectory(
                prediction, pose, self.session.robot_model
            )
            limited_points += limited
            request_id += 1
            header, payload, frames = send_request(self.session.socket, request_id, {
                "cmd": "step_batch",
                "control_method": "trajectory_world",
                "trajectory_world_pose": [trajectory],
                "fork_joint_trajectory": [fork_trajectory],
            })
            state, info, terminated, truncated, reward = batch_row(payload)
            if capture:
                capture.frame(observation, prediction, (info, reward, terminated, truncated), inference_s)
            error = info["error"]
            last_distance = float(error[0])
            last_yaw_deg = float(error[1])
            if terminated:
                result = "success"
                break
            if truncated:
                result = str(info.get("err") or "truncated")
                break
        record = {
            "episode": episode,
            "result": result,
            "success": result == "success",
            "steps": int(info["step_counter"]),
            "initial_pose": initial_pose,
            "final_pose": info["robot_pose_in_world"],
            "position_error_m": last_distance,
            "yaw_error_deg": last_yaw_deg,
            "limited_fork_points": limited_points,
            "reward": reward,
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        return request_id, record

# ============================================================================
# Command-line configuration and client entry point
# ============================================================================


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed-loop", action="store_true", help="run ACT against the batch simulator")
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "/home/yyh/project/act/output/act_forklift_step1000000.pt"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12355)
    parser.add_argument("--record-dir", type=Path, help="New directory for a Data Factory evaluation package")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=700)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1 or args.timeout_ms < 1:
        parser.error("episodes, max-steps, and timeout-ms must be positive")
    return args


def format_summary(records, requested):
    from collections import Counter

    total = len(records)
    successes = sum(row["success"] for row in records)
    reasons = Counter(row["result"] for row in records if not row["success"])
    lines = [
        "\n── 闭环评估汇总 ──",
        f"完成 {total}/{requested} 回合   成功 {successes}   失败 {total - successes}   "
        f"成功率 {successes / total:.1%}",
        f"平均终点位置误差 {np.mean([r['position_error_m'] for r in records]):.3f} m   "
        f"平均终点航向误差 {np.mean([r['yaw_error_deg'] for r in records]):.2f}°",
        f"平均步数 {np.mean([r['steps'] for r in records]):.1f}   "
        f"回合累计耗时 {sum(r['elapsed_s'] for r in records):.1f} s",
    ]
    if reasons:
        lines.append("失败原因   " + "，".join(f"{key} × {n}" for key, n in reasons.most_common()))
    return "\n".join(lines)


def main():
    args = parse_args()
    from eval_isaac.infer_from_sim import infer
    from eval_Aerna.inference import load_model

    bundle, checkpoint_step = load_model(args.checkpoint, args.device)
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
    socket.connect(f"tcp://{args.host}:{args.port}")
    request_id = 0
    records = []
    try:
        request_id += 1
        _, control, _ = send_request(socket, request_id, {
            "cmd": "take_control", "payload_schema_version": 2, "env_ids": [0],
        })
        if control.get("controlled_env_ids") != [0]:
            raise RuntimeError(f"failed to acquire env 0: {control}")
        request_id += 1
        _, robot_model, _ = send_request(socket, request_id, {"cmd": "get_robot_model"})
        recording = None
        if args.record_dir:
            from eval_isaac.act_eval_recording import EvalRecording
            recording = EvalRecording(args.record_dir)
        session = EvaluatorSession(
            socket, bundle, infer, robot_model, args.max_steps, recording
        )
        evaluator = ClosedLoopEvaluator(session)
        print(f"── ACT 闭环评估 · 权重 {checkpoint_step:,} 步 ──\n"
              f"服务 {args.host}:{args.port} | 设备 {args.device} | {args.episodes} 回合 | "
              f"每回合最多 {args.max_steps} 步\n记录目录 {args.record_dir or '未启用'}", flush=True)
        for episode in range(1, args.episodes + 1):
            request_id, record = evaluator.run_episode(request_id, episode)
            record["checkpoint_step"] = checkpoint_step
            if recording:
                recording.episode(record, args.episodes)
            records.append(record)
            line = (
                f"[{episode:02d}/{args.episodes:02d}] {record['result']:<12} | "
                f"{record['steps']:4d} 步 | 位置 {record['position_error_m']:.3f} m | "
                f"航向 {record['yaw_error_deg']:.2f}° | {record['elapsed_s']:.1f} s"
            )
            print(line, flush=True)
        if recording:
            print("正在导出评估记录…", flush=True)
            recording.finish(records)
        report = format_summary(records, args.episodes)
        print(report, flush=True)
        if recording:
            (args.record_dir / "summary.txt").write_text(report + "\n", encoding="utf-8")
    finally:
        socket.close(linger=0)
        context.term()


if __name__ == "__main__":
    main()
