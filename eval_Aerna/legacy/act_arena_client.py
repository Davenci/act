"""ACT Arena 仿真评估客户端：连接 Arena 评估服务（TCP），通过 ZMQ 调模型服务端，下发 16 步轨迹。

典型用法（两个命令）：
  终端 1: .venv/bin/python -m eval_Aerna.legacy.act_zmq_server --checkpoint <ckpt> --port 5557
  终端 2: .venv/bin/python -m eval_Aerna.legacy.act_arena_client --model-port 5557 --task container_unload_task \\
              --unload-mode standard --num-envs 3 --num-episodes 3 --max-steps 700 --seed 41 \\
              --viz none --output <out_dir>

默认由本脚本拉起无头 Arena 评估服务（forklift_arena/scripts/evaluate.sh），结束时自动关闭；
如已有 Arena 服务在运行，可用 --no-launch-arena 直接连接。
"""

from __future__ import annotations

import argparse
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zmq
from PIL import Image


DEFAULT_ARENA_ROOT = Path("/disk1/Arena")
DEFAULT_USD_DIR = Path("/disk1/issc_assets/forklift-arena-db4d0cc.s5eRyN")
REQUIRED_CAMERAS = ("front_rgb", "front_depth", "front_semantics")


# ---------------------------------------------------------------------------
# Arena TCP 协议
# ---------------------------------------------------------------------------
class ArenaConnection:
    """与 forklift_arena EvaluationSession 的长度前缀 JSON + 二进制数组协议。"""

    def __init__(self, port: int, host: str = "127.0.0.1", timeout_s: float = 180.0):
        self.connection = socket.create_connection((host, port), timeout_s)
        self.read_stream = self.connection.makefile("rb")

    def exchange(self, operation: str, **fields):
        request = json.dumps({"operation": operation, **fields}, allow_nan=False, separators=(",", ":")).encode()
        self.connection.sendall(struct.pack("!I", len(request)) + request)
        prefix = self.read_stream.read(4)
        if len(prefix) != 4:
            raise EOFError(f"Arena 在 {operation} 时关闭了连接")
        (size,) = struct.unpack("!I", prefix)
        if not 0 < size <= 32 * 1024**2:
            raise ValueError(f"Arena 响应头长度无效：{size}")
        payload = json.loads(self.read_stream.read(size))
        if "error" in payload:
            raise RuntimeError(f"Arena {operation} 失败：{payload['error']}")
        for row in payload.get("rows", []):
            cameras = {}
            for name, (dtype, shape) in row["cameras"].items():
                array = np.empty(shape, dtype=np.dtype(dtype))
                if self.read_stream.readinto(memoryview(array).cast("B")) != array.nbytes:
                    raise EOFError(f"Arena 相机 {name} 数据不完整")
                cameras[name] = array
            row["cameras"] = cameras
        return payload

    def close(self):
        try:
            self.read_stream.close()
        finally:
            self.connection.close()


# ---------------------------------------------------------------------------
# ZMQ 模型服务端客户端
# ---------------------------------------------------------------------------
class ModelClient:
    def __init__(self, host: str, port: int, timeout_ms: int = 10000):
        self.context = zmq.Context()
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.socket = None
        self._reconnect()
        self.request_id = 0

    def _reconnect(self, timeout_ms: int | None = None):
        """新建 REQ 套接字。REQ 在 send 后未收到回包时处于 EFSM 状态，超时或出错后必须重建。"""
        if self.socket is not None:
            self.socket.close(linger=0)
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def _exchange(self, header: dict, payload: bytes = b""):
        self.request_id += 1
        header = {**header, "request_id": self.request_id}
        frames = [json.dumps(header).encode()]
        if payload:
            frames.append(payload)
        try:
            self.socket.send_multipart(frames)
            reply_frames = self.socket.recv_multipart()
        except zmq.error.ZMQError:
            self._reconnect()
            raise
        reply = json.loads(reply_frames[0])
        if not reply.get("ok"):
            raise RuntimeError(f"模型服务端错误：{reply.get('error')}")
        return reply, (reply_frames[1] if len(reply_frames) > 1 else b"")

    def info(self) -> dict:
        reply, _ = self._exchange({"cmd": "info"})
        return reply

    def ping(self, attempts: int = 60, interval_s: float = 0.5, timeout_ms: int = 1000):
        last = None
        self._reconnect(timeout_ms=timeout_ms)
        try:
            for _ in range(attempts):
                try:
                    self._exchange({"cmd": "ping"})
                    return
                except (zmq.error.ZMQError, RuntimeError) as exc:
                    last = exc
                    time.sleep(interval_s)
            raise RuntimeError(f"模型服务端无响应：{last}")
        finally:
            self._reconnect(timeout_ms=self.timeout_ms)

    def infer(self, images: list[np.ndarray]) -> tuple[np.ndarray, float]:
        expected = images[0].shape
        for image in images:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"期望 uint8 HWC RGB 图像，实际 {image.dtype} {image.shape}")
            if image.shape != expected:
                raise ValueError("同批次图像尺寸不一致")
        shape = [len(images), *expected]
        payload = b"".join(np.ascontiguousarray(image).tobytes() for image in images)
        reply, data = self._exchange({"cmd": "infer", "shape": shape, "dtype": "uint8"}, payload)
        out_shape = tuple(reply["shape"])
        prediction = np.frombuffer(data, dtype=np.float32).reshape(out_shape).copy()
        if out_shape != (len(images), 16, 7) or not np.isfinite(prediction).all():
            raise ValueError(f"模型返回无效预测：{out_shape}")
        return prediction, float(reply.get("inference_ms", 0.0))

    def close(self):
        self.socket.close()
        self.context.term()


# ---------------------------------------------------------------------------
# Arena 服务启动/清理（仅管理本脚本启动的子进程）
# ---------------------------------------------------------------------------
class ArenaLauncher:
    def __init__(self, args):
        self.args = args
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log_file = None

    def _build_command(self):
        a = self.args
        arenalab = Path(a.isaaclab_root)
        arena_python = Path(a.arena_python) if a.arena_python else arenalab / ".venv" / "bin" / "python"
        evaluate = Path(a.arena_root) / "forklift_arena" / "scripts" / "evaluate.sh"
        if not evaluate.is_file():
            raise FileNotFoundError(f"Arena 评估入口不存在：{evaluate}")
        if not Path(a.arena_root).is_dir():
            raise FileNotFoundError(f"Arena 仓库不存在：{a.arena_root}")
        if not arenalab.is_dir():
            raise FileNotFoundError(f"IsaacLab-Arena 运行时不存在：{arenalab}")
        if not Path(a.usd_dir).is_dir():
            raise FileNotFoundError(f"FORKLIFT_ARENA_USD_DIR 不存在：{a.usd_dir}")
        cmd = [
            str(evaluate),
            "--task", a.task,
            "--num_envs", str(a.num_envs),
            "--max_steps", str(a.max_steps),
            "--eval-port", str(a.arena_port),
            "--eval-timeout-s", str(a.arena_timeout_s),
            "--device", a.arena_device,
            "--viz", a.viz,
        ]
        if a.unload_mode:
            cmd += ["--unload-mode", a.unload_mode]
        if a.fork_pitch_mode:
            cmd += ["--fork-pitch-mode", a.fork_pitch_mode]
        cmd += ["--eval-randomize" if a.eval_randomize else "--no-eval-randomize"]
        if a.eval_occ:
            cmd += ["--eval-occ"]
        cmd += ["--seed", str(a.seed)]
        cmd += a.arena_extra
        env = os.environ.copy()
        env.update({
            "ISAACLAB_ARENA_ROOT": str(arenalab),
            "ARENA_PYTHON": str(arena_python),
            "FORKLIFT_ARENA_USD_DIR": str(a.usd_dir),
            "OMNI_KIT_ACCEPT_EULA": env.get("OMNI_KIT_ACCEPT_EULA", "YES"),
            "ACCEPT_EULA": env.get("ACCEPT_EULA", "Y"),
            "JAX_PLATFORMS": env.get("JAX_PLATFORMS", "cpu"),
        })
        return cmd, env

    def start(self):
        a = self.args
        cmd, env = self._build_command()
        a.output.mkdir(parents=True, exist_ok=True)
        self.log_path = a.output / "arena.log"
        self._log_file = open(self.log_path, "wb")
        print(f"启动 Arena 评估服务：{' '.join(cmd)}", flush=True)
        print(f"Arena 日志：{self.log_path}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(a.arena_root),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        marker = f"ARENA_EVAL_READY port={a.arena_port} envs={a.num_envs}".encode()
        deadline = time.monotonic() + a.ready_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                tail = self.log_path.read_bytes()[-4000:].decode(errors="replace")
                raise RuntimeError(f"Arena 提前退出（code={self.proc.returncode}）：\n{tail}")
            try:
                if marker in self.log_path.read_bytes():
                    print(f"Arena 就绪（port={a.arena_port}, envs={a.num_envs}）", flush=True)
                    return
            except FileNotFoundError:
                pass
            time.sleep(1.0)
        tail = self.log_path.read_bytes()[-4000:].decode(errors="replace") if self.log_path.exists() else ""
        raise TimeoutError(f"Arena 在 {a.ready_timeout}s 内未就绪：\n{tail}")

    def stop(self, timeout_s: float = 30.0):
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None


# ---------------------------------------------------------------------------
# 预测 → Arena 轨迹命令
# ---------------------------------------------------------------------------
def build_command(row: dict, prediction: np.ndarray, args) -> dict:
    if prediction.shape != (16, 7) or not np.isfinite(prediction).all():
        raise ValueError(f"期望有限的 16×7 预测，实际 {prediction.shape}")
    item = {"env_id": row["env_id"], "episode": row["episode"], "step": row["step"]}
    if row["step"] < args.warmup_steps:
        return item  # 空命令：Arena 零速驻车并保持当前货叉目标
    pose = np.column_stack((prediction[:, :2], np.arctan2(prediction[:, 2], prediction[:, 3])))
    pose[0] = 0.0
    fork = prediction[:, 4:7].copy()
    if args.hold_pitch:
        fork[:, 0] = -1.0
    if args.disable_sideshift:
        fork[:, 2] = 0.0
    if np.any(np.linalg.norm(pose[:, :2], axis=1) > 1e-8):
        item["trajectory"] = {
            "frame": "body",
            "trajectory_pose": pose.tolist(),
            "fork_joint_trajectory": fork.tolist(),
            "stop_at_goal": False,
        }
    else:
        item["fork_target"] = fork[0].tolist()
    return item


# ---------------------------------------------------------------------------
# 评估主循环
# ---------------------------------------------------------------------------
def reset_fields(args, first_reset: bool) -> dict:
    if args.layout_seed is not None:
        return {"layout_seed": int(args.layout_seed)}
    if not args.eval_randomize:
        return {"randomize": False}
    # 首次复位用启动 seed 固定第一局，后续交由 Arena 内置 RNG（同 seed 可复现序列）。
    if first_reset:
        return {"randomize": True, "seed": int(args.seed)}
    return {"randomize": True}


def episode_result(env_id: int, episode: int, layout_seed, history: dict, status: str) -> dict:
    info = history["last_info"]
    best = max(history["rewards"]) if history["rewards"] else 0.0
    terms = [key for key, active in (info.get("termination_terms") or {}).items() if active]
    success = bool(history["terminated"] and not history["truncated"] and best >= 1.0)
    return {
        "env_id": env_id,
        "episode": episode,
        "episode_index": history["episode_index"],
        "layout_seed": layout_seed,
        "steps": len(history["rewards"]),
        "success": success,
        "status": status,
        "termination_terms": terms,
        "terminated": history["terminated"],
        "truncated": history["truncated"],
        "final_reward": history["rewards"][-1] if history["rewards"] else 0.0,
        "episode_return": float(sum(history["rewards"])),
        "best_reward": float(best),
        "initial_robot_pose_in_world": history["initial_pose"],
        "initial_robot_pose_in_container": history["initial_container_pose"],
        "initial_fork_joint_state": history["initial_fork"],
        "final_robot_pose_in_world": info.get("robot_pose_in_world"),
        "final_pallet_pose_in_robot": info.get("pallet_pose_in_robot"),
        "final_robot_pose_in_container": info.get("robot_pose_in_container"),
        "final_fork_joint_state": info.get("fork_joint_state"),
        "err": info.get("err"),
        "elapsed_s": time.monotonic() - history["start"],
    }


def save_episode_arrays(path: Path, history: dict):
    payload = {
        "predictions": np.asarray(history["predictions"], dtype=np.float32),
        "rewards": np.asarray(history["rewards"], dtype=np.float32),
        "terminated": np.asarray(history["terminated_flags"], dtype=bool),
        "truncated": np.asarray(history["truncated_flags"], dtype=bool),
        "robot_pose_in_world": np.asarray(history["robot_poses"], dtype=np.float32),
        "pallet_pose_in_robot": np.asarray(history["pallet_poses"], dtype=np.float32),
        "robot_pose_in_container": np.asarray(history["container_poses"], dtype=np.float32),
        "fork_joint_state": np.asarray(history["fork_states"], dtype=np.float32),
        "odom_velocity": np.asarray(history["odom_velocities"], dtype=np.float32),
    }
    for key, name in (("actions", "action"), ("effective_actions", "effective_action")):
        values = history[key]
        if values and all(v is not None for v in values):
            try:
                payload[name] = np.asarray(values, dtype=np.float32)
            except ValueError:
                pass
    np.savez_compressed(path, **payload)


def hold_kit_open(connection: ArenaConnection, message: str, keepalive_s: float = 60.0) -> None:
    """失败回合结束后保持 Arena kit 窗口，直到用户按回车；期间定期发 describe 防止服务端空闲超时。"""
    print(message, flush=True)
    print("Arena kit 窗口保持打开：看完后按回车关闭并退出（Ctrl+C 直接退出同样会关闭窗口）", flush=True)
    try:
        stdin_fd = sys.stdin.fileno()
        interactive = sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        return
    if not interactive:
        return
    deadline = time.monotonic() + keepalive_s
    while True:
        try:
            readable, _, _ = select.select([stdin_fd], [], [], 1.0)
        except (OSError, ValueError):
            return
        if readable:
            sys.stdin.readline()
            return
        if time.monotonic() >= deadline:
            try:
                connection.exchange("describe")
            except Exception:
                return
            deadline = time.monotonic() + keepalive_s


def run(args) -> int:
    for attr in ("num_envs", "num_episodes", "max_steps", "seed", "arena_port", "model_port"):
        value = getattr(args, attr)
        if attr in ("seed", "layout_seed") and value is None:
            continue
        if value < (0 if attr == "seed" else 1):
            raise ValueError(f"--{attr.replace('_', '-')} 取值无效：{value}")
    if args.num_episodes < args.num_envs:
        raise ValueError("--num-episodes 不能小于 --num-envs（Arena 首次复位必须覆盖全部环境）")
    if args.layout_seed is not None and not 0 <= args.layout_seed < 2**32:
        raise ValueError("--layout-seed 必须是 uint32 整数")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"输出目录已存在且非空，拒绝覆盖：{args.output}（请换新目录或先手动清理）")

    t0 = time.monotonic()
    # 1) 连接模型服务端（先确认可用，避免浪费 Arena 启动时间）
    model = ModelClient(args.model_host, args.model_port)
    try:
        model.ping()
        model_info = model.info()
        print(
            f"模型服务端就绪：checkpoint={model_info['checkpoint']} step={model_info['checkpoint_step']} "
            f"device={model_info['device']}",
            flush=True,
        )
    except Exception:
        model.close()
        raise

    # 2) 启动并连接 Arena
    launcher = ArenaLauncher(args) if args.launch_arena else None
    connection = None
    episodes = []
    timing_infer: list[float] = []
    timing_advance: list[float] = []
    try:
        if launcher is not None:
            launcher.start()
        deadline = time.monotonic() + args.ready_timeout
        while True:
            try:
                connection = ArenaConnection(args.arena_port, timeout_s=args.arena_timeout_s)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)

        description = connection.exchange("describe")
        if description.get("num_envs") != args.num_envs:
            raise ValueError(f"Arena num_envs={description.get('num_envs')} 与 --num-envs={args.num_envs} 不一致")
        if args.fork_pitch_mode and description.get("fork_pitch_mode") != args.fork_pitch_mode:
            raise ValueError(
                f"Arena fork_pitch_mode={description.get('fork_pitch_mode')} 与 --fork-pitch-mode={args.fork_pitch_mode} 不一致"
            )
        print(f"Arena describe: {json.dumps(description, ensure_ascii=False)}", flush=True)

        num_envs = args.num_envs
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "episodes").mkdir(exist_ok=True)

        # 状态
        active = set(range(num_envs))
        retired: set[int] = set()
        rows: dict[int, dict] = {}
        histories: dict[int, dict] = {}
        episodes_started = 0
        episodes_finished = 0
        episode_seq = 0
        first_reset = True

        def start_histories(row_list):
            nonlocal episodes_started, episode_seq
            for row in row_list:
                env_id = row["env_id"]
                info = row["info"]
                histories[env_id] = {
                    "episode_index": episode_seq,
                    "layout_seed": info.get("layout_seed"),
                    "start": time.monotonic(),
                    "initial_pose": info.get("robot_pose_in_world"),
                    "initial_container_pose": info.get("robot_pose_in_container"),
                    "initial_fork": info.get("fork_joint_state"),
                    "rewards": [], "terminated_flags": [], "truncated_flags": [],
                    "predictions": [], "robot_poses": [], "pallet_poses": [],
                    "container_poses": [], "fork_states": [], "odom_velocities": [],
                    "actions": [], "effective_actions": [],
                    "terminated": False, "truncated": False, "last_info": info,
                }
                episodes_started += 1
                episode_seq += 1
                print(
                    f"START episode={episodes_started - 1} env={env_id} layout_seed={info.get('layout_seed')} "
                    f"pose_world={info.get('robot_pose_in_world')} fork={info.get('fork_joint_state')}",
                    flush=True,
                )

        def reset_envs(env_ids):
            nonlocal rows, first_reset
            fields = reset_fields(args, first_reset)
            payload = connection.exchange("reset", env_ids=sorted(env_ids), **fields)
            first_reset = False
            rows = {row["env_id"]: row for row in payload["rows"]}
            selected = [rows[i] for i in sorted(env_ids)]
            print(
                f"RESET env_ids={sorted(env_ids)} layout_seeds="
                f"{ {str(r['env_id']): r['info'].get('layout_seed') for r in selected} }",
                flush=True,
            )
            start_histories(selected)

        # 首次复位：全部环境
        reset_envs(sorted(active))

        step_counter = 0
        while active:
            step_counter += 1
            # 预测（批量一次 ZMQ 往返）
            env_order = sorted(active)
            images = []
            for env_id in env_order:
                row = rows[env_id]
                cameras = row["cameras"]
                if "front_rgb" not in cameras:
                    raise KeyError(f"Arena 未返回 front_rgb：{sorted(cameras)}")
                image = cameras["front_rgb"]
                if image.dtype != np.uint8 or image.shape[2] != 3:
                    raise ValueError(f"front_rgb 格式无效：{image.dtype} {image.shape}")
                images.append(image)
            predictions, infer_ms = model.infer(images)
            timing_infer.append(infer_ms)

            commands = [
                build_command(rows[env_id], predictions[i], args)
                for i, env_id in enumerate(env_order)
            ]
            advance_start = time.monotonic()
            try:
                payload = connection.exchange("advance", commands=commands)
            except RuntimeError as exc:
                print(f"Arena advance 失败：{exc}", flush=True)
                raise
            timing_advance.append((time.monotonic() - advance_start) * 1000.0)
            rows = {row["env_id"]: row for row in payload["rows"]}

            finished_now: list[int] = []
            for i, env_id in enumerate(env_order):
                outcome = rows[env_id]
                info = outcome["info"]
                history = histories[env_id]
                history["rewards"].append(float(outcome["reward"]))
                history["terminated_flags"].append(bool(outcome["terminated"]))
                history["truncated_flags"].append(bool(outcome["truncated"]))
                history["predictions"].append(predictions[i])
                history["robot_poses"].append(info.get("robot_pose_in_world"))
                history["pallet_poses"].append(info.get("pallet_pose_in_robot"))
                history["container_poses"].append(info.get("robot_pose_in_container"))
                history["fork_states"].append(info.get("fork_joint_state"))
                history["odom_velocities"].append(info.get("odom_velocity"))
                history["actions"].append(info.get("action"))
                history["effective_actions"].append(info.get("effective_action"))
                history["terminated"] = bool(outcome["terminated"])
                history["truncated"] = bool(outcome["truncated"])
                history["last_info"] = info

                if args.save_rgb_every > 0 and len(history["rewards"]) % args.save_rgb_every == 1:
                    rgb_dir = args.output / "frames" / str(env_id)
                    rgb_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(outcome["cameras"]["front_rgb"]).save(
                        rgb_dir / f"{len(history['rewards']) - 1:05d}.png"
                    )

                client_limit = len(history["rewards"]) >= args.max_steps
                arena_done = bool(outcome["terminated"] or outcome["truncated"])
                if arena_done or client_limit:
                    status = "arena_terminal" if arena_done else "client_step_limit"
                    result = episode_result(env_id, history["episode_index"], history["layout_seed"], history, status)
                    episodes.append(result)
                    episodes_finished += 1
                    save_episode_arrays(args.output / "episodes" / f"episode_{history['episode_index']:03d}_env{env_id}.npz", history)
                    print("EPISODE " + json.dumps(result, ensure_ascii=False), flush=True)
                    finished_now.append(env_id)

            if finished_now:
                # 先退役没有额度的环境，再复位仍有额度的环境
                to_retire = []
                to_reset = []
                for env_id in finished_now:
                    if episodes_started < args.num_episodes:
                        to_reset.append(env_id)
                    else:
                        to_retire.append(env_id)
                if to_retire:
                    connection.exchange("retire", env_ids=sorted(to_retire))
                    retired.update(to_retire)
                    active.difference_update(to_retire)
                if to_reset:
                    reset_envs(to_reset)
            if step_counter % 25 == 0:
                print(
                    f"PROGRESS step={step_counter} active={sorted(active)} "
                    f"model_ms={timing_infer[-1]:.2f} arena_ms={timing_advance[-1]:.2f}",
                    flush=True,
                )

        # 结束所有剩余槽位
        if args.viz == "kit" and not args.no_hold_kit:
            failed = [item for item in episodes if item.get("termination_terms") or not item.get("success")]
            if failed:
                terms = sorted({t for item in failed for t in (item.get("termination_terms") or [])})
                hold_kit_open(
                    connection,
                    f"检测到回合失败（termination_terms={terms}），回合结束后不立即关闭 Arena kit",
                )
        if active:
            connection.exchange("retire", env_ids=sorted(active))
            retired.update(active)
            active.clear()
        connection.close()
        connection = None
        if launcher is not None:
            launcher.stop()
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
        if launcher is not None:
            launcher.stop()
        model.close()

    episodes.sort(key=lambda item: item["episode_index"])
    summary = {
        "task": args.task,
        "unload_mode": args.unload_mode,
        "checkpoint": model_info.get("checkpoint"),
        "checkpoint_step": model_info.get("checkpoint_step"),
        "model_device": model_info.get("device"),
        "pitch_mode": args.fork_pitch_mode,
        "seed": args.seed,
        "layout_seed": args.layout_seed,
        "eval_randomize": args.eval_randomize,
        "num_envs": args.num_envs,
        "num_episodes": args.num_episodes,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "hold_pitch": args.hold_pitch,
        "disable_sideshift": args.disable_sideshift,
        "arena_description": description,
        "episodes": episodes,
        "successful_episodes": sum(1 for item in episodes if item["success"]),
        "completed_episodes": len(episodes),
        "inference_ms_mean": float(np.mean(timing_infer)) if timing_infer else 0.0,
        "inference_ms_p95": float(np.quantile(timing_infer, 0.95)) if timing_infer else 0.0,
        "arena_advance_ms_mean": float(np.mean(timing_advance)) if timing_advance else 0.0,
        "elapsed_s": time.monotonic() - t0,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(
        f"DONE episodes={len(episodes)} success={summary['successful_episodes']} "
        f"summary={args.output / 'summary.json'} elapsed_s={summary['elapsed_s']:.1f}",
        flush=True,
    )
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 模型服务端
    parser.add_argument("--model-host", default="127.0.0.1")
    parser.add_argument("--model-port", type=int, default=5557)
    # 评估任务
    parser.add_argument("--task", default="container_unload_task")
    parser.add_argument("--unload-mode", choices=("standard", "near_slot"), default=None)
    parser.add_argument("--output", type=Path, required=True, help="输出目录（必须不存在或为空）")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--num-episodes", type=int, default=None, help="总回合数（默认等于 --num-envs）")
    parser.add_argument("--max-steps", type=int, default=700, help="每回合最大控制步数，默认 700")
    parser.add_argument("--warmup-steps", type=int, default=0, help="开局空命令驻车步数，默认 0")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--layout-seed", type=int, default=None, help="固定布局 seed（与 randomize 互斥）")
    parser.add_argument("--no-eval-randomize", dest="eval_randomize", action="store_false", default=True)
    parser.add_argument("--hold-pitch", action="store_true", help="货叉 pitch 下发 -1（由 Arena 保持/找平）")
    parser.add_argument("--disable-sideshift", action="store_true", help="货叉 shift 强制为 0")
    parser.add_argument("--save-rgb-every", type=int, default=0, help="每 N 步保存一张前视 RGB PNG（0 关闭）")
    # Arena 服务
    parser.add_argument("--launch-arena", dest="launch_arena", action="store_true", default=True)
    parser.add_argument("--no-launch-arena", dest="launch_arena", action="store_false",
                        help="不自动启动 Arena，直接连接已有评估服务")
    parser.add_argument("--arena-root", type=Path, default=DEFAULT_ARENA_ROOT)
    parser.add_argument("--isaaclab-root", type=Path, default=DEFAULT_ARENA_ROOT / "submodules" / "IsaacLab-Arena")
    parser.add_argument("--usd-dir", type=Path, default=Path(os.environ.get("FORKLIFT_ARENA_USD_DIR", str(DEFAULT_USD_DIR))))
    parser.add_argument("--arena-python", default=None)
    parser.add_argument("--arena-port", type=int, default=18366)
    parser.add_argument("--arena-timeout-s", type=float, default=180.0)
    parser.add_argument("--ready-timeout", type=float, default=300.0, help="等待 Arena 就绪秒数，默认 300")
    parser.add_argument("--arena-device", default="cuda:0")
    parser.add_argument("--viz", choices=("none", "kit"), default="none")
    parser.add_argument("--no-hold-kit", action="store_true",
                        help="kit 模式下回合失败后不等待回车，立即关闭 Arena 窗口")
    parser.add_argument("--fork-pitch-mode", choices=("model", "auto_level"), default="model")
    parser.add_argument("--eval-occ", action="store_true", help="传给 Arena 的 --eval-occ")
    parser.add_argument("--arena-extra", nargs=argparse.REMAINDER, default=[],
                        help="追加给 Arena evaluate.sh 的额外参数（放在 -- 之后）")
    args = parser.parse_args()
    if args.num_episodes is None:
        args.num_episodes = args.num_envs
    return args


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，退出评估", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
