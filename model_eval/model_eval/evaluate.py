"""模型评估：驱动用户模型逐回合推理，产出可绘图的中间产物。

这是「评估 → 中间产物 → 绘图」链路的第一环。用户只需提供：

1. 一个 **模型对象**：具有 ``chunk_size`` 与 ``predict(observation) -> [H, D]``，
   PyTorch / NumPy / 远程 API 都行；
2. 一个 **数据集对象**：能按回合、按帧给出观测和真值（见 :class:`Episode`）。

本模块负责：决策点调度、逐点推理、拼接、落盘。
不绑定任何框架，也不内置数据集读取。
"""

from __future__ import annotations

import pathlib
import time
import traceback

import numpy as np

from .builders import build_from_arrays

__all__ = ["Episode", "Dataset", "evaluate"]


class Episode:
    """一个回合的数据视图。

    Parameters
    ----------
    episode_id : 回合标识，会成为输出文件名
    length : 整回合帧数 L
    ground_truth : [L, D] 逐帧真值，必须与模型输出同空间（同为 state 或同为 action）
    observe : 可调用对象，``observe(frame) -> dict`` 返回该帧的模型输入
    prompt : 任务描述，会印在图上

    ``observe`` 返回的 dict 原样交给模型的 ``predict``，本工具不假设内部结构。
    """

    __slots__ = ("episode_id", "length", "ground_truth", "observe", "prompt")

    def __init__(self, episode_id, length, ground_truth, observe, prompt=""):
        self.episode_id = str(episode_id)
        self.length = int(length)
        self.ground_truth = np.asarray(ground_truth, dtype=np.float32)
        self.observe = observe
        self.prompt = str(prompt)
        if self.ground_truth.ndim != 2:
            raise ValueError(f"ground_truth 必须是 [L, D]，实际 {self.ground_truth.shape}")
        if self.ground_truth.shape[0] != self.length:
            raise ValueError(
                f"ground_truth 行数 {self.ground_truth.shape[0]} 与 length {self.length} 不一致"
            )
        if not callable(self.observe):
            raise ValueError("observe 必须是可调用对象")


class Dataset:
    """回合集合。

    ``name`` 会写进中间产物，绘图时可作为数据集说明。
    """

    __slots__ = ("episodes", "name")

    def __init__(self, episodes, name=""):
        self.episodes = list(episodes)
        self.name = str(name)
        if not self.episodes:
            raise ValueError("数据集不能为空")
        for ep in self.episodes:
            if not isinstance(ep, Episode):
                raise TypeError(f"episodes 里必须是 Episode，收到 {type(ep).__name__}")


def _check_model(model):
    chunk = getattr(model, "chunk_size", None)
    if not isinstance(chunk, (int, np.integer)) or isinstance(chunk, bool) or chunk <= 0:
        raise ValueError(f"model.chunk_size 必须是正整数，实际 {chunk!r}")
    if not callable(getattr(model, "predict", None)):
        raise TypeError("model 必须提供可调用的 predict(observation)")
    return int(chunk)


def evaluate(
    model,
    dataset,
    out_dir,
    *,
    stride=None,
    on_error="fail",
    log=print,
):
    """逐回合跑模型推理，把中间产物写进 ``out_dir``。

    每个决策点调用一次 ``model.predict``，取 chunk 的第 0 步作为该点的预测，
    拼接成整回合序列，再用 :func:`build_from_arrays` 落盘。

    Parameters
    ----------
    model : 带 ``chunk_size`` 与 ``predict(obs) -> [H, D]`` 的对象
    dataset : :class:`Dataset`
    out_dir : 产物目录（每个回合一个 npz）
    stride : 重规划间隔（帧），缺省 = chunk_size（每个 chunk 接一个）
    on_error : ``"fail"``（默认，遇错即停）或 ``"skip"``（跳过坏回合继续）
    log : 日志函数，默认 print

    Returns
    -------
    list[dict] 每回合的摘要（含文件路径、决策点数、耗时）
    """
    chunk = _check_model(model)
    if not isinstance(dataset, Dataset):
        raise TypeError("dataset 必须是 Dataset")
    step = int(stride) if stride else chunk
    if step <= 0:
        raise ValueError("stride 必须是正整数")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for ep in dataset.episodes:
        started = time.perf_counter()
        try:
            results.append(_run_one(model, ep, chunk, step, out_dir, log))
        except Exception as exc:  # noqa: BLE001
            if on_error == "skip":
                log(f"  !! {ep.episode_id} 失败，已跳过：{type(exc).__name__}: {exc}")
                log(traceback.format_exc(limit=3).rstrip())
                continue
            raise RuntimeError(
                f"回合 {ep.episode_id} 评估失败：{type(exc).__name__}: {exc}"
            ) from exc
        results[-1]["seconds"] = round(time.perf_counter() - started, 3)
        r = results[-1]
        log(f"  {ep.episode_id}: {r['decisions']} 个决策点 -> {r['path']}  ({r['seconds']}s)")
    return results


def _run_one(model, ep, chunk, step, out_dir, log):
    """单个回合：调度决策点 → 推理 → 拼接 → 落盘。"""
    L = ep.length
    if L <= 0:
        raise ValueError(f"{ep.episode_id}: length 必须为正整数")
    # 决策点：0, step, 2*step, ... ;最后一个可用决策点必须满足 t < L
    points = np.arange(0, L, step, dtype=np.int64)
    if points.size == 0:
        raise ValueError(f"{ep.episode_id}: 无法产生决策点")

    dims = ep.ground_truth.shape[1]
    preds = np.empty((points.size, dims), dtype=np.float32)
    bases = np.empty((points.size, dims), dtype=np.float32)
    for i, t in enumerate(points):
        t = int(t)
        obs = ep.observe(t)
        out = np.asarray(model.predict(obs), dtype=np.float32)
        if out.ndim != 2 or out.shape[0] != chunk or out.shape[1] != dims:
            raise ValueError(
                f"{ep.episode_id} 帧 {t}: predict 返回形状 {out.shape}，"
                f"期望 ({chunk}, {dims})"
            )
        if not np.isfinite(out).all():
            raise ValueError(f"{ep.episode_id} 帧 {t}: predict 返回了 NaN/Inf")
        # 曲线取值：chunk 第 0 步（与训练 target 同源）
        preds[i] = out[0]
        # delta 锚点：用上一帧真值；首帧退回本帧
        bases[i] = ep.ground_truth[max(t - 1, 0)]

    gt = ep.ground_truth[points]
    path = out_dir / f"{ep.episode_id}.npz"
    build_from_arrays(
        preds, gt, path,
        decision_points=points, chunk_size=chunk, episode_length=L,
        state_base=bases, prompt=ep.prompt, episode_id=ep.episode_id,
        metadata={"episode_id": ep.episode_id},
    )
    return {
        "episode_id": ep.episode_id,
        "path": str(path),
        "decisions": int(points.size),
        "chunk_size": chunk,
        "stride": step,
    }
