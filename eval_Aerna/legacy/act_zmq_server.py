"""ACT 模型 ZMQ 服务端：加载 Forklift ACT checkpoint，按图像请求返回 16 步预测。

协议（ZMQ REP，multipart）：
  请求: [header_json, image_bytes]
    header_json = {
      "request_id": int,
      "cmd": "ping" | "info" | "infer",
      "shape": [N, H, W, 3],      # infer 时必填，uint8 RGB 图像
      "dtype": "uint8"
    }
    image_bytes = N 张图像按行主序拼接的原始字节（infer 时）
  响应: [header_json, payload_bytes]
    infer 成功: header={"request_id", "ok": true, "shape": [N, 16, 7], "dtype": "float32",
                       "inference_ms": float}，payload 为 float32 预测（物理单位）
    失败: header={"request_id", "ok": false, "error": str}，payload 为空
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import zmq
from PIL import Image

# 与 infer_from_sim.infer 使用同一套预处理（PIL bilinear 到 224，/255）。
from eval_Aerna.inference import load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Forklift ACT checkpoint (.pt)")
    parser.add_argument("--host", default="*", help="监听地址，默认 *")
    parser.add_argument("--port", type=int, default=5557, help="ZMQ REP 端口，默认 5557")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-size", type=int, default=224, help="模型输入分辨率，默认 224")
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args()


def infer_batch(bundle, images: list[np.ndarray], image_size: int) -> np.ndarray:
    """把 N 张 uint8 RGB 图像编码后批量前向，返回 [N, 16, 7] 物理单位预测。"""
    resized = []
    for image in images:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"期望 uint8 HWC RGB 图像，实际 {image.dtype} {image.shape}")
        resized.append(
            np.asarray(
                Image.fromarray(image).resize((image_size, image_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        )
    tensor = torch.from_numpy(np.stack(resized, axis=0).copy()).permute(0, 3, 1, 2)
    tensor = tensor.to(device=bundle.device, dtype=torch.float32).div_(255.0)
    with torch.inference_mode():
        normalized = bundle.model(tensor).float().cpu().numpy()
    action_chunk = normalized * bundle.target_std[None, None, :] + bundle.target_mean[None, None, :]
    if action_chunk.shape[1:] != (16, 7) or not np.isfinite(action_chunk).all():
        raise ValueError(f"模型输出无效：shape={action_chunk.shape}")
    return action_chunk.astype(np.float32)


def main() -> int:
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))
    device = torch.device(args.device)
    bundle, checkpoint_step = load_model(args.checkpoint, device)

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(f"tcp://{args.host}:{args.port}")
    print(
        f"ACT_ZMQ_READY port={args.port} checkpoint={args.checkpoint} step={checkpoint_step} "
        f"device={device} image_size={args.image_size}",
        flush=True,
    )

    stop = False

    def _stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        while not stop:
            if socket.poll(500) == 0:
                continue
            frames = socket.recv_multipart()
            request_id = None
            try:
                if len(frames) < 1:
                    raise ValueError("空请求")
                header = json.loads(frames[0])
                request_id = header.get("request_id")
                cmd = header.get("cmd")
                if cmd == "ping":
                    reply = {"request_id": request_id, "ok": True, "pong": True}
                    socket.send_multipart([json.dumps(reply).encode(), b""])
                elif cmd == "info":
                    reply = {
                        "request_id": request_id,
                        "ok": True,
                        "checkpoint": str(args.checkpoint),
                        "checkpoint_step": checkpoint_step,
                        "device": str(device),
                        "image_size": args.image_size,
                        "horizon": 16,
                        "output_dim": 7,
                    }
                    socket.send_multipart([json.dumps(reply).encode(), b""])
                elif cmd == "infer":
                    if len(frames) < 2:
                        raise ValueError("infer 请求缺少图像数据")
                    shape = header.get("shape")
                    if (
                        not isinstance(shape, list)
                        or len(shape) != 4
                        or any(type(dim) is not int or dim < 1 for dim in shape)
                        or shape[3] != 3
                    ):
                        raise ValueError(f"infer.shape 无效：{shape}")
                    count, height, width, channels = shape
                    data = frames[1]
                    expected = count * height * width * channels
                    if len(data) != expected:
                        raise ValueError(f"图像字节数不匹配：期望 {expected}，实际 {len(data)}")
                    images = np.frombuffer(data, dtype=np.uint8).reshape(count, height, width, channels)
                    start = time.perf_counter()
                    prediction = infer_batch(bundle, list(images), args.image_size)
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    reply = {
                        "request_id": request_id,
                        "ok": True,
                        "shape": list(prediction.shape),
                        "dtype": "float32",
                        "inference_ms": elapsed_ms,
                    }
                    socket.send_multipart([json.dumps(reply).encode(), prediction.tobytes()])
                else:
                    raise ValueError(f"未知命令：{cmd!r}")
            except Exception as exc:  # noqa: BLE001 - 服务端需把错误回传给客户端
                reply = {"request_id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
                socket.send_multipart([json.dumps(reply).encode(), b""])
    finally:
        socket.close(linger=0)
        context.term()
    return 0


if __name__ == "__main__":
    sys.exit(main())
