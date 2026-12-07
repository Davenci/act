"""Run ACT inference on RGB frames requested from the Isaac Sim batch server."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import zmq
from PIL import Image


DEFAULT_CHECKPOINT = Path(__file__).parent / "output/act_forklift_step1000000.pt"


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    target_mean: np.ndarray
    target_std: np.ndarray
    device: torch.device


def load_model(checkpoint_path: Path, device: torch.device):
    """Load ACT while avoiding training-only dataset dependencies."""
    for module_name, names in {
        "forklift_cache": (
            "ForkliftSampleSource",
            "create_sample_cache",
            "pass_sample_through",
            "tensorize_sample",
        ),
        "forklift_mlflow": ("finish_tracking", "log_training_metrics", "start_tracking"),
        "rolling_cache": ("RollingShardedDataset",),
    }.items():
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, object())
        sys.modules[module_name] = module
    sys.path.insert(0, str(Path(__file__).parent / "detr"))
    from train_forklift import ForkliftACT

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["horizon"] != 16 or checkpoint["output_dim"] != 7:
        raise ValueError("ACT checkpoint must have horizon=16 and output_dim=7")
    model = ForkliftACT().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    mean = np.asarray(checkpoint["target_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["target_std"], dtype=np.float32)
    if mean.shape != (7,) or std.shape != (7,) or not np.isfinite(std).all():
        raise ValueError("checkpoint target statistics must each contain 7 finite values")
    bundle = ModelBundle(model, mean, std, device)
    return bundle, int(checkpoint["steps"])


def request(socket, request_id: int, payload: dict):
    """Exchange one REQ/ROUTER JSON multipart message."""
    socket.send_json({**payload, "request_id": request_id})
    frames = socket.recv_multipart()
    header = json.loads(frames[0])
    if "error" in header.get("payload", {}):
        raise RuntimeError(header["payload"]["error"])
    return header, frames


def extract_camera_rgb(header: dict, frames: list[bytes]) -> np.ndarray:
    payload = header["payload"]
    reference = payload["camera_grid"]
    if reference is None:
        raise RuntimeError(f"simulation returned no camera RGB; layout={payload['layout']}")
    metadata = header["frames"][reference["$frame"]]
    image = np.frombuffer(
        frames[1 + reference["$frame"]], dtype=np.dtype(metadata["dtype"])
    ).reshape(metadata["shape"])
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected uint8 RGB HWC image, got {image.dtype} {image.shape}")
    return image


def infer(bundle: ModelBundle, image_rgb: np.ndarray):
    resized = np.asarray(
        Image.fromarray(image_rgb).resize((224, 224), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device=bundle.device, dtype=torch.float32).div_(255.0)
    with torch.inference_mode():
        normalized = bundle.model(tensor)[0].float().cpu().numpy()
    action_chunk = (
        normalized * bundle.target_std[None, :] + bundle.target_mean[None, :]
    )
    if action_chunk.shape != (16, 7) or not np.isfinite(action_chunk).all():
        raise ValueError("ACT produced an invalid prediction")
    return resized.shape, action_chunk


def run(args) -> None:
    device = torch.device(args.device)
    bundle, checkpoint_step = load_model(args.checkpoint, device)
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
    socket.connect(f"tcp://{args.host}:{args.port}")
    try:
        request_id = 1
        for inference_index in range(args.steps):
            header, frames = request(
                socket, request_id, {"cmd": "camera_grid", "max_cols": 1}
            )
            request_id += 1
            image = extract_camera_rgb(header, frames)
            model_shape, prediction = infer(bundle, image)
            print(json.dumps({
                "inference": inference_index + 1,
                "checkpoint_step": checkpoint_step,
                "camera_shape": list(image.shape),
                "model_input_shape": list(model_shape),
                "prediction_shape": list(prediction.shape),
                "prediction": prediction.tolist(),
                "executed": False,
            }, ensure_ascii=False), flush=True)
            if inference_index + 1 < args.steps:
                request(
                    socket,
                    request_id,
                    {"cmd": "step_batch", "actions": [[0.0, 0.0]], "dummy_mask": [True]},
                )
                request_id += 1
    finally:
        socket.close(linger=0)
        context.term()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12355)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--timeout-ms", type=int, default=20000)
    args = parser.parse_args()
    if args.steps < 1 or args.timeout_ms < 1:
        parser.error("--steps and --timeout-ms must be positive")
    return args


def main():
    # Closed-loop evaluation owns the REQ socket for the full episode.
    if "--closed-loop" in sys.argv[1:]:
        from evaluate_act_closed_loop import main as evaluate
        evaluate()
        return
    # Preserve the original prediction preview for existing callers.
    run(parse_args())


if __name__ == "__main__":
    main()