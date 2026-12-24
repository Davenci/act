"""Export a trained RGB forklift ACT checkpoint as a direct-action ONNX model."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import torch
from torch import nn

from eval_Aerna.inference import load_model


@dataclass(frozen=True)
class ExportSpec:
    checkpoint_path: Path
    output_path: Path
    opset: int


class DenormalizedActionModel(nn.Module):
    """Return physical action values instead of the checkpoint's normalized targets."""

    def __init__(self, model, target_mean, target_std):
        super().__init__()
        self.model = model
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32).view(1, 1, 7))
        self.register_buffer("target_std", torch.as_tensor(target_std, dtype=torch.float32).view(1, 1, 7))

    def forward(self, rgb_image):
        return self.model(rgb_image) * self.target_std + self.target_mean


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="ACT training checkpoint (.pt)")
    parser.add_argument("--output", required=True, type=Path, help="Output ONNX file")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve(strict=True)
    output_path = args.output.resolve()
    if output_path.suffix.lower() != ".onnx":
        raise ValueError("--output must use the .onnx extension")
    if checkpoint_path == output_path:
        raise ValueError("Output path must differ from the checkpoint")
    if args.opset < 17:
        raise ValueError("ACT export requires ONNX opset 17 or newer")
    return ExportSpec(checkpoint_path, output_path, args.opset)


def build_export_model(checkpoint_path):
    bundle, step = load_model(checkpoint_path, "cpu")
    model = DenormalizedActionModel(bundle.model, bundle.target_mean, bundle.target_std).eval()
    sample = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
    with torch.inference_mode():
        output = model(sample)
    if tuple(output.shape) != (1, 16, 7) or not torch.isfinite(output).all():
        raise ValueError(f"Expected finite output (1, 16, 7), got {tuple(output.shape)}")
    return model, sample, step


def write_onnx(model, sample, spec, step):
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("ONNX export requires the 'onnx' package in the ACT Python environment") from exc

    spec.output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{spec.output_path.stem}.", suffix=".onnx", dir=spec.output_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.onnx.export(
            model,
            sample,
            str(temporary_path),
            export_params=True,
            opset_version=spec.opset,
            do_constant_folding=True,
            input_names=["rgb_image"],
            output_names=["action"],
            dynamo=False,
        )
        onnx_model = onnx.load(str(temporary_path))
        onnx.checker.check_model(onnx_model)
        onnx.helper.set_model_props(onnx_model, {
            "checkpoint": str(spec.checkpoint_path),
            "checkpoint_step": str(step),
            "input_contract": "rgb_image:float32[1,3,224,224], RGB values in [0,1]",
            "output_contract": "action:float32[1,16,7]",
            "action_order": "x,y,sin_yaw,cos_yaw,mast_tilt,lift,sideshift",
        })
        onnx.save(onnx_model, str(temporary_path))
        os.replace(temporary_path, spec.output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def export_model(spec):
    model, sample, step = build_export_model(spec.checkpoint_path)
    write_onnx(model, sample, spec, step)
    return {
        "checkpoint": str(spec.checkpoint_path),
        "step": step,
        "onnx": str(spec.output_path),
        "bytes": spec.output_path.stat().st_size,
        "input": {"name": "rgb_image", "dtype": "float32", "shape": [1, 3, 224, 224], "range": "[0, 1]"},
        "output": {"name": "action", "dtype": "float32", "shape": [1, 16, 7]},
        "action_order": ["x", "y", "sin_yaw", "cos_yaw", "mast_tilt", "lift", "sideshift"],
        "opset": spec.opset,
    }


def main():
    print(json.dumps(export_model(parse_args()), indent=2))


if __name__ == "__main__":
    main()
