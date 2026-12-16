import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ACT_ROOT = Path("/mnt/data/usr/yuanyh/act")
DEFAULT_CACHE_ROOT = Path("/mnt/data/usr/yuanyh/cache/act_forklift_eval")
sys.path.insert(0, str(ACT_ROOT))
sys.path.insert(0, str(ACT_ROOT / "rolling_cache"))

from forklift_cache import ForkliftSampleSource, create_sample_cache
from train_forklift import ForkliftACT

DIM_LABELS = [
    "pose component 1", "pose component 2", "pose component 3", "pose component 4",
    "fork joint 1", "fork joint 2", "fork joint 3",
]


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ForkliftACT().to("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return (
        model,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        np.asarray(checkpoint["target_mean"], dtype=np.float32),
        np.asarray(checkpoint["target_std"], dtype=np.float32),
        int(checkpoint["horizon"]),
    )


def predict_chunk(model, device, image, mean, std):
    tensor = torch.from_numpy(np.array(image, copy=True))
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
    tensor = tensor.div_(255.0)
    with torch.inference_mode():
        normalized = model(tensor)[0].float().cpu().numpy()
    return normalized * std[None, :] + mean[None, :]


def plot_chunk(frame_record, prediction, ground_truth, output_path):
    horizon = np.arange(len(ground_truth))
    figure, axes = plt.subplots(7, 1, figsize=(12, 15), sharex=True)
    episode = frame_record["episode_id"]
    frame = frame_record["frame_index"]
    for dimension, axis in enumerate(axes):
        axis.plot(
            horizon, ground_truth[:, dimension],
            marker="o", markersize=3.5, linewidth=1.5, label="ground truth",
        )
        axis.plot(
            horizon, prediction[:, dimension],
            marker="x", markersize=4, linewidth=1.5, label="prediction",
        )
        axis.set_ylabel(DIM_LABELS[dimension])
        axis.grid(alpha=0.25)
        if dimension == 0:
            axis.legend(loc="best")
    axes[-1].set_xlabel("prediction horizon step")
    figure.suptitle(
        f"episode {episode}, observed frame {frame}: 16-step target vs prediction",
        y=0.995,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = args.out_dir
    selection_path = output_root / "random20_selection.json"
    records = json.loads(selection_path.read_text(encoding="utf-8"))
    if len(records) != 20:
        raise ValueError(f"expected 20 selected frames, found {len(records)}")
    source = ForkliftSampleSource(
        "/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/test",
        200,
        224,
    )
    cache_args = type("CacheArgs", (), {
        "data": str(source.dataset_root),
        "episodes": 200,
        "image_size": 224,
        "cache_root": str(args.cache_root),
        "frames_per_shard": 8192,
        "cache_build_workers": 8,
    })()
    reader = create_sample_cache(source, cache_args).build()
    model, device, mean, std, horizon = load_model(args.checkpoint)
    if horizon != 16 or mean.shape != (7,) or std.shape != (7,):
        raise ValueError("checkpoint target dimensions or horizon are unexpected")

    staging = output_root / "random20_plots_horizon16.tmp"
    final = output_root / "random20_plots"
    backup = output_root / "random20_plots_previous"
    if staging.exists() or backup.exists():
        raise FileExistsError("a staging or previous plot directory already exists")
    staging.mkdir(parents=True)
    curves_dir = output_root / "random20_horizon16_curves"
    curves_dir.mkdir(exist_ok=True)

    for record in records:
        global_index = int(record["global_index"])
        sample = reader.get_item(global_index)
        ground_truth = np.asarray(sample["target"], dtype=np.float32)
        prediction = predict_chunk(
            model, device, sample["image"], mean, std
        )
        if prediction.shape != (16, 7) or ground_truth.shape != (16, 7):
            raise ValueError(
                f"frame {global_index}: prediction={prediction.shape}, "
                f"ground_truth={ground_truth.shape}"
            )
        stem = f"frame_{global_index:06d}"
        plot_chunk(record, prediction, ground_truth, staging / f"{stem}.png")
        np.savez_compressed(
            curves_dir / f"{stem}.npz",
            prediction=prediction,
            ground_truth=ground_truth,
            global_index=global_index,
            episode_id=record["episode_id"],
            frame_index=record["frame_index"],
        )

    if len(list(staging.glob("*.png"))) != 20:
        raise RuntimeError("did not generate exactly 20 horizon plots")
    os.replace(final, backup)
    os.replace(staging, final)
    print(f"replaced plots: {final} (20 images)")
    print(f"preserved prior plots: {backup}")
    print(f"saved 16-step prediction arrays: {curves_dir}")


if __name__ == "__main__":
    main()
