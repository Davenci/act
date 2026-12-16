import html
from pathlib import Path

import numpy as np

from .agn_shadow_visualization import render_episode


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def transform_pose_to_episode_frame(poses, pallet_poses):
    pallet_poses = np.asarray(pallet_poses, dtype=np.float64)
    initial = pallet_poses[0]
    current = pallet_poses
    current_cos = np.cos(current[:, 2])
    current_sin = np.sin(current[:, 2])
    inverse_x = -current_cos * current[:, 0] - current_sin * current[:, 1]
    inverse_y = current_sin * current[:, 0] - current_cos * current[:, 1]
    relative_yaw = wrap_angle(initial[2] - current[:, 2])
    relative_x = initial[0] + np.cos(initial[2]) * inverse_x - np.sin(initial[2]) * inverse_y
    relative_y = initial[1] + np.sin(initial[2]) * inverse_x + np.cos(initial[2]) * inverse_y
    poses = np.asarray(poses, dtype=np.float32)
    local_x, local_y = poses[..., 0], poses[..., 1]
    frame_cos = np.cos(relative_yaw)[:, None]
    frame_sin = np.sin(relative_yaw)[:, None]
    common_x = relative_x[:, None] + frame_cos * local_x - frame_sin * local_y
    common_y = relative_y[:, None] + frame_sin * local_x + frame_cos * local_y
    local_yaw = np.arctan2(poses[..., 2], poses[..., 3])
    common_yaw = wrap_angle(relative_yaw[:, None] + local_yaw)
    return np.stack(
        (common_x, common_y, np.sin(common_yaw), np.cos(common_yaw)), axis=-1
    )


def circular_std(angle):
    mean_sin = np.mean(np.sin(angle))
    mean_cos = np.mean(np.cos(angle))
    resultant = np.clip(np.hypot(mean_sin, mean_cos), 1e-12, 1.0)
    return float(np.sqrt(-2.0 * np.log(resultant)))


def measure_episode(data):
    error = data["prediction"] - data["ground_truth"]
    predicted_common = transform_pose_to_episode_frame(
        data["prediction"][..., :4], data["pallet_pose_in_robot"]
    )
    target_common = transform_pose_to_episode_frame(
        data["ground_truth"][..., :4], data["pallet_pose_in_robot"]
    )
    data["predicted_common_pose"] = predicted_common
    data["target_common_pose"] = target_common
    predicted_endpoint = predicted_common[:, -1]
    target_endpoint = target_common[:, -1]
    endpoint_delta = predicted_endpoint[:, :2] - target_endpoint[:, :2]
    predicted_yaw = np.arctan2(predicted_endpoint[:, 2], predicted_endpoint[:, 3])
    target_yaw = np.arctan2(target_endpoint[:, 2], target_endpoint[:, 3])
    heading_delta = wrap_angle(predicted_yaw - target_yaw)
    predicted_center = np.mean(predicted_endpoint[:, :2], axis=0)
    target_center = np.mean(target_endpoint[:, :2], axis=0)
    predicted_std = np.std(predicted_endpoint[:, :2], axis=0)
    target_std = np.std(target_endpoint[:, :2], axis=0)
    return {
        "episode_id": data["episode_id"],
        "global_start_index": int(data["global_start_index"]),
        "frames": int(len(error)),
        "reward_sum": float(np.sum(data["reward"])),
        "reward_mean": float(np.mean(data["reward"])),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae_by_dim": np.mean(np.abs(error), axis=(0, 1)).tolist(),
        "rmse_by_dim": np.sqrt(np.mean(np.square(error), axis=(0, 1))).tolist(),
        "predicted_endpoint_std_x_mm": float(predicted_std[0] * 1000.0),
        "predicted_endpoint_std_y_mm": float(predicted_std[1] * 1000.0),
        "predicted_endpoint_sigma_total_mm": float(np.linalg.norm(predicted_std) * 1000.0),
        "target_endpoint_sigma_total_mm": float(np.linalg.norm(target_std) * 1000.0),
        "endpoint_xy_mae_mm": float(np.mean(np.linalg.norm(endpoint_delta, axis=1)) * 1000.0),
        "endpoint_xy_rmse_mm": float(
            np.sqrt(np.mean(np.sum(endpoint_delta ** 2, axis=1))) * 1000.0
        ),
        "endpoint_x_mae_m": float(np.mean(np.abs(endpoint_delta[:, 0]))),
        "endpoint_x_rmse_m": float(np.sqrt(np.mean(endpoint_delta[:, 0] ** 2))),
        "endpoint_y_mae_m": float(np.mean(np.abs(endpoint_delta[:, 1]))),
        "endpoint_y_rmse_m": float(np.sqrt(np.mean(endpoint_delta[:, 1] ** 2))),
        "endpoint_xy_distance_mae_m": float(
            np.mean(np.linalg.norm(endpoint_delta, axis=1))
        ),
        "endpoint_xy_distance_rmse_m": float(
            np.sqrt(np.mean(np.sum(endpoint_delta ** 2, axis=1)))
        ),
        "endpoint_bias_xy_mm": (np.mean(endpoint_delta, axis=0) * 1000.0).tolist(),
        "predicted_heading_dispersion_deg": float(np.degrees(circular_std(predicted_yaw))),
        "endpoint_heading_mae_deg": float(np.degrees(np.mean(np.abs(heading_delta)))),
        "predicted_endpoint_center_m": predicted_center.tolist(),
        "target_endpoint_center_m": target_center.tolist(),
    }


def write_html(summary, output_dir):
    sections = []
    for row in summary["per_episode"]:
        episode_id = int(row["episode_id"])
        start = int(row["global_start_index"])
        end = start + int(row["frames"]) - 1
        prefix = f"fork_visualizations/ep{episode_id:03d}"
        sample_first = f"pose_visualizations/dataset_sample_{start:06d}.png"
        endpoint = f"{prefix}_pose_endpoint.png"
        rollout = f"{prefix}_pose_rollout_frames/frame_0000.png"
        text_summary = f"{prefix}_pose_summary.txt"
        sample_figure = (
            f"<figure><figcaption>First dataset sample</figcaption>"
            f"<img src='{sample_first}' loading='lazy'></figure>"
            if start < 600 else ""
        )
        sections.append(
            f"<section><h2>Episode {episode_id} ({row['frames']} frames)</h2>"
            f"<p>Endpoint σ: {row['predicted_endpoint_sigma_total_mm']:.2f} mm; "
            f"XY endpoint MAE: {row['endpoint_xy_mae_mm']:.2f} mm</p>"
            f"<div class='grid'>{sample_figure}"
            f"<figure><figcaption>Endpoint alignment</figcaption>"
            f"<img src='{endpoint}' loading='lazy'></figure></div>"
            f"<p><a href='{rollout}'>First rollout frame</a> · "
            f"<a href='{text_summary}'>Pose summary</a></p></section>"
        )
    page = (
        "<!doctype html><meta charset='utf-8'><title>ACT AGN-style shadow visuals</title>"
        "<style>body{font:16px system-ui;margin:2rem auto;max-width:1200px;padding:0 1rem}"
        "section{border-top:1px solid #bbb;padding:1rem 0}"
        ".grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}"
        "img{width:100%;height:auto;border:1px solid #ddd}figure{margin:0}"
        "@media(max-width:720px){.grid{grid-template-columns:1fr}}</style>"
        "<h1>ACT Forklift Offline Shadow Evaluation</h1>"
        f"<p>Checkpoint: {html.escape(summary['checkpoint'])} · "
        f"step {summary['checkpoint_steps']} · {summary['frames']} frames. "
        "Per-frame image inference; no prediction feedback into a simulator.</p>"
        + "".join(sections)
    )
    (Path(output_dir) / "index.html").write_text(page, encoding="utf-8")


def render_episode_visualizations(data, output_dir):
    render_episode(data, output_dir)
