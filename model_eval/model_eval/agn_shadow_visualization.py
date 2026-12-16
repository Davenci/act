from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


POSE_NAMES = ("x", "y", "yaw")
POSE_UNITS = ("m", "m", "rad")


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def xycs_to_xytheta(pose):
    pose = np.asarray(pose, dtype=np.float64)
    yaw = np.arctan2(pose[..., 2], pose[..., 3])
    return np.stack((pose[..., 0], pose[..., 1], yaw), axis=-1)


def compose_pose_2d(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    cos_yaw = np.cos(first[2])
    sin_yaw = np.sin(first[2])
    return np.array([
        first[0] + cos_yaw * second[0] - sin_yaw * second[1],
        first[1] + sin_yaw * second[0] + cos_yaw * second[1],
        wrap_angle(first[2] + second[2]),
    ])


def inverse_pose_2d(pose):
    pose = np.asarray(pose, dtype=np.float64)
    cos_yaw = np.cos(pose[2])
    sin_yaw = np.sin(pose[2])
    return np.array([
        -cos_yaw * pose[0] - sin_yaw * pose[1],
        sin_yaw * pose[0] - cos_yaw * pose[1],
        wrap_angle(-pose[2]),
    ])


def robot_pose_to_xy_yaw(trajectory):
    trajectory = np.asarray(trajectory, dtype=np.float32)
    if trajectory.ndim != 3 or trajectory.shape[-1] != 4:
        raise ValueError(f"expected (T,H,4), got {trajectory.shape}")
    return xycs_to_xytheta(trajectory).astype(np.float32)


def _robot_world_poses(pallet_poses):
    pallet_poses = np.asarray(pallet_poses, dtype=np.float64)
    fixed_pallet = pallet_poses[0]
    return np.asarray([
        compose_pose_2d(fixed_pallet, inverse_pose_2d(pose))
        for pose in pallet_poses
    ])


def _first_frame_x_limits(data):
    robot = np.array([0.0, 0.0, 0.0])
    pallet = data["pallet_pose_in_robot"][0]
    target = xycs_to_xytheta(data["ground_truth"][0, :, :4])
    prediction = xycs_to_xytheta(data["prediction"][0, :, :4])
    x_values = np.concatenate(([robot[0], pallet[0]], target[:, 0], prediction[:, 0]))
    return [float(x_values.min() - 1.0), float(x_values.max() + 1.0)]


def _draw_robot(axis, pose):
    width, height = 0.3, 0.18
    rectangle = np.array([
        [-width / 2, -height / 2], [width / 2, -height / 2],
        [width / 2, height / 2], [-width / 2, height / 2],
        [-width / 2, -height / 2],
    ])
    cos_yaw, sin_yaw = np.cos(pose[2]), np.sin(pose[2])
    rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
    rectangle = rectangle @ rotation.T
    rectangle[:, 0] += pose[0]
    rectangle[:, 1] += pose[1]
    axis.plot(rectangle[:, 0], rectangle[:, 1], color="blue", linewidth=2, label="Robot")
    axis.fill(rectangle[:, 0], rectangle[:, 1], color="blue", alpha=0.3)
    axis.arrow(
        pose[0], pose[1], 0.15 * cos_yaw, 0.15 * sin_yaw,
        head_width=0.1, head_length=0.1, fc="blue", ec="blue",
    )


def _draw_pallet(axis, pose):
    width, height = 0.4, 0.32
    rectangle = np.array([
        [-width / 2, -height / 2], [width / 2, -height / 2],
        [width / 2, height / 2], [-width / 2, height / 2],
        [-width / 2, -height / 2],
    ])
    cos_yaw, sin_yaw = np.cos(pose[2]), np.sin(pose[2])
    rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
    rectangle = rectangle @ rotation.T
    rectangle[:, 0] += pose[0]
    rectangle[:, 1] += pose[1]
    axis.plot(
        rectangle[:, 0], rectangle[:, 1], color="green", linewidth=2,
        linestyle="--", label="Pallet",
    )
    axis.fill(rectangle[:, 0], rectangle[:, 1], color="green", alpha=0.2)
    axis.arrow(
        pose[0], pose[1], 0.24 * cos_yaw, 0.24 * sin_yaw,
        head_width=0.15, head_length=0.15, fc="green", ec="green",
        linewidth=2.5, alpha=0.9,
    )


def _draw_world_trajectory(axis, poses, robot_pose, style):
    axis.plot(
        poses[:, 0], poses[:, 1], color=style["color"], linewidth=2,
        marker=style["marker"], markersize=4, label=style["label"], alpha=0.7,
    )
    axis.plot(robot_pose[0], robot_pose[1], "ko", markersize=8, label="Current Robot")
    if len(poses) == 0:
        return
    endpoint = poses[-1]
    axis.plot(
        endpoint[0], endpoint[1], marker="*", color=style["color"],
        markersize=12, linestyle="None", label=f"{style['label']} End",
    )
    axis.arrow(
        endpoint[0], endpoint[1], 0.3 * np.cos(endpoint[2]),
        0.3 * np.sin(endpoint[2]), head_width=0.1, head_length=0.1,
        fc=style["color"], ec=style["color"], alpha=0.7,
    )


def _draw_world_axes(axis):
    axis.plot(0, 0, "k+", markersize=15, markeredgewidth=2, label="World Origin (Frame 0)")
    axis.arrow(
        0, 0, 0.5, 0, head_width=0.1, head_length=0.1,
        fc="red", ec="red", linewidth=2, alpha=0.7,
    )
    axis.arrow(
        0, 0, 0, 0.5, head_width=0.1, head_length=0.1,
        fc="green", ec="green", linewidth=2, alpha=0.7,
    )
    axis.text(0.6, 0, "X", fontsize=10, color="red", fontweight="bold")
    axis.text(0, 0.6, "Y", fontsize=10, color="green", fontweight="bold")


def _draw_history_ellipses(axis, center, standard_deviation):
    styles = (
        (2, "green", "-", 2, 0.7, "1σ"),
        (4, "orange", "--", 1.5, 0.6, "2σ"),
        (6, "red", ":", 1.5, 0.5, "3σ"),
    )
    for scale, color, linestyle, width, alpha, label in styles:
        axis.add_patch(patches.Ellipse(
            center,
            width=scale * standard_deviation[0],
            height=scale * standard_deviation[1],
            edgecolor=color, facecolor="none", linestyle=linestyle,
            linewidth=width, alpha=alpha, label=label,
        ))


def _draw_history_inset(axis, endpoints, current_endpoint, center):
    inset = inset_axes(
        axis, width="30%", height="30%", bbox_transform=axis.transAxes,
        loc="lower right", borderpad=0.1,
    )
    x_range = endpoints[:, 0].max() - endpoints[:, 0].min()
    y_range = endpoints[:, 1].max() - endpoints[:, 1].min()
    max_range = max(x_range, y_range)
    margin = 0.01 if max_range < 0.001 else max_range * 0.2
    half_range = (max_range + margin) / 2
    inset.set_xlim(center[0] - half_range, center[0] + half_range)
    inset.set_ylim(center[1] - half_range, center[1] + half_range)
    inset.scatter(
        endpoints[:, 0], endpoints[:, 1], c="blue", s=30, alpha=0.4,
        marker="o", edgecolors="darkblue", linewidth=0.5, zorder=5,
        label=f"{len(endpoints)} points",
    )
    inset.plot(*current_endpoint[:2], "r*", markersize=15, label="Current", zorder=10)
    inset.plot(*center, "g+", markersize=15, markeredgewidth=2, label="Mean", zorder=8)
    if len(endpoints) > 1:
        standard_deviation = np.std(endpoints[:, :2], axis=0)
        _draw_history_ellipses(inset, center, standard_deviation)
    inset.set_aspect("equal")
    inset.grid(True, alpha=0.5, linestyle=":", linewidth=0.5)
    inset.tick_params(labelsize=8)
    inset.set_xlabel("X (m)", fontsize=8)
    inset.set_ylabel("Y (m)", fontsize=8)
    view_cm = (max_range + margin) * 100
    title = f"Endpoint Repeatability (n={len(endpoints)})\nView: {view_cm:.1f}cm × {view_cm:.1f}cm"
    if len(endpoints) > 1:
        sigma = np.linalg.norm(np.std(endpoints[:, :2], axis=0)) * 1000
        title += f" | σ={sigma:.2f}mm"
    inset.set_title(title, fontsize=9, pad=5)
    inset.legend(loc="upper right", fontsize=7, framealpha=0.9)
    inset.patch.set_facecolor("white")
    inset.patch.set_alpha(0.95)
    axis.add_patch(patches.Rectangle(
        (center[0] - half_range, center[1] - half_range),
        2 * half_range, 2 * half_range, linewidth=1.5,
        edgecolor="darkblue", facecolor="none", linestyle="--", alpha=0.8,
    ))


def _draw_sigma_inset(axis, endpoints, current_endpoint, center):
    standard_deviation = np.std(endpoints[:, :2], axis=0)
    max_std = max(standard_deviation)
    if max_std < 0.0001:
        max_std = 0.005
    sigma_range = max_std * 1.5
    inset = inset_axes(
        axis, width="30%", height="30%", bbox_to_anchor=(0.02, 0.02, 1, 1),
        bbox_transform=axis.transAxes, loc="lower left", borderpad=0,
    )
    inset.set_xlim(center[0] - sigma_range, center[0] + sigma_range)
    inset.set_ylim(center[1] - sigma_range, center[1] + sigma_range)
    inset.scatter(
        endpoints[:, 0], endpoints[:, 1], c="blue", s=25, alpha=0.5,
        marker="o", edgecolors="darkblue", linewidth=0.5, zorder=5,
    )
    inset.plot(*current_endpoint[:2], "r*", markersize=20, label="Current", zorder=10)
    inset.plot(*center, "g+", markersize=18, markeredgewidth=2.5, label="Mean", zorder=8)
    for scale, color, linestyle, width, alpha, label in (
        (2, "green", "-", 2, 0.7, "1σ"),
        (4, "orange", "--", 1.5, 0.5, "2σ"),
    ):
        inset.add_patch(patches.Ellipse(
            center, width=scale * standard_deviation[0],
            height=scale * standard_deviation[1], edgecolor=color,
            facecolor="none", linestyle=linestyle, linewidth=width,
            alpha=alpha, label=label,
        ))
    inset.set_aspect("equal")
    inset.grid(True, alpha=0.5, linestyle=":", linewidth=0.5)
    inset.tick_params(labelsize=8)
    inset.set_xlabel("X (m)", fontsize=8)
    inset.set_ylabel("Y (m)", fontsize=8)
    sigma = np.linalg.norm(standard_deviation) * 1000
    view_cm = sigma_range * 2 * 100
    inset.set_title(
        f"1σ View (n={len(endpoints)})\n{view_cm:.1f}cm × {view_cm:.1f}cm | σ={sigma:.2f}mm",
        fontsize=9, pad=5,
    )
    inset.legend(loc="upper right", fontsize=7, framealpha=0.9)
    inset.patch.set_facecolor("white")
    inset.patch.set_alpha(0.95)
    axis.add_patch(patches.Rectangle(
        (center[0] - sigma_range, center[1] - sigma_range),
        2 * sigma_range, 2 * sigma_range, linewidth=1.5,
        edgecolor="green", facecolor="none", linestyle="--", alpha=0.8,
    ))


def _draw_endpoint_insets(axis, endpoints, current_endpoint):
    if len(endpoints) == 0:
        return
    center = np.mean(endpoints[:, :2], axis=0)
    _draw_history_inset(axis, endpoints, current_endpoint, center)
    if len(endpoints) > 1:
        _draw_sigma_inset(axis, endpoints, current_endpoint, center)


def plot_pose_sample(data, frame, output_path):
    figure, axis = plt.subplots(1, 1, figsize=(10, 10))
    robot_pose = data["robot_world_poses"][frame]
    pallet_pose = data["pallet_pose_in_robot"][0]
    if frame > 0:
        history = data["robot_world_poses"][:frame + 1]
        axis.plot(
            history[:, 0], history[:, 1], color="purple", linewidth=0.3,
            marker="s", markersize=4, label="Robot History", alpha=0.6,
            linestyle="-",
        )
    _draw_robot(axis, robot_pose)
    _draw_pallet(axis, pallet_pose)
    axis.text(
        pallet_pose[0], pallet_pose[1] + 0.6,
        "Pallet (World):\n"
        f"X={pallet_pose[0]:.3f}m\nY={pallet_pose[1]:.3f}m\n"
        f"θ={np.rad2deg(pallet_pose[2]):.1f}°",
        fontsize=9, color="darkgreen", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="green", alpha=0.8),
    )
    _draw_world_axes(axis)
    target = xycs_to_xytheta(data["target_common_pose"][frame])
    prediction = xycs_to_xytheta(data["predicted_common_pose"][frame])
    actual_style = {"color": "orange", "label": "Ground Truth Trajectory", "marker": "o"}
    predicted_style = {"color": "red", "label": "Predicted Trajectory", "marker": "x"}
    _draw_world_trajectory(axis, target, robot_pose, actual_style)
    _draw_world_trajectory(axis, prediction, robot_pose, predicted_style)
    endpoints = xycs_to_xytheta(data["predicted_common_pose"][:frame, -1])[:, :2]
    current_endpoint = prediction[-1]
    _draw_endpoint_insets(axis, endpoints, current_endpoint)
    axis.set_xlabel("X (m)", fontsize=12)
    axis.set_ylabel("Y (m)", fontsize=12)
    axis.set_title(f"Dataset Sample {data['global_start_index'] + frame}", fontsize=14)
    axis.grid(True, alpha=0.3)
    axis.set_aspect("equal", adjustable="box")
    axis.legend(loc="upper right", fontsize=10)
    axis.set_xlim(*data["fixed_x_limits"])
    axis.set_ylim(-4, 4)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_pose_rollout_per_frame(pose_traj, gt_pose_traj, out_dir, episode_id):
    total_frames, horizon, dimensions = pose_traj.shape
    if gt_pose_traj.shape != pose_traj.shape:
        raise ValueError(
            f"prediction/GT pose shapes differ: {pose_traj.shape}, "
            f"{gt_pose_traj.shape}"
        )
    y_low = pose_traj.reshape(-1, dimensions).min(axis=0)
    y_high = pose_traj.reshape(-1, dimensions).max(axis=0)
    y_low = np.minimum(y_low, gt_pose_traj.reshape(-1, dimensions).min(axis=0))
    y_high = np.maximum(y_high, gt_pose_traj.reshape(-1, dimensions).max(axis=0))
    margin = 0.05 * (y_high - y_low + 1e-9)
    y_low -= margin
    y_high += margin
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    horizon_axis = np.arange(horizon)
    for frame in range(total_frames):
        figure, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True)
        for dimension, axis in enumerate(axes):
            axis.plot(
                horizon_axis, gt_pose_traj[frame, :, dimension], color="black",
                linewidth=1.4, marker="o", markersize=3.5, markeredgewidth=0,
                label=f"GT robot_pose[t={frame}]",
            )
            axis.plot(
                horizon_axis, pose_traj[frame, :, dimension], color="red",
                linestyle="--", linewidth=1.4, marker="o", markersize=3.5,
                markeredgewidth=0, label=f"pred robot_pose[t={frame}]",
            )
            axis.set_xlim(-0.5, horizon - 0.5)
            axis.set_ylim(y_low[dimension], y_high[dimension])
            axis.set_ylabel(f"{POSE_NAMES[dimension]} ({POSE_UNITS[dimension]})")
            axis.grid(True, alpha=0.3)
            if dimension == 0:
                axis.set_title(
                    f"Episode {episode_id}, step t={frame} / {total_frames - 1}    "
                    f"prediction vs robot_pose_in_current GT (H={horizon})"
                )
                axis.legend(loc="upper right", fontsize=9)
        axes[-1].set_xlabel(f"predict step k (0..{horizon - 1})")
        figure.tight_layout()
        figure.savefig(Path(out_dir) / f"frame_{frame:04d}.png", dpi=110)
        plt.close(figure)


def plot_pose_endpoint_alignment(pose_traj, gt_pose_traj, output_path, episode_id):
    total_frames, horizon, dimensions = pose_traj.shape
    if gt_pose_traj.shape != pose_traj.shape:
        raise ValueError(
            f"prediction/GT pose shapes differ: {pose_traj.shape}, "
            f"{gt_pose_traj.shape}"
        )
    predicted_endpoint = pose_traj[:, -1, :]
    target_endpoint = gt_pose_traj[:, -1, :]
    frame_axis = np.arange(total_frames)
    figure, axes = plt.subplots(dimensions, 1, figsize=(13, 3.0 * dimensions), sharex=True)
    for dimension, axis in enumerate(axes):
        axis.plot(
            frame_axis, target_endpoint[:, dimension], color="black", linewidth=1.5,
            marker="o", markersize=3.2, markeredgewidth=0,
            label="GT robot_pose[t, -1]",
        )
        axis.plot(
            frame_axis, predicted_endpoint[:, dimension], color="red", linestyle="--",
            linewidth=1.1, marker="x", markersize=3.5,
            label="pred robot_pose[t, -1]",
        )
        axis.set_ylabel(f"{POSE_NAMES[dimension]} ({POSE_UNITS[dimension]})")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="upper right", fontsize=9)
        if dimension == 0:
            axis.set_title(
                f"Episode {episode_id}: pose endpoint alignment "
                "(pred vs GT robot_pose_in_current[:, -1])"
            )
    axes[-1].set_xlabel("frame t")
    figure.tight_layout()
    figure.savefig(output_path, dpi=130)
    plt.close(figure)


def _pose_summary_lines(pose_traj, gt_pose_traj, episode_id):
    total_frames, horizon, dimensions = pose_traj.shape
    lines = [
        f"# Robot pose trajectory (robot_pose_in_current) — episode {episode_id}",
        f"T = {total_frames}, H = {horizon}", "",
        "## 按预测步 k 的描述统计 (x/y/yaw)",
        f"{'k':<6}{'axis':<8}{'min':>12}{'max':>12}{'mean':>12}{'std':>12}",
    ]
    for step in range(horizon):
        for dimension in range(dimensions):
            values = pose_traj[:, step, dimension]
            lines.append(
                f"{step:<6}{POSE_NAMES[dimension]:<8}{values.min():>12.5g}"
                f"{values.max():>12.5g}{values.mean():>12.5g}{values.std():>12.5g}"
            )
    _append_pose_errors(lines, pose_traj, gt_pose_traj)
    return lines


def _append_pose_errors(lines, pose_traj, gt_pose_traj):
    difference = np.abs(pose_traj - gt_pose_traj)
    yaw_delta = pose_traj[..., 2] - gt_pose_traj[..., 2]
    difference[..., 2] = np.abs(wrap_angle(yaw_delta))
    lines.extend((
        "", "## 预测轨迹 vs robot_pose_in_current GT 误差（全部 t/k）",
        f"{'axis':<8}{'mean':>12}{'std':>12}{'max':>12}",
    ))
    for dimension, name in enumerate(POSE_NAMES):
        values = difference[..., dimension]
        lines.append(f"{name:<8}{values.mean():>12.5g}{values.std():>12.5g}{values.max():>12.5g}")
    endpoint_error = difference[:, -1, :]
    lines.extend((
        "", "## 预测终点 vs robot_pose_in_current GT 终点误差",
        f"{'axis':<8}{'mean':>12}{'std':>12}{'max':>12}",
    ))
    for dimension, name in enumerate(POSE_NAMES):
        values = endpoint_error[:, dimension]
        lines.append(f"{name:<8}{values.mean():>12.5g}{values.std():>12.5g}{values.max():>12.5g}")


def write_pose_summary(pose_traj, gt_pose_traj, output_path, episode_id):
    lines = _pose_summary_lines(pose_traj, gt_pose_traj, episode_id)
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def render_episode(data, output_dir, max_pose_samples=600):
    output_dir = Path(output_dir)
    pose_dir = output_dir / "pose_visualizations"
    fork_dir = output_dir / "fork_visualizations"
    pose_dir.mkdir(parents=True, exist_ok=True)
    fork_dir.mkdir(parents=True, exist_ok=True)
    data["robot_world_poses"] = _robot_world_poses(data["pallet_pose_in_robot"])
    data["fixed_x_limits"] = _first_frame_x_limits(data)
    episode_id = int(data["episode_id"])
    for frame in range(len(data["frame_index"])):
        sample_index = int(data["global_start_index"]) + frame
        if sample_index < max_pose_samples:
            plot_pose_sample(
                data, frame, pose_dir / f"dataset_sample_{sample_index:06d}.png"
            )
    prediction = robot_pose_to_xy_yaw(data["prediction"][..., :4])
    target = robot_pose_to_xy_yaw(data["ground_truth"][..., :4])
    prefix = fork_dir / f"ep{episode_id:03d}"
    plot_pose_rollout_per_frame(
        prediction, target, f"{prefix}_pose_rollout_frames", episode_id
    )
    plot_pose_endpoint_alignment(
        prediction, target, f"{prefix}_pose_endpoint.png", episode_id
    )
    write_pose_summary(
        prediction, target, f"{prefix}_pose_summary.txt", episode_id
    )
