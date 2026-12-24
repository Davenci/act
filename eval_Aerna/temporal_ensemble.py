"""Blend overlapping ACT trajectory chunks in the current vehicle frame."""
import numpy as np


class TemporalEnsembler:
    def __init__(self, horizon, window, decay):
        if type(horizon) is not int or horizon < 2:
            raise ValueError("horizon must be an integer of at least two")
        if type(window) is not int or not 1 <= window <= horizon:
            raise ValueError("window must be between one and horizon")
        if type(decay) not in (int, float) or not 0 < decay <= 1:
            raise ValueError("decay must be in (0, 1]")
        self.horizon = horizon
        self.window = window
        self.decay = float(decay)
        self.history = []

    def reset(self):
        self.history.clear()

    def update(self, step, pose, prediction):
        step = int(step)
        pose = np.asarray(pose, dtype=np.float64)
        source = np.asarray(prediction)
        output_dtype = source.dtype
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError("Expected one finite vehicle pose [x, y, yaw]")
        if source.shape != (self.horizon, 7) or not np.isfinite(source).all():
            raise ValueError(f"Expected a finite trajectory of shape ({self.horizon}, 7)")
        if self.history and step != self.history[-1][0] + 1:
            raise ValueError("Temporal ensemble requires consecutive observations")
        source = source.astype(np.float64, copy=True)
        self.history.append((step, pose.copy(), source))
        self.history = self.history[-self.window:]
        output = np.empty_like(source)
        source_counts = []
        for horizon_index in range(self.horizon):
            position = np.zeros(2, dtype=np.float64)
            angle = np.zeros(2, dtype=np.float64)
            fork = np.zeros(3, dtype=np.float64)
            weight_sum = 0.0
            count = 0
            for old_step, old_pose, old_prediction in reversed(self.history):
                age = step - old_step
                old_index = horizon_index + age
                if old_index >= self.horizon:
                    continue
                aligned = self.align(old_prediction[old_index], old_pose, pose)
                weight = self.decay ** age
                position += weight * aligned[:2]
                angle += weight * aligned[2:4]
                fork += weight * aligned[4:]
                weight_sum += weight
                count += 1
            if count == 0 or weight_sum <= 0:
                raise ValueError("No aligned ACT prediction for a future step")
            angle_norm = np.linalg.norm(angle)
            if angle_norm <= 1e-12:
                raise ValueError("Temporal yaw average is undefined")
            output[horizon_index, :2] = position / weight_sum
            output[horizon_index, 2:4] = angle / angle_norm
            output[horizon_index, 4:] = fork / weight_sum
            source_counts.append(count)
        return output.astype(output_dtype, copy=False), source_counts

    @staticmethod
    def align(prediction, old_pose, current_pose):
        old_yaw, current_yaw = old_pose[2], current_pose[2]
        map_delta = current_pose[:2] - old_pose[:2]
        cos_old, sin_old = np.cos(old_yaw), np.sin(old_yaw)
        delta_x = cos_old * map_delta[0] + sin_old * map_delta[1]
        delta_y = -sin_old * map_delta[0] + cos_old * map_delta[1]
        yaw_delta = np.arctan2(np.sin(current_yaw - old_yaw), np.cos(current_yaw - old_yaw))
        relative = prediction[:2] - np.asarray([delta_x, delta_y])
        cos_delta, sin_delta = np.cos(yaw_delta), np.sin(yaw_delta)
        aligned = prediction.copy()
        aligned[0] = cos_delta * relative[0] + sin_delta * relative[1]
        aligned[1] = -sin_delta * relative[0] + cos_delta * relative[1]
        yaw = np.arctan2(prediction[2], prediction[3]) - yaw_delta
        aligned[2:4] = (np.sin(yaw), np.cos(yaw))
        return aligned
