"""RGB contract shared by the inference service and the observation recorder."""
import numpy as np

protocol = 'act.near_slot.rgb480x640.nearest224.odom.v2'


def sample_rgb(images):
    # Nearest-neighbor 480x640 -> 448x448 then even samples -> 224x224.
    if images.shape[1:] != (480, 640, 3) or images.dtype != np.uint8:
        raise ValueError('Expected Arena front camera in RGB24')
    rows = np.arange(224) * 480 // 224
    cols = np.arange(224) * 640 // 224
    return np.ascontiguousarray(images[:, rows[:, None], cols[None, :]])
