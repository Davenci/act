"""Load the RGB Forklift ACT network and its training statistics without importing trainers."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from forklift_model import ForkliftACT


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    target_mean: np.ndarray
    target_std: np.ndarray
    device: torch.device


def load_model(checkpoint_path: Path, device: torch.device | str) -> tuple[ModelBundle, int]:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    shape = (checkpoint['image_size'], checkpoint['horizon'], checkpoint['output_dim'])
    if shape != (224, 16, 7):
        raise ValueError(f'Expected RGB 224, horizon 16 and 7 outputs, got {shape}')
    mean = np.asarray(checkpoint['target_mean'], dtype=np.float32)
    std = np.asarray(checkpoint['target_std'], dtype=np.float32)
    if any(v.shape != (7,) or not np.isfinite(v).all() for v in (mean, std)) or (std <= 0).any():
        raise ValueError('Expected seven finite means and seven positive finite standard deviations')
    target = torch.device(device)
    model = ForkliftACT()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(target).eval()
    return ModelBundle(model, mean, std, target), int(checkpoint['steps'])


@torch.inference_mode()
def predict(bundle: ModelBundle, sampled: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(sampled).permute(0, 3, 1, 2).to(bundle.device, torch.float32)
    prediction = bundle.model(tensor / 255).cpu().numpy() * bundle.target_std + bundle.target_mean
    if prediction.shape != (1, 16, 7) or not np.isfinite(prediction).all():
        raise ValueError('Expected one finite ACT trajectory with shape (1, 16, 7)')
    return prediction.astype(np.float32, copy=False)
