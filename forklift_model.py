"""Forklift ACT visual encoder, transformer and trajectory head."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent / "detr"))
import detr.models.backbone as backbone_module
from detr.models.backbone import build_backbone
from detr.models.detr_vae import build_transformer


class ForkliftACT(nn.Module):
    def __init__(self, hidden_dim=256, dim_feedforward=2048, *, input_channels=3):
        super().__init__()
        args = SimpleNamespace(
            hidden_dim=hidden_dim, lr_backbone=1e-5, masks=False,
            dilation=False, position_embedding="sine", backbone="resnet18",
            enc_layers=4, dec_layers=7, nheads=8,
            dim_feedforward=dim_feedforward, dropout=0.1, pre_norm=False,
        )
        backbone_module.is_main_process = lambda: False
        self.backbone = build_backbone(args)
        if input_channels not in (1, 2, 3):
            raise ValueError("input_channels must be 1 (depth), 2 (depth + mask) or 3 (RGB)")
        self.state_proj = nn.Linear(3, hidden_dim) if input_channels == 2 else None
        if input_channels != 3:
            self.backbone[0].body.conv1 = nn.Conv2d(input_channels, 64, 7, stride=2, padding=3, bias=False)
        self.input_proj = nn.Conv2d(self.backbone.num_channels, hidden_dim, 1)
        self.transformer = build_transformer(args)
        self.query_embed = nn.Embedding(16, hidden_dim)
        self.context = nn.Parameter(torch.zeros(2, hidden_dim))
        self.context_pos = nn.Embedding(2, hidden_dim)
        self.action_head = nn.Linear(hidden_dim, 7)

    def forward(self, image, state=None):
        features, positions = self.backbone(image)
        source = self.input_proj(features[0])
        context = self.context.unsqueeze(0).expand(image.shape[0], -1, -1)
        latent, proprio = context.unbind(1)
        if self.state_proj is not None:
            proprio = proprio + self.state_proj(state)
        hidden = self.transformer(
            source, None, self.query_embed.weight, positions[0], latent,
            proprio, self.context_pos.weight,
        )[0]
        return self.action_head(hidden)
