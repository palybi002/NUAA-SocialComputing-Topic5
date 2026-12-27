"""
Custom lightweight thermal-aware PyTorch modules for PV-TinySeg-YOLO.
Includes:
  - ThermalCoordAtt: Dual Mean+Max Coordinate Attention + Local Thermal High-Pass Contrast Residual
    Designed specifically for UAV infrared PV panel arrays:
      1. Mean+Max directional H/W pooling captures orthogonal PV row/column structure without
         washing out tiny (<16x16 px) hotspot thermal peaks.
      2. Local 3x3 high-pass residual (x - AvgPool3x3(x)) explicitly enhances localized positive
         thermal anomalies relative to surrounding uniform solar cells.
      3. Uses pure tensor mean/amax/conv/avg_pool2d operations for 100% ONNX & TensorRT exportability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermalCoordAtt(nn.Module):
    """Lightweight Dual-Pooling Coordinate Attention with Local Thermal Contrast Residual."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = int(channels)
        mid_channels = max(8, self.channels // int(reduction))

        # Shared directional coordinate encoder
        self.conv_reduce = nn.Conv2d(self.channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU(inplace=True)

        self.conv_h = nn.Conv2d(mid_channels, self.channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_channels, self.channels, kernel_size=1, stride=1, padding=0)

        # Lightweight depthwise local thermal contrast branch (high-pass: x - local_mean)
        self.dw_contrast = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=3, stride=1, padding=1, groups=self.channels, bias=False),
            nn.BatchNorm2d(self.channels),
            nn.SiLU(inplace=True),
        )
        # Learnable gate initialized small so pretrained backbone features adapt smoothly
        self.gamma = nn.Parameter(torch.full((1, self.channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # Dual Mean + Max directional pooling along W -> (B, C, H, 1) and along H -> (B, C, 1, W)
        x_h = 0.5 * (x.mean(dim=3, keepdim=True) + x.amax(dim=3, keepdim=True))
        x_w = 0.5 * (x.mean(dim=2, keepdim=True) + x.amax(dim=2, keepdim=True)).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.act(self.bn(self.conv_reduce(y)))

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)  # (B, mid, 1, W)

        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        attended = x * a_h * a_w

        # Local thermal high-pass contrast enhancement
        local_bg = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        contrast = self.dw_contrast(x - local_bg)

        return attended + self.gamma * contrast


_REGISTERED = False


def register_custom_modules() -> None:
    """Register ThermalCoordAtt into Ultralytics module namespaces and torch safe globals."""
    global _REGISTERED
    if _REGISTERED:
        return

    import ultralytics.nn.modules as u_modules
    import ultralytics.nn.tasks as u_tasks

    setattr(u_modules, "ThermalCoordAtt", ThermalCoordAtt)
    setattr(u_tasks, "ThermalCoordAtt", ThermalCoordAtt)

    # Allow clean torch.load with weights_only=True in PyTorch >= 2.5 if needed
    if hasattr(torch.serialization, "add_safe_globals"):
        try:
            torch.serialization.add_safe_globals([ThermalCoordAtt])
        except Exception:
            pass

    _REGISTERED = True
