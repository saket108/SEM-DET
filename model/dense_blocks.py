"""Shared convolutional blocks for DenseSeg / PRISM modules."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, max_groups: int = 32) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBNAct(nn.Module):
    """Conv2d + GroupNorm + GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self.norm = nn.GroupNorm(_group_count(out_channels), out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.conv(x)))


class DilatedContextBridge(nn.Module):
    """Multi-scale context bridge with lightweight dilated branches."""

    def __init__(self, channels: int, dilation_rates: tuple[int, int, int] = (1, 2, 3)) -> None:
        super().__init__()
        hidden = max(channels // 2, 16)
        self.proj_in = ConvBNAct(channels, hidden, kernel_size=1)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden, hidden, kernel_size=3, padding=rate, dilation=rate, groups=hidden, bias=False),
                    nn.GroupNorm(_group_count(hidden), hidden),
                    nn.GELU(),
                )
                for rate in dilation_rates
            ]
        )
        self.proj_out = ConvBNAct(hidden * len(dilation_rates), channels, kernel_size=1)
        self.res_scale = nn.Parameter(torch.full((channels, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj_in(x)
        y = torch.cat([branch(z) for branch in self.branches], dim=1)
        return x + self.res_scale * self.proj_out(y)


class SpatialChannelGate(nn.Module):
    """Joint spatial and channel gating for fused features."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = torch.sigmoid(self.channel_gate(x))
        mean_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        spatial = self.spatial_gate(torch.cat([mean_map, max_map], dim=1))
        return x * channel * spatial

