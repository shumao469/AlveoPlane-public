from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import normalize_torch


def _groups(channels: int) -> int:
    for g in (16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False)
        )

    def forward(self, x):
        identity = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.silu(x + identity)


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        )

    def forward(self, x):
        identity = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.silu(x + identity)


class Up3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.reduce = nn.Conv3d(in_ch, out_ch, 1)
        self.block = ConvBlock3D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        x = self.reduce(x)
        return self.block(torch.cat([x, skip], dim=1))


class Up2D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, out_ch, 1)
        self.block = ConvBlock2D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        return self.block(torch.cat([x, skip], dim=1))


class ToothDetector3D(nn.Module):
    """12-channel whole-CBCT heatmap detector and FDI numbering model."""

    def __init__(self, in_channels: int = 1, out_channels: int = 12, base: int = 16):
        super().__init__()
        self.e1 = ConvBlock3D(in_channels, base)
        self.e2 = ConvBlock3D(base, base * 2, stride=2)
        self.e3 = ConvBlock3D(base * 2, base * 4, stride=2)
        self.e4 = ConvBlock3D(base * 4, base * 8, stride=2)
        self.bottleneck = ConvBlock3D(base * 8, base * 12, stride=2)
        self.u4 = Up3D(base * 12, base * 8, base * 8)
        self.u3 = Up3D(base * 8, base * 4, base * 4)
        self.u2 = Up3D(base * 4, base * 2, base * 2)
        self.u1 = Up3D(base * 2, base, base)
        self.head = nn.Conv3d(base, out_channels, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        x = self.bottleneck(s4)
        x = self.u4(x, s4)
        x = self.u3(x, s3)
        x = self.u2(x, s2)
        x = self.u1(x, s1)
        return self.head(x)


class Encoder3D(nn.Module):
    def __init__(self, in_channels: int = 1, base: int = 24, embedding_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock3D(in_channels, base),
            ConvBlock3D(base, base * 2, stride=2),
            ConvBlock3D(base * 2, base * 4, stride=2),
            ConvBlock3D(base * 4, base * 8, stride=2),
            ConvBlock3D(base * 8, base * 12, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base * 12, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

    def forward(self, x):
        return self.fc(self.pool(self.net(x)))


class LPPlaneModel(nn.Module):
    """
    Partially supervised joint model:
      - L endpoints: two ordered points in normalized ROI coordinates.
      - P plane: sign-invariant unit normal and signed offset from ROI center.
    """

    def __init__(self, in_channels: int = 1, base: int = 24, embedding_dim: int = 256, max_offset_mm: float = 12.0):
        super().__init__()
        self.encoder = Encoder3D(in_channels, base, embedding_dim)
        self.l_head = nn.Linear(embedding_dim, 6)
        self.p_normal_head = nn.Linear(embedding_dim, 3)
        self.p_offset_head = nn.Linear(embedding_dim, 1)
        self.quality_head = nn.Linear(embedding_dim, 1)
        self.max_offset_mm = float(max_offset_mm)

    def forward(self, x):
        z = self.encoder(x)
        l = torch.tanh(self.l_head(z)).view(-1, 2, 3)
        n = normalize_torch(self.p_normal_head(z))
        offset = torch.tanh(self.p_offset_head(z).squeeze(-1)) * self.max_offset_mm
        quality = self.quality_head(z).squeeze(-1)
        return {
            "l_endpoints_norm": l,
            "p_normal_lps": n,
            "p_offset_mm": offset,
            "quality_logit": quality,
            "embedding": z,
        }


class DFMPRModel(nn.Module):
    """
    Three-plane 2.5D model.

    Input channels are P-delta, P, P+delta. Outputs:
      - four endpoint heatmaps: D-coronal, D-apical, F-coronal, F-apical
      - D/F presence logits
      - direct nonnegative D/F length estimates (auxiliary)
    """

    def __init__(self, in_channels: int = 3, base: int = 32):
        super().__init__()
        self.e1 = ConvBlock2D(in_channels, base)
        self.e2 = ConvBlock2D(base, base * 2, stride=2)
        self.e3 = ConvBlock2D(base * 2, base * 4, stride=2)
        self.e4 = ConvBlock2D(base * 4, base * 8, stride=2)
        self.b = ConvBlock2D(base * 8, base * 12, stride=2)
        self.u4 = Up2D(base * 12, base * 8, base * 8)
        self.u3 = Up2D(base * 8, base * 4, base * 4)
        self.u2 = Up2D(base * 4, base * 2, base * 2)
        self.u1 = Up2D(base * 2, base, base)
        self.endpoint_head = nn.Conv2d(base, 4, 1)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base * 12, base * 4),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.class_head = nn.Linear(base * 4, 2)
        self.length_head = nn.Linear(base * 4, 2)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        bottleneck = self.b(s4)
        y = self.u4(bottleneck, s4)
        y = self.u3(y, s3)
        y = self.u2(y, s2)
        y = self.u1(y, s1)
        endpoint_logits = self.endpoint_head(y)

        z = self.classifier(self.global_pool(bottleneck))
        class_logits = self.class_head(z)
        length_mm = F.softplus(self.length_head(z))
        return {
            "endpoint_logits": endpoint_logits,
            "class_logits": class_logits,
            "length_mm_aux": length_mm,
        }
