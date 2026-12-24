"""Clean GroupNorm+SiLU residual U-Net for intrinsic minimap decomposition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as nnf


@dataclass(frozen=True)
class IntrinsicDecompConfig:
    """Architecture hyperparameters for IntrinsicDecompUNet."""

    in_channels: int = 3
    base_channels: int = 48
    levels: int = 4


def _make_group_norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ResidualConvBlock(nn.Module):
    """Residual double 3x3 convolution block using GroupNorm and SiLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_group_norm(out_channels)
        self.act = nn.SiLU(inplace=False)
        self.skip: nn.Module = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + residual)


class _DecoderStage(nn.Module):
    """Bilinear upsample + 3x3 conv + skip fusion residual block (no checkerboard artifacts)."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.up_norm = _make_group_norm(out_channels)
        self.act = nn.SiLU(inplace=False)
        self.fuse = ResidualConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        h = nnf.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        h = self.act(self.up_norm(self.up_conv(h)))
        return self.fuse(torch.cat([h, skip], dim=1))


class _PredictionHead(nn.Module):
    """Lightweight specialized 3x3 + 1x1 head off the final shared decoder features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_group_norm(in_channels)
        self.act = nn.SiLU(inplace=False)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(self.norm1(self.conv1(x))))


class IntrinsicDecompUNet(nn.Module):
    """Multi-head residual U-Net predicting albedo, shade, and upper-hemisphere normals."""

    def __init__(self, config: IntrinsicDecompConfig | None = None) -> None:
        super().__init__()
        self.config = config or IntrinsicDecompConfig()
        if self.config.levels < 1:
            raise ValueError(f"levels must be >= 1, got {self.config.levels}")
        if self.config.base_channels < 2:
            raise ValueError(f"base_channels must be >= 2, got {self.config.base_channels}")

        enc_channels = [
            self.config.base_channels * (2 ** min(i, 3))
            for i in range(self.config.levels)
        ]
        bottleneck_channels = self.config.base_channels * (2 ** min(self.config.levels, 3))

        self.encoders = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        in_ch = self.config.in_channels
        for out_ch in enc_channels:
            self.encoders.append(ResidualConvBlock(in_ch, out_ch))
            self.downsamplers.append(
                nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)
            )
            in_ch = out_ch

        self.bottleneck = ResidualConvBlock(enc_channels[-1], bottleneck_channels)

        self.decoders = nn.ModuleList()
        dec_in = bottleneck_channels
        for skip_ch in reversed(enc_channels):
            self.decoders.append(_DecoderStage(dec_in, skip_ch, skip_ch))
            dec_in = skip_ch

        head_ch = enc_channels[0]
        self.albedo_head = _PredictionHead(head_ch, 3)
        self.shade_head = _PredictionHead(head_ch, 1)
        self.normal_head = _PredictionHead(head_ch, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips: list[torch.Tensor] = []
        h = x
        for encoder, down in zip(self.encoders, self.downsamplers, strict=True):
            h = encoder(h)
            skips.append(h)
            h = down(h)

        h = self.bottleneck(h)

        for decoder, skip in zip(self.decoders, reversed(skips), strict=True):
            h = decoder(h, skip)

        # Run final head activations and normal unit-length normalization in float32
        # to avoid bf16 precision collapse in softplus / normalize backward.
        albedo_logits = self.albedo_head(h).float()
        shade_logits = self.shade_head(h).float()
        raw_normal = self.normal_head(h).float()

        albedo = torch.sigmoid(albedo_logits)
        shade = torch.sigmoid(shade_logits)

        nx_ny = raw_normal[:, :2, :, :]
        nz = nnf.softplus(raw_normal[:, 2:3, :, :]) + 1e-3
        normal = nnf.normalize(torch.cat([nx_ny, nz], dim=1), dim=1, eps=1e-6)

        return {
            "albedo": albedo,
            "shade": shade,
            "normal": normal,
        }
