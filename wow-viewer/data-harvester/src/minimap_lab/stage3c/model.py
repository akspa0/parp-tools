"""Stage 3C TerrainRefinerUNet (13-channel SE-ResUNet) and Spectral-Norm Geometry PatchGAN."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from torch.nn.utils.parametrizations import spectral_norm

from minimap_lab.height_recovery import WOW_TILE_SIZE_YARDS

OUTER_CELL_SPACING_YARDS: float = WOW_TILE_SIZE_YARDS / 128.0


@dataclass(frozen=True)
class TerrainRefinerConfig:
    """Architecture hyperparameters for TerrainRefinerUNet."""

    in_channels: int = 13
    base_channels: int = 48
    levels: int = 4
    height_norm_yards: float = 100.0
    max_inner_dev_yards: float = 6.0


def _make_group_norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel gating block (spatial-size invariant)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.SiLU(inplace=False)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = nnf.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(self.act(self.fc1(w))))
        return x * w


class SEResidualConvBlock(nn.Module):
    """Residual double 3x3 convolution block with GroupNorm, SiLU, and SE gating."""

    def __init__(self, in_channels: int, out_channels: int, se_reduction: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_group_norm(out_channels)
        self.se = SEBlock(out_channels, reduction=se_reduction)
        self.act = nn.SiLU(inplace=False)
        self.skip: nn.Module = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.act(self.norm1(self.conv1(x)))
        h = self.se(self.norm2(self.conv2(h)))
        return self.act(h + residual)


class _SEDecoderStage(nn.Module):
    """Bilinear upsample + 3x3 conv + skip fusion SE-residual block."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.up_norm = _make_group_norm(out_channels)
        self.act = nn.SiLU(inplace=False)
        self.fuse = SEResidualConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        h = nnf.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        h = self.act(self.up_norm(self.up_conv(h)))
        return self.fuse(torch.cat([h, skip], dim=1))


class _ResidualHead(nn.Module):
    """Float32-safe 3x3 residual refinement + 1x1 projection head."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_group_norm(in_channels)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_group_norm(in_channels)
        self.act = nn.SiLU(inplace=False)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.act(self.norm2(self.conv2(h)) + x)
        return self.proj(h)


def assemble_height_257(outer_129: torch.Tensor, inner_dev_128: torch.Tensor) -> torch.Tensor:
    """Assemble dense ADT heightfield `(B, 1, 2*H_c + 1, 2*W_c + 1)` from outer and inner residual.

    For standard `(B, 1, 129, 129)` outer and `(B, 1, 128, 128)` inner residual:
      - even/even vertices = `outer_129`
      - odd/odd vertices = `avg4(outer_129) + inner_dev_128`
      - even/odd & odd/even vertices = midpoints of adjacent outer vertices
    Works identically on halo-padded grids (e.g. `193x193` + `192x192` -> `385x385`).
    """
    if outer_129.ndim != 4 or inner_dev_128.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors (B, 1, H_o, W_o) and (B, 1, H_i, W_i), got "
            f"{tuple(outer_129.shape)} and {tuple(inner_dev_128.shape)}"
        )
    bsz, ch, h_o, w_o = outer_129.shape
    h_i, w_i = inner_dev_128.shape[-2:]
    if h_i != h_o - 1 or w_i != w_o - 1:
        raise ValueError(
            f"Inner grid shape {(h_i, w_i)} must equal (H_o - 1, W_o - 1) = {(h_o - 1, w_o - 1)}"
        )

    outer = outer_129.float()
    inner_dev = inner_dev_128.float()

    avg4 = 0.25 * (
        outer[:, :, :-1, :-1]
        + outer[:, :, :-1, 1:]
        + outer[:, :, 1:, :-1]
        + outer[:, :, 1:, 1:]
    )
    inner_abs = avg4 + inner_dev
    mid_horiz = 0.5 * (outer[:, :, :, :-1] + outer[:, :, :, 1:])
    mid_vert = 0.5 * (outer[:, :, :-1, :] + outer[:, :, 1:, :])

    out = outer.new_empty((bsz, ch, 2 * h_i + 1, 2 * w_i + 1))
    out[:, :, 0::2, 0::2] = outer
    out[:, :, 1::2, 1::2] = inner_abs
    out[:, :, 0::2, 1::2] = mid_horiz
    out[:, :, 1::2, 0::2] = mid_vert
    return out


def extract_geometry_features(
    outer_129: torch.Tensor,
    inner_dev_128: torch.Tensor,
    ds: float = OUTER_CELL_SPACING_YARDS,
) -> torch.Tensor:
    """Compute 4 scale-invariant, DC-free geometry channels `(gx/ds, gy/ds, lap/ds, inner/ds)`.

    Output shape is `(B, 4, H_c, W_c)` aligned to the `128x128` outer cell lattice.
    """
    outer = outer_129.float()
    inner = inner_dev_128.float()
    inv_ds = 1.0 / float(ds)

    gx = (
        0.5
        * (
            (outer[:, :, :-1, 1:] - outer[:, :, :-1, :-1])
            + (outer[:, :, 1:, 1:] - outer[:, :, 1:, :-1])
        )
        * inv_ds
    )
    gy = (
        0.5
        * (
            (outer[:, :, 1:, :-1] - outer[:, :, :-1, :-1])
            + (outer[:, :, 1:, 1:] - outer[:, :, :-1, 1:])
        )
        * inv_ds
    )

    padded = nnf.pad(outer, (1, 1, 1, 1), mode="replicate")
    lap_outer = (
        padded[:, :, :-2, 1:-1]
        + padded[:, :, 2:, 1:-1]
        + padded[:, :, 1:-1, :-2]
        + padded[:, :, 1:-1, 2:]
        - 4.0 * outer
    ) * inv_ds
    lap_cell = 0.25 * (
        lap_outer[:, :, :-1, :-1]
        + lap_outer[:, :, :-1, 1:]
        + lap_outer[:, :, 1:, :-1]
        + lap_outer[:, :, 1:, 1:]
    )
    inner_norm = inner * inv_ds
    return torch.cat([gx, gy, lap_cell, inner_norm], dim=1)


class TerrainRefinerUNet(nn.Module):
    """13-channel SE-Residual U-Net predicting exact ADT outer/inner heightfields + normals."""

    def __init__(self, config: TerrainRefinerConfig | None = None) -> None:
        super().__init__()
        self.config = config or TerrainRefinerConfig()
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
            self.encoders.append(SEResidualConvBlock(in_ch, out_ch))
            self.downsamplers.append(
                nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False)
            )
            in_ch = out_ch

        self.bottleneck = SEResidualConvBlock(enc_channels[-1], bottleneck_channels)

        self.decoders = nn.ModuleList()
        dec_in = bottleneck_channels
        for skip_ch in reversed(enc_channels):
            self.decoders.append(_SEDecoderStage(dec_in, skip_ch, skip_ch))
            dec_in = skip_ch

        head_ch = enc_channels[0]
        self.outer_head = _ResidualHead(head_ch, 1)
        self.inner_head = _ResidualHead(head_ch, 1)
        self.normal_head = _ResidualHead(head_ch, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected input shape (B, {self.config.in_channels}, H, W), got {tuple(x.shape)}"
            )
        height_in, width_in = x.shape[-2:]
        divisor = 2 ** self.config.levels
        if height_in % divisor != 0 or width_in % divisor != 0:
            raise ValueError(
                f"Input spatial size {(height_in, width_in)} must be divisible by {divisor}"
            )

        skips: list[torch.Tensor] = []
        h = x
        for encoder, down in zip(self.encoders, self.downsamplers, strict=True):
            h = encoder(h)
            skips.append(h)
            h = down(h)

        h = self.bottleneck(h)

        for decoder, skip in zip(self.decoders, reversed(skips), strict=True):
            h = decoder(h, skip)

        # Keep all geometric output heads in float32 for CUDA fp16 AMP stability.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            h_f32 = h.float()
            x_f32 = x.float()

            outer_size = (height_in // 2 + 1, width_in // 2 + 1)
            inner_size = (height_in // 2, width_in // 2)

            h_outer_feat = nnf.interpolate(
                h_f32, size=outer_size, mode="bilinear", align_corners=True
            )
            outer_delta = self.outer_head(h_outer_feat)

            wdl_outer_norm = nnf.interpolate(
                x_f32[:, 3:4], size=outer_size, mode="bilinear", align_corners=True
            )
            has_wdl_outer = nnf.interpolate(
                x_f32[:, 6:7], size=outer_size, mode="bilinear", align_corners=True
            ).clamp(0.0, 1.0)

            outer_yards = (
                wdl_outer_norm * has_wdl_outer + outer_delta
            ) * float(self.config.height_norm_yards)

            h_inner_feat = nnf.interpolate(
                h_f32, size=inner_size, mode="bilinear", align_corners=False
            )
            inner_dev = float(self.config.max_inner_dev_yards) * torch.tanh(
                self.inner_head(h_inner_feat)
            )

            raw_normal = self.normal_head(h_f32)
            nx_ny = raw_normal[:, :2, :, :]
            nz = nnf.softplus(raw_normal[:, 2:3, :, :]) + 1e-3
            normal_256 = nnf.normalize(torch.cat([nx_ny, nz], dim=1), dim=1, eps=1e-6)

            height_257 = assemble_height_257(outer_yards, inner_dev)

        return {
            "outer_129": outer_yards,
            "inner_dev_128": inner_dev,
            "height_257": height_257,
            "normal_256": normal_256,
            "outer_delta": outer_delta,
        }


class TerrainGeometryDiscriminator(nn.Module):
    """Lightweight 4-layer Spectral-Norm PatchGAN judging local `(gx, gy, lap, inner_dev)`."""

    def __init__(self, in_channels: int = 4, base_channels: int = 32) -> None:
        super().__init__()
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            spectral_norm(nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            spectral_norm(nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            spectral_norm(nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            spectral_norm(nn.Conv2d(c3, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, geom_4ch: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=geom_4ch.device.type, enabled=False):
            return self.net(geom_4ch.float())
