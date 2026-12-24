"""Stage 1 Canonicalizer U-Net (I_real -> I_clean, M_obj, M_water) for Spec 326."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from minimap_lab.model import ResidualConvBlock, _DecoderStage, _PredictionHead


@dataclass(frozen=True)
class CanonicalizerConfig:
    """Architecture hyperparameters for CanonicalizerUNet."""

    in_channels: int = 3
    base_channels: int = 48
    levels: int = 4


class CanonicalizerUNet(nn.Module):
    """Multi-head residual U-Net predicting de-objected clean minimap and object/water logits."""

    def __init__(self, config: CanonicalizerConfig | None = None) -> None:
        super().__init__()
        self.config = config or CanonicalizerConfig()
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
        self.clean_head = _PredictionHead(head_ch, 3)
        self.obj_head = _PredictionHead(head_ch, 1)
        self.water_head = _PredictionHead(head_ch, 1)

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

        # Keep head outputs in float32 for numerical stability under AMP.
        clean = torch.sigmoid(self.clean_head(h).float())
        obj_logits = self.obj_head(h).float()
        water_logits = self.water_head(h).float()

        return {
            "clean": clean,
            "obj_logits": obj_logits,
            "water_logits": water_logits,
        }
