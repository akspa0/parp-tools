"""Spec 325 synthetic control: work backwards from minimap synthesis.

Generates synthetic heightfields + known baking law (Lambert hillshade x albedo, gain/ambient/
gamma, uint8 quantisation), then runs the trained Stage 2 Intrinsic Decomposer backwards on the
synthetic minimaps. Comparing synthetic recovery against real development recovery isolates
whether the gap is the inverse model or the forward baking law.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HARVESTER_SRC = Path(__file__).resolve().parents[1] / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HARVESTER_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v325_stage2_ceiling import DEFAULT_CHECKPOINT, load_stage2  # noqa: E402

from harvester.v50.terrain_lighting_torch import render_hillshade_torch  # noqa: E402
from harvester.v60.dxt1_parity import dxt1_encode_decode_rgb  # noqa: E402


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    x -= x.mean()
    y -= y.mean()
    d = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float((x @ y) / d) if d > 1e-12 else 0.0


def sun_vector(azimuth_deg: float, elevation_deg: float) -> torch.Tensor:
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    return torch.tensor(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=torch.float32
    )


def synthetic_heightfields(count: int, seed: int = 325) -> np.ndarray:
    """Generate (count, 1, 257, 257) yard-scale fBm + ridge heightfields."""
    rng = np.random.default_rng(seed)
    out = np.zeros((count, 1, 257, 257), dtype=np.float32)
    for i in range(count):
        field = np.zeros((257, 257), dtype=np.float32)
        amp = 120.0
        for freq in (2, 4, 8, 16, 32):
            small = rng.normal(size=(freq, freq)).astype(np.float32)
            up = torch.nn.functional.interpolate(
                torch.from_numpy(small)[None, None], size=(257, 257), mode="bicubic", align_corners=False
            )[0, 0].numpy()
            field += amp * up
            amp *= 0.5
        ridge = np.abs(field - np.median(field))
        out[i, 0] = 0.7 * field + 0.3 * ridge
    return out


def synthetic_albedos(count: int, seed: int = 326) -> np.ndarray:
    """Generate (count, 3, 256, 256) smooth earth/grass/rock albedo fields in [0.15, 0.85]."""
    rng = np.random.default_rng(seed)
    out = np.zeros((count, 3, 256, 256), dtype=np.float32)
    for i in range(count):
        base = rng.uniform(0.25, 0.65, size=(3, 1, 1)).astype(np.float32)
        noise = rng.normal(size=(3, 16, 16)).astype(np.float32)
        smooth = torch.nn.functional.interpolate(
            torch.from_numpy(noise)[None], size=(256, 256), mode="bilinear", align_corners=False
        )[0].numpy()
        out[i] = np.clip(base + 0.12 * smooth, 0.15, 0.85)
    return out


def run_control(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    count: int = 32,
    azimuth_deg: float = 217.0,
    elevation_deg: float = 39.5,
    gain: float = 0.82,
    ambient: float = 0.18,
    gamma: float = 0.93,
    apply_dxt1: bool = False,
    device_spec: str = "auto",
) -> dict[str, Any]:
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_stage2(checkpoint, device)
    heights = torch.from_numpy(synthetic_heightfields(count))
    albedos = torch.from_numpy(synthetic_albedos(count))
    light = sun_vector(azimuth_deg, elevation_deg)
    with torch.no_grad():
        lambert = render_hillshade_torch(heights, light)[:, :, :256, :256]
        shade = torch.clamp(gain * lambert + ambient, 0.0, 1.0) ** gamma
        rgb = torch.clamp(albedos * shade, 0.0, 1.0)
        rgb_u8 = torch.round(rgb * 255.0) / 255.0  # uint8 quantisation control
        if apply_dxt1:
            dxt1 = np.stack([
                dxt1_encode_decode_rgb(im.permute(1, 2, 0).numpy()).transpose(2, 0, 1)
                for im in rgb_u8
            ])
            rgb_u8 = torch.from_numpy(dxt1.astype(np.float32) / 255.0)
        pred = model(rgb_u8.to(device))["shade"].float().cpu()[:, 0]

    rows = []
    for i in range(count):
        rows.append({
            "index": i,
            "pred_vs_lambert": pearson(pred[i].numpy(), lambert[i, 0].numpy()),
            "pred_vs_baked_shade": pearson(pred[i].numpy(), shade[i, 0].numpy()),
            "albedo_vs_lambert": pearson(albedos[i].mean(dim=0).numpy(), lambert[i, 0].numpy()),
        })
    return {
        "count": count,
        "checkpoint": str(checkpoint),
        "device": str(device),
        "baking_law": {
            "azimuth_deg": azimuth_deg, "elevation_deg": elevation_deg,
            "gain": gain, "ambient": ambient, "gamma": gamma, "dxt1": apply_dxt1,
        },
        "pred_vs_lambert_mean": float(np.mean([r["pred_vs_lambert"] for r in rows])),
        "pred_vs_baked_shade_mean": float(np.mean([r["pred_vs_baked_shade"] for r in rows])),
        "per_tile": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--dxt1", action="store_true", help="Apply DXT1/BC1 block quantisation to the synthetic composite input")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    result = run_control(args.checkpoint, args.count, apply_dxt1=args.dxt1)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_tile"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
