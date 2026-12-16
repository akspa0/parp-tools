#!/usr/bin/env python3
"""Deterministic photometric inversion for one or more tiles (amendment 2026-12-15).

No neural network, no training, no depth regeneration. Uses the known
differentiable hillshade forward model + WDL anchors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from harvester.v318.albedo import divide_albedo, mccv_luma_from_npy
from harvester.v318.inversion import clean_minimap_luma, infer_lighting, invert_shading
from harvester.v318.lighting import load_lighting_match


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimap", required=True, type=Path)
    parser.add_argument("--tile-inventory", required=True, type=Path,
                        help="tile-inventory-all.json with wdlOuter17/wdlInner16")
    parser.add_argument("--tile", required=True, help="x_y")
    parser.add_argument("--object-mask", type=Path, default=None)
    parser.add_argument("--mccv", type=Path, default=None,
                        help="257x257 MCCV RGB dump from 'inspect adt mccv-dump'; albedo is divided out")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--tv-weight", type=float, default=0.002)
    parser.add_argument("--fan-weight", type=float, default=0.0,
                        help="WDL-fan attraction; raises smoothness, lowers photometric fit")
    parser.add_argument("--shape-weight", type=float, default=0.0,
                        help="scale-invariant shading-pattern weight (ignores albedo brightness)")
    parser.add_argument("--azimuth", type=float, default=45.0)
    parser.add_argument("--elevation", type=float, default=45.0)
    parser.add_argument("--infer-lighting", action="store_true",
                        help="grid-search azimuth/elevation before the final inversion")
    parser.add_argument("--lighting-json", type=Path, default=None,
                        help="C# 'inspect adt lighting-match' JSON; overrides --infer-lighting")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    tx, ty = (int(v) for v in args.tile.split("_"))
    inventory = json.loads(args.tile_inventory.read_text(encoding="utf-8"))
    row = next(
        (r for r in inventory["tiles"] if int(r["tileX"]) == tx and int(r["tileY"]) == ty), None
    )
    if row is None:
        raise SystemExit(f"tile {args.tile} not in tile inventory")
    outer = np.asarray(row["wdlOuter17"], dtype=np.float64).reshape(17, 17)
    inner = np.asarray(row["wdlInner16"], dtype=np.float64).reshape(16, 16)
    rgb = np.asarray(Image.open(args.minimap).convert("RGB"), dtype=np.float32)
    obj = None
    if args.object_mask is not None and args.object_mask.exists():
        obj = np.asarray(Image.open(args.object_mask).convert("L")) > 127
    target = clean_minimap_luma(rgb, object_mask=obj)
    albedo_status = "none"
    if args.mccv is not None:
        mccv = mccv_luma_from_npy(args.mccv)
        if mccv is not None:
            target = divide_albedo(target, mccv)
            albedo_status = "mccv"
    az, el = args.azimuth, args.elevation
    lighting_source = "fixed"
    if args.lighting_json is not None:
        match = load_lighting_match(args.lighting_json)
        az, el = match.azimuth_deg, match.elevation_deg
        lighting_source = f"lighting_json:{match.source}"
    elif args.infer_lighting:
        choice = infer_lighting(
            target, outer, inner, fan_weight=args.fan_weight, device=args.device
        )
        az, el = choice.azimuth_deg, choice.elevation_deg
        lighting_source = "inferred_grid"
    result = invert_shading(
        target, outer, inner,
        azimuth_deg=az, elevation_deg=el,
        iterations=args.iterations, tv_weight=args.tv_weight,
        fan_weight=args.fan_weight, shape_weight=args.shape_weight, device=args.device,
    )
    record = {
        "tile": args.tile,
        "photometric_mae": result.photometric_mae,
        "converged": result.converged,
        "iterations": result.iterations,
        "lighting": result.lighting,
        "lighting_source": lighting_source,
        "albedo_status": albedo_status,
    }
    if args.apply:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out,
            height_257=np.ascontiguousarray(result.height_257, dtype="<f4"),
        )
        args.out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
