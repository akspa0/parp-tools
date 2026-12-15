"""Build a real donor ledger from the Spec 316 archive (T028).

Reads a real donor tile's ``height_257`` from the archive's plain-file Zarr v3 store and writes the
donor ledger JSON the ``plan-regions`` / ``development-rebuild`` verbs consume. The donor detail grid
is derived from the real terrain roughness (``detail_from_height``), not fabricated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from harvester.v316.plainfile import PlainZarrArray
from harvester.v317.detail import detail_from_height


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a real donor ledger from the Spec 316 archive")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--rev-id", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--tile-x", type=int, required=True)
    parser.add_argument("--tile-y", type=int, required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    array = PlainZarrArray(
        Path(args.archive) / "revisions" / args.rev_id / "signals" / args.map / "height_257"
    )
    height = np.asarray(array.read_prefix((args.tile_y, args.tile_x)), dtype=np.float32)
    if height.shape != (257, 257):
        raise SystemExit(f"height_257 shape {height.shape} != (257, 257)")
    grid = detail_from_height(height)
    ledger = {
        "donors": [
            {
                "build": args.build,
                "map": args.map,
                "tile_x": args.tile_x,
                "tile_y": args.tile_y,
                "detail": grid.tolist(),
                "height": height.tolist(),
            }
        ]
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(ledger), encoding="utf-8")
    print(
        json.dumps(
            {
                "donor": f"{args.map}/{args.tile_x}_{args.tile_y}",
                "height_min": float(height.min()),
                "height_max": float(height.max()),
                "detail_histogram": np.bincount(grid.ravel(), minlength=4).tolist(),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
