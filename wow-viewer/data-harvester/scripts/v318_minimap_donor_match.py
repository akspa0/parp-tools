"""Tile-level minimap match: development minimaps vs 3.3.5 donor minimaps (Spec 318).

DISCOVERY (2026-12-16): the development map contains whole tiles copied from the
donor maps with the minimap copied along (corr up to 0.997 at 32x32 RGB). Matches
form contiguous runs with a constant per-region offset, e.g.
dev(36,43..45) = Northrend(29,24..26) + (7,19). The minimap match therefore
identifies the donor tile AND the region offset, which drives a whole-tile
terrain transfer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402

TILE_RE = re.compile(r"(\w+)_(\d+)_(\d+)\.png$")

MATCH_SCHEMA = pa.schema(
    [
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("rank", pa.int32()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("corr", pa.float32()),
        ("offset_x", pa.int32()),
        ("offset_y", pa.int32()),
    ]
)

REGION_SCHEMA = pa.schema(
    [
        ("donor_map", pa.string()),
        ("offset_x", pa.int32()),
        ("offset_y", pa.int32()),
        ("tiles", pa.int64()),
        ("mean_corr", pa.float32()),
        ("min_corr", pa.float32()),
        ("members", pa.list_(pa.string())),
    ]
)


def load(path: Path, size: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (32x32 RGB image, normalised vector) or None for degenerate tiles."""
    full = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    if full.mean() < 20 or full.std() < 15:
        return None
    if len(np.unique(full.reshape(-1, 3), axis=0)) < 64:
        return None
    image = np.asarray(Image.open(path).convert("RGB").resize((size, size)), dtype=np.float32)
    flat = image.reshape(-1).astype(np.float64)
    flat = flat - flat.mean()
    norm = np.linalg.norm(flat)
    if norm <= 0:
        return None
    return image, flat / norm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimap-dir", type=Path, required=True)
    parser.add_argument("--donor-dirs", required=True, help="comma-separated donor minimap dirs")
    parser.add_argument("--zarr-archive", type=Path, default=None)
    parser.add_argument("--zarr-rev-ids", default="", help="comma-separated revision ids with minimap_rgb")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--min-corr", type=float, default=0.8)
    args = parser.parse_args()

    dev: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for path in sorted(args.minimap_dir.glob("development_*.png")):
        match = TILE_RE.search(path.name)
        if not match:
            continue
        loaded = load(path, args.size)
        if loaded is not None:
            dev[(int(match.group(2)), int(match.group(3)))] = loaded
    print(f"development minimaps usable: {len(dev)}")

    donor: dict[tuple[str, int, int], np.ndarray] = {}
    for dir_text in args.donor_dirs.split(","):
        donor_dir = Path(dir_text.strip())
        map_name = donor_dir.name
        for path in sorted(donor_dir.glob("*.png")):
            match = TILE_RE.search(path.name)
            if not match:
                continue
            loaded = load(path, args.size)
            if loaded is not None:
                donor[(map_name, int(match.group(2)), int(match.group(3)))] = loaded[1]
    # Additional donor coverage from the zarr archives (e.g. 0.5.3 minimap_rgb).
    if args.zarr_archive is not None and args.zarr_rev_ids:
        archive = args.zarr_archive.resolve()
        for rev_id in [r.strip() for r in args.zarr_rev_ids.split(",") if r.strip()]:
            signals_root = archive / "revisions" / rev_id / "signals"
            if not signals_root.exists():
                continue
            for map_dir in sorted(signals_root.iterdir()):
                if not map_dir.is_dir():
                    continue
                kind_dir = map_dir / "minimap_rgb" / "c"
                if not kind_dir.exists():
                    continue
                for y_dir in kind_dir.iterdir():
                    if not y_dir.is_dir() or not y_dir.name.isdigit():
                        continue
                    for x_dir in y_dir.iterdir():
                        if not x_dir.is_dir() or not x_dir.name.isdigit():
                            continue
                        tile_x, tile_y = int(x_dir.name), int(y_dir.name)
                        signal = _read_signal(
                            archive, rev_id, map_dir.name, "minimap_rgb", tile_x, tile_y
                        )
                        if signal is None:
                            continue
                        image = np.asarray(signal, dtype=np.float32)
                        if image.mean() < 20 or image.std() < 15:
                            continue
                        if len(np.unique(image.reshape(-1, 3), axis=0)) < 64:
                            continue
                        small = np.asarray(
                            Image.fromarray(image.astype(np.uint8)).resize(
                                (args.size, args.size)
                            ),
                            dtype=np.float32,
                        )
                        flat = small.reshape(-1).astype(np.float64)
                        flat = flat - flat.mean()
                        norm = np.linalg.norm(flat)
                        if norm <= 0:
                            continue
                        donor[(f"{map_dir.name}@{rev_id[:8]}", tile_x, tile_y)] = flat / norm
    print(f"donor minimaps usable: {len(donor)}")
    donor_keys = list(donor.keys())
    matrix = np.stack([donor[key] for key in donor_keys])

    rows: list[dict] = []
    offset_clusters: dict[tuple[str, int, int], list[tuple[int, int, float]]] = defaultdict(list)
    for (tile_x, tile_y), (_image, vec) in sorted(dev.items()):
        corrs = matrix @ vec
        order = np.argsort(-corrs)[: args.top]
        for rank, index in enumerate(order, start=1):
            dmap, dx, dy = donor_keys[int(index)]
            corr = float(corrs[int(index)])
            if rank == 1 and corr >= args.min_corr:
                offset_clusters[(dmap, tile_x - dx, tile_y - dy)].append(
                    (tile_x, tile_y, corr)
                )
            rows.append(
                {
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "rank": rank,
                    "donor_map": dmap,
                    "donor_tile_x": dx,
                    "donor_tile_y": dy,
                    "corr": corr,
                    "offset_x": tile_x - dx,
                    "offset_y": tile_y - dy,
                }
            )

    region_rows: list[dict] = []
    for (dmap, ox, oy), members in offset_clusters.items():
        if len(members) < 2:
            continue
        corrs = [c for _, _, c in members]
        region_rows.append(
            {
                "donor_map": dmap,
                "offset_x": ox,
                "offset_y": oy,
                "tiles": len(members),
                "mean_corr": float(np.mean(corrs)),
                "min_corr": float(np.min(corrs)),
                "members": [f"{x}_{y}" for x, y, _ in sorted(members)],
            }
        )
    region_rows.sort(key=lambda row: (-row["tiles"], -row["mean_corr"]))

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=MATCH_SCHEMA), args.out / "minimap-donor-match.parquet")
    pq.write_table(pa.Table.from_pylist(region_rows, schema=REGION_SCHEMA), args.out / "minimap-donor-regions.parquet")
    strong = [row for row in rows if row["rank"] == 1 and row["corr"] >= args.min_corr]
    summary = {
        "development_usable": len(dev),
        "donor_usable": len(donor),
        "strong_matches": len(strong),
        "regions": len(region_rows),
        "top_regions": region_rows[:15],
        "top_matches": sorted(strong, key=lambda row: -row["corr"])[:20],
    }
    (args.out / "minimap-donor-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"strong matches (corr>={args.min_corr}): {len(strong)}")
    print("top regions (donor map + constant offset):")
    for row in region_rows[:15]:
        print(
            f"  {row['donor_map']} offset=({row['offset_x']},{row['offset_y']}) "
            f"tiles={row['tiles']} corr={row['mean_corr']:.3f}..{row['min_corr']:.3f} "
            f"members={row['members'][:6]}{'...' if row['tiles'] > 6 else ''}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
