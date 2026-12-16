"""Discover alpha-guided swaths and match them to the Spec 318 alpha atlas (Spec 319 A2).

Alpha is the primary signal: contiguous multi-chunk blocks of one alpha
signature are discovered in each development tile's alpha dump, then queried
against the cross-era alpha paste atlas at one constant chunk offset. The
minimap crop correlation is a cross-check gate, not the driver. This slice
writes a ledger and a summary; it never writes a map or touches the C# writer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.swaths import (  # noqa: E402
    alpha_key_grid,
    discover_swaths,
    load_dev_alpha_grid,
    load_dev_minimap,
    load_donor_minimap,
    minimap_crop_corr,
    query_swath,
)

TILE_RE = re.compile(r"development_(\d+)_(\d+)(?:_tex0)?_alpha\.bin$")

LEDGER_SCHEMA = pa.schema(
    [
        ("dev_tile_x", pa.int32()),
        ("dev_tile_y", pa.int32()),
        ("swath_key", pa.string()),
        ("row_min", pa.int32()),
        ("col_min", pa.int32()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("chunk_count", pa.int32()),
        ("donor_build_id", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("donor_block_id", pa.string()),
        ("donor_row_min", pa.int32()),
        ("donor_col_min", pa.int32()),
        ("offset_row", pa.int32()),
        ("offset_col", pa.int32()),
        ("matched_chunks", pa.int32()),
        ("alpha_score", pa.float32()),
        ("rarity", pa.float32()),
        ("minimap_corr", pa.float32()),
        ("verdict", pa.string()),
    ]
)


def _parse_tiles(spec: str | None) -> set[tuple[int, int]] | None:
    """Parse a comma-separated ``x_y`` filter; ``None`` means no filter."""
    if not spec or spec.strip().lower() == "all":
        return None
    tiles: set[tuple[int, int]] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split("_")
        if len(parts) != 2:
            raise ValueError(f"bad --tiles token {token!r}; expected x_y")
        tiles.add((int(parts[0]), int(parts[1])))
    return tiles


def _dev_tiles(alpha_dir: Path, tiles: set[tuple[int, int]] | None) -> list[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    for path in sorted(alpha_dir.glob("development_*_alpha.bin")):
        match = TILE_RE.search(path.name)
        if match is None:
            continue
        tile = (int(match.group(1)), int(match.group(2)))
        if tiles is None or tile in tiles:
            found.add(tile)
    return sorted(found)


def _row_sort_key(row: dict) -> tuple:
    return (
        row["dev_tile_y"],
        row["dev_tile_x"],
        -row["chunk_count"],
        row["swath_key"],
        row["row_min"],
        row["col_min"],
        row["donor_build_id"],
        row["donor_map"],
        row["donor_tile_x"],
        row["donor_tile_y"],
        row["offset_row"],
        row["offset_col"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-alpha-dir", type=Path, required=True)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--minimap-dir", type=Path, required=True)
    parser.add_argument("--donor-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-chunks", type=int, default=4)
    parser.add_argument("--min-corr", type=float, default=0.5)
    parser.add_argument("--tiles", default=None, help="comma-separated x_y filter, or 'all'")
    parser.add_argument("--top", type=int, default=8, help="candidates per swath")
    parser.add_argument("--archive", type=Path, default=None, help="zarr archive for 0.5.3 minimaps")
    parser.add_argument("--limit", type=int, default=0, help="cap tiles processed (0 = all)")
    args = parser.parse_args()

    tile_filter = _parse_tiles(args.tiles)
    dev_tiles = _dev_tiles(args.dev_alpha_dir, tile_filter)
    if args.limit > 0:
        dev_tiles = dev_tiles[: args.limit]

    dev_minimaps: dict[tuple[int, int], np.ndarray | None] = {}
    donor_minimaps: dict[tuple[str, str, int, int], np.ndarray | None] = {}
    rows: list[dict] = []
    swaths_discovered = 0
    swaths_with_candidates = 0

    for tile_x, tile_y in dev_tiles:
        alpha_path = None
        for pattern in (
            f"development_{tile_x}_{tile_y}_tex0_alpha.bin",
            f"development_{tile_x}_{tile_y}_alpha.bin",
        ):
            candidate = args.dev_alpha_dir / pattern
            if candidate.exists():
                alpha_path = candidate
                break
        if alpha_path is None:
            continue
        grid = load_dev_alpha_grid(alpha_path)
        swaths = discover_swaths(alpha_key_grid(grid), args.min_chunks)
        swaths_discovered += len(swaths)
        if not swaths:
            continue
        if (tile_x, tile_y) not in dev_minimaps:
            dev_minimaps[(tile_x, tile_y)] = load_dev_minimap(args.minimap_dir, tile_x, tile_y)
        dev_minimap = dev_minimaps[(tile_x, tile_y)]

        for swath in swaths:
            candidates = query_swath(swath, args.atlas_dir, top=args.top)
            if candidates:
                swaths_with_candidates += 1
            for candidate in candidates:
                donor_key = (candidate.build_id, candidate.map, candidate.tile_x, candidate.tile_y)
                if donor_key not in donor_minimaps:
                    donor_minimaps[donor_key] = load_donor_minimap(
                        args.donor_root,
                        candidate.build_id,
                        candidate.map,
                        candidate.tile_x,
                        candidate.tile_y,
                        archive=args.archive,
                    )
                donor_minimap = donor_minimaps[donor_key]
                if dev_minimap is None or donor_minimap is None:
                    corr = 0.0
                    verdict = "no_minimap"
                else:
                    corr = minimap_crop_corr(
                        dev_minimap,
                        donor_minimap,
                        swath.rect,
                        (candidate.offset_row, candidate.offset_col),
                    )
                    verdict = "verified" if corr >= args.min_corr else "below_minimap"
                rows.append(
                    {
                        "dev_tile_x": tile_x,
                        "dev_tile_y": tile_y,
                        "swath_key": swath.key,
                        "row_min": swath.row_min,
                        "col_min": swath.col_min,
                        "width": swath.width,
                        "height": swath.height,
                        "chunk_count": swath.chunk_count,
                        "donor_build_id": candidate.build_id,
                        "donor_map": candidate.map,
                        "donor_tile_x": candidate.tile_x,
                        "donor_tile_y": candidate.tile_y,
                        "donor_block_id": candidate.block_id,
                        "donor_row_min": candidate.row_min,
                        "donor_col_min": candidate.col_min,
                        "offset_row": candidate.offset_row,
                        "offset_col": candidate.offset_col,
                        "matched_chunks": candidate.matched_chunks,
                        "alpha_score": float(candidate.alpha_score),
                        "rarity": float(candidate.rarity),
                        "minimap_corr": float(corr),
                        "verdict": verdict,
                    }
                )

    rows.sort(key=_row_sort_key)
    args.out.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out / "swath-ledger.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=LEDGER_SCHEMA), ledger_path)

    passing = [row for row in rows if row["verdict"] == "verified"]
    donor_counts: dict[str, int] = {}
    for row in passing:
        donor_counts[row["donor_map"]] = donor_counts.get(row["donor_map"], 0) + 1
    top_donor_maps = [
        {"map": name, "verified_rows": count}
        for name, count in sorted(donor_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    summary = {
        "spec": "319-northrend-prealpha-remix",
        "task": "A2 alpha-mask-guided swath discovery (first slice)",
        "min_chunks": args.min_chunks,
        "min_corr": args.min_corr,
        "tiles_processed": len(dev_tiles),
        "swaths_discovered": swaths_discovered,
        "swaths_with_candidates": swaths_with_candidates,
        "candidate_rows": len(rows),
        "candidates_passing_gate": len(passing),
        "distinct_donor_maps": len(donor_counts),
        "top_donor_maps": top_donor_maps,
        "ledger": str(ledger_path),
    }
    (args.out / "swath-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "top_donor_maps"}, indent=2))
    print("top donor maps (verified rows):")
    for entry in top_donor_maps[:10]:
        print(f"  {entry['map']}: {entry['verified_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
