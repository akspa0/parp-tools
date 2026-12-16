"""Discover native MCAL/MCLY swaths and match them to donor PAINT1 dumps (Spec 319 A3).

The primary signal is the lossless native 64x64 layer stack from the C#
``inspect adt native-paint-dump`` PAINT1 binary. There is no minimap gate, no
water special case and no zarr dependency. Zarr ``alpha_256`` and
``mcly_texture_ids`` are 16x16 downsampled and are NOT an acceptable primary
signal for this path; a clearly-labelled fallback is out of scope here.

This slice writes a ledger and a summary; it never writes a map or touches C#.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.native_swaths import (  # noqa: E402
    build_donor_paint_index,
    discover_native_swaths,
    load_native_paint,
    query_native_swath,
)

SIGNAL_SOURCE = "native-paint1-64x64-mcal-mcly"
TILE_RE = re.compile(r"(\d+)_(\d+)_paint\.bin$")

LEDGER_SCHEMA = pa.schema(
    [
        ("dev_tile_x", pa.int32()),
        ("dev_tile_y", pa.int32()),
        ("swath_signature", pa.string()),
        ("row_min", pa.int32()),
        ("col_min", pa.int32()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("chunk_count", pa.int32()),
        ("donor_tile", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("donor_chunk", pa.int32()),
        ("offset_row", pa.int32()),
        ("offset_col", pa.int32()),
        ("matched_chunks", pa.int32()),
        ("texture_agreement", pa.float32()),
        ("alpha_mae", pa.float32()),
        ("score", pa.float32()),
        ("signal_source", pa.string()),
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


def _dev_tiles(
    paint_dir: Path, tiles: set[tuple[int, int]] | None
) -> dict[tuple[int, int], Path]:
    """Discover dev tiles from ``<x>_<y>_paint.bin`` filename suffixes.

    The real dumps carry a ``development_`` prefix, so the discovered path is
    retained rather than reconstructed from the parsed coordinates.
    """
    found: dict[tuple[int, int], Path] = {}
    for path in sorted(paint_dir.glob("*_paint.bin")):
        match = TILE_RE.search(path.name)
        if match is None:
            continue
        tile = (int(match.group(1)), int(match.group(2)))
        if tiles is None or tile in tiles:
            found.setdefault(tile, path)
    return dict(sorted(found.items()))


def _row_sort_key(row: dict) -> tuple:
    return (
        row["dev_tile_y"],
        row["dev_tile_x"],
        -row["chunk_count"],
        row["swath_signature"],
        row["row_min"],
        row["col_min"],
        row["donor_tile"],
        row["offset_row"],
        row["offset_col"],
        row["donor_chunk"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-paint-dir", type=Path, required=True)
    parser.add_argument("--donor-paint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-chunks", type=int, default=4)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument(
        "--alpha-mae-tolerance",
        type=float,
        default=0.0,
        help="0 = exact lossless signature equality (default); >0 = documented seed-anchored "
        "tolerance: same texture-ID sequence and per-layer alpha MAE <= threshold",
    )
    parser.add_argument("--top", type=int, default=8, help="candidates per swath")
    parser.add_argument("--limit", type=int, default=0, help="cap dev tiles processed (0 = all)")
    parser.add_argument("--tiles", default=None, help="comma-separated x_y filter, or 'all'")
    args = parser.parse_args()

    donor_paths = sorted(args.donor_paint_dir.glob("*_paint.bin"))
    if not donor_paths:
        print(
            f"error: no *_paint.bin files in donor dir {args.donor_paint_dir}; "
            "dump donor ADTs with `inspect adt native-paint-dump` first "
            "(no zarr fallback on this native path)",
            file=sys.stderr,
        )
        return 2

    tile_filter = _parse_tiles(args.tiles)
    dev_tiles = _dev_tiles(args.dev_paint_dir, tile_filter)
    if args.limit > 0:
        dev_tiles = dict(list(dev_tiles.items())[: args.limit])

    donor_index = build_donor_paint_index(donor_paths)
    rows: list[dict] = []
    swaths_discovered = 0
    swaths_with_candidates = 0

    for (tile_x, tile_y), paint_path in dev_tiles.items():
        paint = load_native_paint(paint_path)
        swaths = discover_native_swaths(
            paint, args.min_chunks, alpha_mae_tolerance=args.alpha_mae_tolerance
        )
        swaths_discovered += len(swaths)
        for swath in swaths:
            candidates = query_native_swath(
                swath,
                donor_index,
                top=args.top,
                min_score=args.min_score,
                alpha_mae_tolerance=args.alpha_mae_tolerance,
            )
            if candidates:
                swaths_with_candidates += 1
            for candidate in candidates:
                rows.append(
                    {
                        "dev_tile_x": tile_x,
                        "dev_tile_y": tile_y,
                        "swath_signature": repr(swath.signature),
                        "row_min": swath.row_min,
                        "col_min": swath.col_min,
                        "width": swath.width,
                        "height": swath.height,
                        "chunk_count": swath.chunk_count,
                        "donor_tile": candidate.donor_tile,
                        "donor_tile_x": candidate.donor_tile_x,
                        "donor_tile_y": candidate.donor_tile_y,
                        "donor_chunk": candidate.donor_chunk,
                        "offset_row": candidate.offset_row,
                        "offset_col": candidate.offset_col,
                        "matched_chunks": candidate.matched_chunks,
                        "texture_agreement": float(candidate.texture_agreement),
                        "alpha_mae": float(candidate.alpha_mae),
                        "score": float(candidate.score),
                        "signal_source": SIGNAL_SOURCE,
                    }
                )

    rows.sort(key=_row_sort_key)
    args.out.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out / "native-swath-ledger.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=LEDGER_SCHEMA), ledger_path)

    donor_counts: dict[str, int] = {}
    for row in rows:
        donor = row["donor_tile"]
        donor_counts[donor] = donor_counts.get(donor, 0) + 1
    top_donor_maps = [
        {"donor_tile": donor, "rows": count}
        for donor, count in sorted(donor_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    summary = {
        "config": {
            "dev_paint_dir": str(args.dev_paint_dir),
            "donor_paint_dir": str(args.donor_paint_dir),
            "min_chunks": args.min_chunks,
            "min_score": args.min_score,
            "alpha_mae_tolerance": args.alpha_mae_tolerance,
            "match_mode": (
                "exact-lossless-signature"
                if args.alpha_mae_tolerance <= 0.0
                else "seed-anchored-texture-id-and-alpha-mae-tolerance"
            ),
            "top": args.top,
            "limit": args.limit,
            "tiles": args.tiles,
        },
        "dev_tiles": len(dev_tiles),
        "swaths_discovered": swaths_discovered,
        "swaths_with_candidates": swaths_with_candidates,
        "candidate_rows": len(rows),
        "top_donor_maps": top_donor_maps,
        "top_candidates": rows[:10],
        "signal_source": SIGNAL_SOURCE,
    }
    (args.out / "native-swath-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"native-swath-match: dev_tiles={len(dev_tiles)} swaths={swaths_discovered} "
        f"candidates={len(rows)} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
