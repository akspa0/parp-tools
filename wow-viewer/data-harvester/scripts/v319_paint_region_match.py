"""Match dev painted regions against the whole-corpus alpha index (Spec 319 A6).

The unit is the painted region (4-connected component of painted chunks), not a
fixed 4x4 window. The score is masked (only the painted footprint contributes),
so shared zeros never dominate. The index is the whole corpus (zarr
``alpha_256``), coarse per-chunk descriptors + offset consensus, then masked
verification. This slice writes a ledger and a summary; it never writes a map
or touches C#.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.native_swaths import load_native_paint  # noqa: E402
from harvester.v319.paint_regions import (  # noqa: E402
    DEFAULT_DENSITY_RATIO,
    DEFAULT_MAX_MASKED_MAE,
    DEFAULT_MIN_CONSENSUS,
    DEFAULT_MIN_MASK_IOU,
    DEFAULT_MIN_MASKED_CORR,
    DEFAULT_PAINT_THRESHOLD,
    DEFAULT_TOP_K,
    PAINT_REGION_SIGNAL_SOURCE,
    build_donor_coarse_index,
    discover_paint_regions,
    match_region,
)

LEDGER_SCHEMA = pa.schema(
    [
        ("dev_tile_x", pa.int32()),
        ("dev_tile_y", pa.int32()),
        ("dev_row_min", pa.int32()),
        ("dev_col_min", pa.int32()),
        ("dev_height", pa.int32()),
        ("dev_width", pa.int32()),
        ("dev_chunk_count", pa.int32()),
        ("donor_build", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("offset_row", pa.int32()),
        ("offset_col", pa.int32()),
        ("consensus_chunks", pa.int32()),
        ("masked_mae", pa.float32()),
        ("masked_corr", pa.float32()),
        ("mask_iou", pa.float32()),
        ("density_ratio", pa.float32()),
        ("score", pa.float32()),
        ("donor_count", pa.int32()),
        ("distinctive", pa.bool_()),
        ("rank_score", pa.float32()),
        ("signal_source", pa.string()),
        ("donor_source", pa.string()),
        ("same_coordinate", pa.bool_()),
    ]
)


def _row_sort_key(row: dict) -> tuple:
    return (
        -int(row.get("same_coordinate", False)),
        -int(row["distinctive"]),
        -float(row["rank_score"]),
        -float(row["score"]),
        -int(row["consensus_chunks"]),
        float(row["masked_mae"]),
        int(row["dev_tile_x"]),
        int(row["dev_tile_y"]),
        int(row["dev_row_min"]),
        int(row["dev_col_min"]),
        str(row["donor_build"]),
        str(row["donor_map"]),
        int(row["donor_tile_x"]),
        int(row["donor_tile_y"]),
        int(row["offset_row"]),
        int(row["offset_col"]),
    )


def _parse_tiles(text: str | None) -> set[tuple[int, int]] | None:
    if not text:
        return None
    tiles: set[tuple[int, int]] = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        x_text, _, y_text = token.partition("_")
        tiles.add((int(x_text), int(y_text)))
    return tiles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-paint-dir", type=Path, required=True)
    parser.add_argument("--donor-paint-dir", type=Path, default=None)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--builds", default="3_0_1_8303,0_5_3_3368")
    parser.add_argument("--maps", default="", help="comma-separated donor maps (empty = all)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-consensus", type=int, default=DEFAULT_MIN_CONSENSUS)
    parser.add_argument("--min-mask-iou", type=float, default=DEFAULT_MIN_MASK_IOU)
    parser.add_argument("--min-masked-corr", type=float, default=DEFAULT_MIN_MASKED_CORR)
    parser.add_argument("--max-masked-mae", type=float, default=DEFAULT_MAX_MASKED_MAE)
    parser.add_argument("--paint-threshold", type=float, default=DEFAULT_PAINT_THRESHOLD)
    parser.add_argument("--top", type=int, default=8, help="candidates per dev region")
    parser.add_argument("--limit", type=int, default=0, help="cap dev tiles processed (0 = all)")
    parser.add_argument("--tiles", default="", help="comma-separated dev x_y tokens")
    args = parser.parse_args()

    builds = [token.strip() for token in args.builds.split(",") if token.strip()]
    maps = [token.strip() for token in args.maps.split(",") if token.strip()] or None
    tile_filter = _parse_tiles(args.tiles)

    dev_paths = sorted(args.dev_paint_dir.glob("*_paint.bin"))
    if tile_filter is not None:
        dev_paths = [
            path
            for path in dev_paths
            if tuple(int(part) for part in path.stem.replace("_paint", "").split("_")[-2:])
            in tile_filter
        ]
    if args.limit > 0:
        dev_paths = dev_paths[: args.limit]
    if not dev_paths:
        print(f"error: no dev paint files in {args.dev_paint_dir}", file=sys.stderr)
        return 2

    print(f"paint-region-match: building coarse index builds={builds} maps={maps or 'all'}", file=sys.stderr)
    index = build_donor_coarse_index(
        args.archive,
        builds,
        maps,
        threshold=args.paint_threshold,
    )
    print(f"paint-region-match: coarse index rows={len(index)}", file=sys.stderr)

    rows: list[dict] = []
    regions_total = 0
    regions_matched = 0
    dev_tiles_read = 0
    for path in dev_paths:
        try:
            paint = load_native_paint(path)
        except (ValueError, OSError) as exc:
            print(f"warning: skipping malformed dev paint {path}: {exc}", file=sys.stderr)
            continue
        dev_tiles_read += 1
        regions = discover_paint_regions(paint, paint_threshold=args.paint_threshold)
        regions_total += len(regions)
        for region in regions:
            candidates = match_region(
                region,
                paint,
                index,
                args.archive,
                top_k=args.top_k,
                min_consensus=args.min_consensus,
                min_mask_iou=args.min_mask_iou,
                min_masked_corr=args.min_masked_corr,
                max_masked_mae=args.max_masked_mae,
                density_ratio_bounds=DEFAULT_DENSITY_RATIO,
                threshold=args.paint_threshold,
                top=args.top,
                donor_paint_dir=args.donor_paint_dir,
            )
            if candidates:
                regions_matched += 1
            donor_count = len(
                {
                    (c.donor_build, c.donor_map, c.donor_tile_x, c.donor_tile_y)
                    for c in candidates
                }
            )
            distinctive = donor_count == 1
            rank_score = float(candidates[0].score) / (1.0 + donor_count) if candidates else 0.0
            for candidate in candidates:
                rows.append(
                    {
                        "dev_tile_x": candidate.dev_tile_x,
                        "dev_tile_y": candidate.dev_tile_y,
                        "dev_row_min": candidate.dev_row_min,
                        "dev_col_min": candidate.dev_col_min,
                        "dev_height": candidate.dev_height,
                        "dev_width": candidate.dev_width,
                        "dev_chunk_count": candidate.dev_chunk_count,
                        "donor_build": candidate.donor_build,
                        "donor_map": candidate.donor_map,
                        "donor_tile_x": candidate.donor_tile_x,
                        "donor_tile_y": candidate.donor_tile_y,
                        "offset_row": candidate.offset_row,
                        "offset_col": candidate.offset_col,
                        "consensus_chunks": candidate.consensus_chunks,
                        "masked_mae": float(candidate.masked_mae),
                        "masked_corr": float(candidate.masked_corr),
                        "mask_iou": float(candidate.mask_iou),
                        "density_ratio": float(candidate.density_ratio),
                        "score": float(candidate.score),
                        "donor_count": donor_count,
                        "distinctive": distinctive,
                        "rank_score": rank_score,
                        "signal_source": PAINT_REGION_SIGNAL_SOURCE,
                        "donor_source": candidate.donor_source,
                        "same_coordinate": candidate.is_same_coordinate,
                    }
                )

    rows.sort(key=_row_sort_key)
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=LEDGER_SCHEMA), args.out / "paint-region-ledger.parquet")

    donor_counts: dict[str, int] = {}
    donor_source_counts: dict[str, int] = {}
    for row in rows:
        donor = f"{row['donor_build']}:{row['donor_map']}_{row['donor_tile_x']}_{row['donor_tile_y']}"
        donor_counts[donor] = donor_counts.get(donor, 0) + 1
        source = str(row["donor_source"])
        donor_source_counts[source] = donor_source_counts.get(source, 0) + 1
    top_donors = [
        {"donor": donor, "rows": count}
        for donor, count in sorted(donor_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    summary = {
        "config": {
            "dev_paint_dir": str(args.dev_paint_dir),
            "donor_paint_dir": str(args.donor_paint_dir) if args.donor_paint_dir else None,
            "archive": str(args.archive),
            "builds": builds,
            "maps": maps,
            "top_k": args.top_k,
            "min_consensus": args.min_consensus,
            "min_mask_iou": args.min_mask_iou,
            "min_masked_corr": args.min_masked_corr,
            "max_masked_mae": args.max_masked_mae,
            "paint_threshold": args.paint_threshold,
            "top": args.top,
            "limit": args.limit,
            "match_mode": "painted-region-masked-coarse-to-fine",
        },
        "dev_tiles": dev_tiles_read,
        "coarse_index_rows": len(index),
        "regions_total": regions_total,
        "regions_matched": regions_matched,
        "distinctive_regions": len(
            {
                (r["dev_tile_x"], r["dev_tile_y"], r["dev_row_min"], r["dev_col_min"])
                for r in rows
                if r["distinctive"]
            }
        ),
        "ambiguous_regions": len(
            {
                (r["dev_tile_x"], r["dev_tile_y"], r["dev_row_min"], r["dev_col_min"])
                for r in rows
                if not r["distinctive"]
            }
        ),
        "candidate_rows": len(rows),
        "donor_sources": dict(sorted(donor_source_counts.items())),
        "top_donors": top_donors[:20],
        "top_candidates": rows[:10],
        "signal_source": PAINT_REGION_SIGNAL_SOURCE,
    }
    (args.out / "paint-region-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"paint-region-match: dev_tiles={dev_tiles_read} regions={regions_total} "
        f"matched={regions_matched} rows={len(rows)} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
