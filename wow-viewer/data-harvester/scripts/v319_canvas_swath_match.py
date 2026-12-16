"""Discover assembled alpha canvases and match them to donor PAINT1 dumps (Spec 319 A5).

The unit is a native-resolution (window*64)^2 alpha canvas assembled from a
chunk window, not an identical per-chunk signature (A2-A4). Uniform blankets
are excluded; only graded brush shapes are matched. This slice writes a ledger
and a summary; it never writes a map or touches C#.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.canvas_swaths import (  # noqa: E402
    CANVAS_SIGNAL_SOURCE,
    DEFAULT_MAX_MAE,
    DEFAULT_MAX_MASS_DELTA,
    DEFAULT_MIN_INFORMATIVE,
    DEFAULT_MIN_MASK_IOU,
    DEFAULT_STRIDE,
    DEFAULT_WINDOW,
    build_donor_canvas_index,
    discover_canvas_windows,
    query_canvas_window,
)
from harvester.v319.native_swaths import MAX_LAYERS, load_native_paint  # noqa: E402

LEDGER_SCHEMA = pa.schema(
    [
        ("dev_tile", pa.string()),
        ("dev_row0", pa.int32()),
        ("dev_col0", pa.int32()),
        ("window", pa.int32()),
        ("layer_index", pa.int32()),
        ("donor_tile", pa.string()),
        ("donor_row0", pa.int32()),
        ("donor_col0", pa.int32()),
        ("offset_row", pa.int32()),
        ("offset_col", pa.int32()),
        ("canvas_mae", pa.float32()),
        ("score", pa.float32()),
        ("informative_fraction", pa.float32()),
        ("signal_source", pa.string()),
    ]
)


def _row_sort_key(row: dict) -> tuple:
    """Deterministic ledger order: best score first, then stable addresses."""
    return (
        -float(row["score"]),
        float(row["canvas_mae"]),
        str(row["dev_tile"]),
        int(row["dev_row0"]),
        int(row["dev_col0"]),
        int(row["layer_index"]),
        str(row["donor_tile"]),
        int(row["donor_row0"]),
        int(row["donor_col0"]),
        int(row["offset_row"]),
        int(row["offset_col"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-paint-dir", type=Path, required=True)
    parser.add_argument("--donor-paint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--max-mae", type=float, default=DEFAULT_MAX_MAE)
    parser.add_argument("--max-mass-delta", type=float, default=DEFAULT_MAX_MASS_DELTA)
    parser.add_argument("--min-mask-iou", type=float, default=DEFAULT_MIN_MASK_IOU)
    parser.add_argument("--min-informative", type=float, default=DEFAULT_MIN_INFORMATIVE)
    parser.add_argument("--top", type=int, default=8, help="candidates per dev canvas window")
    parser.add_argument("--limit", type=int, default=0, help="cap dev tiles processed (0 = all)")
    args = parser.parse_args()

    donor_paths = sorted(args.donor_paint_dir.glob("*_paint.bin"))
    if not donor_paths:
        print(
            f"error: no *_paint.bin files in donor dir {args.donor_paint_dir}; "
            "dump donor ADTs with `inspect adt native-paint-dump` first",
            file=sys.stderr,
        )
        return 2

    dev_paths = sorted(args.dev_paint_dir.glob("*_paint.bin"))
    if args.limit > 0:
        dev_paths = dev_paths[: args.limit]

    donor_paints = []
    for path in donor_paths:
        try:
            donor_paints.append(load_native_paint(path))
        except (ValueError, OSError) as exc:
            print(f"warning: skipping malformed donor paint {path}: {exc}", file=sys.stderr)

    donor_index = build_donor_canvas_index(
        donor_paints,
        window=args.window,
        min_informative=args.min_informative,
        stride=args.stride,
    )

    rows: list[dict] = []
    windows_scanned = 0
    informative_windows = 0
    dev_tiles_read = 0
    positions = len(range(0, 16 - args.window + 1, args.stride))
    for path in dev_paths:
        try:
            paint = load_native_paint(path)
        except (ValueError, OSError) as exc:
            print(f"warning: skipping malformed dev paint {path}: {exc}", file=sys.stderr)
            continue
        dev_tiles_read += 1
        windows_scanned += positions * positions * MAX_LAYERS
        windows = discover_canvas_windows(
            paint,
            window=args.window,
            min_informative=args.min_informative,
            stride=args.stride,
        )
        informative_windows += len(windows)
        for item in windows:
            candidates = query_canvas_window(
                item,
                donor_index,
                max_mae=args.max_mae,
                top=args.top,
                max_mass_delta=args.max_mass_delta,
                min_mask_iou=args.min_mask_iou,
            )
            for candidate in candidates:
                rows.append(
                    {
                        "dev_tile": path.name,
                        "dev_row0": item.row0,
                        "dev_col0": item.col0,
                        "window": item.h,
                        "layer_index": item.layer_index,
                        "donor_tile": candidate.donor_tile,
                        "donor_row0": candidate.donor_row0,
                        "donor_col0": candidate.donor_col0,
                        "offset_row": candidate.offset_row,
                        "offset_col": candidate.offset_col,
                        "canvas_mae": float(candidate.canvas_mae),
                        "score": float(candidate.score),
                        "informative_fraction": float(candidate.informative_fraction),
                        "signal_source": CANVAS_SIGNAL_SOURCE,
                    }
                )

    rows.sort(key=_row_sort_key)
    args.out.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out / "canvas-swath-ledger.parquet"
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
            "window": args.window,
            "stride": args.stride,
            "max_mae": args.max_mae,
            "max_mass_delta": args.max_mass_delta,
            "min_mask_iou": args.min_mask_iou,
            "min_informative": args.min_informative,
            "top": args.top,
            "limit": args.limit,
            "match_mode": "assembled-native-alpha-canvas-mae",
        },
        "dev_tiles": dev_tiles_read,
        "donor_tiles": len(donor_paints),
        "windows_scanned": windows_scanned,
        "windows_discovered": informative_windows,
        "informative_windows": informative_windows,
        "candidate_rows": len(rows),
        "top_donor_maps": top_donor_maps,
        "top_candidates": rows[:10],
        "signal_source": CANVAS_SIGNAL_SOURCE,
    }
    (args.out / "canvas-swath-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"canvas-swath-match: dev_tiles={dev_tiles_read} donor_tiles={len(donor_paints)} "
        f"windows_scanned={windows_scanned} informative_windows={informative_windows} "
        f"candidates={len(rows)} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
