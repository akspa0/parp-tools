"""Verify native PAINT1 dumps parse with ``load_native_paint`` and match the catalog.

Epic 321 T006: every ``*_paint.bin`` in a dump directory must parse strictly, its header
tile coordinates must match the file stem, and the per-map tile count must equal the
catalog's ``alpha_256`` tile count for the same build/map.

Usage:
    uv run python scripts/v319_native_paint_verify.py \
        --paint-dir ../output/tmp/v319/donor-301-native-northrend \
        --archive ../output/zarr/donor-archive \
        --build-id 3_0_1_8303 --maps Northrend
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from harvester.v319.native_swaths import load_native_paint

_COLS = ["build_id", "map", "tile_x", "tile_y", "kind", "present"]


def _catalog_alpha_tiles(
    archive: Path, build_id: str, maps: set[str] | None
) -> dict[str, set[tuple[int, int]]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        raise FileNotFoundError(f"no catalog.parquet under {archive}")
    # Column projection + pushdown filter: the catalog is ~424 MB, so never to_pylist it.
    # Count ALL alpha_256 rows (present and recorded-absent): the dump enumerates every
    # WDT-occupied tile, while the catalog records which ones had alpha available.
    table = pq.read_table(catalog, columns=_COLS)
    mask = pc.and_(
        pc.equal(table["build_id"], build_id),
        pc.equal(table["kind"], "alpha_256"),
    )
    if maps is not None:
        mask = pc.and_(mask, pc.is_in(table["map"], value_set=pa.array(sorted(maps))))
    table = table.filter(mask)
    out: dict[str, set[tuple[int, int]]] = {}
    maps_col = table["map"].to_pylist()
    xs = table["tile_x"].to_pylist()
    ys = table["tile_y"].to_pylist()
    for map_name, x, y in zip(maps_col, xs, ys):
        out.setdefault(map_name, set()).add((int(x), int(y)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paint-dir", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--build-id", required=True)
    ap.add_argument("--maps", default="all", help="comma list or 'all'")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paint_dir = Path(args.paint_dir)
    archive = Path(args.archive)
    files = sorted(paint_dir.glob("*_paint.bin"))
    parsed: dict[str, set[tuple[int, int]]] = {}
    errors: list[str] = []
    for path in files:
        stem = path.name[: -len("_paint.bin")]
        parts = stem.rsplit("_", 2)
        if len(parts) != 3:
            errors.append(f"{path.name}: cannot parse map_x_y stem")
            continue
        map_name, tx, ty = parts[0], int(parts[1]), int(parts[2])
        try:
            paint = load_native_paint(path)
        except Exception as exc:  # noqa: BLE001 - report every parse failure
            errors.append(f"{path.name}: {exc}")
            continue
        if (paint.tile_x, paint.tile_y) != (tx, ty):
            errors.append(
                f"{path.name}: header tile ({paint.tile_x},{paint.tile_y}) != stem ({tx},{ty})"
            )
            continue
        parsed.setdefault(map_name, set()).add((tx, ty))

    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    catalog_tiles = _catalog_alpha_tiles(archive, args.build_id, maps)
    if maps is None:
        maps = set(catalog_tiles) | set(parsed)

    report: dict[str, object] = {
        "paint_dir": str(paint_dir),
        "build_id": args.build_id,
        "files": len(files),
        "parsed": sum(len(v) for v in parsed.values()),
        "parse_errors": errors,
        "maps": {},
    }
    mismatches = 0
    for map_name in sorted(maps):
        got = parsed.get(map_name, set())
        want = catalog_tiles.get(map_name, set())
        missing = sorted(want - got)
        extra = sorted(got - want)
        if missing or extra:
            mismatches += 1
        report["maps"][map_name] = {
            "paint_tiles": len(got),
            "catalog_alpha_tiles": len(want),
            "missing": len(missing),
            "extra": len(extra),
        }
    report["mismatched_maps"] = mismatches
    report["ok"] = not errors and mismatches == 0
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
