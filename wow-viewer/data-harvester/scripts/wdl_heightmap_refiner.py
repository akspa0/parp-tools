"""Register native WDL, reconstruct a terrain tile, or compare donor samples."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from harvester.v60.wdl_refiner import DEFAULT_METHOD, METHOD_IDS, height_digest, refine_heightmap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest-mare", help="register a viewer wdl-read map export")
    ingest.add_argument("--npz", type=Path, required=True)
    refine = commands.add_parser("refine", help="predict from a stored WDL tile")
    refine.add_argument("--x", type=int, required=True)
    refine.add_argument("--y", type=int, required=True)
    refine.add_argument(
        "--lane", choices=("native", "terrain-derived", "analytic"), default="native"
    )
    refine.add_argument("--method", choices=METHOD_IDS, default=DEFAULT_METHOD)
    bench = commands.add_parser(
        "benchmark", help="compare methods with existing Zarr donor terrain"
    )
    bench.add_argument("--manifest", type=Path, required=True)
    for command in (ingest, refine, bench):
        command.add_argument("--db", type=Path, required=True, help="local OCDBT WDL store")
    for command in (ingest, refine):
        command.add_argument("--build", required=True)
        command.add_argument("--map", dest="map_name", required=True)
    for command in (refine, bench):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        from harvester.v60.wdl_store import TileKey, WdlStore, ingest_mare

        start = perf_counter()
        db = WdlStore(args.db)
        if args.command == "ingest-mare":
            report = ingest_mare(db, args.npz.resolve(), args.build, args.map_name)
            report["elapsed_ms"] = (perf_counter() - start) * 1000
        else:
            from harvester.v60.wdl_refiner_benchmark import (
                read_timed,
                run_benchmark,
                write_heightmap,
                write_json,
            )

            if args.command == "refine":
                key = TileKey(args.build, args.map_name, args.x, args.y, args.lane)
                tile, timings = read_timed(db, key)
                refine_start = perf_counter()
                height = refine_heightmap(tile.outer, tile.inner, args.method)
                refine_ms = (perf_counter() - refine_start) * 1000
                write_heightmap(args.output, key, height)
                report = {
                    "schema": "wdl-height-result-v1",
                    "tile": asdict(key),
                    "method": args.method,
                    "height_sha256": height_digest(height),
                    "wdl_sha256": tile.digest,
                    "wdl_source": tile.source,
                    "wdl_source_sha256": tile.source_sha256,
                    "units": "world yards",
                    "lookup_ms": timings,
                    "refine_ms": refine_ms,
                }
                write_json(args.output / "result.json", report)
            else:
                benchmark = run_benchmark(db, args.manifest.resolve(), args.output)
                report = {
                    "report": str(args.output / "benchmark.json"),
                    "coverage": benchmark["coverage"],
                    "selected_method": benchmark["selected_method"],
                    "preview_method": benchmark["preview_method"],
                    "unavailable_pairs": len(benchmark["unavailable_pairs"]),
                    "elapsed_ms": (perf_counter() - start) * 1000,
                }
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"wdl_heightmap_refiner: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
