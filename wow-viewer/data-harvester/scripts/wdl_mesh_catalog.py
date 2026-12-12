"""CLI for the WDL descriptor and chunk-mesh catalog (Spec 314 T011).

Subcommands
-----------
ingest  Resolve donor rows through index.parquet and publish descriptors,
        three per-tile chunk-axis arrays (mcvt/mcnr/base_height) and full donor
        arrays into OCDBT Zarr v3.
rank    Rank native WDL shapes by vertically-centered MAE, reporting absolute
        MAE and offset separately; exclude the query identity and expose ties.
read    Read a donor's full arrays and slice one chunk from the per-tile arrays,
        then compare byte-for-byte with the source Zarr row.
verify  Report catalog counts, key samples, normal_frame attributes and replay
        determinism.

All paths default to the repository-managed output root.  Run with the
data-harvester .venv and PYTHONPATH pointing at the Stage 1 wheel packages.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from harvester.v60.wdl_mesh_catalog import (
    DEFAULT_CATALOG_ROOT,
    DESCRIPTOR_LEN,
    MeshCatalog,
    descriptor_key_for_tile,
    ingest,
    rank,
    read_tile,
    verify,
)
from harvester.v60.wdl_store import WdlStore

DEFAULT_WDL_DB = DEFAULT_CATALOG_ROOT.parent / "wdl-refiner.ocdbt"
DEFAULT_MANIFEST = DEFAULT_CATALOG_ROOT.parents[1] / "wdl-refiner/donor-samples.json"


def _tile(text: str) -> tuple[str, str, int, int]:
    parts = text.split("/")
    if len(parts) != 3:
        raise ValueError("--tile must be BUILD/MAP/X_Y, e.g. 0_5_3_3368/kalidar/30_23")
    xy = parts[2].split("_")
    if len(xy) != 2:
        raise ValueError("--tile X_Y must contain an underscore")
    return parts[0], parts[1], int(xy[0]), int(xy[1])


def _values(path: Path) -> np.ndarray:
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        document = json.loads(text)
        if isinstance(document, dict):
            document = document.get("descriptor")
        values = np.asarray(document, dtype="<f4")
    except (ValueError, TypeError):
        values = np.asarray([float(part) for part in text.replace(",", " ").split()], dtype="<f4")
    if values.shape != (DESCRIPTOR_LEN,):
        raise ValueError(f"--values must contain {DESCRIPTOR_LEN} numbers, got {values.shape}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = commands.add_parser("ingest", help="publish WDL descriptors and chunk mesh rows")
    ingest_cmd.add_argument("--db", type=Path, default=DEFAULT_CATALOG_ROOT)
    ingest_cmd.add_argument("--wdl-db", type=Path, default=DEFAULT_WDL_DB)
    ingest_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ingest_cmd.add_argument("--limit", type=int, default=None, help="max rows per donor (bounded runs)")
    ingest_cmd.add_argument("--build", action="append", default=None, help="donor build to include (repeatable)")

    rank_cmd = commands.add_parser("rank", help="rank native WDL shapes by centered MAE")
    rank_cmd.add_argument("--db", type=Path, default=DEFAULT_CATALOG_ROOT)
    source = rank_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--tile", help="query descriptor by BUILD/MAP/X_Y")
    source.add_argument("--values", type=Path, help="file with 545 descriptor values")
    rank_cmd.add_argument("--top", type=int, default=10)
    rank_cmd.add_argument("--tie-epsilon", type=float, default=0.01)
    rank_cmd.add_argument("--include-self", action="store_true", help="keep the query identity in results")

    read_cmd = commands.add_parser("read", help="read a donor mesh and compare with its source row")
    read_cmd.add_argument("--db", type=Path, default=DEFAULT_CATALOG_ROOT)
    read_cmd.add_argument("--tile", required=True, help="BUILD/MAP/X_Y")
    read_cmd.add_argument("--chunk", type=int, default=0)
    read_cmd.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    verify_cmd = commands.add_parser("verify", help="report catalog counts and replay determinism")
    verify_cmd.add_argument("--db", type=Path, default=DEFAULT_CATALOG_ROOT)
    verify_cmd.add_argument("--samples", type=int, default=3)

    args = parser.parse_args()
    try:
        catalog = MeshCatalog(args.db)
        if args.command == "ingest":
            report = ingest(
                args.manifest.resolve(),
                catalog,
                WdlStore(args.wdl_db),
                limit=args.limit,
                builds=set(args.build) if args.build else None,
            )
        elif args.command == "rank":
            if args.tile is not None:
                build, map_name, x, y = _tile(args.tile)
                key = descriptor_key_for_tile(catalog, build, map_name, x, y)
                query = catalog.read_array(key)
            else:
                key, query = None, _values(args.values)
            report = rank(
                catalog,
                query,
                query_key=key,
                top=args.top,
                tie_epsilon=args.tie_epsilon,
                exclude_self=not args.include_self,
            )
        elif args.command == "read":
            build, map_name, x, y = _tile(args.tile)
            report = read_tile(
                catalog,
                build,
                map_name,
                x,
                y,
                chunk_index=args.chunk,
                manifest_path=args.manifest.resolve(),
            )
        else:
            report = verify(catalog, samples=args.samples)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"wdl_mesh_catalog: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
