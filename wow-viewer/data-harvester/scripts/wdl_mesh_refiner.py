"""Transfer donor fine detail, pack a 4x4 MCNK block, or verify a transfer.

Spec 314 T012.  All commands read the T011 mesh catalog and write only under
``wow-viewer/output/``.  Run from ``wow-viewer/data-harvester`` with
``PYTHONPATH`` pointing at ``src`` and the TensorStore wheel directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from harvester.v60.wdl_mesh_catalog import DEFAULT_CATALOG_ROOT, MeshCatalog, rank
from harvester.v60.wdl_mesh_refiner import (
    D4_TRANSFORMS,
    TAPER_CELLS,
    load_catalog_tile,
    pack_from_height,
    pack_patch,
    parse_descriptor_key,
    transfer,
    verify_transfer,
    write_patch,
    write_transfer,
)
from harvester.v60.wdl_refiner import DEFAULT_METHOD


def _add_tile(parser: argparse.ArgumentParser, prefix: str) -> None:
    parser.add_argument(f"--{prefix}-build", required=True)
    parser.add_argument(f"--{prefix}-map", dest=f"{prefix}_map", required=True)
    parser.add_argument(f"--{prefix}-x", type=int, required=True)
    parser.add_argument(f"--{prefix}-y", type=int, required=True)


def _add_donor(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--donor-build", help="explicit donor build; omit to use catalog rank")
    parser.add_argument("--donor-map", dest="donor_map")
    parser.add_argument("--donor-x", type=int)
    parser.add_argument("--donor-y", type=int)


def _add_transfer_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--transform", choices=D4_TRANSFORMS, default="identity")
    parser.add_argument("--offset-x", type=int, default=0, help="integer dense-cell shift")
    parser.add_argument("--offset-y", type=int, default=0, help="integer dense-cell shift")
    parser.add_argument("--method", default=DEFAULT_METHOD)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_ROOT)


def _resolve_donor(catalog: MeshCatalog, target: dict, args: argparse.Namespace) -> tuple[dict, str]:
    explicit = (args.donor_build, args.donor_map, args.donor_x, args.donor_y)
    if all(value is not None for value in explicit):
        donor = load_catalog_tile(
            catalog, args.donor_build, args.donor_map, args.donor_x, args.donor_y
        )
        return donor, "explicit"
    if any(value is not None for value in explicit):
        raise ValueError("donor selection needs build, map, x and y together")
    report = rank(catalog, target["descriptor"], query_key=target["descriptor_key"], top=1)
    if not report["top"]:
        raise ValueError("catalog has no donor candidate")
    identity = parse_descriptor_key(report["top"][0]["key"])
    donor = load_catalog_tile(
        catalog, identity["build"], identity["map"], identity["x"], identity["y"]
    )
    return donor, "rank"


def _identity(tile: dict) -> dict:
    return {
        "build": tile["build"],
        "map": tile["map"],
        "x": tile["x"],
        "y": tile["y"],
        "descriptor_key": tile["descriptor_key"],
        "descriptor_digest": tile["descriptor_digest"],
        "tile_sha256": tile["tile_sha256"],
        "normal_frame": tile["normal_frame"],
    }


def _run_transfer(args: argparse.Namespace) -> dict:
    start = perf_counter()
    catalog = MeshCatalog(args.catalog)
    target = load_catalog_tile(
        catalog, args.target_build, args.target_map, args.target_x, args.target_y
    )
    donor, selection = _resolve_donor(catalog, target, args)
    result = transfer(
        target["outer"],
        target["inner"],
        donor["height"],
        donor["outer"],
        donor["inner"],
        transform=args.transform,
        offset_cells=(args.offset_x, args.offset_y),
        taper_cells=TAPER_CELLS,
        method=args.method,
    )
    patch = pack_patch(result.height, result.normals, args.block_x, args.block_y)
    report = write_transfer(
        args.output, target, donor, result, patch, method=args.method, selection=selection
    )
    report["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
    return report


def _run_pack(args: argparse.Namespace) -> dict:
    start = perf_counter()
    height = np.load(args.height, allow_pickle=False)
    patch = pack_from_height(height, args.block_x, args.block_y)
    sidecar = write_patch(args.output, patch)
    sidecar["source_height"] = str(args.height)
    sidecar["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
    return sidecar


def _run_verify(args: argparse.Namespace) -> dict:
    from harvester.v60.wdl_refiner_benchmark import write_json

    start = perf_counter()
    catalog = MeshCatalog(args.catalog)
    target = load_catalog_tile(
        catalog, args.target_build, args.target_map, args.target_x, args.target_y
    )
    donor, selection = _resolve_donor(catalog, target, args)
    neighbor = (
        np.load(args.neighbor_height, allow_pickle=False)
        if args.neighbor_height is not None
        else None
    )
    report = verify_transfer(
        target["outer"],
        target["inner"],
        donor["height"],
        donor["outer"],
        donor["inner"],
        transform=args.transform,
        offset_cells=(args.offset_x, args.offset_y),
        taper_cells=TAPER_CELLS,
        method=args.method,
        neighbor_height=neighbor,
        neighbor_axis=args.neighbor_axis,
    )
    report["target"] = _identity(target)
    report["donor"] = _identity(donor)
    report["donor_selection"] = selection
    report["transform"] = args.transform
    report["offset_cells"] = [args.offset_x, args.offset_y]
    report["taper_cells"] = TAPER_CELLS
    report["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "verify.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    transfer_cmd = commands.add_parser("transfer", help="transfer donor fine detail onto a target")
    _add_tile(transfer_cmd, "target")
    _add_donor(transfer_cmd)
    _add_transfer_options(transfer_cmd)
    transfer_cmd.add_argument("--block-x", type=int, default=0)
    transfer_cmd.add_argument("--block-y", type=int, default=0)
    transfer_cmd.add_argument("--output", type=Path, required=True)

    pack_cmd = commands.add_parser("pack", help="pack a 4x4 MCNK block from a height NPY")
    pack_cmd.add_argument("--height", type=Path, required=True)
    pack_cmd.add_argument("--block-x", type=int, default=0)
    pack_cmd.add_argument("--block-y", type=int, default=0)
    pack_cmd.add_argument("--output", type=Path, required=True)

    verify_cmd = commands.add_parser("verify", help="assert anchors, perimeter, seam, determinism")
    _add_tile(verify_cmd, "target")
    _add_donor(verify_cmd)
    _add_transfer_options(verify_cmd)
    verify_cmd.add_argument("--neighbor-height", type=Path)
    verify_cmd.add_argument("--neighbor-axis", choices=("x", "y"), default="x")
    verify_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    try:
        if args.command == "transfer":
            report = _run_transfer(args)
        elif args.command == "pack":
            report = _run_pack(args)
        else:
            report = _run_verify(args)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"wdl_mesh_refiner: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
