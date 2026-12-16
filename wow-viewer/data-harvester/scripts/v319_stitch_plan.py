"""Build the Spec 319 stitch plan from the chunk ledger (quickstart §2).

Emits the stitch plan JSON (contracts/stitch-plan.md): per placed tile,
``byte-copy`` (whole-tile fast path) or ``chunk-stitch`` (256 chunk entries,
each a source or a named hole), plus the coverage report on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.chunkledger import CONSENSUS_GATE_DEFAULT  # noqa: E402
from harvester.v319.stitch import (  # noqa: E402
    CONFLICT_POLICY_V1,
    build_stitch_plan,
    load_verified_transfers,
    write_plan,
)


def parse_tiles(raw: str | None) -> list[tuple[int, int]] | None:
    """Parse ``--tiles 33_44,33_45`` into (x, y) pairs; None when unset."""
    if raw is None:
        return None
    tiles: list[tuple[int, int]] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        x_text, _, y_text = token.partition("_")
        tiles.append((int(x_text), int(y_text)))
    return tiles


def parse_tiles_file(path: Path | None) -> list[tuple[int, int]] | None:
    """Parse ``--tiles-file`` (one ``x_y`` pair per line); None when unset."""
    if path is None:
        return None
    tiles: list[tuple[int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        token = line.strip()
        if not token or token.startswith("#"):
            continue
        x_text, _, y_text = token.partition("_")
        tiles.append((int(x_text), int(y_text)))
    return sorted(set(tiles))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True, help="chunk ledger parquet (US1)")
    parser.add_argument(
        "--verdicts",
        type=Path,
        default=None,
        help="ChunkVerdict parquet (default: re-aggregated from the ledger at the gate)",
    )
    parser.add_argument("--consensus-gate", type=float, default=CONSENSUS_GATE_DEFAULT)
    parser.add_argument("--conflict-policy", type=str, default=CONFLICT_POLICY_V1)
    parser.add_argument("--out", type=Path, required=True, help="output stitch plan JSON")
    parser.add_argument("--map-name", type=str, default="northrend_prealpha")
    parser.add_argument("--tiles", type=str, default=None, help="bounded tile set, e.g. 33_44,33_45")
    parser.add_argument("--tiles-file", type=Path, default=None, help="text file with one x_y pair per line")
    parser.add_argument(
        "--verified-transfers",
        type=Path,
        default=None,
        help="Spec 318 donor-transfer-provenance.csv; transferred rows become byte-copy donors",
    )
    parser.add_argument(
        "--verified-rev",
        type=str,
        default="3_0_1_8303",
        help="donor rev recorded for verified whole-tile transfers (provenance label)",
    )
    args = parser.parse_args()

    tiles = parse_tiles(args.tiles)
    if tiles is None:
        tiles = parse_tiles_file(args.tiles_file)

    verified = load_verified_transfers(args.verified_transfers) if args.verified_transfers else None
    plan, report = build_stitch_plan(
        args.ledger,
        consensus_gate=args.consensus_gate,
        policy=args.conflict_policy,
        map_name=args.map_name,
        verdicts_path=args.verdicts,
        verified_transfers=verified,
        verified_rev=args.verified_rev,
        tiles=tiles,
    )
    path = write_plan(plan, args.out)
    report["plan"] = str(path)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
