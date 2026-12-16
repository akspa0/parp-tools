"""Build the Spec 319 chunk ledger over the development signals (quickstart §1).

Emits per-chunk ledger rows (channels ``mcvt``/``alpha``/``mcnr``) with scores
and named rejections. ``--seeds`` carries the mosaic's hand-labeled regions and
the Spec 318 verified regions as priors (research R5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.chunkledger import CONSENSUS_GATE_DEFAULT, build_ledger  # noqa: E402


def parse_tiles(raw: str | None) -> list[tuple[int, int]] | None:
    """Parse ``--tiles 2_3,2_4`` into (x, y) pairs; None when unset."""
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
    parser.add_argument("--archive", type=Path, required=True, help="Spec 316 zarr donor archive")
    parser.add_argument(
        "--dev-signals",
        type=Path,
        default=None,
        help="development signals dir (zarr), e.g. <archive>/revisions/<rev>/signals/development_nonweighted; alternative to --dev-chunkdump-dir",
    )
    parser.add_argument(
        "--dev-chunkdump-dir",
        type=Path,
        default=None,
        help="adt chunk-dump output dir (T003a dev source; alternative to --dev-signals)",
    )
    parser.add_argument(
        "--dev-alpha-dir",
        type=Path,
        default=None,
        help="adt alpha-dump output dir (pairs with --dev-chunkdump-dir)",
    )
    parser.add_argument("--out", type=Path, required=True, help="output ledger parquet")
    parser.add_argument("--seeds", type=Path, default=None, help="seeds.json (contracts/seeds.md)")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--atlas", type=Path, default=None, help="paste atlas dir (default <archive>/pastes)")
    parser.add_argument(
        "--alpha-atlas",
        type=Path,
        default=None,
        help="second (alpha-only) paste atlas merged into the query index, e.g. <archive>/pastes-alpha",
    )
    parser.add_argument("--tiles", type=str, default=None, help="bounded tile set, e.g. 2_3,2_4")
    parser.add_argument(
        "--tiles-file",
        type=Path,
        default=None,
        help="text file with one x_y tile pair per line (e.g. real-terrain tiles from a pairing parquet)",
    )
    parser.add_argument("--limit", type=int, default=None, help="cap the number of dev tiles")
    parser.add_argument("--shortlist-cap", type=int, default=24)
    parser.add_argument(
        "--consensus-gate",
        type=float,
        default=None,
        help="verdict consensus gate (default: module CONSENSUS_GATE_DEFAULT)",
    )
    parser.add_argument(
        "--verdicts-out",
        type=Path,
        default=None,
        help="ChunkVerdict parquet (default: chunk-verdicts.parquet next to --out)",
    )
    args = parser.parse_args()
    if (args.dev_signals is None) == (args.dev_chunkdump_dir is None):
        parser.error("exactly one of --dev-signals / --dev-chunkdump-dir is required")

    tiles = parse_tiles(args.tiles)
    if tiles is None:
        tiles = parse_tiles_file(args.tiles_file)
    if tiles is None and args.limit is not None:
        if args.dev_chunkdump_dir is not None:
            from harvester.v319.chunkledger import dev_dump_tiles

            tiles = dev_dump_tiles(args.dev_chunkdump_dir)[: args.limit]
        else:
            from harvester.v319.chunkledger import dev_tiles

            tiles = dev_tiles(args.dev_signals)[: args.limit]

    summary = build_ledger(
        args.archive,
        args.dev_signals,
        args.out,
        seeds_path=args.seeds,
        min_score=args.min_score,
        tiles=tiles,
        atlas_dir=args.atlas,
        alpha_atlas_dir=args.alpha_atlas,
        shortlist_cap=args.shortlist_cap,
        dev_chunkdump_dir=args.dev_chunkdump_dir,
        dev_alpha_dir=args.dev_alpha_dir,
        consensus_gate=(
            args.consensus_gate if args.consensus_gate is not None else CONSENSUS_GATE_DEFAULT
        ),
        verdicts_out=args.verdicts_out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
