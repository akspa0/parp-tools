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

from harvester.v319.chunkledger import build_ledger  # noqa: E402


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Spec 316 zarr donor archive")
    parser.add_argument(
        "--dev-signals",
        type=Path,
        required=True,
        help="development signals dir, e.g. <archive>/revisions/<rev>/signals/development_nonweighted",
    )
    parser.add_argument("--out", type=Path, required=True, help="output ledger parquet")
    parser.add_argument("--seeds", type=Path, default=None, help="seeds.json (contracts/seeds.md)")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--atlas", type=Path, default=None, help="paste atlas dir (default <archive>/pastes)")
    parser.add_argument("--tiles", type=str, default=None, help="bounded tile set, e.g. 2_3,2_4")
    parser.add_argument("--limit", type=int, default=None, help="cap the number of dev tiles")
    parser.add_argument("--shortlist-cap", type=int, default=24)
    args = parser.parse_args()

    tiles = parse_tiles(args.tiles)
    if tiles is None and args.limit is not None:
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
        shortlist_cap=args.shortlist_cap,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
