"""Render the Spec 319 per-chunk verdict state map (T011).

Reads a ``chunk-verdicts.parquet`` (data-model.md ``ChunkVerdict``) and draws
one 16x16 block per development tile over the dev tile span: green = sourced,
orange = contested, dark = hole, black = tile absent from the run. Output is a
deterministic PNG (no timestamps embedded).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from pyarrow import parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.chunkledger import VERDICT_VALUES  # noqa: E402

#: One RGB colour per verdict, indexed like VERDICT_VALUES.
VERDICT_COLORS = {
    "sourced": (72, 168, 96),
    "contested": (232, 146, 58),
    "hole": (44, 44, 48),
}
ABSENT_COLOR = (12, 12, 14)

#: Pixels per dev chunk (16x16 blocks per tile at this scale).
PIXELS_PER_CHUNK = 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdicts", type=Path, required=True, help="chunk-verdicts.parquet")
    parser.add_argument("--out", type=Path, required=True, help="output PNG path")
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="output pixels per dev chunk (image is scaled up by this factor)",
    )
    args = parser.parse_args()

    table = pq.read_table(args.verdicts, columns=["tile_x", "tile_y", "chunk_x", "chunk_y", "verdict"])
    rows = table.to_pylist()
    if not rows:
        raise SystemExit(f"no verdict rows in {args.verdicts}")

    state: dict[tuple[int, int, int, int], str] = {}
    tiles: set[tuple[int, int]] = set()
    for row in rows:
        key = (int(row["tile_x"]), int(row["tile_y"]), int(row["chunk_x"]), int(row["chunk_y"]))
        verdict = str(row["verdict"])
        if verdict not in VERDICT_COLORS:
            raise SystemExit(f"unknown verdict {verdict!r}")
        state[key] = verdict
        tiles.add((key[0], key[1]))

    min_tx, max_tx = min(t[0] for t in tiles), max(t[0] for t in tiles)
    min_ty, max_ty = min(t[1] for t in tiles), max(t[1] for t in tiles)
    width = (max_tx - min_tx + 1) * 16
    height = (max_ty - min_ty + 1) * 16

    counts: dict[str, int] = defaultdict(int)
    image = Image.new("RGB", (width, height), ABSENT_COLOR)
    pixels = image.load()
    for tile_x, tile_y in sorted(tiles):
        for chunk_y in range(16):
            for chunk_x in range(16):
                verdict = state.get((tile_x, tile_y, chunk_x, chunk_y))
                if verdict is None:
                    continue  # absent tile cell stays black
                counts[verdict] += 1
                pixels[tile_x * 16 + chunk_x - min_tx * 16, tile_y * 16 + chunk_y - min_ty * 16] = (
                    VERDICT_COLORS[verdict]
                )
    if args.scale > 1:
        image = image.resize((width * args.scale, height * args.scale), Image.NEAREST)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out, format="PNG")

    print(
        f"span tiles x[{min_tx}..{max_tx}] y[{min_ty}..{max_ty}] "
        f"({len(tiles)} tiles present); chunk cells: "
        + ", ".join(f"{name}={counts.get(name, 0)}" for name in VERDICT_VALUES)
    )
    print(f"wrote {args.out} ({image.width}x{image.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
