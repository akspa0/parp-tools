"""Query development minimaps against the paste <-> minimap table (Spec 318 piece 3).

For each development tile's minimap, per chunk compute the same minimap descriptor
the paste table was built with, find the paste pattern whose mean minimap appearance
correlates best, then rank donor tiles by how many target chunks matched patterns
that appear in that donor tile (via the alpha atlas instances).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

SCHEMA = pa.schema(
    [
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("rank", pa.int32()),
        ("donor_build_id", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("matched_chunks", pa.int32()),
        ("mean_corr", pa.float32()),
    ]
)

TILE_RE = re.compile(r"development_(\d+)_(\d+)\.png$")


def _descriptor(sub: np.ndarray, size: int) -> np.ndarray:
    factor = 16 // size
    return sub.reshape(size, factor, size, factor, 3).mean(axis=(1, 3)).reshape(-1)


def _normalise(flat: np.ndarray) -> np.ndarray:
    flat = flat.astype(np.float64)
    flat = flat - flat.mean()
    norm = np.linalg.norm(flat)
    return flat / norm if norm > 0 else flat


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimap-dir", type=Path, required=True)
    parser.add_argument("--paste-minimap", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, required=True, help="alpha atlas dir with instances.parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--desc-size", type=int, default=8)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--min-corr", type=float, default=0.3)
    args = parser.parse_args()

    table = pq.read_table(args.paste_minimap).to_pylist()
    patterns = [row["pattern_id"] for row in table]
    matrix = np.stack(
        [_normalise(np.asarray(row["minimap_desc"], dtype=np.float32)) for row in table]
    )  # (P, D)

    # pattern_id -> donor instances (build, map, x, y)
    pattern_donors: dict[str, set[tuple[str, str, int, int]]] = defaultdict(set)
    for row in pq.read_table(args.atlas / "instances.parquet").to_pylist():
        pattern_donors[row["pattern_id"]].add(
            (row["build_id"], row["map"], int(row["tile_x"]), int(row["tile_y"]))
        )
    print(f"patterns: {len(patterns)}")

    rows: list[dict] = []
    tiles = 0
    chunks_matched = 0
    for path in sorted(args.minimap_dir.glob("development_*.png")):
        match = TILE_RE.search(path.name)
        if not match:
            continue
        tile_x, tile_y = int(match.group(1)), int(match.group(2))
        image = np.asarray(Image.open(path).convert("RGB").resize((256, 256)), dtype=np.float32)
        tiles += 1

        donor_matches: dict[tuple[str, str, int, int], list[float]] = defaultdict(list)
        for chunk in range(256):
            row, col = divmod(chunk, 16)
            sub = image[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
            desc = _normalise(_descriptor(sub, args.desc_size))
            corrs = matrix @ desc
            best = int(np.argmax(corrs))
            if float(corrs[best]) < args.min_corr:
                continue
            chunks_matched += 1
            pattern_id = patterns[best]
            for donor in pattern_donors.get(pattern_id, ()):
                donor_matches[donor].append(float(corrs[best]))

        ranked = sorted(
            donor_matches.items(), key=lambda item: (-len(item[1]), -np.mean(item[1]))
        )[: args.top]
        for rank, (donor, corrs) in enumerate(ranked, start=1):
            rows.append(
                {
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "rank": rank,
                    "donor_build_id": donor[0],
                    "donor_map": donor[1],
                    "donor_tile_x": donor[2],
                    "donor_tile_y": donor[3],
                    "matched_chunks": len(corrs),
                    "mean_corr": float(np.mean(corrs)),
                }
            )

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), args.out / "minimap-paste.parquet")
    best = [row for row in rows if row["rank"] == 1]
    best.sort(key=lambda row: -row["matched_chunks"])
    summary = {
        "tiles": tiles,
        "chunks_matched": chunks_matched,
        "total_chunks": tiles * 256,
        "top_tile_matches": best[:20],
    }
    (args.out / "minimap-paste-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"tiles={tiles} chunks_matched={chunks_matched}/{tiles * 256}"
    )
    for row in best[:20]:
        print(
            f"  {row['tile_x']}_{row['tile_y']} -> {row['donor_build_id']} {row['donor_map']} "
            f"{row['donor_tile_x']}_{row['donor_tile_y']} chunks={row['matched_chunks']}/256 "
            f"corr={row['mean_corr']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
