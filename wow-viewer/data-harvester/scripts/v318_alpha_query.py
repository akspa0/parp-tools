"""Query the alpha-mask paste atlas for the development map's tiles (Spec 318 T057).

For each development tile's dumped ``alpha_256`` grid, compute the per-chunk alpha
signature (the same signature the atlas was built with), look the signature up in
the cross-era alpha rosetta atlas, and rank donor tiles by how many target chunks
they can build. Also grow the target's macro blocks and match them to atlas blocks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.pastes import alpha_key_grid, grow_blocks  # noqa: E402

TILE_RE = re.compile(r"development_(\d+)_(\d+)_tex0_alpha\.bin$")

DONOR_SCHEMA = pa.schema(
    [
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("has_real_terrain", pa.bool_()),
        ("donor_build_id", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("matched_chunks", pa.int32()),
        ("painted_chunks", pa.int32()),
        ("coverage", pa.float32()),
        ("rarity_score", pa.float32()),
        ("top_patterns", pa.list_(pa.string())),
    ]
)

BLOCK_SCHEMA = pa.schema(
    [
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("pattern_id", pa.string()),
        ("chunk_count", pa.int32()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("atlas_instances", pa.int32()),
        ("atlas_tiles", pa.int32()),
        ("donor_build_id", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
    ]
)


def _load_pairing(path: Path | None) -> dict[tuple[int, int], bool]:
    if path is None or not path.exists():
        return {}
    rows = pq.read_table(path).to_pylist()
    return {
        (int(row["tile_x"]), int(row["tile_y"])): bool(row.get("has_real_terrain", False))
        for row in rows
    }


def _load_atlas(atlas: Path) -> tuple[dict[str, list[tuple[str, str, int, int, int]]], dict[str, dict]]:
    patterns = {row["pattern_id"]: row for row in pq.read_table(atlas / "patterns.parquet").to_pylist()}
    instances: dict[str, list[tuple[str, str, int, int, int]]] = defaultdict(list)
    for row in pq.read_table(atlas / "instances.parquet").to_pylist():
        instances[row["pattern_id"]].append(
            (row["build_id"], row["map"], int(row["tile_x"]), int(row["tile_y"]), int(row["chunk"]))
        )
    return instances, patterns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-dir", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairing", type=Path, default=None)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    pairing = _load_pairing(args.pairing)
    instances, patterns = _load_atlas(args.atlas)

    donor_rows: list[dict] = []
    block_rows: list[dict] = []
    tiles_processed = 0
    tiles_with_matches = 0
    total_painted = 0
    total_matched = 0

    for path in sorted(args.alpha_dir.glob("development_*_tex0_alpha.bin")):
        match = TILE_RE.search(path.name)
        if not match:
            continue
        tile_x, tile_y = int(match.group(1)), int(match.group(2))
        alpha = np.fromfile(path, dtype="<f4").reshape(256, 256, 4)
        keys = alpha_key_grid(alpha)
        painted = [key for key in keys if key]
        tiles_processed += 1
        total_painted += len(painted)
        if not painted:
            continue

        # Rank donor tiles by matched chunks; rarity_score weights rare patterns higher.
        donor_matches: dict[tuple[str, str, int, int], int] = defaultdict(int)
        donor_rarity: dict[tuple[str, str, int, int], float] = defaultdict(float)
        donor_patterns: dict[tuple[str, str, int, int], list[str]] = defaultdict(list)
        for key in painted:
            pattern = patterns.get(key)
            if pattern is None:
                continue
            rarity = 1.0 / max(1, int(pattern["chunk_count"]))
            # Count each target chunk once per donor tile, even when the pattern
            # repeats many times inside that donor tile.
            donor_tiles_for_key = {
                (build_id, map_name, dx, dy)
                for build_id, map_name, dx, dy, _chunk in instances.get(key, [])
            }
            for donor in donor_tiles_for_key:
                donor_matches[donor] += 1
                donor_rarity[donor] += rarity
                if key not in donor_patterns[donor]:
                    donor_patterns[donor].append(key)

        if donor_matches:
            tiles_with_matches += 1
            total_matched += len(painted)
        ranked = sorted(
            donor_matches.items(),
            key=lambda item: (-item[1], -donor_rarity[item[0]], item[0]),
        )
        for donor, count in ranked[: args.top]:
            build_id, map_name, dx, dy = donor
            donor_rows.append(
                {
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "has_real_terrain": pairing.get((tile_x, tile_y), False),
                    "donor_build_id": build_id,
                    "donor_map": map_name,
                    "donor_tile_x": dx,
                    "donor_tile_y": dy,
                    "matched_chunks": count,
                    "painted_chunks": len(painted),
                    "coverage": count / len(painted),
                    "rarity_score": donor_rarity[donor],
                    "top_patterns": donor_patterns[donor][:8],
                }
            )

        # Macro scene pieces: grow the target's blocks and match them to atlas blocks.
        for block in grow_blocks(keys, 2):
            pattern = patterns.get(block["pattern_id"])
            if pattern is None:
                continue
            block_instances = instances.get(block["pattern_id"], [])
            donor_tiles = {(b, m, x, y) for b, m, x, y, _ in block_instances}
            first = sorted(donor_tiles)[0] if donor_tiles else ("", "", -1, -1)
            block_rows.append(
                {
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "pattern_id": block["pattern_id"],
                    "chunk_count": len(block["chunks"]),
                    "width": block["width"],
                    "height": block["height"],
                    "atlas_instances": int(pattern["chunk_count"]),
                    "atlas_tiles": int(pattern["tile_count"]),
                    "donor_build_id": first[0],
                    "donor_map": first[1],
                    "donor_tile_x": first[2],
                    "donor_tile_y": first[3],
                }
            )

    donor_rows.sort(key=lambda row: (row["tile_y"], row["tile_x"], -row["matched_chunks"]))
    block_rows.sort(key=lambda row: (-row["chunk_count"], row["tile_x"], row["tile_y"]))

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(donor_rows, schema=DONOR_SCHEMA), args.out / "alpha-query.parquet")
    pq.write_table(pa.Table.from_pylist(block_rows, schema=BLOCK_SCHEMA), args.out / "alpha-blocks.parquet")

    top_donors = sorted(
        {(r["donor_build_id"], r["donor_map"], r["donor_tile_x"], r["donor_tile_y"]): 0 for r in donor_rows}
    )
    summary = {
        "tiles_processed": tiles_processed,
        "tiles_with_matches": tiles_with_matches,
        "painted_chunks": total_painted,
        "matched_chunks": total_matched,
        "donor_rows": len(donor_rows),
        "block_rows": len(block_rows),
        "distinct_donor_tiles": len(top_donors),
        "top_blocks": block_rows[:10],
    }
    (args.out / "alpha-query-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "top_blocks"}, indent=2))
    print("top blocks:")
    for row in block_rows[:10]:
        print(
            f"  {row['pattern_id'][:8]} chunks={row['chunk_count']} "
            f"rect={row['width']}x{row['height']} target={row['tile_x']}_{row['tile_y']} "
            f"atlas_instances={row['atlas_instances']} donor={row['donor_build_id']} "
            f"{row['donor_map']} {row['donor_tile_x']}_{row['donor_tile_y']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
