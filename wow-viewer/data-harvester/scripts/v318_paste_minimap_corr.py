"""Build the paste <-> minimap correlation on the 0.5.3 archive (Spec 318 piece 2).

For each 0.5.3 donor tile (which carries both ``alpha_256`` and ``minimap_rgb``),
compute per chunk the alpha-mask signature (the paste) and a minimap descriptor
(block-mean downsample of the 16x16x3 minimap sub-block). Aggregate per paste
pattern: the pattern's mean minimap appearance, its instance count, and a
diagnostic correlation between the alpha mask and the minimap channels.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402
from harvester.v316.pastes import chunk_alpha_signature  # noqa: E402

SCHEMA = pa.schema(
    [
        ("pattern_id", pa.string()),
        ("instances", pa.int64()),
        ("tiles", pa.int64()),
        ("minimap_desc", pa.list_(pa.float32())),
        ("alpha_minimap_corr", pa.float32()),
        ("first_build_id", pa.string()),
        ("first_map", pa.string()),
        ("first_tile_x", pa.int32()),
        ("first_tile_y", pa.int32()),
        ("first_chunk", pa.int32()),
    ]
)


def _tiles_from_signal(
    archive: Path, rev_id: str, map_name: str, kind: str
) -> list[tuple[int, int]]:
    root = archive / "revisions" / rev_id / "signals" / map_name / kind / "c"
    if not root.exists():
        return []
    tiles: list[tuple[int, int]] = []
    for y_dir in root.iterdir():
        if not y_dir.is_dir() or not y_dir.name.isdigit():
            continue
        for x_dir in y_dir.iterdir():
            if not x_dir.is_dir() or not x_dir.name.isdigit():
                continue
            tiles.append((int(y_dir.name), int(x_dir.name)))
    return sorted(tiles)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--rev-id", required=True)
    parser.add_argument("--maps", default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--desc-size", type=int, default=4)
    args = parser.parse_args()

    archive = args.archive.resolve()
    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}
    meta_path = archive / "revisions" / args.rev_id / "zarr.json"
    build_id = args.rev_id
    if meta_path.exists():
        build_id = json.loads(meta_path.read_text(encoding="utf-8")).get("attributes", {}).get(
            "build_id", args.rev_id
        )

    map_names = sorted(maps) if maps is not None else [
        p.name for p in (archive / "revisions" / args.rev_id / "signals").iterdir() if p.is_dir()
    ]

    pattern_descs: dict[str, list[np.ndarray]] = defaultdict(list)
    pattern_corrs: dict[str, list[float]] = defaultdict(list)
    pattern_tiles: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    pattern_first: dict[str, tuple[str, str, int, int, int]] = {}
    tiles_read = 0

    for map_name in map_names:
        alpha_tiles = set(_tiles_from_signal(archive, args.rev_id, map_name, "alpha_256"))
        minimap_tiles = set(_tiles_from_signal(archive, args.rev_id, map_name, "minimap_rgb"))
        for tile_y, tile_x in sorted(alpha_tiles & minimap_tiles):
            alpha = _read_signal(archive, args.rev_id, map_name, "alpha_256", tile_x, tile_y)
            minimap = _read_signal(archive, args.rev_id, map_name, "minimap_rgb", tile_x, tile_y)
            if alpha is None or minimap is None:
                continue
            alpha = np.asarray(alpha, dtype=np.float32)
            minimap = np.asarray(minimap, dtype=np.float32)
            tiles_read += 1
            for chunk in range(256):
                key = chunk_alpha_signature(alpha, chunk)
                if not key:
                    continue
                row, col = divmod(chunk, 16)
                sub = minimap[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
                factor = 16 // args.desc_size
                desc = sub.reshape(
                    args.desc_size, factor, args.desc_size, factor, 3
                ).mean(axis=(1, 3))
                pattern_descs[key].append(desc.reshape(-1).astype(np.float32))
                # Diagnostic: best alpha-layer vs minimap-channel correlation.
                best = 0.0
                for layer in range(4):
                    for channel in range(3):
                        best = max(
                            best,
                            abs(_corr(alpha[..., layer][row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16], sub[..., channel])),
                        )
                pattern_corrs[key].append(best)
                pattern_tiles[key].add((map_name, tile_x, tile_y))
                if key not in pattern_first:
                    pattern_first[key] = (build_id, map_name, tile_x, tile_y, chunk)

    rows: list[dict] = []
    for key, descs in pattern_descs.items():
        if len(descs) < 2:
            continue
        first = pattern_first[key]
        rows.append(
            {
                "pattern_id": key,
                "instances": len(descs),
                "tiles": len(pattern_tiles[key]),
                "minimap_desc": np.mean(np.stack(descs), axis=0).astype(np.float32).tolist(),
                "alpha_minimap_corr": float(np.mean(pattern_corrs[key])),
                "first_build_id": first[0],
                "first_map": first[1],
                "first_tile_x": first[2],
                "first_tile_y": first[3],
                "first_chunk": first[4],
            }
        )
    rows.sort(key=lambda row: (-row["instances"], row["pattern_id"]))

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), args.out / "paste-minimap.parquet")
    summary = {
        "rev_id": args.rev_id,
        "build_id": build_id,
        "tiles_read": tiles_read,
        "patterns": len(rows),
        "instances": sum(row["instances"] for row in rows),
        "mean_alpha_minimap_corr": float(np.mean([row["alpha_minimap_corr"] for row in rows])) if rows else 0.0,
    }
    (args.out / "paste-minimap-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("top patterns by instances:")
    for row in rows[:10]:
        print(
            f"  {row['pattern_id'][:8]} instances={row['instances']} tiles={row['tiles']} "
            f"corr={row['alpha_minimap_corr']:.3f} first={row['first_map']} "
            f"{row['first_tile_x']}_{row['first_tile_y']}/{row['first_chunk']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
