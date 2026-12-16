"""Correlation search: match development alpha masks to donor tiles across the corpus.

The exact-hash paste atlas only matched flat paint regions. The development map's
alpha masks are continuous paintings (roads, rivers, fields, towns; mountain blobs
are fractals across multiple layers), so match by per-layer normalised correlation
of the 4-layer alpha mask. A flat layer has zero variance and contributes 0, so the
detail score is the mean of the per-layer correlations (not the combined one, which
is dominated by flat green layers).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402

TILE_RE = re.compile(r"development_(\d+)_(\d+)_tex0_alpha\.bin$")

RESULT_SCHEMA = pa.schema(
    [
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("rank", pa.int32()),
        ("donor_build_id", pa.string()),
        ("donor_map", pa.string()),
        ("donor_tile_x", pa.int32()),
        ("donor_tile_y", pa.int32()),
        ("detail_corr", pa.float32()),
        ("combined_corr", pa.float32()),
        ("layer_corrs", pa.list_(pa.float32())),
    ]
)


def _tiles_from_signal(
    archive: Path, rev_id: str, map_name: str, kind: str = "alpha_256"
) -> list[tuple[int, int]]:
    """Enumerate tiles from the signal's chunk directory (avoids loading the 424 MB catalog)."""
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


def _downsample(alpha: np.ndarray, size: int) -> np.ndarray:
    factor = 256 // size
    return alpha.reshape(size, factor, size, factor, 4).mean(axis=(1, 3))


def _normalise(flat: np.ndarray) -> np.ndarray:
    flat = flat.astype(np.float64)
    flat = flat - flat.mean()
    norm = np.linalg.norm(flat)
    return flat / norm if norm > 0 else flat


def _layer_matrix(alpha: np.ndarray, size: int) -> np.ndarray:
    """(4, size*size) normalised per-layer vectors."""
    small = _downsample(alpha, size)
    return np.stack([_normalise(small[..., layer].reshape(-1)) for layer in range(4)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rev-ids", required=True, help="comma-separated revision ids")
    parser.add_argument("--maps", default="all")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    archive = args.archive.resolve()
    rev_ids = [r.strip() for r in args.rev_ids.split(",") if r.strip()]
    maps = None if args.maps == "all" else {m.strip() for m in args.maps.split(",") if m.strip()}

    donor_meta: list[tuple[str, str, int, int]] = []
    donor_layers: list[np.ndarray] = []
    for rev_id in rev_ids:
        build_id = rev_id
        meta_path = archive / "revisions" / rev_id / "zarr.json"
        if meta_path.exists():
            build_id = json.loads(meta_path.read_text(encoding="utf-8")).get("attributes", {}).get(
                "build_id", rev_id
            )
        map_names = sorted(maps) if maps is not None else [
            p.name for p in (archive / "revisions" / rev_id / "signals").iterdir() if p.is_dir()
        ]
        for map_name in map_names:
            for tile_y, tile_x in _tiles_from_signal(archive, rev_id, map_name):
                alpha = _read_signal(archive, rev_id, map_name, "alpha_256", tile_x, tile_y)
                if alpha is None:
                    continue
                donor_meta.append((build_id, map_name, tile_x, tile_y))
                donor_layers.append(_layer_matrix(np.asarray(alpha, dtype=np.float32), args.size))
    print(f"donor tiles: {len(donor_meta)}")
    donor_stack = np.stack(donor_layers)  # (N, 4, D)

    rows: list[dict] = []
    for path in sorted(args.alpha_dir.glob("development_*_tex0_alpha.bin")):
        match = TILE_RE.search(path.name)
        if not match:
            continue
        tile_x, tile_y = int(match.group(1)), int(match.group(2))
        target = np.fromfile(path, dtype="<f4").reshape(256, 256, 4)
        target_layers = _layer_matrix(target, args.size)  # (4, D)
        # Per-layer correlation: (4, N)
        layer_corr = np.einsum("ld,nld->ln", target_layers, donor_stack)
        detail_corr = layer_corr.mean(axis=0)
        combined = _normalise(_downsample(target, args.size).reshape(-1)) @ np.stack(
            [_normalise(d.reshape(-1)) for d in donor_stack.reshape(len(donor_meta), -1)]
        ).T
        order = np.argsort(-detail_corr)[: args.top]
        for rank, index in enumerate(order, start=1):
            build_id, map_name, dx, dy = donor_meta[int(index)]
            rows.append(
                {
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "rank": rank,
                    "donor_build_id": build_id,
                    "donor_map": map_name,
                    "donor_tile_x": dx,
                    "donor_tile_y": dy,
                    "detail_corr": float(detail_corr[int(index)]),
                    "combined_corr": float(combined[int(index)]),
                    "layer_corrs": [float(v) for v in layer_corr[:, int(index)]],
                }
            )

    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=RESULT_SCHEMA), args.out / "alpha-corr.parquet")
    best = [row for row in rows if row["rank"] == 1]
    best.sort(key=lambda row: -row["detail_corr"])
    summary = {
        "tiles": len(best),
        "donor_tiles": len(donor_meta),
        "top_matches": best[:20],
    }
    (args.out / "alpha-corr-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"tiles: {len(best)}")
    for row in best[:20]:
        print(
            f"  {row['tile_x']}_{row['tile_y']} -> {row['donor_build_id']} {row['donor_map']} "
            f"{row['donor_tile_x']}_{row['donor_tile_y']} detail={row['detail_corr']:.3f} "
            f"combined={row['combined_corr']:.3f} "
            f"layers={[round(c, 2) for c in row['layer_corrs']]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
