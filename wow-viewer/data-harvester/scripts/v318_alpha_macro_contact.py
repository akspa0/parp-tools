"""Render the top alpha-mask macro blocks from the alpha paste atlas as a contact sheet.

Reads ``<atlas>/blocks.parquet`` (one row per grown block) and the archive's
``alpha_256`` signal, then draws the largest macro scene pieces (blocks of many
chunks sharing one alpha-mask paint) so the operator can see the works of art.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.correlate import _read_signal  # noqa: E402


def _build_to_rev(archive: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    revisions = archive / "revisions"
    if not revisions.exists():
        return mapping
    for rev_dir in revisions.iterdir():
        meta = rev_dir / "zarr.json"
        if not meta.exists():
            continue
        build_id = json.loads(meta.read_text(encoding="utf-8")).get("attributes", {}).get(
            "build_id", rev_dir.name
        )
        mapping[str(build_id)] = rev_dir.name
    return mapping


def _alpha_rgb(crop: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*crop.shape[:2], 3), dtype=np.float32)
    rgb[..., 0] = crop[..., 0]
    rgb[..., 1] = crop[..., 1]
    rgb[..., 2] = crop[..., 2]
    rgb += crop[..., 3:4] * 0.5
    return np.clip(rgb, 0, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("../output/zarr/donor-archive"))
    parser.add_argument("--atlas", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("../output/tmp/v318/alpha_macro_contact.png"))
    parser.add_argument("--top", type=int, default=16)
    parser.add_argument("--min-chunks", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=255)
    parser.add_argument("--cell", type=int, default=192)
    parser.add_argument("--cols", type=int, default=4)
    args = parser.parse_args()

    archive = args.archive.resolve()
    atlas = args.atlas.resolve() if args.atlas else archive / "pastes-alpha"
    blocks = pq.read_table(atlas / "blocks.parquet").to_pylist()
    blocks = [
        row
        for row in blocks
        if args.min_chunks <= row["chunk_count"] <= args.max_chunks
        # A full-tile uniform block is a tiling water/ocean paint, not a scene piece.
        and not (row["width"] == 16 and row["height"] == 16)
    ]
    blocks.sort(key=lambda row: (-row["chunk_count"], -row["width"] * row["height"]))
    top = blocks[: args.top]
    print(f"blocks in range: {len(blocks)}; rendering top {len(top)}")
    for row in top:
        print(
            f"  {row['block_id']} {row['pattern_id'][:8]} chunks={row['chunk_count']} "
            f"rect={row['width']}x{row['height']} {row['build_id']} {row['map']} "
            f"{row['tile_x']}_{row['tile_y']}"
        )

    build_to_rev = _build_to_rev(archive)
    cell = args.cell
    cols = args.cols
    rows = (len(top) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 24)), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    for index, block in enumerate(top):
        rev_id = build_to_rev.get(str(block["build_id"]))
        if rev_id is None:
            continue
        alpha = _read_signal(
            archive, rev_id, block["map"], "alpha_256", block["tile_x"], block["tile_y"]
        )
        if alpha is None:
            continue
        r0 = block["row_min"] * 16
        r1 = (block["row_min"] + block["height"]) * 16
        c0 = block["col_min"] * 16
        c1 = (block["col_min"] + block["width"]) * 16
        crop = np.asarray(alpha, dtype=np.float32)[r0:r1, c0:c1, :]
        image = Image.fromarray((_alpha_rgb(crop) * 255).astype(np.uint8), mode="RGB")
        image = image.resize((cell, cell), Image.Resampling.NEAREST)
        cx, cy = index % cols, index // cols
        sheet.paste(image, (cx * cell, cy * (cell + 24)))
        draw.text(
            (cx * cell + 4, cy * (cell + 24) + cell + 4),
            f"{block['pattern_id'][:8]} {block['chunk_count']}ch "
            f"{block['width']}x{block['height']} {block['build_id']} "
            f"{block['tile_x']}_{block['tile_y']}",
            fill=(230, 230, 230),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
