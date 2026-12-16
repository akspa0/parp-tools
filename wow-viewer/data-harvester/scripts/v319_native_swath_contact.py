"""Render native 64x64 dev-vs-donor layer pairs from a native swath ledger (Spec 319 A3).

Each ledger row becomes one band: up to four MCLY layers, each shown as the
dev 64x64 MCAL alpha map beside the donor 64x64 MCAL alpha map, with texture-ID
labels, score and offset. Alpha maps are pasted at native resolution (no
resizing). This is an eye-verification artifact only; it writes no map.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.native_swaths import (  # noqa: E402
    ALPHA_SIZE,
    MAX_LAYERS,
    NativePaint,
    load_native_paint,
)

CELL = ALPHA_SIZE
LAYER_GAP = 16
LAYER_STRIDE = 2 * CELL + LAYER_GAP
ROW_HEADER = 20
LABEL_HEIGHT = 16
ROW_HEIGHT = ROW_HEADER + CELL + LABEL_HEIGHT
MARGIN = 8
SHEET_WIDTH = MARGIN * 2 + MAX_LAYERS * LAYER_STRIDE


def _rank(row: dict) -> tuple:
    """Best score first, then largest block, then deterministic address."""
    return (
        -float(row["score"]),
        -int(row["matched_chunks"]),
        float(row["alpha_mae"]),
        int(row["dev_tile_y"]),
        int(row["dev_tile_x"]),
        str(row["donor_tile"]),
        int(row["donor_chunk"]),
    )


def _alpha_image(alpha: bytes) -> Image.Image:
    """Native 64x64 grayscale alpha, converted to RGB for the sheet.

    A thin border makes a uniform-255 (fully opaque) map visible against the
    white sheet background; uniform maps are common generic paint and must not
    silently disappear from the eye-verification artifact.
    """
    image = Image.frombytes("L", (CELL, CELL), alpha).convert("RGB")
    ImageDraw.Draw(image).rectangle((0, 0, CELL - 1, CELL - 1), outline=(160, 160, 160))
    return image


def _blank() -> Image.Image:
    return Image.new("RGB", (CELL, CELL), (255, 255, 255))


def _load_paint(directory: Path, file_name: str) -> NativePaint | None:
    path = directory / file_name
    if not path.exists():
        return None
    try:
        return load_native_paint(path)
    except (ValueError, OSError) as exc:
        print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
        return None


def _find_dev_paint(directory: Path, tile_x: int, tile_y: int) -> str | None:
    """Real dumps use a ``development_`` prefix; accept bare names too."""
    for name in (f"development_{tile_x}_{tile_y}_paint.bin", f"{tile_x}_{tile_y}_paint.bin"):
        if (directory / name).exists():
            return name
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--dev-paint-dir", type=Path, required=True)
    parser.add_argument("--donor-paint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    rows = pq.read_table(args.ledger).to_pylist()
    rows.sort(key=_rank)
    selected = rows[: args.top] if args.top > 0 else rows

    rendered: list[tuple[dict, NativePaint, NativePaint]] = []
    skipped = 0
    paint_cache: dict[tuple[str, str], NativePaint | None] = {}
    for row in selected:
        dev_name = _find_dev_paint(args.dev_paint_dir, int(row["dev_tile_x"]), int(row["dev_tile_y"]))
        donor_name = str(row["donor_tile"])
        dev_key = ("dev", dev_name)
        donor_key = ("donor", donor_name)
        if dev_name is None:
            skipped += 1
            continue
        if dev_key not in paint_cache:
            paint_cache[dev_key] = _load_paint(args.dev_paint_dir, dev_name)
        if donor_key not in paint_cache:
            paint_cache[donor_key] = _load_paint(args.donor_paint_dir, donor_name)
        dev_paint = paint_cache[dev_key]
        donor_paint = paint_cache[donor_key]
        if dev_paint is None or donor_paint is None:
            skipped += 1
            continue
        rendered.append((row, dev_paint, donor_paint))

    sheet = Image.new("RGB", (SHEET_WIDTH, MARGIN * 2 + len(rendered) * ROW_HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for index, (row, dev_paint, donor_paint) in enumerate(rendered):
        top = MARGIN + index * ROW_HEIGHT
        dev_row, dev_col = int(row["row_min"]), int(row["col_min"])
        dev_stack = dev_paint.chunk_at(dev_row, dev_col)
        donor_stack = donor_paint.chunks[int(row["donor_chunk"])]
        header = (
            f"dev {int(row['dev_tile_x'])}_{int(row['dev_tile_y'])} -> {row['donor_tile']} "
            f"off=({int(row['offset_row'])},{int(row['offset_col'])}) "
            f"score={float(row['score']):.3f} mae={float(row['alpha_mae']):.3f} "
            f"{int(row['matched_chunks'])}ch"
        )
        draw.text((MARGIN, top), header, fill=(0, 0, 0))
        for layer_index in range(MAX_LAYERS):
            left_x = MARGIN + layer_index * LAYER_STRIDE
            dev_layer = dev_stack[layer_index] if layer_index < len(dev_stack) else None
            donor_layer = donor_stack[layer_index] if layer_index < len(donor_stack) else None
            sheet.paste(
                _alpha_image(dev_layer.alpha) if dev_layer is not None else _blank(),
                (left_x, top + ROW_HEADER),
            )
            sheet.paste(
                _alpha_image(donor_layer.alpha) if donor_layer is not None else _blank(),
                (left_x + CELL, top + ROW_HEADER),
            )
            dev_tid = dev_layer.texture_id if dev_layer is not None else "-"
            donor_tid = donor_layer.texture_id if donor_layer is not None else "-"
            uniform = ""
            if dev_layer is not None and len(set(dev_layer.alpha)) == 1:
                uniform = f" [uniform alpha={dev_layer.alpha[0]}]"
            draw.text(
                (left_x, top + ROW_HEADER + CELL + 2),
                f"dev tid={dev_tid} / donor tid={donor_tid}{uniform}",
                fill=(0, 0, 0),
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    if skipped:
        print(f"warning: skipped {skipped} ledger rows with missing paint files", file=sys.stderr)
    print(f"native-swath-contact: rows={len(rendered)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
