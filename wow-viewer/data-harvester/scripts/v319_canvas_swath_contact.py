"""Render top canvas-swath candidates as dev-vs-donor alpha canvases (Spec 319 A5).

Each ledger row becomes one band: the dev assembled canvas beside the donor
assembled canvas at native resolution (window*64 square, e.g. 256x256 for the
default 4x4 window). These are the actual brush shapes -- roads, rivers, fields
-- not per-chunk blobs or uniform blankets. Eye-verification artifact only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.canvas_swaths import assemble_layer_canvas  # noqa: E402
from harvester.v319.native_swaths import ALPHA_SIZE, load_native_paint  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "output/tmp/v319/canvas-swath-contact.png"
DEFAULT_WINDOW_SIDE = 4 * ALPHA_SIZE
HEADER_HEIGHT = 22
LABEL_HEIGHT = 16
MARGIN = 8
GAP = 16


def _rank(row: dict) -> tuple:
    """Best score first, then lowest MAE, then stable addresses."""
    return (
        -float(row["score"]),
        float(row["canvas_mae"]),
        str(row["dev_tile"]),
        int(row["dev_row0"]),
        int(row["dev_col0"]),
        int(row["layer_index"]),
        str(row["donor_tile"]),
        int(row["donor_row0"]),
        int(row["donor_col0"]),
    )


def _canvas_image(canvas: bytes, side: int) -> tuple[Image.Image, int]:
    """Native-resolution alpha canvas, contrast-stretched so low-opacity paint is visible.

    Real MCAL alpha is often faint (graded bytes in the 1..35 range), which is
    nearly black on a raw 0..255 grayscale. Stretching the 99th percentile of
    non-zero alpha to white reveals the actual brush shape without resizing or
    changing the canvas geometry. The white point is returned for the label.
    """
    array = np.frombuffer(canvas, dtype=np.uint8)
    non_zero = array[array > 0]
    white_point = int(np.percentile(non_zero, 99)) if non_zero.size else 255
    white_point = max(1, white_point)
    scaled = np.clip(array.astype(np.float32) * (255.0 / white_point), 0, 255).astype(np.uint8)
    image = Image.fromarray(scaled.reshape(side, side), mode="L").convert("RGB")
    ImageDraw.Draw(image).rectangle((0, 0, side - 1, side - 1), outline=(128, 128, 128))
    return image, white_point


def _load_paint(directory: Path, name: str):
    path = directory / name
    if not path.exists():
        return None
    try:
        return load_native_paint(path)
    except (ValueError, OSError) as exc:
        print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--dev-paint-dir", type=Path, required=True)
    parser.add_argument("--donor-paint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument(
        "--min-informative",
        type=float,
        default=0.0,
        help="minimum graded-canvas fraction shown (0 = show all ledger candidates)",
    )
    args = parser.parse_args()

    rows = pq.read_table(args.ledger).to_pylist()
    rows = [row for row in rows if float(row["informative_fraction"]) >= args.min_informative]
    rows.sort(key=_rank)
    selected = rows[: args.top] if args.top > 0 else rows

    rendered: list[tuple[dict, bytes, bytes]] = []
    cache: dict[tuple[str, str], object] = {}
    skipped = 0
    for row in selected:
        dev_name = str(row["dev_tile"])
        donor_name = str(row["donor_tile"])
        dev_key = ("dev", dev_name)
        donor_key = ("donor", donor_name)
        if dev_key not in cache:
            cache[dev_key] = _load_paint(args.dev_paint_dir, dev_name)
        if donor_key not in cache:
            cache[donor_key] = _load_paint(args.donor_paint_dir, donor_name)
        dev_paint = cache[dev_key]
        donor_paint = cache[donor_key]
        if dev_paint is None or donor_paint is None:
            skipped += 1
            continue
        window = int(row["window"])
        layer_index = int(row["layer_index"])
        dev_canvas = assemble_layer_canvas(
            dev_paint, int(row["dev_row0"]), int(row["dev_col0"]), window, window, layer_index
        )
        donor_canvas = assemble_layer_canvas(
            donor_paint,
            int(row["donor_row0"]),
            int(row["donor_col0"]),
            window,
            window,
            layer_index,
        )
        rendered.append((row, dev_canvas, donor_canvas))

    side = DEFAULT_WINDOW_SIDE
    if rendered:
        side = int(rendered[0][0]["window"]) * ALPHA_SIZE
    row_height = HEADER_HEIGHT + side + LABEL_HEIGHT
    sheet_width = MARGIN * 2 + side * 2 + GAP
    sheet_height = MARGIN * 2 + len(rendered) * row_height
    sheet = Image.new("RGB", (sheet_width, sheet_height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for index, (row, dev_canvas, donor_canvas) in enumerate(rendered):
        top = MARGIN + index * row_height
        header = (
            f"dev {row['dev_tile']} w=({row['dev_row0']},{row['dev_col0']}) -> "
            f"{row['donor_tile']} w=({row['donor_row0']},{row['donor_col0']}) "
            f"off=({row['offset_row']},{row['offset_col']}) L{row['layer_index']} "
            f"mae={float(row['canvas_mae']):.3f} score={float(row['score']):.3f} "
            f"graded={float(row['informative_fraction']):.3f}"
        )
        draw.text((MARGIN, top), header, fill=(0, 0, 0))
        dev_image, dev_white = _canvas_image(dev_canvas, side)
        donor_image, donor_white = _canvas_image(donor_canvas, side)
        sheet.paste(dev_image, (MARGIN, top + HEADER_HEIGHT))
        sheet.paste(donor_image, (MARGIN + side + GAP, top + HEADER_HEIGHT))
        draw.text(
            (MARGIN, top + HEADER_HEIGHT + side + 2),
            f"dev canvas {side}x{side} (stretch white={dev_white})",
            fill=(0, 0, 0),
        )
        draw.text(
            (MARGIN + side + GAP, top + HEADER_HEIGHT + side + 2),
            f"donor canvas {side}x{side} (stretch white={donor_white})",
            fill=(0, 0, 0),
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    if skipped:
        print(f"warning: skipped {skipped} ledger rows with missing paint files", file=sys.stderr)
    print(f"canvas-swath-contact: rows={len(rendered)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
