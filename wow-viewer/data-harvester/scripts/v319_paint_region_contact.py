"""Render top paint-region candidates as dev-vs-donor masked fields (Spec 319 A6).

Each ledger row becomes one band: the dev painted region's native 64x64 field
beside the donor region's field at the matched offset (native PAINT1 when a
donor paint dir is supplied, otherwise zarr ``alpha_256`` upsampled to 64x64).
Both panels are contrast-stretched so faint MCAL alpha is visible; the geometry
is the region's native bbox, no resizing. The donor source is labelled on each
band. Eye-verification artifact only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.native_swaths import load_native_paint  # noqa: E402
from harvester.v319.paint_regions import (  # noqa: E402
    DEFAULT_PAINT_THRESHOLD,
    _revision_build_map,
    discover_paint_regions,
    donor_region_field,
)

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "output/tmp/v319/paint-region-contact.png"
HEADER_HEIGHT = 22
LABEL_HEIGHT = 16
MARGIN = 8
GAP = 16
MAX_PANEL = 256


def _rank(row: dict) -> tuple:
    return (
        -int(row.get("same_coordinate", False)),
        -int(row.get("distinctive", False)),
        -float(row.get("rank_score", row["score"])),
        -float(row["score"]),
        -int(row["consensus_chunks"]),
        float(row["masked_mae"]),
        int(row["dev_tile_x"]),
        int(row["dev_tile_y"]),
        int(row["dev_row_min"]),
        int(row["dev_col_min"]),
        str(row["donor_build"]),
        str(row["donor_map"]),
        int(row["donor_tile_x"]),
        int(row["donor_tile_y"]),
    )


def _field_image(field: np.ndarray, side: int) -> tuple[Image.Image, int]:
    """Contrast-stretched grayscale field, resized to ``side`` for the sheet."""
    non_zero = field[field > 0]
    white_point = float(np.percentile(non_zero, 99)) if non_zero.size else 1.0
    white_point = max(white_point, 1e-6)
    scaled = np.clip(field * (255.0 / white_point), 0, 255).astype(np.uint8)
    image = Image.fromarray(scaled, mode="L").resize((side, side), Image.NEAREST).convert("RGB")
    ImageDraw.Draw(image).rectangle((0, 0, side - 1, side - 1), outline=(128, 128, 128))
    return image, int(round(white_point * 255))


def _load_paint(directory: Path, tile_x: int, tile_y: int):
    path = directory / f"development_{tile_x}_{tile_y}_paint.bin"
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
    parser.add_argument("--donor-paint-dir", type=Path, default=None)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--paint-threshold", type=float, default=DEFAULT_PAINT_THRESHOLD)
    args = parser.parse_args()

    rows = pq.read_table(args.ledger).to_pylist()
    rows.sort(key=_rank)
    selected = rows[: args.top] if args.top > 0 else rows

    rev_by_build = _revision_build_map(args.archive)
    cache: dict[tuple[str, str, int, int], np.ndarray | None] = {}
    native_cache: dict[tuple[str, int, int], object] = {}
    paint_cache: dict[tuple[int, int], object] = {}
    rendered: list[tuple[dict, np.ndarray, np.ndarray, str]] = []
    skipped = 0
    for row in selected:
        dev_x, dev_y = int(row["dev_tile_x"]), int(row["dev_tile_y"])
        if (dev_x, dev_y) not in paint_cache:
            paint_cache[(dev_x, dev_y)] = _load_paint(args.dev_paint_dir, dev_x, dev_y)
        paint = paint_cache[(dev_x, dev_y)]
        if paint is None:
            skipped += 1
            continue
        regions = discover_paint_regions(paint, paint_threshold=args.paint_threshold)
        region = next(
            (
                item
                for item in regions
                if item.row_min == int(row["dev_row_min"])
                and item.col_min == int(row["dev_col_min"])
                and item.height == int(row["dev_height"])
                and item.width == int(row["dev_width"])
            ),
            None,
        )
        if region is None:
            skipped += 1
            continue
        donor_field, _donor_mask, donor_source = donor_region_field(
            args.archive,
            rev_by_build,
            str(row["donor_build"]),
            str(row["donor_map"]),
            int(row["donor_tile_x"]),
            int(row["donor_tile_y"]),
            region,
            int(row["offset_row"]),
            int(row["offset_col"]),
            args.paint_threshold,
            cache,
            donor_paint_dir=args.donor_paint_dir,
            native_cache=native_cache,
        )
        rendered.append((row, region.field, donor_field, donor_source))

    if not rendered:
        print("paint-region-contact: no rows rendered", file=sys.stderr)
        return 1

    max_height = max(field.shape[0] for _, field, _, _ in rendered)
    max_width = max(field.shape[1] for _, field, _, _ in rendered)
    scale = min(1.0, MAX_PANEL / max(max_height, max_width))
    panel_height = max(1, int(round(max_height * scale)))
    panel_width = max(1, int(round(max_width * scale)))
    row_height = HEADER_HEIGHT + panel_height + LABEL_HEIGHT
    sheet_width = MARGIN * 2 + panel_width * 2 + GAP
    sheet_height = MARGIN * 2 + len(rendered) * row_height
    sheet = Image.new("RGB", (sheet_width, sheet_height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for index, (row, dev_field, donor_field, donor_source) in enumerate(rendered):
        top = MARGIN + index * row_height
        header = (
            f"dev {row['dev_tile_x']}_{row['dev_tile_y']} region "
            f"({row['dev_row_min']},{row['dev_col_min']}) {row['dev_height']}x{row['dev_width']} "
            f"chunks={row['dev_chunk_count']} -> {row['donor_build']}:{row['donor_map']} "
            f"{row['donor_tile_x']}_{row['donor_tile_y']} off=({row['offset_row']},{row['offset_col']}) "
            f"cons={row['consensus_chunks']} mae={float(row['masked_mae']):.3f} "
            f"corr={float(row['masked_corr']):.3f} iou={float(row['mask_iou']):.3f} "
            f"dens={float(row['density_ratio']):.2f} score={float(row['score']):.3f} "
            f"donor_source={donor_source}"
        )
        draw.text((MARGIN, top), header, fill=(0, 0, 0))
        dev_image, dev_white = _field_image(dev_field, panel_width)
        donor_image, donor_white = _field_image(donor_field, panel_width)
        sheet.paste(dev_image, (MARGIN, top + HEADER_HEIGHT))
        sheet.paste(donor_image, (MARGIN + panel_width + GAP, top + HEADER_HEIGHT))
        draw.text(
            (MARGIN, top + HEADER_HEIGHT + panel_height + 2),
            f"dev field {dev_field.shape[1]}x{dev_field.shape[0]} (stretch white={dev_white})",
            fill=(0, 0, 0),
        )
        draw.text(
            (MARGIN + panel_width + GAP, top + HEADER_HEIGHT + panel_height + 2),
            f"donor field {donor_field.shape[1]}x{donor_field.shape[0]} "
            f"source={donor_source} (stretch white={donor_white})",
            fill=(0, 0, 0),
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    if skipped:
        print(f"warning: skipped {skipped} ledger rows", file=sys.stderr)
    print(f"paint-region-contact: rows={len(rendered)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
