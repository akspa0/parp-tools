"""Render the top alpha-guided swath matches as a four-panel contact sheet (Spec 319 A2).

Each swath row shows, left to right: dev alpha crop, donor alpha crop, dev
minimap crop, donor minimap crop. This is the operator's eye-verification
artifact for the swath ledger; it renders evidence only and writes no map.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.swaths import (  # noqa: E402
    alpha_crop_rgb,
    load_dev_alpha_grid,
    load_dev_minimap,
    load_donor_alpha_grid,
    load_donor_minimap,
)

PANELS = ("dev alpha", "donor alpha", "dev minimap", "donor minimap")


def _rank(row: dict) -> tuple:
    """Verified first, then minimap agreement, then swath size, then address."""
    return (
        0 if row["verdict"] == "verified" else 1,
        -float(row["minimap_corr"]),
        -int(row["chunk_count"]),
        int(row["dev_tile_y"]),
        int(row["dev_tile_x"]),
        str(row["swath_key"]),
        str(row["donor_build_id"]),
        str(row["donor_map"]),
        int(row["donor_tile_x"]),
        int(row["donor_tile_y"]),
    )


def _panel(image: np.ndarray, cell: int) -> Image.Image:
    """Scale a float RGB crop to a cell, nearest-neighbour for alpha blocks."""
    array = np.clip(image, 0, 1)
    result = Image.fromarray((array * 255).astype(np.uint8), mode="RGB")
    return result.resize((cell, cell), Image.Resampling.NEAREST)


def _blank(cell: int) -> Image.Image:
    return Image.new("RGB", (cell, cell), (32, 32, 36))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--dev-alpha-dir", type=Path, required=True)
    parser.add_argument("--minimap-dir", type=Path, required=True)
    parser.add_argument("--donor-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="zarr archive for donor alpha")
    parser.add_argument("--out", type=Path, default=Path("../output/tmp/v319/swath-contact.png"))
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--cell", type=int, default=160)
    args = parser.parse_args()

    rows = pq.read_table(args.ledger).to_pylist()
    rows.sort(key=_rank)
    top = rows[: args.top] if args.top > 0 else rows
    print(f"ledger rows: {len(rows)}; rendering top {len(top)}")

    cell = args.cell
    label_height = 40
    header_height = 24
    sheet = Image.new(
        "RGB",
        (len(PANELS) * cell, header_height + len(top) * (cell + label_height)),
        (18, 18, 20),
    )
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(PANELS):
        draw.text((column * cell + 4, 6), title, fill=(230, 230, 230))

    dev_alpha_cache: dict[tuple[int, int], np.ndarray | None] = {}
    dev_minimap_cache: dict[tuple[int, int], np.ndarray | None] = {}
    donor_alpha_cache: dict[tuple[str, str, int, int], np.ndarray | None] = {}
    donor_minimap_cache: dict[tuple[str, str, int, int], np.ndarray | None] = {}

    for index, row in enumerate(top):
        tile_x, tile_y = int(row["dev_tile_x"]), int(row["dev_tile_y"])
        build_id, map_name = str(row["donor_build_id"]), str(row["donor_map"])
        donor_x, donor_y = int(row["donor_tile_x"]), int(row["donor_tile_y"])
        offset_row, offset_col = int(row["offset_row"]), int(row["offset_col"])
        rect = (
            int(row["row_min"]),
            int(row["col_min"]),
            int(row["height"]),
            int(row["width"]),
        )
        donor_rect = (
            rect[0] - offset_row,
            rect[1] - offset_col,
            rect[2],
            rect[3],
        )

        if (tile_x, tile_y) not in dev_alpha_cache:
            path = args.dev_alpha_dir / f"development_{tile_x}_{tile_y}_tex0_alpha.bin"
            if not path.exists():
                path = args.dev_alpha_dir / f"development_{tile_x}_{tile_y}_alpha.bin"
            dev_alpha_cache[(tile_x, tile_y)] = (
                load_dev_alpha_grid(path) if path.exists() else None
            )
        if (tile_x, tile_y) not in dev_minimap_cache:
            dev_minimap_cache[(tile_x, tile_y)] = load_dev_minimap(args.minimap_dir, tile_x, tile_y)

        donor_key = (build_id, map_name, donor_x, donor_y)
        if donor_key not in donor_alpha_cache:
            donor_alpha_cache[donor_key] = load_donor_alpha_grid(
                args.archive, build_id, map_name, donor_x, donor_y
            )
        if donor_key not in donor_minimap_cache:
            donor_minimap_cache[donor_key] = load_donor_minimap(
                args.donor_root, build_id, map_name, donor_x, donor_y, archive=args.archive
            )

        dev_alpha = dev_alpha_cache[(tile_x, tile_y)]
        donor_alpha = donor_alpha_cache[donor_key]
        dev_minimap = dev_minimap_cache[(tile_x, tile_y)]
        donor_minimap = donor_minimap_cache[donor_key]

        panels: list[Image.Image] = []
        panels.append(
            _panel(alpha_crop_rgb(dev_alpha, rect), cell) if dev_alpha is not None else _blank(cell)
        )
        panels.append(
            _panel(alpha_crop_rgb(donor_alpha, donor_rect), cell)
            if donor_alpha is not None
            else _blank(cell)
        )
        if dev_minimap is not None:
            r0, c0 = rect[0] * 16, rect[1] * 16
            crop = dev_minimap[r0 : r0 + rect[2] * 16, c0 : c0 + rect[3] * 16] / 255.0
            panels.append(_panel(crop, cell))
        else:
            panels.append(_blank(cell))
        if donor_minimap is not None:
            dr0, dc0 = donor_rect[0] * 16, donor_rect[1] * 16
            crop = donor_minimap[dr0 : dr0 + donor_rect[2] * 16, dc0 : dc0 + donor_rect[3] * 16]
            panels.append(_panel(crop / 255.0, cell))
        else:
            panels.append(_blank(cell))

        band_top = header_height + index * (cell + label_height)
        for column, panel in enumerate(panels):
            sheet.paste(panel, (column * cell, band_top))
        label = (
            f"dev {tile_x}_{tile_y} {rect[3]}x{rect[2]} {row['chunk_count']}ch "
            f"-> {build_id} {map_name} {donor_x}_{donor_y} "
            f"off=({offset_row},{offset_col}) corr={float(row['minimap_corr']):.3f} "
            f"{row['verdict']}"
        )
        draw.text((4, band_top + cell + 4), label, fill=(230, 230, 230))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
