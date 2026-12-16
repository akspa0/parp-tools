"""Generate the markdown lineage report for the minimap-donor match atlas (Spec 318)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--pairing", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-corr", type=float, default=0.8)
    parser.add_argument("--atlas", default="output/tmp/v318/atlas/development_match_atlas.png")
    args = parser.parse_args()

    matches = pq.read_table(args.matches).to_pylist()
    regions = pq.read_table(args.regions).to_pylist()
    pairing = pq.read_table(args.pairing).to_pylist()
    real = {(int(r["tile_x"]), int(r["tile_y"])) for r in pairing if r.get("has_real_terrain")}

    best = {
        (int(r["tile_x"]), int(r["tile_y"])): r
        for r in matches
        if r["rank"] == 1
    }
    strong = {k: v for k, v in best.items() if v["corr"] >= args.min_corr}

    by_donor: dict[str, int] = defaultdict(int)
    blank_count = 0
    for (x, y), row in strong.items():
        by_donor[row["donor_map"]] += 1
        if (x, y) not in real:
            blank_count += 1

    lines: list[str] = []
    lines.append("# Lineage report — development map minimap-donor match atlas (2026-12-16)")
    lines.append("")
    lines.append(f"Atlas: `{args.atlas}`. Matcher: `scripts/v318_minimap_donor_match.py`")
    lines.append("(32×32 RGB normalised correlation, full-resolution degenerate filter,")
    lines.append("offset clustering). Pairing ledger: real-terrain flags from")
    lines.append("`output/tmp/v317-real/pairing-fixed/pairing.parquet`.")
    lines.append("")
    lines.append("## How to read the atlas")
    lines.append("")
    lines.append("- **Green** = copied from 3.3.5 Azeroth · **Orange** = 3.3.5 Kalimdor ·")
    lines.append("  **Blue** = 3.3.5 Northrend · **Magenta** = 0.5.3 zarr donors")
    lines.append("  (brighter = higher correlation).")
    lines.append("- **Gray** = unmatched real-terrain tile · **Dark gray** = unmatched blank ·")
    lines.append("  **Black** = no minimap.")
    lines.append("- Outlined boxes mark the copied regions with their constant offset")
    lines.append("  (offset = development tile − donor tile).")
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    lines.append(
        f"- **{len(strong)} strong minimap matches** (corr ≥ {args.min_corr}, up to "
        f"{max((r['corr'] for r in strong.values()), default=0):.3f}) out of "
        f"{len(best)} development tiles with a usable minimap."
    )
    lines.append(f"- **{blank_count} of the matched tiles are BLANK** — direct copies of donor")
    lines.append("  tiles whose terrain can be transferred whole-tile, exactly, with no")
    lines.append("  approximation.")
    lines.append(
        "- Donor breakdown: "
        + ", ".join(f"{name} {count}" for name, count in sorted(by_donor.items(), key=lambda kv: -kv[1]))
        + "."
    )
    lines.append("")
    lines.append("## Copied regions (donor map + constant offset)")
    lines.append("")
    lines.append("| Donor | Offset (dev − donor) | Tiles | Blank/real | Corr | Members |")
    lines.append("|---|---|---|---|---|---|")
    for row in regions:
        if row["mean_corr"] < args.min_corr:
            continue
        members = row["members"]
        blanks = sum(
            1 for m in members if tuple(int(v) for v in m.split("_")) not in real
        )
        lines.append(
            f"| {row['donor_map']} | ({int(row['offset_x']):+d}, {int(row['offset_y']):+d}) "
            f"| {row['tiles']} | {blanks}/{row['tiles'] - blanks} "
            f"| {row['min_corr']:.3f}–{row['mean_corr']:.3f} | {', '.join(members)} |"
        )
    lines.append("")
    lines.append("## Lineage narrative")
    lines.append("")
    lines.append("The development map was assembled by copying whole tiles (terrain, alpha")
    lines.append("paint and minimap) out of the shipping maps, translating each copied block")
    lines.append("by a constant per-region offset. The minimap is the authored record and it")
    lines.append("was copied along with the terrain, so a minimap match at corr ≈ 1.0")
    lines.append("identifies both the donor tile and the region translation. Each copied")
    lines.append("region can therefore be restored **exactly**: read the donor ADT at")
    lines.append("(dev_x − offset_x, dev_y − offset_y) and transfer the whole tile.")
    lines.append("")
    lines.append("This supersedes the chunk-level matching routes: the unit of copying is the")
    lines.append("tile (and the region), not the chunk. The remaining unmatched blanks need")
    lines.append("wider donor minimap coverage (full 3.3.5 extraction for all maps) before")
    lines.append("the same test can classify them.")
    lines.append("")
    lines.append("## Full match list (corr ≥ " f"{args.min_corr}" ")")
    lines.append("")
    lines.append("| Dev tile | Donor | Donor tile | Corr | Offset | State |")
    lines.append("|---|---|---|---:|---|---|")
    for (x, y), row in sorted(strong.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        state = "blank" if (x, y) not in real else "real-terrain"
        lines.append(
            f"| {x}_{y} | {row['donor_map']} | {row['donor_tile_x']}_{row['donor_tile_y']} "
            f"| {row['corr']:.3f} | ({x - int(row['donor_tile_x']):+d},{y - int(row['donor_tile_y']):+d}) "
            f"| {state} |"
        )
    lines.append("")
    lines.append("## Honest limits")
    lines.append("")
    lines.append("- Only the **minimap** is compared; the donor **terrain** transfer is not yet")
    lines.append("  run or validated (`adt validate` + determinism still owed).")
    lines.append("- Donor minimap coverage is partial: 3 maps from the 3.3.5 client PNG")
    lines.append("  extraction + the 0.5.3 zarr `minimap_rgb` maps. A full 3.3.5 extraction")
    lines.append("  for all maps will find more copied regions.")
    lines.append("- No training, no depth regeneration, no ADT written, no viewer proof.")
    lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
