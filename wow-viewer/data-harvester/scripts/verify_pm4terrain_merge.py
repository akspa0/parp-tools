"""Verify the per-chunk Museum+PM4 terrain merge.

For every tile that has a PM4 ADT, compare the Museum ADT with the merged ADT:
  - MTEX / MMDX / MWMO / MDDF / MODF must be preserved (same counts);
  - per-chunk MCLY texture ids must be preserved;
  - per-chunk MCVT heights must differ (PM4 terrain substituted).

For Museum-only tiles, the merged file must be byte-identical to the Museum file.

No writes.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MERGED = ROOT.parent / "output" / "exports" / "merged_development_pm4terrain"
PM4_SRC = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"

TILE_RE = re.compile(r"_(\d+)_(\d+)$")


def tile_of(stem: str) -> tuple[int, int] | None:
    m = TILE_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def read_chunks(data: bytes) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        out[magic] = (pos + 8, size)
        pos += 8 + size
    return out


def mtex_count(data: bytes, chunks: dict[str, tuple[int, int]]) -> int:
    if "MTEX" not in chunks:
        return 0
    off, size = chunks["MTEX"]
    return data[off : off + size].count(b"\x00")


def chunk_fields(data: bytes, chunks: dict[str, tuple[int, int]]) -> list[tuple[tuple[int, ...], tuple[float, ...]]]:
    """Return per-MCNK (mcly texture ids, mcvt heights)."""
    out: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
    if "MCIN" not in chunks:
        return out
    mcin_off, mcin_size = chunks["MCIN"]
    for i in range(min(256, mcin_size // 16)):
        mcnk = struct.unpack_from("<I", data, mcin_off + i * 16)[0]
        if mcnk == 0 or mcnk + 0x48 > len(data):
            out.append(((), ()))
            continue
        ofs_height = struct.unpack_from("<I", data, mcnk + 8 + 0x14)[0]
        ofs_layer = struct.unpack_from("<I", data, mcnk + 8 + 0x1C)[0]
        n_layers = struct.unpack_from("<I", data, mcnk + 8 + 0x0C)[0]

        heights: tuple[float, ...] = ()
        if ofs_height:
            sub = mcnk + ofs_height
            if data[sub : sub + 4][::-1] == b"MCVT":
                heights = struct.unpack_from("<145f", data, sub + 8)

        tex_ids: tuple[int, ...] = ()
        if ofs_layer and n_layers:
            sub = mcnk + ofs_layer
            if data[sub : sub + 4][::-1] == b"MCLY":
                tex_ids = tuple(
                    struct.unpack_from("<I", data, sub + 8 + j * 16)[0] for j in range(n_layers)
                )
        out.append((tex_ids, heights))
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--merged", type=Path, default=MERGED)
    parser.add_argument("--pm4-src", type=Path, default=PM4_SRC)
    args = parser.parse_args()

    pm4_tiles = {t for p in args.pm4_src.glob("*.pm4") if (t := tile_of(p.stem)) is not None}
    museum_by_tile = {t: p for p in args.museum.glob("*.adt") if (t := tile_of(p.stem)) is not None}
    merged_by_tile: dict[tuple[int, int], Path] = {}
    for p in args.merged.glob("*.adt"):
        t = tile_of(p.stem)
        if t is not None:
            merged_by_tile[t] = p

    print(f"museum tiles: {len(museum_by_tile)}  merged tiles: {len(merged_by_tile)}  pm4 tiles: {len(pm4_tiles)}")

    merged_ok = 0
    mtex_ok = mddf_ok = modf_ok = mcly_ok = 0
    chunks_ok = 0
    terrain_changed = 0
    delta_max: list[float] = []
    delta_mean: list[float] = []
    problems: list[str] = []

    for tile in sorted(pm4_tiles & set(museum_by_tile) & set(merged_by_tile)):
        m = museum_by_tile[tile].read_bytes()
        g = merged_by_tile[tile].read_bytes()
        mc, gc = read_chunks(m), read_chunks(g)

        # No top-level chunk may be lost: MH2O, MFBO, MCCV/MCLV carriers, etc. must survive.
        if set(mc.keys()) == set(gc.keys()):
            chunks_ok += 1
        else:
            problems.append(f"{tile}: chunk set changed {sorted(set(mc) - set(gc))} lost")

        if mtex_count(m, mc) == mtex_count(g, gc):
            mtex_ok += 1
        else:
            problems.append(f"{tile}: MTEX count changed")

        mddf_m = mc["MDDF"][1] // 36 if "MDDF" in mc else 0
        mddf_g = gc["MDDF"][1] // 36 if "MDDF" in gc else 0
        if mddf_m == mddf_g:
            mddf_ok += 1
        else:
            problems.append(f"{tile}: MDDF {mddf_m}->{mddf_g}")

        modf_m = mc["MODF"][1] // 64 if "MODF" in mc else 0
        modf_g = gc["MODF"][1] // 64 if "MODF" in gc else 0
        if modf_m == modf_g:
            modf_ok += 1
        else:
            problems.append(f"{tile}: MODF {modf_m}->{modf_g}")

        fm = chunk_fields(m, mc)
        fg = chunk_fields(g, gc)
        if len(fm) == len(fg) and all(a[0] == b[0] for a, b in zip(fm, fg)):
            mcly_ok += 1
        else:
            problems.append(f"{tile}: MCLY texture ids changed")

        deltas = [
            abs(x - y)
            for a, b in zip(fm, fg)
            for x, y in zip(a[1], b[1])
            if a[1] and b[1]
        ]
        if deltas:
            max_delta = max(deltas)
            mean_delta = sum(deltas) / len(deltas)
            delta_max.append(max_delta)
            delta_mean.append(mean_delta)
        if any(a[1] != b[1] for a, b in zip(fm, fg)):
            terrain_changed += 1
        else:
            problems.append(f"{tile}: MCVT unchanged (PM4 terrain not applied)")

        merged_ok += 1

    museum_only = sorted(set(museum_by_tile) - pm4_tiles)
    identical = sum(1 for t in museum_only if sha256(args.museum / museum_by_tile[t].name) == sha256(args.merged / museum_by_tile[t].name))

    print(f"merged tiles checked: {merged_ok}")
    print(f"  top-level chunk set preserved: {chunks_ok}/{merged_ok}")
    print(f"  MTEX preserved: {mtex_ok}/{merged_ok}")
    print(f"  MDDF preserved: {mddf_ok}/{merged_ok}")
    print(f"  MODF preserved: {modf_ok}/{merged_ok}")
    print(f"  MCLY texture ids preserved: {mcly_ok}/{merged_ok}")
    print(f"  MCVT terrain changed: {terrain_changed}/{merged_ok}")
    if delta_max:
        print(f"  |dZ| max: mean={sum(delta_max)/len(delta_max):.4f} "
              f"max={max(delta_max):.4f} yd")
        print(f"  |dZ| per-vertex mean: mean={sum(delta_mean)/len(delta_mean):.4f} yd")
    print(f"museum-only tiles byte-identical: {identical}/{len(museum_only)}")
    if problems:
        print(f"PROBLEMS ({len(problems)}):")
        for p in problems[:20]:
            print("  " + p)
    else:
        print("no problems")


if __name__ == "__main__":
    main()
