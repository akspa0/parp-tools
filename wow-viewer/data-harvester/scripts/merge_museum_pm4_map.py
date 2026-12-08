"""Merge the WoWMuseum development map folder with PM4-restored ADTs into one output.

This is a UNION merge, not an overlay:

  * Museum tiles are authoritative. Every tile the Museum already has keeps its own
    ADT bytes verbatim (terrain, textures, MMDX/MMID/MWMO/MWID, MDDF/MODF objects).
  * PM4-restored ADTs are added ONLY for tiles the Museum does not have. Those are the
    tiles that were "totally missing real terrain data".
  * The PM4 files are copied so the result is inspectable with PM4s intact.
  * The two WDTs are merged by OR-ing the MAIN HasAdt flags (union of tiles), keeping the
    Museum's MPHD/MWMO/MODF.

The previous version overlaid all 616 PM4 ADTs, which silently replaced 552 Museum tiles
with terrain-only ADTs and dropped their objects. This version never overwrites a Museum
tile; it verifies that with a SHA-256 comparison and fails loudly if it ever does.

Read-only on the sources; writes only under the output root.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
PM4_SRC = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
PM4_EXPORT = ROOT.parent / "output" / "exports" / "merged_development_pm4"
OUTPUT = ROOT.parent / "output" / "exports" / "merged_development"

TILES = 64
ENTRY = 8
MAP = "development"


def read_chunks(path: Path) -> dict[str, bytes]:
    data = path.read_bytes()
    out: dict[str, bytes] = {}
    pos = 0
    while pos + 8 <= len(data):
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        out[magic] = data[pos + 8 : pos + 8 + size]
        pos += 8 + size
    return out


def write_chunk(bw: io.BytesIO, magic: str, payload: bytes) -> None:
    bw.write(magic.encode("latin1")[::-1])
    bw.write(struct.pack("<I", len(payload)))
    bw.write(payload)


def main_flags(payload: bytes) -> list[int]:
    flags = [0] * (TILES * TILES)
    for i in range(TILES * TILES):
        if i * ENTRY + 4 <= len(payload):
            flags[i] = struct.unpack_from("<I", payload, i * ENTRY)[0]
    return flags


def merge_wdt(museum_wdt: Path, pm4_wdt: Path, out_wdt: Path) -> tuple[int, int, int]:
    m = read_chunks(museum_wdt)
    p = read_chunks(pm4_wdt)
    fm = main_flags(m.get("MAIN", b""))
    fp = main_flags(p.get("MAIN", b""))
    union_flags = [a | b for a, b in zip(fm, fp)]

    museum_tiles = sum(1 for f in fm if f & 1)
    pm4_tiles = sum(1 for f in fp if f & 1)
    union = sum(1 for f in union_flags if f & 1)

    main_payload = bytearray()
    for f in union_flags:
        main_payload += struct.pack("<II", f, 0)

    bw = io.BytesIO()
    write_chunk(bw, "MVER", m.get("MVER", struct.pack("<I", 18)))
    write_chunk(bw, "MPHD", m.get("MPHD", b"\x00" * 32))
    write_chunk(bw, "MAIN", bytes(main_payload))
    write_chunk(bw, "MWMO", m.get("MWMO", b""))
    write_chunk(bw, "MODF", m.get("MODF", b""))
    out_wdt.write_bytes(bw.getvalue())
    return museum_tiles, pm4_tiles, union


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--pm4-adt", type=Path, default=PM4_EXPORT)
    parser.add_argument("--pm4-src", type=Path, default=PM4_SRC)
    parser.add_argument("--map", default=MAP)
    args = parser.parse_args()

    out: Path = args.output
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    museum_adts = {p.name: p for p in args.museum.glob("*.adt")}
    pm4_adts = {p.name: p for p in args.pm4_adt.glob("*.adt")}
    overlap = sorted(set(museum_adts) & set(pm4_adts))
    pm4_only = sorted(set(pm4_adts) - set(museum_adts))
    museum_only = sorted(set(museum_adts) - set(pm4_adts))

    # 1. Copy every Museum file except the WDT (merged below).
    museum_files = 0
    for src in args.museum.iterdir():
        if not src.is_file():
            continue
        if src.name == f"{args.map}.wdt":
            continue
        shutil.copy2(src, out / src.name)
        museum_files += 1

    # 2. Add PM4-restored ADTs ONLY for tiles the Museum does not have.
    added = 0
    for name in pm4_only:
        shutil.copy2(pm4_adts[name], out / name)
        added += 1

    # 3. Copy the PM4 files so the result is inspectable with PM4s intact.
    pm4_files = 0
    for src in args.pm4_src.glob("*.pm4"):
        shutil.copy2(src, out / src.name)
        pm4_files += 1

    # 4. Merge the WDTs (union of tiles, Museum MPHD/MWMO/MODF preserved).
    museum_tiles, pm4_tiles, union = merge_wdt(
        args.museum / f"{args.map}.wdt", args.pm4_adt / f"{args.map}.wdt", out / f"{args.map}.wdt")

    # 5. Copy the PM4 WDL (the Museum has none).
    wdl = args.pm4_adt / f"{args.map}.wdl"
    if wdl.is_file():
        shutil.copy2(wdl, out / wdl.name)

    # 6. Verify no Museum tile was replaced: every overlapping tile must be byte-identical.
    replaced = [name for name in overlap if sha256(out / name) != sha256(museum_adts[name])]
    if replaced:
        raise SystemExit(f"ERROR: {len(replaced)} Museum tiles were modified, e.g. {replaced[:5]}")

    adt_total = len(list(out.glob("*.adt")))
    report = {
        "output": str(out),
        "map": args.map,
        "museumTiles": len(museum_adts),
        "pm4Tiles": len(pm4_adts),
        "overlapTiles": len(overlap),
        "museumOnlyTiles": len(museum_only),
        "pm4OnlyTilesAdded": added,
        "museumTilesPreserved": len(overlap),
        "museumTilesReplaced": len(replaced),
        "adtTotal": adt_total,
        "pm4FilesCopied": pm4_files,
        "museumFilesCopied": museum_files,
        "wdtTiles": {"museum": museum_tiles, "pm4": pm4_tiles, "union": union},
    }
    (out / "merge-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"output: {out}")
    print(f"  museum tiles (authoritative, preserved): {len(museum_adts)}")
    print(f"  PM4 tiles: {len(pm4_adts)}")
    print(f"  overlap (Museum kept, PM4 not applied): {len(overlap)}")
    print(f"  PM4-only tiles added: {added}")
    print(f"  Museum tiles replaced: {len(replaced)}")
    print(f"  ADTs in output: {adt_total}")
    print(f"  PM4 files copied: {pm4_files}")
    print(f"  WDT tiles: museum={museum_tiles} pm4={pm4_tiles} union={union}")


if __name__ == "__main__":
    main()
