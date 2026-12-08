"""Merge the WoWMuseum development map folder with PM4-restored ADTs into one output.

Steps:
  1. Copy the Museum map folder to the output (base: 2,303 ADTs + WDT).
  2. Overlay the PM4-restored ADTs (616 tiles) from the PM4 export folder.
  3. Copy the PM4 files into the output so the result is inspectable with PM4s intact.
  4. Merge the two WDTs: OR the MAIN HasAdt flags so the union of tiles is registered.

Read-only on the sources; writes only under the output root.
"""
from __future__ import annotations

import argparse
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


def write_chunk(bw, magic: str, payload: bytes) -> None:
    bw.write(magic.encode("latin1")[::-1])
    bw.write(struct.pack("<I", len(payload)))
    bw.write(payload)


def merge_wdt(museum_wdt: Path, pm4_wdt: Path, out_wdt: Path) -> tuple[int, int, int]:
    m = read_chunks(museum_wdt)
    p = read_chunks(pm4_wdt)
    main_m = m.get("MAIN", b"")
    main_p = p.get("MAIN", b"")
    flags = [0] * (TILES * TILES)
    for i in range(TILES * TILES):
        fm = struct.unpack_from("<I", main_m, i * ENTRY)[0] if i * ENTRY + 4 <= len(main_m) else 0
        fp = struct.unpack_from("<I", main_p, i * ENTRY)[0] if i * ENTRY + 4 <= len(main_p) else 0
        flags[i] = fm | fp
    museum_tiles = sum(1 for i in range(TILES * TILES)
                       if i * ENTRY + 4 <= len(main_m) and struct.unpack_from("<I", main_m, i * ENTRY)[0] & 1)
    pm4_tiles = sum(1 for i in range(TILES * TILES)
                    if i * ENTRY + 4 <= len(main_p) and struct.unpack_from("<I", main_p, i * ENTRY)[0] & 1)
    union = sum(1 for f in flags if f & 1)

    main_payload = bytearray()
    for f in flags:
        main_payload += struct.pack("<II", f, 0)

    with out_wdt.open("wb") as fh:
        import io
        bw = io.BytesIO()
        write_chunk(bw, "MVER", m.get("MVER", struct.pack("<I", 18)))
        write_chunk(bw, "MPHD", m.get("MPHD", b"\x00" * 32))
        write_chunk(bw, "MAIN", bytes(main_payload))
        write_chunk(bw, "MWMO", m.get("MWMO", b""))
        write_chunk(bw, "MODF", m.get("MODF", b""))
        fh.write(bw.getvalue())
    return museum_tiles, pm4_tiles, union


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. Copy the Museum folder as the base.
    museum_files = 0
    for src in MUSEUM.iterdir():
        if src.is_file():
            shutil.copy2(src, out / src.name)
            museum_files += 1

    # 2. Overlay the PM4-restored ADTs.
    pm4_adt = 0
    for src in PM4_EXPORT.glob("*.adt"):
        shutil.copy2(src, out / src.name)
        pm4_adt += 1

    # 3. Copy the PM4 files so the result is inspectable with PM4s intact.
    pm4_files = 0
    for src in PM4_SRC.glob("*.pm4"):
        shutil.copy2(src, out / src.name)
        pm4_files += 1

    # 4. Merge the WDTs.
    museum_tiles, pm4_tiles, union = merge_wdt(
        MUSEUM / "development.wdt", PM4_EXPORT / "development.wdt", out / "development.wdt")

    # 5. Copy the PM4 WDL (the Museum has none).
    wdl = PM4_EXPORT / "development.wdl"
    if wdl.is_file():
        shutil.copy2(wdl, out / "development.wdl")

    adt_total = len(list(out.glob("*.adt")))
    print(f"output: {out}")
    print(f"  museum files copied: {museum_files}")
    print(f"  PM4-restored ADTs overlaid: {pm4_adt}")
    print(f"  PM4 files copied: {pm4_files}")
    print(f"  ADTs in output: {adt_total}")
    print(f"  WDT tiles: museum={museum_tiles} pm4={pm4_tiles} union={union}")


if __name__ == "__main__":
    main()
