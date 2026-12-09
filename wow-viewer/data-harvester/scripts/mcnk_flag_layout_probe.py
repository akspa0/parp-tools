"""Pin the MCNK flag layout for the development split format and standard LK.

Why this probe exists
---------------------
The Phase 0 band detector (`adt_water_band_probe.py`) used the mask `0x48`
(`0x08 | 0x40`) as "water". On the development corpus that produced 49
"perimeter water" tiles even though the corpus contains no liquid at all. The
`0x40` bit is **HasMccv** (vertex colours), not water, and the development
split format also carries a constant `0x8000` bit on every chunk. This probe
separates the candidate bits against *actual* liquid presence so the band
signal is only trusted once the bit is pinned.

Pinned layout (measured 2026-12-08)
-----------------------------------
Both the development split format (reversed fourCC: `REVM`/`RDHM`/`KNCM`/
`TVCM`) and standard LK use the same 128-byte MCNK header:

    +0x00  uint32  flags
    +0x04  int32   indexX (column, 0..15)
    +0x08  int32   indexY (row, 0..15)
    +0x70  float   base height
    +0x80  first sub-chunk (MCVT/MCNR/MCLQ/...)

Liquid bits (standard LK, and the only bits that ever correlate with liquid):

    0x04 river, 0x08 ocean, 0x10 magma, 0x20 slime  ->  mask 0x3C

Non-liquid bits that the Phase 0 mask confused with water:

    0x40  HasMccv (MCCV vertex colours)  -- NOT water
    0x8000 constant on every development chunk -- NOT water

Liquid presence is confirmed independently of the flags:

* split/alpha format: an `MCLQ` sub-chunk inside the MCNK payload;
* LK: the top-level `MH2O` chunk's per-chunk `layerCount` (256 x 12 bytes).

Read-only. Writes only under `wow-viewer/output/` or a caller-supplied path.

Usage
-----
    uv run python scripts/mcnk_flag_layout_probe.py --dir <adt-dir> --format dev
    uv run python scripts/mcnk_flag_layout_probe.py --dir <adt-dir> --format lk
    uv run python scripts/mcnk_flag_layout_probe.py --manifest-dir <dir> \
        --manifest-source <label> --manifest-out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
OUT = ROOT.parent / "output" / "exports" / "atlas" / "mcnk_flag_layout.json"

# Logical chunk ids, used to normalise both on-disk orientations.
KNOWN_TAGS = {
    "MVER", "MHDR", "MCIN", "MCNK", "MCVT", "MCNR", "MCLQ", "MCCV", "MCLY",
    "MCAL", "MCSH", "MCSE", "MCRF", "MCRD", "MCRW", "MH2O", "MTEX", "MMDX",
    "MMID", "MWMO", "MWID", "MDDF", "MODF", "MAIN", "MPHD", "MDNM", "MONM",
}

# Candidate flag bits tested against actual liquid presence.
CANDIDATE_BITS = {
    "river_0x04": 0x04,
    "ocean_0x08": 0x08,
    "magma_0x10": 0x10,
    "slime_0x20": 0x20,
    "liquid_0x3C": 0x3C,
    "mccv_0x40": 0x40,
    "phase0_0x48": 0x48,
    "high_0x8000": 0x8000,
}

LIQUID_MASK = 0x3C
MCCV_MASK = 0x40
DEV_CONSTANT_MASK = 0x8000


def norm_tag(raw: bytes) -> str:
    """Return the logical fourCC for either on-disk orientation."""
    fwd = raw.decode("latin1", "ignore")
    if fwd in KNOWN_TAGS:
        return fwd
    rev = raw[::-1].decode("latin1", "ignore")
    return rev if rev in KNOWN_TAGS else fwd


def scan_chunks(d: bytes) -> list[tuple[str, int, int]]:
    """Walk the top-level chunk stream. Returns (logical tag, payload offset, size)."""
    out = []
    pos = 0
    while pos + 8 <= len(d):
        tag = norm_tag(d[pos:pos + 4])
        size = struct.unpack_from("<I", d, pos + 4)[0]
        if pos + 8 + size > len(d):
            break
        out.append((tag, pos + 8, size))
        pos += 8 + size
    return out


def scan_subchunks(payload: bytes) -> list[str]:
    """Walk MCNK sub-chunks from +0x80 and return logical tags."""
    tags = []
    pos = 0x80
    while pos + 8 <= len(payload):
        tag = norm_tag(payload[pos:pos + 4])
        size = struct.unpack_from("<I", payload, pos + 4)[0]
        if pos + 8 + size > len(payload):
            break
        tags.append(tag)
        pos += 8 + size
    return tags


def read_mh2o_layers(d: bytes) -> dict[tuple[int, int], int]:
    """Return {(chunkX, chunkY): layerCount} from the top-level MH2O chunk."""
    out: dict[tuple[int, int], int] = {}
    for tag, off, size in scan_chunks(d):
        if tag != "MH2O" or size < 256 * 12:
            continue
        for i in range(256):
            layer_count = struct.unpack_from("<I", d, off + i * 12 + 4)[0]
            if layer_count > 0:
                out[(i % 16, i // 16)] = layer_count
    return out


def is_perimeter(cx: int, cy: int) -> bool:
    return cx in (0, 15) or cy in (0, 15)


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def adt_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.adt"))
    return [p for p in files if "_tex0" not in p.stem and "_obj0" not in p.stem]


def scan_tile(path: Path) -> dict:
    d = path.read_bytes()
    mh2o = read_mh2o_layers(d)
    chunks = []
    for tag, off, size in scan_chunks(d):
        if tag != "MCNK" or size < 0x80:
            continue
        flags = struct.unpack_from("<I", d, off)[0]
        cx = struct.unpack_from("<i", d, off + 0x04)[0]
        cy = struct.unpack_from("<i", d, off + 0x08)[0]
        if not (0 <= cx < 16 and 0 <= cy < 16):
            continue
        sub = scan_subchunks(d[off:off + size])
        has_mclq = "MCLQ" in sub
        has_mccv = "MCCV" in sub
        mh2o_layers = mh2o.get((cx, cy), 0)
        chunks.append({
            "cx": cx,
            "cy": cy,
            "flags": flags,
            "hasMclq": has_mclq,
            "hasMccv": has_mccv,
            "mh2oLayers": mh2o_layers,
            "hasLiquid": has_mclq or mh2o_layers > 0,
        })
    return {"path": path, "chunks": chunks}


def summarise(tiles: list[dict], label: str) -> dict:
    total = 0
    flags_hist: Counter[int] = Counter()
    bit_counts: Counter[str] = Counter()
    liquid_chunks = 0
    mclq_chunks = 0
    mh2o_chunks = 0
    mccv_chunks = 0
    # candidate -> [tp, fp, fn, tn]
    confusion = {name: [0, 0, 0, 0] for name in CANDIDATE_BITS}
    mccv_confusion = [0, 0, 0, 0]  # 0x40 vs actual MCCV sub-chunk
    rows = []
    banded = 0
    perimeter_water_tiles = 0
    interior_water_tiles = 0
    perimeter_liquid_chunks = 0
    interior_liquid_chunks = 0
    liquid_band_only_tiles = 0
    liquid_band_only_list: list[str] = []

    for tile in tiles:
        chunks = tile["chunks"]
        if not chunks:
            continue
        perim = [c for c in chunks if is_perimeter(c["cx"], c["cy"])]
        inner = [c for c in chunks if not is_perimeter(c["cx"], c["cy"])]
        perim_water = sum(1 for c in perim if c["flags"] & LIQUID_MASK)
        inner_water = sum(1 for c in inner if c["flags"] & LIQUID_MASK)
        perim_liquid = sum(1 for c in perim if c["hasLiquid"])
        inner_liquid = sum(1 for c in inner if c["hasLiquid"])
        band_only = perim_water > 0 and inner_water == 0
        if band_only:
            banded += 1
        if perim_water > 0:
            perimeter_water_tiles += 1
        if inner_water > 0:
            interior_water_tiles += 1
        perimeter_liquid_chunks += perim_liquid
        interior_liquid_chunks += inner_liquid
        liquid_band_only = perim_liquid > 0 and inner_liquid == 0
        if liquid_band_only:
            liquid_band_only_tiles += 1
            tile_xy = tile_of(tile["path"].stem)
            liquid_band_only_list.append(
                f"{tile_xy[0]}_{tile_xy[1]}" if tile_xy else tile["path"].stem)

        for c in chunks:
            total += 1
            flags = c["flags"]
            flags_hist[flags] += 1
            liquid_chunks += c["hasLiquid"]
            mclq_chunks += c["hasMclq"]
            mh2o_chunks += c["mh2oLayers"] > 0
            mccv_chunks += c["hasMccv"]
            for name, bit in CANDIDATE_BITS.items():
                fired = bool(flags & bit)
                actual = c["hasLiquid"]
                if fired and actual:
                    confusion[name][0] += 1
                elif fired and not actual:
                    confusion[name][1] += 1
                elif not fired and actual:
                    confusion[name][2] += 1
                else:
                    confusion[name][3] += 1
            fired = bool(flags & MCCV_MASK)
            actual = c["hasMccv"]
            if fired and actual:
                mccv_confusion[0] += 1
            elif fired and not actual:
                mccv_confusion[1] += 1
            elif not fired and actual:
                mccv_confusion[2] += 1
            else:
                mccv_confusion[3] += 1

        tile_xy = tile_of(tile["path"].stem)
        rows.append({
            "tile": f"{tile_xy[0]}_{tile_xy[1]}" if tile_xy else tile["path"].stem,
            "chunks": len(chunks),
            "perimeterChunks": len(perim),
            "perimeterWater": perim_water,
            "interiorChunks": len(inner),
            "interiorWater": inner_water,
            "perimeterLiquid": perim_liquid,
            "interiorLiquid": inner_liquid,
            "bandOnly": band_only,
        })

    def rates(tp: int, fp: int, fn: int, tn: int) -> dict:
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        return {
            "truePositive": tp,
            "falsePositive": fp,
            "falseNegative": fn,
            "trueNegative": tn,
            "precision": precision,
            "recall": recall,
        }

    return {
        "label": label,
        "tiles": len(rows),
        "chunks": total,
        "liquidChunks": liquid_chunks,
        "mclqChunks": mclq_chunks,
        "mh2oChunks": mh2o_chunks,
        "mccvChunks": mccv_chunks,
        "noLiquidChunks": total - liquid_chunks,
        "flagsHistogram": {f"0x{k:08X}": v for k, v in flags_hist.most_common(16)},
        "bitCounts": {name: sum(1 for t in tiles for c in t["chunks"] if c["flags"] & bit)
                      for name, bit in CANDIDATE_BITS.items()},
        "candidateSeparation": {name: rates(*vals) for name, vals in confusion.items()},
        "mccvBitSeparation": rates(*mccv_confusion),
        "perimeterWaterTiles": perimeter_water_tiles,
        "interiorWaterTiles": interior_water_tiles,
        "bandOnlyTiles": banded,
        "perimeterLiquidChunks": perimeter_liquid_chunks,
        "interiorLiquidChunks": interior_liquid_chunks,
        "liquidBandOnlyTiles": liquid_band_only_tiles,
        "liquidBandOnlyList": liquid_band_only_list,
        "tileRows": rows,
    }


def build_manifest(directory: Path, source: str, map_name: str) -> dict:
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    entries = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({
            "file": path.relative_to(directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest,
        })
    return {
        "sourceArchive": source,
        "map": map_name,
        "fileCount": len(entries),
        "files": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=DEV)
    parser.add_argument("--format", default="auto", choices=["auto", "dev", "lk"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--manifest-source", default="")
    parser.add_argument("--manifest-map", default="")
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()

    if args.manifest_dir:
        if not args.manifest_out:
            parser.error("--manifest-dir requires --manifest-out")
        manifest = build_manifest(
            args.manifest_dir,
            args.manifest_source,
            args.manifest_map or args.manifest_dir.name,
        )
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"manifest: {manifest['fileCount']} files -> {args.manifest_out}")
        return

    files = adt_files(args.dir)
    if not files:
        parser.error(f"no ADT files under {args.dir}")

    tiles = [scan_tile(p) for p in files]
    label = args.format
    if label == "auto":
        first = files[0].read_bytes()[:4]
        label = "dev" if first in (b"REVM", b"RDHM") else "lk"
    summary = summarise(tiles, label)

    print(f"format: {summary['label']}  dir: {args.dir}")
    print(f"tiles: {summary['tiles']}  chunks: {summary['chunks']}")
    print(f"  liquid chunks: {summary['liquidChunks']} "
          f"(MCLQ={summary['mclqChunks']}, MH2O={summary['mh2oChunks']})")
    print(f"  MCCV chunks: {summary['mccvChunks']}  no-liquid chunks: {summary['noLiquidChunks']}")
    print(f"  flags histogram: {summary['flagsHistogram']}")
    print("  candidate bit separation (vs actual liquid):")
    for name, sep in summary["candidateSeparation"].items():
        print(f"    {name:14s} tp={sep['truePositive']:6d} fp={sep['falsePositive']:6d} "
              f"fn={sep['falseNegative']:6d} tn={sep['trueNegative']:6d} "
              f"precision={sep['precision']} recall={sep['recall']}")
    print(f"  0x40 vs MCCV sub-chunk: {summary['mccvBitSeparation']}")
    print(f"  perimeter water tiles: {summary['perimeterWaterTiles']}  "
          f"interior water tiles: {summary['interiorWaterTiles']}  "
          f"bandOnly: {summary['bandOnlyTiles']}")
    print(f"  actual liquid: perimeter chunks={summary['perimeterLiquidChunks']} "
          f"interior chunks={summary['interiorLiquidChunks']} "
          f"liquidBandOnly tiles={summary['liquidBandOnlyTiles']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"report: {args.out}")


if __name__ == "__main__":
    main()
