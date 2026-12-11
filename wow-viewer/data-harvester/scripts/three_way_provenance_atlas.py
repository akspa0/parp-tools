"""Three-way merge provenance atlas: every tile the review-gated merge would patch.

Slice C of Epic 311 E-05. The operator asked for "an atlas of all the tiles we patched, where
they came from, where they are on the development map" plus a deterministic random sample of
regenerated tiles for real review-file testing (0_0 alone is a rosetta stone, not a test).

Statuses (mutually exclusive, first match wins):

  donor-proposed     base ADT present AND a regenerated cell-ledger row exists within the WDL
                     candidate tolerance; the merge would propose donor MCVT/MCNR replacement
  over-tolerance     base ADT present, ledger row exists but wdlDeltaYd exceeds --tolerance
                     (default 533 yd): recorded here, NOT silently dropped; the CLI's
                     --tolerance gate skips it and the per-tile review file remains the real gate
  ghost-rebuilt      tile absent from the base corpus, referenced by a PM4 MSLK portal link that
                     carries MSPV/MSPI geometry (rebuilt from neighbours/portals)
  ghost-no-geometry  tile absent from the base corpus, referenced only by anchor-only links
  base-only          base ADT present, no ledger row, PM4 file present (merge would not patch)
  no-PM4             base ADT present, no ledger row, no PM4 file (no object data source)
  pm4-only           PM4 file present, no base ADT, no ghost link (expanded Slice D1 target set)

PROVENANCE LEVEL: proposal-level. donorBuild/donorMap/donorTile/window come from the real
regenerated cell ledger (Slice A WDL matching); they are NOT a claim of verified donor-map
lineage for the Slice B stand-in donor ADT. Ghost statuses come from real PM4 MSLK->MSPI/MSPV
links. Nothing here is applied: the merge is review-gated and --apply defers PM4 proposals.

Read-only except: PNG/JSON under --out, the sample manifest, and (only with the explicit
--emit-donor-standins flag) byte copies of sampled tiles' own base ADTs into a scratch donor
directory so the real `merge-three-way --propose` CLI can emit terrain proposals. Those copies
are stand-ins with no donor lineage claim; nothing is written into any corpus.

Usage (from data-harvester/):
  uv run python scripts/three_way_provenance_atlas.py [--out <dir>] [--reviews <dir> ...]
      [--sample-size 16] [--seed 3018303]
      [--emit-donor-standins <dir>]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import struct
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]        # data-harvester/
WOW = ROOT.parent                                  # wow-viewer/
BASE = WOW / "test_data" / "original_development" / "World" / "Maps" / "development"
PM4 = WOW / "test_data" / "development" / "World" / "Maps" / "development"
LEDGER = WOW / "output" / "tmp" / "three-way-real" / "cell-ledger-301-8303-allmaps.json"
CLEAN_EXPORT = WOW / "output" / "exports" / "clean_development"
MINIMAP = WOW / "test_data" / "original_development" / "World" / "Textures" / "Minimap"
OUT = WOW / "output" / "exports" / "atlas"

GRID = 64
TILE_PX = 16
PITCH = 16  # ledger window pitch; donorTile = (windowX // PITCH, windowY // PITCH)

ROSETTA = "0_0"

COLORS = {
    "donor-proposed": (40, 200, 60),
    "over-tolerance": (250, 210, 0),
    "ghost-rebuilt": (255, 140, 0),
    "ghost-no-geometry": (220, 30, 30),
    "base-only": (150, 150, 150),
    "no-PM4": (100, 100, 200),
    "pm4-only": (170, 60, 200),
    "no-data": (0, 0, 0),
}


def tile_of(stem: str) -> tuple[int, int] | None:
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def parse_tile(key: str) -> tuple[int, int] | None:
    """Ledger-style 'x_y' tile id (file stems carry a map-name prefix; ledger keys do not)."""
    parts = key.split("_")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return None


def index_tiles(directory: Path, pattern: str) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    if not directory.is_dir():
        return out
    for p in directory.glob(pattern):
        t = tile_of(p.stem)
        if t is not None:
            out.add(t)
    return out


def read_chunks(data: bytes) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    pos = 0
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4][::-1].decode("latin1", "ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        if pos + 8 + size > len(data):
            break
        out[tag] = (pos + 8, size)
        pos += 8 + size
    return out


def ghost_tiles(pm4_dir: Path) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Return (all absent tiles, absent tiles with portal geometry) from PM4 MSLK links."""
    present = index_tiles(pm4_dir, "development_*.pm4")
    absent: set[tuple[int, int]] = set()
    with_geometry: set[tuple[int, int]] = set()
    for path in sorted(pm4_dir.glob("development_*.pm4")):
        data = path.read_bytes()
        chunks = read_chunks(data)
        if "MSLK" not in chunks:
            continue
        off, size = chunks["MSLK"]
        has_mspi = "MSPI" in chunks and "MSPV" in chunks
        for i in range(size // 20):
            base = off + i * 20
            link_id = struct.unpack_from("<I", data, base + 0x0C)[0]
            if (link_id >> 16) & 0xFFFF != 0xFFFF:
                continue
            tx, ty = link_id & 0xFF, (link_id >> 8) & 0xFF
            if (tx, ty) in present:
                continue
            absent.add((tx, ty))
            if not has_mspi:
                continue
            first = struct.unpack_from("<i", data, base + 0x08)[0] & 0xFFFFFF
            if first & 0x800000:
                first -= 0x1000000
            count = data[base + 0x0B]
            if first >= 0 and count >= 2:
                with_geometry.add((tx, ty))
    return absent, with_geometry


def load_ledger(path: Path) -> tuple[dict[str, dict], dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[str, dict] = {}
    for row in doc.get("tiles", []):
        tile = row.get("developmentTile")
        if not isinstance(tile, str) or "_" not in tile:
            continue
        rows[tile] = row
    return rows, doc


def load_decisions(review_dirs: list[Path]) -> dict[str, str]:
    """decision per tile from real --propose review files: pending / accept / mixed."""
    out: dict[str, str] = {}
    for d in review_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            tile = doc.get("tile")
            props = doc.get("proposals") or []
            decisions = {pr.get("decision") for pr in props if isinstance(pr, dict)}
            if not decisions:
                continue
            if decisions == {"pending"}:
                verdict = "pending"
            elif decisions == {"accept"}:
                verdict = "accept"
            elif "accept" in decisions:
                verdict = "mixed"
            else:
                verdict = "pending"
            out[str(tile)] = verdict
    return out


def load_applied(applied_dir: Path, map_name: str) -> dict[str, dict]:
    """Per-tile applied status from the real cohesive output folder. A tile is 'regenerated' when
    its applied ADT differs byte-wise from the original-development base; 'unchanged' when it is
    byte-identical; 'ghost-rebuilt' when it is one of the PM4 portal-rebuilt tiles; 'absent' when
    no applied ADT exists. No proposal labels are used here."""
    out: dict[str, dict] = {}
    if applied_dir is None or not applied_dir.is_dir():
        return out
    map_dir = applied_dir / "World" / "Maps" / map_name
    for p in sorted(map_dir.glob(f"{map_name}_*_*.adt")):
        t = tile_of(p.stem)
        if t is None:
            continue
        out[f"{t[0]}_{t[1]}"] = {"path": str(p), "size": p.stat().st_size}
    return out


def load_field_sources(manifest_path: Path) -> dict[str, dict]:
    """Per-tile winning source labels from the real field-harvest manifest."""
    out: dict[str, dict] = {}
    if manifest_path is None or not manifest_path.is_file():
        return out
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    for cand in doc.get("candidates", []):
        tile = cand.get("tile")
        if not tile:
            continue
        sources = {}
        for f in cand.get("fields", []):
            sources[f.get("field")] = f.get("source")
        out[tile] = sources
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--pm4-src", type=Path, default=PM4)
    parser.add_argument("--clean-export", type=Path, default=CLEAN_EXPORT)
    parser.add_argument("--reviews", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--applied", type=Path, default=None,
        help="cohesive APPLIED output folder (World/Maps/<map>); when given, each tile is stamped "
             "with its real applied status (regenerated / unchanged / ghost-rebuilt / absent) "
             "and the atlas is labelled applied, not proposal-level")
    parser.add_argument(
        "--field-manifest", type=Path, default=None,
        help="field-harvest manifest; supplies per-tile texture/mccv/object/liquid source labels")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--donor-build", default="3.0.1.8303")
    parser.add_argument("--donor-map", default="EmeraldDream")
    parser.add_argument("--tolerance", type=float, default=133.0,
                        help="WDL gate candidate filter, yards (operator amendment 2026-12-09: "
                             "133, initially 533); rows above it are shown as over-tolerance, "
                             "not dropped")
    parser.add_argument("--sample-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3018303)
    parser.add_argument(
        "--coverage-manifest", type=Path, default=None,
        help="Slice F pm4-only coverage manifest (development.pm4-only-coverage.json); when given, "
             "pm4-only tiles are stamped with generatedAdt and notes.generatedAdtCoverage")
    parser.add_argument(
        "--emit-donor-standins", type=Path, default=None,
        help="scratch dir for stand-in donor ADTs (byte copies of sampled tiles' own base "
             "ADTs) so the real merge-three-way --propose CLI can emit terrain proposals")
    args = parser.parse_args()

    # Base presence = the root object ADT the merge CLI reads (development_x_y.adt); _tex0/_obj0
    # variants alone do not make a tile present.
    base_tiles = {
        t for t in index_tiles(args.base, "development_*_*.adt")
        if (args.base / f"development_{t[0]}_{t[1]}.adt").is_file()
    }
    pm4_names: dict[tuple[int, int], str] = {}
    if args.pm4_src.is_dir():
        for p in sorted(args.pm4_src.glob("development_*.pm4")):
            t = tile_of(p.stem)
            if t is not None:
                pm4_names[t] = p.name
    absent, geom = ghost_tiles(args.pm4_src)
    ledger, ledger_doc = load_ledger(args.ledger)
    decisions = load_decisions(args.reviews)
    applied = load_applied(args.applied, args.donor_map if args.applied and args.donor_map == "development" else "development")
    field_sources = load_field_sources(args.field_manifest)
    self_donor_map = (ledger_doc.get("selfDonor") or {}).get("map")
    ledger_tolerance = ledger_doc.get("toleranceYd", args.tolerance)

    # Ghost = referenced by a PM4 portal link AND absent from the PM4 corpus (no PM4 object data
    # of its own). This is the corpus definition behind the established 59 absent / 44 rebuilt /
    # 15 no-geometry counts; a few ghost tiles also carry a base ADT, which the row's baseAdt
    # field and the ghostTilesWithBaseAdt note record explicitly.
    ghost_with_base = absent & base_tiles

    # Cross-check: ghost-rebuilt tiles already present in the earlier clean_development export.
    clean_tiles = {
        t for t in index_tiles(args.clean_export, "development_*_*.adt")
        if (args.clean_export / f"development_{t[0]}_{t[1]}.adt").is_file()
    }
    clean_ghost_rebuilt = sorted(clean_tiles & geom)

    print(f"base ADTs: {len(base_tiles)}")
    print(f"PM4 files: {len(pm4_names)}")
    print(f"cell-ledger rows: {len(ledger)}")
    print(f"ghost (PM4-linked, absent from PM4 corpus) tiles: {len(absent)} "
          f"(with portal geometry: {len(geom)}; linked but base-present: {len(ghost_with_base)})")
    print(f"clean_development export tiles: {len(clean_tiles)} "
          f"(ghost-rebuilt present there: {len(clean_ghost_rebuilt)})")

    def tile_str(t: tuple[int, int]) -> str:
        return f"{t[0]}_{t[1]}"

    # Expanded target set: every base tile + every ghost tile + every PM4-only tile + every
    # ledger tile (the full 1,496-tile applied corpus). When --applied is given the atlas must
    # cover the whole applied map, not just the base/PM4/ghost subset.
    all_tiles: set[tuple[int, int]] = base_tiles | absent | pm4_names.keys()
    ledger_tiles = {t for t in (parse_tile(k) for k in ledger) if t is not None}
    if applied:
        all_tiles |= ledger_tiles
    pm4_only = {t for t in pm4_names if t not in base_tiles and t not in absent}

    tiles_out: list[dict] = []
    statuses: dict[tuple[int, int], str] = {}
    overlap_ledger_ghost = 0
    for (tx, ty) in sorted(all_tiles):
        if not (0 <= tx < GRID and 0 <= ty < GRID):
            continue
        tile = (tx, ty)
        key = tile_str(tile)
        row = ledger.get(key)
        is_ghost = tile in absent
        has_base = tile in base_tiles
        pm4_file = pm4_names.get(tile)

        wdl_delta = row.get("wdlDeltaYd") if row is not None else None
        over_tolerance = bool(
            row is not None and wdl_delta is not None and float(wdl_delta) > args.tolerance)
        if is_ghost:
            status = "ghost-rebuilt" if tile in geom else "ghost-no-geometry"
            ghost_status = "rebuilt" if tile in geom else "no-geometry"
        elif has_base:
            if row is not None and over_tolerance:
                status = "over-tolerance"
            elif row is not None:
                status = "donor-proposed"
            elif pm4_file is not None:
                status = "base-only"
            else:
                status = "no-PM4"
            ghost_status = "not-ghost"
        elif tile in pm4_only:
            # PM4-only target (Slice D1): PM4 object data but no base ADT and no ghost link.
            status = "pm4-only"
            ghost_status = "not-ghost"
        else:
            # referenced by a ledger row but neither base ADT nor ghost link nor PM4 file
            status = "no-PM4"
            ghost_status = "unknown"
        if row is not None and is_ghost:
            overlap_ledger_ghost += 1
        statuses[tile] = status

        if row is not None:
            wx, wy = int(row["windowX"]), int(row["windowY"])
            donor_tile = f"{wx // PITCH}_{wy // PITCH}"
            window = [wx, wy]
            transform = row.get("transform")
            cell_ssd = row.get("ssd")
            donor_build = row.get("donorBuild") or args.donor_build
            donor_map = row.get("donorMap") or args.donor_map
        else:
            donor_tile = window = transform = cell_ssd = None
            donor_build = donor_map = None

        base_adt = f"development_{tx}_{ty}.adt" if has_base else None
        if key in decisions:
            decision = decisions[key]
        elif status in ("donor-proposed", "ghost-rebuilt", "ghost-no-geometry"):
            decision = "pending"
        else:
            decision = "none"

        # Applied status: byte-compare the real applied ADT against the original-development base.
        applied_info = applied.get(key)
        applied_status = "not-applied"
        if applied_info is not None:
            if is_ghost and tile in geom:
                applied_status = "ghost-rebuilt"
            else:
                base_path = args.base / f"development_{tx}_{ty}.adt"
                if base_path.is_file() and base_path.stat().st_size > 0:
                    applied_status = ("unchanged" if base_path.read_bytes() == Path(applied_info["path"]).read_bytes()
                                      else "regenerated")
                else:
                    applied_status = "regenerated"  # no base ADT: any applied tile is new content
        sources = field_sources.get(key, {})
        tiles_out.append({
            "tile": key,
            "x": tx,
            "y": ty,
            "status": status,
            "donorBuild": donor_build,
            "donorMap": donor_map,
            "donorTile": donor_tile,
            "window": window,
            "transform": transform,
            "cellSsd": cell_ssd,
            "wdlDeltaYd": wdl_delta,
            "ghostStatus": ghost_status,
            "pm4File": pm4_file,
            "baseAdt": base_adt,
            "decision": decision,
            "inLedger": row is not None,
            "appliedStatus": applied_status,
            "appliedAdt": applied_info["path"] if applied_info else None,
            "appliedBytes": applied_info["size"] if applied_info else None,
            "fieldSources": sources,
        })

    counts = Counter(t["status"] for t in tiles_out)
    print("status counts:")
    for name in COLORS:
        if name == "no-data":
            continue
        print(f"  {name}: {counts.get(name, 0)}")
    print(f"  (represented tiles: {len(tiles_out)}; ledger rows on ghost tiles: "
          f"{overlap_ledger_ghost}; ledger tolerance: {ledger_tolerance:g} yd)")

    # Deterministic random sample of regenerated (propose-able) tiles: ledger rows whose base
    # ADT exists and which pass the WDL candidate filter -- exactly the population the real CLI
    # can emit review files for (over-tolerance rows are skipped by the CLI's --tolerance gate).
    population = sorted(
        t["tile"] for t in tiles_out
        if t["inLedger"] and t["baseAdt"] is not None and t["status"] != "over-tolerance"
    )
    rng = random.Random(args.seed)
    sample_size = min(args.sample_size, len(population))
    sampled = sorted(rng.sample(population, sample_size))
    if ROSETTA not in sampled:
        sampled = sorted(sampled + [ROSETTA])
    print(f"sample: seed={args.seed} population={len(population)} "
          f"size={len(sampled)} (incl. {ROSETTA})")
    for s in sampled:
        print(f"  {s}")

    donor_adt_sources: dict[str, dict] = {}
    if args.emit_donor_standins is not None:
        standin_dir = args.emit_donor_standins
        standin_dir.mkdir(parents=True, exist_ok=True)
        rows_by_tile = {t["tile"]: t for t in tiles_out}
        for s in sampled:
            sx, sy = (int(v) for v in s.split("_"))
            src = args.base / f"development_{sx}_{sy}.adt"
            if not src.is_file():
                print(f"  stand-in skipped, no base ADT: {s}")
                continue
            # Self-donor rows (operator directive 2026-12-09: the development map donates to
            # other parts of itself): when the matched window is the donor tile's own aligned
            # identity window, the DONOR tile's base ADT is the real full-resolution donor
            # terrain -- copy it instead of a stand-in. Everything else stays a stand-in
            # (byte copy of the tile's own base ADT, no donor lineage claim).
            row = rows_by_tile.get(s) or {}
            real_src: Path | None = None
            if (row.get("donorMap") == self_donor_map
                    and row.get("transform") == "identity"
                    and row.get("window") is not None
                    and row["window"][0] % PITCH == 0 and row["window"][1] % PITCH == 0):
                dx, dy = row["window"][0] // PITCH, row["window"][1] // PITCH
                if (dx, dy) != (sx, sy):
                    cand = args.base / f"development_{dx}_{dy}.adt"
                    if cand.is_file():
                        real_src = cand
            if real_src is not None:
                shutil.copyfile(real_src, standin_dir / f"donor_{sx}_{sy}.adt")
                donor_adt_sources[s] = {
                    "source": "donor-tile", "from": real_src.name,
                    "note": "real full-resolution self-donor terrain (identity, tile-aligned)",
                }
            else:
                shutil.copyfile(src, standin_dir / f"donor_{sx}_{sy}.adt")
                donor_adt_sources[s] = {
                    "source": "stand-in", "from": src.name,
                    "note": "byte copy of the tile's own base ADT; no donor lineage claim",
                }
        real_n = sum(1 for v in donor_adt_sources.values() if v["source"] == "donor-tile")
        print(f"donor ADTs for sampled tiles: {standin_dir} "
              f"(real self-donor tiles: {real_n}; stand-ins: {len(donor_adt_sources) - real_n})")

    # Render: faint minimap background + status colour, legend below.
    atlas = Image.new("RGB", (GRID * TILE_PX, GRID * TILE_PX), (0, 0, 0))
    draw = ImageDraw.Draw(atlas)
    for tile, status in statuses.items():
        tx, ty = tile
        x0, y0 = tx * TILE_PX, ty * TILE_PX
        color = COLORS[status]
        mini = MINIMAP / f"development_{tx}_{ty}.png"
        if mini.is_file():
            try:
                with Image.open(mini) as img:
                    bg = img.convert("RGB").resize((TILE_PX, TILE_PX), Image.Resampling.BILINEAR)
                bg = Image.blend(bg, Image.new("RGB", (TILE_PX, TILE_PX), color), 0.55)
                atlas.paste(bg, (x0, y0))
                continue
            except Exception:  # noqa: BLE001
                pass
        draw.rectangle([x0, y0, x0 + TILE_PX - 1, y0 + TILE_PX - 1], fill=color)

    legend_h = 24 * len(COLORS) + 40
    canvas = Image.new("RGB", (atlas.width, atlas.height + legend_h), (20, 20, 20))
    canvas.paste(atlas, (0, 0))
    ldraw = ImageDraw.Draw(canvas)
    y = atlas.height + 8
    for name, color in COLORS.items():
        ldraw.rectangle([8, y, 24, y + 14], fill=color)
        ldraw.text((32, y), f"{name}  ({counts.get(name, 0)})", fill=(230, 230, 230))
        y += 24
    applied_counts = Counter(t["appliedStatus"] for t in tiles_out)
    if applied:
        ldraw.text((8, y), f"APPLIED output: regenerated={applied_counts.get('regenerated',0)} "
                   f"ghost-rebuilt={applied_counts.get('ghost-rebuilt',0)} "
                   f"unchanged={applied_counts.get('unchanged',0)}",
                   fill=(160, 160, 160))
    else:
        ldraw.text((8, y), "proposal-level provenance; nothing applied (review-gated merge)",
                   fill=(160, 160, 160))

    args.out.mkdir(parents=True, exist_ok=True)
    png = args.out / "three_way_merge_provenance.png"
    canvas.save(png)
    manifest = {
        "grid": GRID,
        "tilePx": TILE_PX,
        "counts": dict(sorted(counts.items())),
        "tiles": tiles_out,
        "sample": {
            "seed": args.seed,
            "population": len(population),
            "rosetta": ROSETTA,
            "tiles": sampled,
            "donorAdt": donor_adt_sources,
        },
        "notes": {
            "provenanceLevel": "applied" if applied else "proposal",
            "appliedOutput": str(args.applied) if applied else None,
            "appliedStatusCounts": dict(sorted(applied_counts.items())) if applied else None,
            "fieldManifest": str(args.field_manifest) if args.field_manifest else None,
            "statementApplied": ("appliedStatus is derived by byte-comparing each real applied ADT "
                                 "in the cohesive folder against the original-development base; "
                                 "ghost-rebuilt tiles carry PM4 portal geometry; fieldSources are "
                                 "the real winning sources from the field-harvest manifest")
                                if applied else None,
            "statement": "donorBuild/donorMap/donorTile/window are proposal-level labels from "
                         "the regenerated cell ledger (Slice A/D1 WDL matching); no verified "
                         "donor-map lineage is claimed for stand-in donor ADTs; self-donor "
                         "tiles with an aligned identity window use the real donor tile's base "
                         "ADT (see sample.donorAdt)",
            "ledgerPath": str(args.ledger),
            "toleranceYd": args.tolerance,
            "ledgerToleranceYd": ledger_tolerance,
            "overToleranceTiles": counts.get("over-tolerance", 0),
            "overToleranceRows": [
                {"tile": row.get("developmentTile"), "donorMap": row.get("donorMap"),
                 "donorBuild": row.get("donorBuild"), "wdlDeltaYd": row.get("wdlDeltaYd"),
                 "note": "above the WDL candidate tolerance; skipped by the CLI --tolerance "
                         "gate, kept visible here and in the ledger"}
                for row in ledger_doc.get("tiles", [])
                if row.get("wdlDeltaYd") is not None and float(row["wdlDeltaYd"]) > args.tolerance
            ],
            "donorMapsInLedger": sorted({t["donorMap"] for t in tiles_out if t["donorMap"]}),
            "selfDonor": ledger_doc.get("selfDonor"),
            "ghostSource": "PM4 MSLK portal links (MSPI/MSPV geometry) over "
                           "test_data/development PM4 files; ghost = linked AND absent from "
                           "the PM4 corpus",
            "cleanDevelopmentGhostRebuilt": len(clean_ghost_rebuilt),
            "ledgerRowsOnGhostTiles": overlap_ledger_ghost,
            "ghostTilesWithBaseAdt": len(ghost_with_base),
            "pm4OnlyTiles": len(pm4_only),
            "ledgerCoverage": {
                "rows": len(ledger),
                "onBaseTiles": sum(1 for t in ledger_tiles if t in base_tiles),
                "onGhostTiles": sum(1 for t in ledger_tiles if t in absent),
                "withoutBaseAdt": sum(1 for t in ledger_tiles if t not in base_tiles),
            },
            "reviewDirs": [str(d) for d in args.reviews],
        },
    }
    json_path = args.out / "three_way_merge_provenance.json"
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"atlas: {png}")
    print(f"manifest: {json_path}")


if __name__ == "__main__":
    main()
