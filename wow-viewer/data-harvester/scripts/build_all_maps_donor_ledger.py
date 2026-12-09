"""All-maps donor ledger (Slice D1, Epic 311): every WDL map in an approved client as donor.

Loops every map that ships a WDL in the client root's listfile cache, extracts each map's WDL to
NPZ with the real `WowViewer.Tool.WdlRead` CLI, runs the fast whole-field FFT matcher
(`wdl_cell_matcher_fast` functions, `--dev-divisor 8` semantics) against the development WDL, and
emits ONE union ledger where every row adds `donorMap` and `donorBuild`.

Ledger layout (extends the Slice A format; the merge CLI reads only `tiles`):
  tiles       one row per development tile = best (lowest SSD) candidate across all donor maps;
              each row carries donorMap/donorBuild/wdlDeltaYd
  candidates  every per-map row (full audit trail; over-tolerance rows stay visible here)
  maps        per-map summary (donor tile count, row count, npz path)

Gate: `--tolerance` (default 533 yd) is a CANDIDATE filter only. Rows carry `wdlDeltaYd`
(max |dZ| in yards between the development tile lattice and the matched donor window under the
chosen transform); rows above tolerance are NOT dropped from the ledger — the merge CLI's
`--tolerance` skips them at propose time and the provenance atlas records them as
`over-tolerance`. The per-tile review file remains the real gate.

Deterministic and resumable: a map is skipped when BOTH its NPZ and its per-map part ledger
already exist. Re-running after an interrupted batch continues where it stopped.

Usage (from data-harvester/):
  uv run python scripts/build_all_maps_donor_ledger.py --client-root <ROOT> \
      --cache ../output/tmp/slice-a-listfile-cache/3.0.1-8303.json \
      [--maps Kalimdor,Expansion01,...] [--top N] \
      [--work-dir ../output/tmp/three-way-real/allmaps-ledger] \
      [--out ../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wdl_cell_matcher_fast import (  # noqa: E402
    FIELD,
    OUTER,
    PITCH,
    TRANSFORMS,
    build_field,
    read_donor_npz,
    read_wdl,
)

ROOT = Path(__file__).resolve().parents[1]        # data-harvester/
WOW = ROOT.parent                                  # wow-viewer/
DEV_WDL = WOW / "test_data" / "development" / "World" / "Maps" / "development" / "development.wdl"
SELF_DONOR_WDL = WOW / "test_data" / "original_development" / "World" / "Maps" / "development" / "development.wdl"
WDL_TOOL = WOW / "tools" / "wdl-read" / "WowViewer.Tool.WdlRead" / "bin" / "Debug" / "net10.0" / "WowViewer.Tool.WdlRead.exe"
CACHE = WOW / "output" / "tmp" / "slice-a-listfile-cache" / "3.0.1-8303.json"
WORK = WOW / "output" / "tmp" / "three-way-real" / "allmaps-ledger"
OUT = WOW / "output" / "tmp" / "three-way-real" / "cell-ledger-301-8303-allmaps.json"
SELF_DONOR_NAME = "development"
SELF_DONOR_BUILD = "original-development"

N_CELLS = OUTER * OUTER
WDL_PATH_RE = re.compile(r"^World\\Maps\\([^\\]+)\\[^\\]+\.wdl$", re.IGNORECASE)


def maps_from_cache(cache: Path) -> list[str]:
    doc = json.loads(cache.read_text(encoding="utf-8"))
    names = set()
    for entry in doc.get("AllEntries", []):
        m = WDL_PATH_RE.match(str(entry))
        if m:
            names.add(m.group(1))
    return sorted(names)


def run_wdl_read(tool: Path, client_root: str, map_name: str, npz: Path, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(tool), "read", "--client-root", client_root, "--map", map_name, "--output", str(npz)],
        capture_output=True, text=True, timeout=600,
    )
    log.write_text(f"exit={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
                   encoding="utf-8")
    if proc.returncode != 0 or not npz.is_file():
        raise RuntimeError(f"WdlRead failed for {map_name} (exit {proc.returncode}); log: {log}")


MATCHER_VERSION = 2  # 2 = corrected FFT SSD (unreversed patch, corr unsliced); see receipt


def match_one_map(
    dev: dict[tuple[int, int], np.ndarray],
    donor_npz: Path | None,
    donor_tiles: dict[tuple[int, int], np.ndarray] | None = None,
    exclude_own_window: bool = False,
) -> list[dict]:
    """Fast whole-field match of every development tile against one donor field.

    Same math as the corrected wdl_cell_matcher_fast.ssd_map (matcherVersion 2): the correlation
    term uses the UNREVERSED patch and index d = window top-left with no slice; the patch-
    independent sum(f_window^2) term is precomputed once per donor field and sliced by
    (OUTER-1, OUTER-1) so its index is also the window top-left.

    `exclude_own_window` (self-donor mode): mask each tile's own identity window so the best
    self-donor row is a genuine "copy from elsewhere in the map" candidate, never the no-op
    self-copy.
    """
    donor = donor_tiles if donor_tiles is not None else read_donor_npz(donor_npz)
    if not donor:
        return []
    field, count = build_field(donor)
    m = FIELD - OUTER + 1
    field_fft = np.fft.rfft2(field.astype(np.float64))
    field_sq_fft = np.fft.rfft2((field.astype(np.float64)) ** 2)
    ones = np.zeros((FIELD, FIELD), dtype=np.float64)
    ones[:OUTER, :OUTER] = 1.0
    ones_fft = np.fft.rfft2(ones)
    # sum(f_window^2) over every valid window; index = window top-left.
    s2 = np.fft.irfft2(ones_fft * field_sq_fft, s=(FIELD, FIELD))
    s2 = s2[OUTER - 1 : FIELD, OUTER - 1 : FIELD]
    from scipy.ndimage import minimum_filter
    half = OUTER // 2
    min_count = minimum_filter(count, size=(OUTER, OUTER), mode="constant", cval=0.0)
    min_count = min_count[half : FIELD - half, half : FIELD - half]

    rows = []
    for idx, ((tx, ty), patch) in enumerate(sorted(dev.items())):
        p_yd = patch.astype(np.float64)  # already divided by dev-divisor by the caller
        best = (float("inf"), 0, 0, "identity", None)
        for name, transform in TRANSFORMS:
            p = transform(p_yd)
            p_sq = float((p * p).sum())
            p_padded = np.zeros((FIELD, FIELD), dtype=np.float64)
            p_padded[:OUTER, :OUTER] = p
            corr = np.fft.irfft2(np.conj(np.fft.rfft2(p_padded)) * field_fft, s=(FIELD, FIELD))
            corr = corr[0:m, 0:m]
            ssd = np.maximum(p_sq - (2.0 * corr) + s2, 0.0)
            ssd[min_count <= 0.0] = np.inf
            if exclude_own_window and name == "identity":
                # The tile's own identity window sits at (ty*PITCH, tx*PITCH) in the field.
                oy, ox = ty * PITCH, tx * PITCH
                if 0 <= oy < m and 0 <= ox < m:
                    ssd[oy, ox] = np.inf
            j = int(np.argmin(ssd))
            wy, wx = divmod(j, ssd.shape[1])
            value = float(ssd[wy, wx])
            if value < best[0]:
                window = field[wy : wy + OUTER, wx : wx + OUTER]
                delta = float(np.max(np.abs(p - window)))
                best = (value, wy, wx, name, delta)
        rows.append({
            "developmentTile": f"{tx}_{ty}",
            "windowY": best[1],
            "windowX": best[2],
            "ssd": round(best[0], 3),
            "meanAbsZd": round((best[0] / N_CELLS) ** 0.5, 4),
            "wdlDeltaYd": round(best[4], 4) if best[4] is not None else None,
            "transform": best[3],
            "exact": bool(best[0] == 0.0),
        })
        if (idx + 1) % 250 == 0:
            print(f"  {idx + 1}/{len(dev)}", flush=True)
    rows.sort(key=lambda r: r["ssd"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-root", required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--maps", default=None, help="comma-separated subset (validation runs)")
    parser.add_argument("--top", type=int, default=0, help="keep only the N maps with the most donor tiles (after extraction)")
    parser.add_argument("--wdl-tool", type=Path, default=WDL_TOOL)
    parser.add_argument("--dev-divisor", type=float, default=8.0)
    parser.add_argument("--tolerance", type=float, default=133.0,
                        help="WDL gate candidate filter, yards (operator amendment 2026-12-09: "
                             "133, initially 533)")
    parser.add_argument("--donor-build", default="3.0.1.8303")
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--self-donor-wdl", type=Path, default=SELF_DONOR_WDL,
                        help="original development map's own WDL, used as an additional donor "
                             "(operator directive 2026-12-09: the development map is a donor to "
                             "other parts of itself)")
    parser.add_argument("--no-self-donor", action="store_true")
    args = parser.parse_args()

    dev = read_wdl(DEV_WDL)
    if args.dev_divisor != 1.0:
        dev = {k: v / args.dev_divisor for k, v in dev.items()}
    print(f"development tiles (base for matching): {len(dev)}", flush=True)

    all_maps = maps_from_cache(args.cache)
    print(f"WDL maps in cache: {len(all_maps)}", flush=True)
    maps = sorted(args.maps.split(",")) if args.maps else all_maps
    unknown = [m for m in maps if m not in all_maps]
    if unknown:
        raise SystemExit(f"maps not in cache: {unknown}")

    npz_dir = args.work_dir / "npz"
    parts_dir = args.work_dir / "parts"
    logs_dir = args.work_dir / "logs"
    npz_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Pass 0 — the original development map as a donor to itself (operator directive). Its WDL is
    # byte-identical to the PM4 matching base (sha256 1161BC93...70B1B), so candidates are genuine
    # full-resolution "copy from elsewhere in the map" signals; the tile's own window is masked.
    parts: dict[str, dict] = {}
    failed: list[str] = []
    if not args.no_self_donor and args.self_donor_wdl.is_file():
        self_part_path = parts_dir / f"{SELF_DONOR_NAME}.json"
        cached = None
        if self_part_path.is_file():
            cached = json.loads(self_part_path.read_text(encoding="utf-8"))
        if cached is not None and "error" not in cached \
                and cached.get("matcherVersion") == MATCHER_VERSION:
            print(f"[self-donor] {SELF_DONOR_NAME}: resumable skip "
                  f"(donorTiles={cached['donorTiles']}, rows={len(cached['tiles'])})", flush=True)
            parts[SELF_DONOR_NAME] = cached
        else:
            print(f"[self-donor] {SELF_DONOR_NAME}: matching {args.self_donor_wdl} ...", flush=True)
            try:
                self_tiles = read_wdl(args.self_donor_wdl)
                if args.dev_divisor != 1.0:
                    self_tiles = {k: v / args.dev_divisor for k, v in self_tiles.items()}
                t0 = time.time()
                rows = match_one_map(dev, None, donor_tiles=self_tiles, exclude_own_window=True)
                part = {
                    "map": SELF_DONOR_NAME,
                    "donorBuild": SELF_DONOR_BUILD,
                    "matcherVersion": MATCHER_VERSION,
                    "donorTiles": len(self_tiles),
                    "npz": None,
                    "wdl": str(args.self_donor_wdl),
                    "excludesOwnWindow": True,
                    "tiles": rows,
                }
                self_part_path.write_text(json.dumps(part, indent=2), encoding="utf-8")
                parts[SELF_DONOR_NAME] = part
                print(f"[self-donor] {SELF_DONOR_NAME}: donorTiles={len(self_tiles)} "
                      f"rows={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed.append(SELF_DONOR_NAME)
                self_part_path.write_text(
                    json.dumps({"map": SELF_DONOR_NAME, "donorBuild": SELF_DONOR_BUILD,
                                "error": str(exc)}, indent=2), encoding="utf-8")
                print(f"[self-donor] {SELF_DONOR_NAME}: FAILED: {exc}", flush=True)
    elif not args.no_self_donor:
        print(f"[self-donor] {SELF_DONOR_NAME}: WDL not found at {args.self_donor_wdl}, skipped",
              flush=True)

    # Pass 1 — extract + match each map (resumable: skip when NPZ AND part ledger both exist).
    for i, map_name in enumerate(maps, 1):
        npz = npz_dir / f"{map_name}.npz"
        part_path = parts_dir / f"{map_name}.json"
        if npz.is_file() and part_path.is_file():
            part = json.loads(part_path.read_text(encoding="utf-8"))
            if "error" not in part and part.get("matcherVersion") == MATCHER_VERSION:
                print(f"[{i}/{len(maps)}] {map_name}: resumable skip "
                      f"(donorTiles={part['donorTiles']}, rows={len(part['tiles'])})", flush=True)
                parts[map_name] = part
                continue
        print(f"[{i}/{len(maps)}] {map_name}: extracting WDL ...", flush=True)
        try:
            if not npz.is_file():
                run_wdl_read(args.wdl_tool, args.client_root, map_name, npz,
                             logs_dir / f"{map_name}.wdlread.log")
            t0 = time.time()
            rows = match_one_map(dev, npz)
            donor_tiles = len(read_donor_npz(npz))
            part = {
                "map": map_name,
                "donorBuild": args.donor_build,
                "matcherVersion": MATCHER_VERSION,
                "donorTiles": donor_tiles,
                "npz": str(npz),
                "tiles": rows,
            }
            part_path.write_text(json.dumps(part, indent=2), encoding="utf-8")
            parts[map_name] = part
            print(f"[{i}/{len(maps)}] {map_name}: donorTiles={donor_tiles} rows={len(rows)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001 — record and continue the batch
            failed.append(map_name)
            err = {"map": map_name, "donorBuild": args.donor_build, "error": str(exc)}
            part_path.write_text(json.dumps(err, indent=2), encoding="utf-8")
            print(f"[{i}/{len(maps)}] {map_name}: FAILED: {exc}", flush=True)

    if args.top and len(parts) > args.top:
        keep = {m for m, p in sorted(parts.items(), key=lambda kv: (-kv[1]["donorTiles"], kv[0]))[: args.top]}
        dropped = sorted(set(parts) - keep)
        print(f"--top {args.top}: keeping {sorted(keep)}; dropping {dropped}", flush=True)
        parts = {m: parts[m] for m in sorted(keep)}

    # Pass 2 — union: best (lowest SSD) candidate per development tile across donor maps.
    best: dict[str, dict] = {}
    for map_name in sorted(parts):
        for row in parts[map_name]["tiles"]:
            tile = row["developmentTile"]
            cur = best.get(tile)
            if cur is None or (row["ssd"], map_name) < (cur["ssd"], cur["donorMap"]):
                best[tile] = {
                    "developmentTile": tile,
                    "windowY": row["windowY"],
                    "windowX": row["windowX"],
                    "ssd": row["ssd"],
                    "meanAbsZd": row["meanAbsZd"],
                    "wdlDeltaYd": row["wdlDeltaYd"],
                    "transform": row["transform"],
                    "exact": row["exact"],
                    "donorMap": map_name,
                    "donorBuild": parts[map_name]["donorBuild"],
                }
    tiles = [best[t] for t in sorted(best, key=lambda k: (int(k.split("_")[0]), int(k.split("_")[1])))]
    candidates = []
    for map_name in sorted(parts):
        for row in parts[map_name]["tiles"]:
            candidates.append({**row, "donorMap": map_name, "donorBuild": parts[map_name]["donorBuild"]})

    over = [t for t in tiles if t["wdlDeltaYd"] is not None and t["wdlDeltaYd"] > args.tolerance]
    doc = {
        "pitch": PITCH,
        "outer": OUTER,
        "matcherVersion": MATCHER_VERSION,
        "donorBuild": args.donor_build,
        "clientRoot": args.client_root,
        "toleranceYd": args.tolerance,
        "selfDonor": None if args.no_self_donor else {
            "map": SELF_DONOR_NAME,
            "build": SELF_DONOR_BUILD,
            "wdl": str(args.self_donor_wdl),
            "excludesOwnWindow": True,
        },
        "maps": [
            {"map": m, "donorTiles": parts[m]["donorTiles"], "rows": len(parts[m]["tiles"]),
             "npz": parts[m]["npz"]}
            for m in sorted(parts)
        ],
        "tiles": tiles,
        "candidates": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"union ledger: {args.out}")
    print(f"  donor maps used: {len(parts)}; failed: {failed if failed else 'none'}")
    print(f"  chosen rows (one per dev tile): {len(tiles)}; candidate rows (all maps): {len(candidates)}")
    print(f"  over-tolerance (> {args.tolerance:g} yd wdlDeltaYd): {len(over)}")
    for m in sorted(parts):
        wins = sum(1 for t in tiles if t["donorMap"] == m)
        print(f"    {m}: donorTiles={parts[m]['donorTiles']} rows={len(parts[m]['tiles'])} best-donor-for={wins}")
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
