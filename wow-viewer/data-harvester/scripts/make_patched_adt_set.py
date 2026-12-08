"""Build a patch set: only the ADTs that differ from the Museum, plus WDT and PM4 files.

Input:  output/exports/merged_development_pm4terrain (the full merged map)
Output: output/exports/patched_development (only changed ADTs + WDT + PM4 files)

Each patched tile is labelled:
  - "refined"  : the tile has a PM4 file and its terrain was MPRR-refined;
  - "ghost"    : the tile has no PM4 file and its terrain was rebuilt from portal links.

No writes outside the output root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUSEUM = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MERGED = ROOT.parent / "output" / "exports" / "merged_development_pm4terrain"
PM4_SRC = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
OUTPUT = ROOT.parent / "output" / "exports" / "patched_development"

TILE_RE = re.compile(r"_(\d+)_(\d+)$")


def tile_of(stem: str):
    m = TILE_RE.search(stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--museum", type=Path, default=MUSEUM)
    parser.add_argument("--merged", type=Path, default=MERGED)
    parser.add_argument("--pm4-src", type=Path, default=PM4_SRC)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--map", default="development")
    args = parser.parse_args()

    out: Path = args.output
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    pm4_tiles = {t for p in args.pm4_src.glob("*.pm4") if (t := tile_of(p.stem))}
    museum = {p.name: p for p in args.museum.glob("*.adt")}
    merged = {p.name: p for p in args.merged.glob("*.adt")}

    patched = []
    for name, path in sorted(merged.items()):
        base = museum.get(name)
        if base is not None and sha(base) == sha(path):
            continue
        tile = tile_of(Path(name).stem)
        reason = "refined" if tile in pm4_tiles else "ghost"
        shutil.copy2(path, out / name)
        patched.append({"file": name, "tile": f"{tile[0]}_{tile[1]}" if tile else None, "reason": reason})

    # WDT and PM4 files travel with the patch.
    wdt = args.merged / f"{args.map}.wdt"
    if wdt.is_file():
        shutil.copy2(wdt, out / wdt.name)
    pm4_files = 0
    for src in args.pm4_src.glob("*.pm4"):
        shutil.copy2(src, out / src.name)
        pm4_files += 1

    refined = sum(1 for p in patched if p["reason"] == "refined")
    ghost = sum(1 for p in patched if p["reason"] == "ghost")
    report = {
        "output": str(out),
        "map": args.map,
        "patchedAdts": len(patched),
        "refined": refined,
        "ghost": ghost,
        "pm4Files": pm4_files,
        "tiles": patched,
    }
    (out / "patch-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"output: {out}")
    print(f"  patched ADTs: {len(patched)} (refined={refined}, ghost={ghost})")
    print(f"  PM4 files: {pm4_files}")
    print(f"  WDT: {wdt.name if wdt.is_file() else 'missing'}")


if __name__ == "__main__":
    main()
