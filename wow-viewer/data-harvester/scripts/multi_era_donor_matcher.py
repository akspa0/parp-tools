"""Match development map tiles to donor-era tiles, 3.0.1 first, then 3.3.5.

Each development minimap is embedded as a normalised colour + gradient vector and compared against
each donor era's minimaps. For every development tile the ledger records the best donor match per
era and a chosen donor, preferring 3.0.1 when it clears the similarity threshold.

This is the "compare via minimap/WDL, then bring over data" step. It is read-only; the mesh
transfer is a separate pass.

Usage:
  uv run python scripts/multi_era_donor_matcher.py [--threshold 0.82] [--out <ledger.json>]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEV_MINIMAP = ROOT.parent / "test_data" / "original_development" / "World" / "Textures" / "Minimap"
OUT = ROOT.parent / "output" / "multi_era_donor_matches.json"

# (era, directory, priority) — lower priority wins ties.
DONORS = [
    ("3.0.1", ROOT.parent / "output" / "northrend_minimaps_301", 0),
    ("3.3.5", ROOT.parent / "output" / "kalimdor_minimaps_335", 1),
]


def embed(paths: list[Path], thumb: int = 32):
    feats, stems = [], []
    for p in paths:
        try:
            with Image.open(p) as img:
                arr = np.asarray(img.convert("RGB").resize((thumb, thumb), Image.Resampling.BILINEAR),
                                 dtype=np.float32) / 255.0
            gray = arr.mean(axis=-1)
            gy, gx = np.gradient(gray)
            f = np.concatenate([arr.ravel(), gx.ravel(), gy.ravel()])
            n = np.linalg.norm(f)
            feats.append(f / n if n > 1e-4 else np.zeros_like(f))
            stems.append(p.stem)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] {p.name}: {exc}")
    return np.asarray(feats, dtype=np.float32), stems


def tile_of(stem: str):
    parts = stem.split("_")
    if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return int(parts[-2]), int(parts[-1])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    t0 = time.time()
    dev_files = sorted(DEV_MINIMAP.glob("development_*.png"))
    print(f"development minimaps: {len(dev_files)}")
    dev_feats, dev_stems = embed(dev_files)

    era_matches: dict[str, list[dict]] = {}
    for era, directory, _priority in DONORS:
        files = sorted(directory.glob("*.png")) if directory.is_dir() else []
        print(f"{era}: {len(files)} donor minimaps in {directory}")
        if not files:
            continue
        donor_feats, donor_stems = embed(files)
        sim = dev_feats @ donor_feats.T
        best = np.argmax(sim, axis=1)
        matches = []
        for i, stem in enumerate(dev_stems):
            j = int(best[i])
            score = float(sim[i, j])
            if score < args.threshold:
                continue
            matches.append({
                "developmentTile": stem,
                "donorEra": era,
                "donorTile": donor_stems[j],
                "similarity": round(score, 4),
            })
        era_matches[era] = matches
        print(f"  strong matches: {len(matches)}")

    # Prefer the lower-priority-number era per development tile.
    chosen: dict[str, dict] = {}
    for era, _directory, _priority in DONORS:
        for m in era_matches.get(era, []):
            chosen.setdefault(m["developmentTile"], m)

    ledger = {
        "developmentMinimaps": len(dev_files),
        "threshold": args.threshold,
        "eras": {era: len(m) for era, m in era_matches.items()},
        "chosen": sorted(chosen.values(), key=lambda m: -m["similarity"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"development tiles with a donor: {len(chosen)}/{len(dev_stems)}")
    for era in era_matches:
        print(f"  chosen from {era}: {sum(1 for m in chosen.values() if m['donorEra'] == era)}")
    print(f"ledger: {args.out}")
    print(f"elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()