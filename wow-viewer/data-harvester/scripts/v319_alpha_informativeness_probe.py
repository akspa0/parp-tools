"""Probe: how much of the dev/donor native alpha is actually informative (non-uniform)?

The A4 matcher found only uniform blankets because it groups IDENTICAL per-chunk
signatures. This checks whether the underlying 64x64 alpha maps contain real
brush shapes (edges, partial coverage) that a canvas-based matcher could use.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v319.native_swaths import load_native_paint  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def classify(alpha: bytes) -> str:
    n0 = alpha.count(0)
    n255 = alpha.count(255)
    n = len(alpha)
    if n0 == n:
        return "all_zero"
    if n255 == n:
        return "all_255"
    if n0 + n255 == n:
        return "binary_only"
    return "graded"


def main() -> int:
    for label, d in [
        ("dev", ROOT / "output/tmp/v319/dev-native-paint"),
        ("donor", ROOT / "output/tmp/v319/donor-301-native-wide"),
    ]:
        counts: dict[str, int] = {}
        layers = 0
        files = sorted(d.glob("*_paint.bin"))
        for path in files[:40]:  # bounded probe
            paint = load_native_paint(path)
            for stack in paint.chunks:
                for layer in stack:
                    layers += 1
                    k = classify(layer.alpha)
                    counts[k] = counts.get(k, 0) + 1
        print(f"{label}: files={len(files)} (probed {min(40, len(files))}) layers={layers}")
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {k}: {v} ({100*v/layers:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
