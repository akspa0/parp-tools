"""Spec 325 Wayfinder T4 / Q8: Tier 1 cardinal-neighbor continuation CLI.

Usage (from wow-viewer/data-harvester):
    uv run python -u scripts/v325_tier1_neighbor_continuation.py --check
    uv run python -u scripts/v325_tier1_neighbor_continuation.py
    uv run python -u scripts/v325_tier1_neighbor_continuation.py --out-dir ../output/tmp/tier1-trestles

No GPU training, no MPQ harvests, no ADT/WDL writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HARVESTER = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.tier1_neighbor_continuation import (  # noqa: E402
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_GUIDE_ROOT,
    DEFAULT_MAX_ITER,
    DEFAULT_OMEGA,
    DEFAULT_TOLERANCE,
    GATE_EDGE_DELTA_Z_MAX,
    load_tier1_dataset,
    run_evaluation,
)

_WOWVIEWER = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_OUT = _WOWVIEWER / "output" / "tmp" / "tier1-neighbor-continuation-2026-12-27.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_OUT)
    parser.add_argument("--out-dir", type=Path, default=None, help="optional directory for trestle NPZs")
    parser.add_argument("--check", action="store_true", help="verify dataset/neighbors without writing")
    parser.add_argument("--omega", type=float, default=DEFAULT_OMEGA)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    args = parser.parse_args()

    if args.check:
        try:
            dataset = load_tier1_dataset(args.benchmark_dir, args.guide_root)
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        summary = {
            "ok": True,
            "benchmark_version": dataset.benchmark_version,
            "canonical_corpus": dataset.canonical_corpus,
            "tier1_total": len(dataset.tiles),
            "nonblank": len(dataset.nonblank_stems),
            "blank_excluded": len(dataset.blank_stems),
            "neighbor_counts": {str(k): v for k, v in dataset.neighbor_counts.items()},
            "measured_edges": sum(len(t.neighbors) for t in dataset.tiles.values()),
            "gate_limit_yd": GATE_EDGE_DELTA_Z_MAX,
        }
        print(json.dumps(summary, indent=2))
        return 0

    gate = run_evaluation(
        args.benchmark_dir,
        args.guide_root,
        omega=args.omega,
        tolerance=args.tolerance,
        max_iter=args.max_iter,
    )
    metrics = gate.metrics
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for stem in sorted(gate.results):
            result = gate.results[stem]
            if result.trestle is None:
                continue  # Blank Minimap Exclusion: no fabricated relief
            npz_path = args.out_dir / f"{stem}.npz"
            with npz_path.open("wb") as fh:
                np.savez_compressed(
                    fh,
                    trestle=result.trestle,
                    lattice17=result.trestle[::16, ::16].copy(),
                )
            written += 1
        metrics["trestle_npz_written"] = written
        metrics["trestle_out_dir"] = str(args.out_dir)

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0 if gate.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
