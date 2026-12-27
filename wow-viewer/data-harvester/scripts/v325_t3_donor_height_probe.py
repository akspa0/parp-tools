"""Spec 325 Wayfinder T3: measure lineage donor real-ADT heights vs development WDL17.

Requires the 257x257 donor height NPYs produced by `inspect donor-adt-height-probe`.
Usage (from wow-viewer/data-harvester):
    uv run python scripts/v325_t3_donor_height_probe.py --out-json ../output/tmp/t3-donor-heights-2026-12-27.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HARVESTER = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.donor_height_probe import measure_donor_heights  # noqa: E402

_WOWVIEWER = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = _WOWVIEWER / "output" / "minimap-lab" / "benchmarks" / "no-wdl-v1"
DEFAULT_GUIDE_ROOT = _WOWVIEWER / "output" / "minimap-lab" / "dev-guide-packs" / "development"
DEFAULT_DONOR_DIR = _WOWVIEWER / "output" / "minimap-lab" / "benchmarks" / "no-wdl-v1" / "donor-heights"
DEFAULT_LEDGER = _WOWVIEWER / "output" / "development_to_northrend_matches.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--min-similarity", type=float, default=0.85)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = measure_donor_heights(
        args.benchmark, args.guide_root, args.donor_dir, args.ledger, min_similarity=args.min_similarity
    )
    summary = {
        "counts": result["counts"],
        "aggregate": result["aggregate"],
        "similarity_bins": result["similarity_bins"],
        "controls": result["controls"],
        "answer": result["answer"],
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
