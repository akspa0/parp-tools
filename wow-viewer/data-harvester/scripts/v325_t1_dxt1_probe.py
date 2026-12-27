"""Spec 325 Wayfinder T1: measure DXT1 endpoint-field vs WDL17 correlation.

Requires the frozen no-wdl-v1 benchmark's `dxt1_endpoints/<stem>.npz` files produced by
`converter extract-dxt1-endpoints`. Usage (from wow-viewer/data-harvester):
    uv run python scripts/v325_t1_dxt1_probe.py --out-json ../output/tmp/t1-dxt1-endpoints.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HARVESTER = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.dxt1_endpoint_probe import measure_endpoint_signal  # noqa: E402

_WOWVIEWER = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = _WOWVIEWER / "output" / "minimap-lab" / "benchmarks" / "no-wdl-v1"
DEFAULT_GUIDE_ROOT = _WOWVIEWER / "output" / "minimap-lab" / "dev-guide-packs" / "development"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    result = measure_endpoint_signal(args.benchmark, args.guide_root)
    summary = {
        "counts": result["counts"],
        "features": result["features"],
        "controls": result["controls"],
        "fusion": result["fusion"],
        "answer": result["answer"],
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
