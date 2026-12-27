"""Spec 325 Wayfinder T5: build or verify the canonical no-WDL benchmark.

Usage (from wow-viewer/data-harvester):
    uv run python scripts/v325_build_no_wdl_benchmark.py
    uv run python scripts/v325_build_no_wdl_benchmark.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HARVESTER = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.no_wdl_benchmark import (  # noqa: E402
    BENCHMARK_VERSION,
    BLOCK_SIZE,
    SPLIT_SEED,
    VAL_FRACTION,
    build_benchmark,
    verify_benchmark,
)

_WOWVIEWER = Path(__file__).resolve().parents[2]
DEFAULT_GUIDE_ROOT = _WOWVIEWER / "output" / "minimap-lab" / "dev-guide-packs" / "development"
DEFAULT_ANCHOR_REPORT = _WOWVIEWER / "output" / "tmp" / "t2-pm4-z-anchors.json"
DEFAULT_OUT_DIR = _WOWVIEWER / "output" / "minimap-lab" / "benchmarks" / BENCHMARK_VERSION


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--anchor-report", type=Path, default=DEFAULT_ANCHOR_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--check", action="store_true", help="verify frozen benchmark without writing")
    args = parser.parse_args()

    if args.check:
        errors = verify_benchmark(args.out_dir, args.guide_root, args.anchor_report)
        if errors:
            print(json.dumps({"ok": False, "errors": errors}, indent=2))
            return 1
        print(json.dumps({"ok": True, "version": BENCHMARK_VERSION, "out_dir": str(args.out_dir)}, indent=2))
        return 0

    result = build_benchmark(
        args.guide_root,
        args.anchor_report,
        args.out_dir,
        block_size=BLOCK_SIZE,
        val_fraction=VAL_FRACTION,
        seed=SPLIT_SEED,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
