#!/usr/bin/env python3
"""Evaluate the v318 refiner output (T027)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harvester.v318.evaluate import evaluate_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height-dir", required=True, type=Path)
    parser.add_argument("--museum-dir", required=True, type=Path,
                        help="directory of museum_<x>_<y>.f32 lattices from development-ab --dump-dir")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    report = evaluate_batch(args.height_dir, args.museum_dir, args.out, apply=args.apply)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.to_dict()["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
