#!/usr/bin/env python3
"""Build the clean paired corpus for Spec 318 (T010)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harvester.v318.corpus import build_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--lighting-dir", type=Path, default=None,
                        help="directory of C# 'inspect adt lighting-match' JSON files")
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    summary = build_corpus(
        args.archive, args.out, args.depth_dir, args.lighting_dir,
        apply=args.apply, max_tiles=args.max_tiles,
    )
    print(json.dumps(summary.__dict__, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
