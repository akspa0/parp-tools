"""Spec 317 development-rebuild CLI wrapper (T002).

Thin dispatcher over ``harvester.v317.cli``. Exit codes: 0 ok, 1 named failure,
2 usage, 3 internal.

Examples::

    uv run python scripts/v317_rebuild.py curate `
      --height-index ../output/datasets/development-rebuild/height/height-index.parquet `
      --height-dir ../output/datasets/development-rebuild/height `
      --out ../output/datasets/development-rebuild/curation --apply
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v317.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
