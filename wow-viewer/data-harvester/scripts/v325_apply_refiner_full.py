"""Spec 325: CLI for applying the landed 6-channel Trestle Residual refiner to all WDL tiles.

Examples:
    # Read-only preflight (canonical 1,241 tiles + EMA checkpoint)
    uv run python -u scripts/v325_apply_refiner_full.py --check

    # Bounded CPU smoke on 8 real WDL-backed tiles (wiring check only)
    uv run python -u scripts/v325_apply_refiner_full.py --limit 8 --device cpu \
        --out-dir ../output/tmp/refiner-smoke-pred --metrics-out ../output/tmp/refiner-smoke.json \
        --no-copy-unrefined

    # Full operator-owned CUDA apply (1,241 tiles, complete refined factor pred-dir)
    uv run python -u scripts/v325_apply_refiner_full.py --device cuda --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_HARVESTER_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER_SRC) not in sys.path:
    sys.path.insert(0, str(_HARVESTER_SRC))

from harvester.v60.trestle_residual_apply import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_GUIDE_ROOT,
    DEFAULT_METRICS_OUT,
    DEFAULT_OUT_DIR,
    DEFAULT_PRED_DIR,
    RESIDUAL_SCALE,
    SPIKE_LIMIT,
    apply_refiner,
    check_inputs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only canonical preflight")
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--pred-dir", type=Path, default=DEFAULT_PRED_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_OUT)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--limit", type=int, default=None, help="bounded smoke on first N WDL tiles")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--spike-limit", type=float, default=SPIKE_LIMIT)
    parser.add_argument("--residual-scale", type=float, default=RESIDUAL_SCALE)
    parser.add_argument(
        "--no-copy-unrefined",
        action="store_true",
        help="skip copying the non-WDL factor tile folders (bounded smoke only)",
    )
    args = parser.parse_args()

    if args.check:
        result = check_inputs(
            guide_root=args.guide_root, pred_dir=args.pred_dir, checkpoint=args.checkpoint
        )
    else:
        device_spec = (
            ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        )
        result = apply_refiner(
            guide_root=args.guide_root,
            pred_dir=args.pred_dir,
            checkpoint=args.checkpoint,
            out_dir=args.out_dir,
            metrics_out=args.metrics_out,
            device_spec=device_spec,
            limit=args.limit,
            batch_size=args.batch_size,
            spike_limit=args.spike_limit,
            residual_scale=args.residual_scale,
            copy_unrefined=not args.no_copy_unrefined,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
