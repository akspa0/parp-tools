"""Spec 325 Amendment A3: apply the Trestle Residual refiner to Tier 1 trestles.

Usage (from wow-viewer/data-harvester):
    uv run python -u scripts/v325_tier1_apply_refiner.py --check
    uv run python -u scripts/v325_tier1_apply_refiner.py --limit 2 --device cpu \
        --out-dir ../output/tmp/tier1-refiner-smoke-2026-12-27 \
        --metrics-out ../output/tmp/tier1-refiner-smoke-2026-12-27.json
    uv run python -u scripts/v325_tier1_apply_refiner.py --device cuda \
        --out-dir ../output/tmp/tier1-refiner-heights-2026-12-27 \
        --metrics-out ../output/tmp/tier1-refiner-apply-2026-12-27.json

Writes ``<x>_<y>/h_mcvt_pred.npy`` (257x257 little-endian float32) for
``MinimapLab build-wdl --heights-dir``. No GPU training, no MPQ harvests, no ADT/WDL writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HARVESTER = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.tier1_neighbor_continuation import (  # noqa: E402
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_GUIDE_ROOT,
    load_tier1_dataset,
)
from harvester.v60.tier1_refiner_apply import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_METRICS_OUT,
    DEFAULT_OUT_DIR,
    DEFAULT_TRESTLE_DIR,
    RESIDUAL_SCALE,
    SPIKE_LIMIT,
    check_inputs,
    evaluate_refined,
    load_ema_model,
    load_refiner_samples,
    refine_tile,
    write_build_wdl_heights,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trestle-dir", type=Path, default=DEFAULT_TRESTLE_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_OUT)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--device", default="cpu", help="cpu or cuda (operator-owned GPU run)")
    parser.add_argument("--limit", type=int, default=0, help="0 = all 48 Tier 1 tiles")
    parser.add_argument("--spike-limit", type=float, default=SPIKE_LIMIT)
    parser.add_argument("--residual-scale", type=float, default=RESIDUAL_SCALE)
    parser.add_argument("--check", action="store_true", help="verify inputs without writing")
    args = parser.parse_args()

    if args.check:
        try:
            summary = check_inputs(
                args.trestle_dir, args.checkpoint, args.benchmark_dir, args.guide_root
            )
        except (ValueError, OSError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(summary, indent=2))
        return 0

    if args.limit < 0:
        print(json.dumps({"ok": False, "error": "--limit must be >= 0"}, indent=2))
        return 2

    samples = load_refiner_samples(
        args.trestle_dir, args.benchmark_dir, args.guide_root
    )
    dataset = load_tier1_dataset(args.benchmark_dir, args.guide_root)
    selected = samples[: args.limit] if args.limit > 0 else samples
    model, device, ckpt_info = load_ema_model(args.checkpoint, args.device)

    results = {
        s.stem: refine_tile(
            s, model, device, spike_limit=args.spike_limit, residual_scale=args.residual_scale
        )
        for s in selected
    }
    metrics = evaluate_refined(
        results, selected, blank_stems=set(dataset.blank_stems)
    )
    written = write_build_wdl_heights(results, args.out_dir)
    metrics.update(
        {
            "checkpoint": ckpt_info,
            "device": str(device),
            "limit": args.limit,
            "total_tier1_nonblank": len(samples),
            "output": written,
        }
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0 if metrics["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
