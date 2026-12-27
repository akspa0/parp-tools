"""Spec 325 Wayfinder T4/Q7: WDL17 Prior CLI (check, CPU smoke, operator GPU training).

Run from ``wow-viewer/data-harvester``:
    uv run python -u scripts/v325_wdl17_prior.py --check
    uv run python -u scripts/v325_wdl17_prior.py --epochs 1 --device cpu --limit 32 --out-json ../output/tmp/wdl17-prior-smoke.json
    uv run python -u scripts/v325_wdl17_prior.py --print-gpu-command

GPU training is operator-owned; this CLI never launches a GPU job unless explicitly invoked
by the operator with ``--device cuda``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_HARVESTER = Path(__file__).resolve().parents[1] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.wdl17_prior import (  # noqa: E402
    BENCHMARK_VERSION,
    SPLIT_SEED,
    SUPPRESS_RESIDUAL_SCALE,
    SUPPRESS_SPIKE_LIMIT,
    train_wdl17_prior,
    verify_dataset,
)

_WOWVIEWER = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_DIR = _WOWVIEWER / "output" / "minimap-lab" / "benchmarks" / BENCHMARK_VERSION
DEFAULT_GUIDE_ROOT = _WOWVIEWER / "output" / "minimap-lab" / "dev-guide-packs" / "development"
DEFAULT_OUT_DIR = _WOWVIEWER / "output" / "minimap-lab" / "runs" / "wdl17-prior-dev-v1"

OPERATOR_GPU_COMMAND = (
    "cd I:/parp/parp-tools/wow-viewer/data-harvester; "
    "uv run python -u scripts/v325_wdl17_prior.py "
    "--device cuda --epochs 60 --batch-size 16 --lr 3e-4 "
    "--amp --ema-decay 0.995 --resume "
    "--out-dir ../output/minimap-lab/runs/wdl17-prior-dev-v1 "
    "--out-json ../output/tmp/wdl17-prior-gate-2026-12-27.json"
)


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    gate = result["gate"]
    return {
        "benchmark_version": result["benchmark_version"],
        "canonical_corpus": result["canonical_corpus"],
        "device": result["device"],
        "amp": result["amp"],
        "smoke": result["smoke"],
        "train_tiles": result["train_tiles"],
        "val_tiles": result["val_tiles"],
        "parameters": result["parameters"],
        "epochs": len(result["history"]),
        "gate_metrics": gate["metrics"],
        "gate_controls": gate["controls"],
        "gate_diagnostics": gate["diagnostics"],
        "gate_passed": gate["passed"],
        "gate_failures": gate["failures"],
        "fail_closed_action": gate["fail_closed_action"],
        "suppression": {
            "spike_limit": SUPPRESS_SPIKE_LIMIT,
            "residual_scale": SUPPRESS_RESIDUAL_SCALE,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--check", action="store_true", help="verify frozen dataset/manifest without writing")
    parser.add_argument("--print-gpu-command", action="store_true", help="print exact PowerShell 7 operator command")
    parser.add_argument("--out-dir", type=Path, default=None, help="checkpoint + metrics.json output directory")
    parser.add_argument("--out-json", type=Path, default=None, help="write compact JSON metrics to this path")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--amp", action="store_true", help="enable AMP on CUDA (default off for CPU smoke)")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=False)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="cap train/val tiles for bounded CPU smoke")
    args = parser.parse_args()

    if args.print_gpu_command:
        print(OPERATOR_GPU_COMMAND)
        return 0

    if args.check:
        try:
            report = verify_dataset(args.benchmark_dir, args.guide_root)
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(report, indent=2))
        return 0

    result = train_wdl17_prior(
        args.benchmark_dir,
        args.guide_root,
        args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_spec=args.device,
        seed=args.seed,
        amp=args.amp,
        ema_decay=args.ema_decay,
        resume=args.resume,
        limit=args.limit,
    )
    summary = _summary(result)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
