"""Spec 325: minimap -> MPRR-steep classifier + 7-channel Trestle Residual refiner ablation CLI.

Run from ``wow-viewer/data-harvester``:
    uv run python -u scripts/v325_mprr_steep_ablation.py --check
    uv run python -u scripts/v325_mprr_steep_ablation.py --epochs 1 --device cpu --limit 8 --out-json ../output/tmp/mprr-steep-smoke.json
    uv run python -u scripts/v325_mprr_steep_ablation.py --print-gpu-command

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

from harvester.v60.mprr_steep_prior import (  # noqa: E402
    BASELINE_MAE_MEAN,
    BASELINE_VAL_TILES,
    DEFAULT_GUIDE_ROOT,
    GATE_CLASSIFIER_AUC_MIN,
    GATE_CLASSIFIER_IOU_MIN,
    GATE_ROUGHNESS_MAX,
    SPLIT_SEED,
    SUPPRESS_RESIDUAL_SCALE,
    SUPPRESS_SPIKE_LIMIT,
    run_ablation,
    verify_check,
)

OPERATOR_GPU_COMMAND = (
    "cd I:/parp/parp-tools/wow-viewer/data-harvester; "
    "uv run python -u scripts/v325_mprr_steep_ablation.py "
    "--device cuda --epochs 60 --batch-size 8 --lr 3e-4 "
    "--amp --ema-decay 0.995 "
    "--out-json ../output/tmp/mprr-steep-ablation-gate-2026-12-27.json"
)


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    gate = result["gate"]
    return {
        "canonical_corpus": result["canonical_corpus"],
        "device": result["device"],
        "amp": result["amp"],
        "seed": result["seed"],
        "limit": result["limit"],
        "smoke": result["smoke"],
        "wiring_check_only": result["smoke"],
        "steep_train_tiles": result["steep_train_tiles"],
        "steep_val_tiles": result["steep_val_tiles"],
        "refiner_train_tiles": result["refiner_train_tiles"],
        "refiner_val_tiles": result["refiner_val_tiles"],
        "classifier_parameters": result["classifier_parameters"],
        "refiner_parameters": result["refiner_parameters"],
        "classifier_metrics": gate["classifier"]["metrics"],
        "classifier_controls": gate["classifier"]["controls"],
        "refiner_metrics": gate["refiner"],
        "gate_criteria": gate["criteria"],
        "gate_passed": gate["passed"],
        "gate_failures": gate["failures"],
        "fail_closed_action": gate["fail_closed_action"],
        "suppression": {
            "spike_limit": SUPPRESS_SPIKE_LIMIT,
            "residual_scale": SUPPRESS_RESIDUAL_SCALE,
        },
        "baseline": {
            "mae_mean": BASELINE_MAE_MEAN,
            "val_tiles": BASELINE_VAL_TILES,
            "roughness_max": GATE_ROUGHNESS_MAX,
            "classifier_iou_min": GATE_CLASSIFIER_IOU_MIN,
            "classifier_auc_min": GATE_CLASSIFIER_AUC_MIN,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--check", action="store_true", help="verify canonical dataset without writing")
    parser.add_argument("--print-gpu-command", action="store_true", help="print exact PowerShell 7 operator command")
    parser.add_argument("--out-json", type=Path, default=None, help="write compact JSON metrics to this path")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--amp", action="store_true", help="enable AMP on CUDA (default off for CPU smoke)")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=False)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--limit", type=int, default=None, help="cap train/val tiles for bounded CPU smoke")
    args = parser.parse_args()

    if args.print_gpu_command:
        print(OPERATOR_GPU_COMMAND)
        return 0

    if args.check:
        try:
            report = verify_check(args.guide_root)
        except (ValueError, FileNotFoundError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            return 1
        print(json.dumps(report, indent=2))
        return 0

    result = run_ablation(
        args.guide_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_spec=args.device,
        amp=args.amp,
        ema_decay=args.ema_decay,
        seed=args.seed,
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
