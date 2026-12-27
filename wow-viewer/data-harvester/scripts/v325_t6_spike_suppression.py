"""Spec 325 Wayfinder T6: evaluate post-hoc spike suppression on the landed trestle residual model.

Loads the EMA weights from `trestle-residual-dev-v1/last.pt`, predicts the 54 held-out tiles,
and sweeps Laplacian clamp limits. Also reports the early-stopping curve from the checkpoint
history. No training, no GPU required.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS = Path(__file__).resolve().parent
_HARVESTER = _SCRIPTS.parent / "src"
for _p in (str(_SCRIPTS), str(_HARVESTER)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v325_trestle_residual import (  # noqa: E402
    DEFAULT_GUIDE_ROOT,
    TrestleElevationUNet,
    TrestleResidualDataset,
    evaluate_predictions,
    load_trestle_samples,
    spatial_block_split,
)

from harvester.v60.trestle_spike_suppression import laplacian_max_abs, suppress_spikes  # noqa: E402

DEFAULT_CKPT = _HARVESTER.parent.parent / "output" / "minimap-lab" / "runs" / "trestle-residual-dev-v1" / "last.pt"


def predict_val(ckpt_path: Path, guide_root: Path, device_spec: str = "cpu") -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device_spec, weights_only=False)
    device = torch.device(device_spec)
    model = TrestleElevationUNet(in_channels=6).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()

    samples = load_trestle_samples(guide_root)
    _, val_samples = spatial_block_split(samples, 0.2, seed=325)
    loader = torch.utils.data.DataLoader(TrestleResidualDataset(val_samples), batch_size=8, shuffle=False)
    preds: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for batch in loader:
            delta, _ = model(batch["features"].to(device))
            z = batch["z_trestle"].to(device) + delta.float()
            for i, stem in enumerate(batch["stem"]):
                preds[stem] = z[i].float().cpu().numpy()
    return preds, val_samples, ckpt


def evaluate_sweep(
    preds: dict[str, np.ndarray],
    val_samples: list[dict[str, Any]],
    configs: list[tuple[float, float]],
) -> dict[str, Any]:
    by_stem = {s["stem"]: s for s in val_samples}
    baseline = evaluate_predictions(preds, val_samples)
    diagnostic = {
        "wdl_spike_tiles": sum(laplacian_max_abs(s["w"]) > 25.0 for s in val_samples),
        "gt_spike_tiles": sum(laplacian_max_abs(s["h"]) > 25.0 for s in val_samples),
        "wdl_max_laplacian": max(laplacian_max_abs(s["w"]) for s in val_samples),
        "model_added_spike_tiles": baseline["spike_tiles"]
        - sum(laplacian_max_abs(s["w"]) > 25.0 for s in val_samples),
    }
    sweep = []
    for limit, scale in configs:
        clamped = {
            stem: suppress_spikes(p, by_stem[stem]["w"], spike_limit=limit, residual_scale=scale)
            for stem, p in preds.items()
        }
        metrics = evaluate_predictions(clamped, val_samples)
        sweep.append({"spike_limit": limit, "residual_scale": scale, **metrics})
    return {"baseline": baseline, "diagnostic": diagnostic, "sweep": sweep}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limits", default="25,20,15,12,10,8,6")
    parser.add_argument("--scales", default="1.0,0.8,0.6,0.4")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    preds, val_samples, ckpt = predict_val(args.checkpoint, args.guide_root, args.device)
    limits = [float(x) for x in args.limits.split(",") if x.strip()]
    scales = [float(x) for x in args.scales.split(",") if x.strip()]
    configs = [(limit, scale) for limit in limits for scale in scales]
    result = evaluate_sweep(preds, val_samples, configs)
    history = ckpt.get("history", [])
    result["early_stopping"] = [
        {"epoch": h["epoch"], "mae_mean": h["mae_mean"], "spike_tiles": h["spike_tiles"], "roughness_ratio_mean": h["roughness_ratio_mean"]}
        for h in history
        if h["epoch"] % 5 == 0 or h["epoch"] == 1
    ]
    result["checkpoint"] = str(args.checkpoint)
    result["val_tiles"] = len(val_samples)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": result["baseline"], "sweep": result["sweep"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
