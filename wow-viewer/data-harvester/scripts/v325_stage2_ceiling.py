"""Spec 325 follow-up: target-domain ceiling using the trained Stage 2 hillshade decomposer.

Read-only inference over the development map's own 352 paired root ADTs + minimaps.
No datastore, no training, no ADT written. Uses helpers from
``v325_development_minimap_ceiling.py`` so there is one measurement vocabulary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HARVESTER_SRC = Path(__file__).resolve().parents[1] / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HARVESTER_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v325_development_minimap_ceiling import (  # noqa: E402
    DEFAULT_GATE,
    DEFAULT_MAPS,
    DEFAULT_MINIMAPS,
    compute_controls,
    high_pass,
    pearson,
    render_hillshade,
)

from harvester.v60.development_ground_truth import DevelopmentGroundTruthExtractor  # noqa: E402
from harvester.v60.development_tile_loader import (  # noqa: E402
    enumerate_development_tiles,
    load_development_tile,
    summarize_enumeration,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet  # noqa: E402

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2]
    / "output"
    / "minimap-lab"
    / "runs"
    / "stage2-curated-v3"
    / "best.pt"
)
AZIMUTHS = range(0, 360, 15)
ELEVATIONS = range(10, 81, 10)
METRICS = (
    "luma_vs_shade_raw",
    "luma_vs_shade_hp",
    "stage2_vs_shade_raw",
    "stage2_vs_shade_hp",
    "stage2_vs_height_raw",
    "stage2_vs_height_hp",
)


def load_stage2(checkpoint_path: Path, device: torch.device) -> IntrinsicDecompUNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg_raw = ckpt.get("config", {})
    if isinstance(cfg_raw, dict):
        cfg = IntrinsicDecompConfig(
            **{k: cfg_raw[k] for k in ("in_channels", "base_channels", "levels") if k in cfg_raw}
        )
    else:
        cfg = cfg_raw
    model = IntrinsicDecompUNet(cfg)
    state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt
    model.load_state_dict(state)
    return model.to(device).eval()


def select_best_light(
    heights: list[np.ndarray],
    signals: list[np.ndarray],
    indices: list[int],
) -> tuple[int, int, float]:
    best = (-1.0, 0, 0)
    for az in AZIMUTHS:
        for el in ELEVATIONS:
            scores = [pearson(signals[i], render_hillshade(heights[i], az, el)) for i in indices]
            mean_score = float(np.mean(scores)) if scores else -1.0
            if mean_score > best[0]:
                best = (mean_score, az, el)
    return best[1], best[2], best[0]


def aggregate_stage2(rows: list[dict[str, Any]], indices: list[int], gate: float = DEFAULT_GATE) -> dict[str, Any]:
    out: dict[str, Any] = {"tile_count": len(indices)}
    for metric in METRICS:
        values = [float(rows[i][metric]) for i in indices]
        out[metric] = {
            "mean": float(np.mean(values)) if values else 0.0,
            "median": float(np.median(values)) if values else 0.0,
            "fraction_above_gate": float(np.mean([v >= gate for v in values])) if values else 0.0,
            "max": float(np.max(values)) if values else 0.0,
        }
    return out


def apply_stage2_gate(held_out: dict[str, Any], gate: float = DEFAULT_GATE) -> dict[str, Any]:
    candidates = {
        "stage2_vs_shade_raw": held_out["stage2_vs_shade_raw"]["mean"],
        "stage2_vs_shade_hp": held_out["stage2_vs_shade_hp"]["mean"],
        "stage2_vs_height_raw": held_out["stage2_vs_height_raw"]["mean"],
        "stage2_vs_height_hp": held_out["stage2_vs_height_hp"]["mean"],
    }
    best_metric = max(candidates, key=candidates.get)
    best_r = candidates[best_metric]
    return {
        "gate": gate,
        "best_metric": best_metric,
        "held_out_r": best_r,
        "passed": bool(best_r >= gate),
        "decision": "proceed_to_training" if best_r >= gate else "fail_no_training",
    }


def run_stage2_ceiling(
    maps_dir: Path = DEFAULT_MAPS,
    minimaps_dir: Path = DEFAULT_MINIMAPS,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    *,
    gate: float = DEFAULT_GATE,
    device_spec: str = "auto",
    progress: bool = False,
) -> dict[str, Any]:
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_stage2(checkpoint_path, device)
    enumeration = enumerate_development_tiles(maps_dir, minimaps_dir)
    counts = summarize_enumeration(enumeration)
    extractor = DevelopmentGroundTruthExtractor(maps_dir, minimaps_dir)

    rows: list[dict[str, Any]] = []
    skipped = {"load_failed": 0, "flat_or_invalid": 0}
    paired = [e for e in enumeration.entries if e.has_minimap]
    with torch.no_grad():
        for n, entry in enumerate(paired, start=1):
            if progress and (n == 1 or n % 50 == 0):
                print(f"  stage2 {n}/{len(paired)} ({entry.tile_x}_{entry.tile_y}) ...", flush=True)
            data = load_development_tile(entry, extractor)
            if data is None:
                skipped["load_failed"] += 1
                continue
            h = np.asarray(data.height_257, dtype=np.float32)
            rgb = np.asarray(data.minimap_rgb, dtype=np.float32)
            if h.shape != (257, 257) or rgb.shape != (256, 256, 3) or float(h.std()) < 1e-3 or not np.isfinite(h).all():
                skipped["flat_or_invalid"] += 1
                continue
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            pred = model(x)["shade"][0, 0].float().cpu().numpy()
            luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            rows.append({
                "tile_x": entry.tile_x,
                "tile_y": entry.tile_y,
                "has_alpha": data.alpha_mask is not None,
                "_luma": luma,
                "_stage2": pred,
                "_height": h[:256, :256],
            })

    if not rows:
        return {"counts": counts, "skipped": skipped, "measured": 0, "gate_decision": apply_stage2_gate(aggregate_stage2([], []), gate)}

    calibration = [i for i in range(len(rows)) if i % 5 == 0]
    held_out = [i for i in range(len(rows)) if i % 5 != 0]
    az, el, cal_r = select_best_light(
        [r["_height"] for r in rows], [r["_luma"] for r in rows], calibration
    )
    for row in rows:
        shade = render_hillshade(row["_height"], az, el)
        row["_shade"] = shade
        row["luma_vs_shade_raw"] = pearson(row["_luma"], shade)
        row["luma_vs_shade_hp"] = pearson(high_pass(row["_luma"]), high_pass(shade))
        row["stage2_vs_shade_raw"] = pearson(row["_stage2"], shade)
        row["stage2_vs_shade_hp"] = pearson(high_pass(row["_stage2"]), high_pass(shade))
        row["stage2_vs_height_raw"] = pearson(row["_stage2"], row["_height"])
        row["stage2_vs_height_hp"] = pearson(high_pass(row["_stage2"]), high_pass(row["_height"]))

    all_indices = list(range(len(rows)))
    controls = compute_controls(
        [{**r, "_shadow": r["_stage2"]} for r in rows], held_out
    )
    return {
        "counts": counts,
        "skipped": skipped,
        "measured": len(rows),
        "calibration_tiles": len(calibration),
        "held_out_tiles": len(held_out),
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "best_light": {"azimuth_deg": az, "elevation_deg": el, "calibration_luma_vs_shade": cal_r},
        "full_set": aggregate_stage2(rows, all_indices, gate),
        "held_out": aggregate_stage2(rows, held_out, gate),
        "controls": controls,
        "gate_decision": apply_stage2_gate(aggregate_stage2(rows, held_out, gate), gate),
        "per_tile": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-dir", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--minimaps-dir", type=Path, default=DEFAULT_MINIMAPS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--gate", type=float, default=DEFAULT_GATE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    result = run_stage2_ceiling(
        args.maps_dir, args.minimaps_dir, args.checkpoint,
        gate=args.gate, device_spec=args.device, progress=args.progress,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_tile"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
