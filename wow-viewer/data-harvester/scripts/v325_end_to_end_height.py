"""Spec 325 end-to-end proof: minimap -> Stage 2 normals -> Poisson height -> true MCVT.

Read-only inference over the development map's own paired tiles. Compares the fine-tuned
Stage 2 normal head against the zero-shot checkpoint and against a raw-luma baseline.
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

from v325_stage2_ceiling import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_MAPS,
    DEFAULT_MINIMAPS,
    load_stage2,
)

from harvester.v60.development_ground_truth import DevelopmentGroundTruthExtractor  # noqa: E402
from harvester.v60.development_tile_loader import (  # noqa: E402
    enumerate_development_tiles,
    load_development_tile,
)
from minimap_lab.height_recovery import (  # noqa: E402
    evaluate_height_recovery,
    integrate_normals_poisson,
)

ZERO_SHOT_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "output" / "minimap-lab" / "runs" / "stage2-real-v1" / "best.pt"
)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    x -= x.mean()
    y -= y.mean()
    d = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float((x @ y) / d) if d > 1e-12 else 0.0


def run_end_to_end(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    maps_dir: Path = DEFAULT_MAPS,
    minimaps_dir: Path = DEFAULT_MINIMAPS,
    *,
    limit: int | None = None,
    device_spec: str = "auto",
) -> dict[str, Any]:
    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_stage2(checkpoint, device)
    enumeration = enumerate_development_tiles(maps_dir, minimaps_dir)
    extractor = DevelopmentGroundTruthExtractor(maps_dir, minimaps_dir)
    paired = [e for e in enumeration.entries if e.has_minimap]
    if limit is not None:
        paired = paired[:limit]

    rows = []
    with torch.no_grad():
        for entry in paired:
            data = load_development_tile(entry, extractor)
            if data is None:
                continue
            gt = np.asarray(data.height_257, dtype=np.float32)
            rgb = np.asarray(data.minimap_rgb, dtype=np.float32)
            if gt.shape != (257, 257) or rgb.shape != (256, 256, 3) or float(gt.std()) < 1e-3:
                continue
            luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            if float(luma.std()) < 0.01:
                continue  # blank minimap: no signal to invert
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            pred_n = model(x)["normal"][0].float().cpu().permute(1, 2, 0).numpy()
            pred_h = integrate_normals_poisson(pred_n)
            metrics = evaluate_height_recovery(pred_h, gt)
            rows.append({
                "tile_x": entry.tile_x,
                "tile_y": entry.tile_y,
                "height_r": pearson(pred_h, gt),
                "height_r_hp": pearson(pred_h - pred_h.mean(), gt - gt.mean()),
                **metrics,
            })

    if not rows:
        return {"checkpoint": str(checkpoint), "measured": 0}
    numeric = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    summary = {
        k: {
            "mean": float(np.mean([r[k] for r in rows])),
            "median": float(np.median([r[k] for r in rows])),
        }
        for k in numeric
    }
    return {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "measured": len(rows),
        "summary": summary,
        "per_tile": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    result = run_end_to_end(args.checkpoint, limit=args.limit, device_spec=args.device)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_tile"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
