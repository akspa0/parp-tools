"""Spec 325 US1/US2: read-only target-domain minimap→height ceiling measurement.

Reads only the development map's own loose files (root ADT, minimap PNG, optional
``_tex0.adt`` alpha and ``_obj0.adt`` building mask). No datastore, no MPQ, no writes
except an optional JSON result file under the repository output root.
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
if str(HARVESTER_SRC) not in sys.path:
    sys.path.insert(0, str(HARVESTER_SRC))

from harvester.v50.terrain_lighting_torch import (  # noqa: E402
    render_hillshade_torch,
    sun_vector_torch,
)
from harvester.v60.development_ground_truth import (  # noqa: E402
    DevelopmentGroundTruthExtractor,
    DevelopmentTileData,
)
from harvester.v60.development_tile_loader import (  # noqa: E402
    enumerate_development_tiles,
    load_development_tile,
    summarize_enumeration,
)
from harvester.v60.minimap_shadow_stripper import MinimapShadowStripper  # noqa: E402

DEFAULT_MAPS = (
    Path(__file__).resolve().parents[2]
    / "test_data"
    / "original_development"
    / "World"
    / "Maps"
    / "development"
)
DEFAULT_MINIMAPS = (
    Path(__file__).resolve().parents[2]
    / "test_data"
    / "original_development"
    / "World"
    / "Textures"
    / "Minimap"
)
DEFAULT_GATE = 0.7
HIGH_PASS_K = 9
AZIMUTHS = range(0, 360, 45)
ELEVATIONS = (20, 30, 45, 60, 75)
METRICS = (
    "luma_vs_shade_raw",
    "luma_vs_shade_hp",
    "luma_vs_height_raw",
    "luma_vs_height_hp",
    "shadow_vs_shade_raw",
    "shadow_vs_shade_hp",
    "shadow_vs_height_raw",
    "shadow_vs_height_hp",
)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation over flattened arrays; 0.0 when either is constant."""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size != y.size or x.size == 0:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float((x @ y) / denom) if denom > 1e-12 else 0.0


def box_blur(x: np.ndarray, k: int = HIGH_PASS_K) -> np.ndarray:
    """2-D box average with replicate padding (matches the 2026-12-18 probe)."""
    t = torch.from_numpy(np.asarray(x, dtype=np.float32))[None, None]
    pad = k // 2
    padded = torch.nn.functional.pad(t, (pad, pad, pad, pad), mode="replicate")
    return torch.nn.functional.avg_pool2d(padded, k, stride=1)[0, 0].numpy()


def high_pass(x: np.ndarray, k: int = HIGH_PASS_K) -> np.ndarray:
    return np.asarray(x, dtype=np.float32) - box_blur(x, k)


def render_hillshade(height: np.ndarray, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Render the 256×256 Lambert hillshade from a 257×257 height lattice."""
    h = torch.from_numpy(np.asarray(height, dtype=np.float32)[None, None])
    light = sun_vector_torch(azimuth_deg, elevation_deg)
    return render_hillshade_torch(h, light)[0, 0, :256, :256].numpy()


def select_best_light(
    heights: list[np.ndarray],
    lumas: list[np.ndarray],
    indices: list[int],
) -> tuple[int, int, float]:
    """Pick the light direction maximising mean raw-luma vs hillshade correlation."""
    best = (-1.0, 0, 0)
    for az in AZIMUTHS:
        for el in ELEVATIONS:
            scores = [
                pearson(lumas[i], render_hillshade(heights[i], az, el))
                for i in indices
            ]
            mean_score = float(np.mean(scores)) if scores else -1.0
            if mean_score > best[0]:
                best = (mean_score, az, el)
    return best[1], best[2], best[0]


def measure_tile(
    data: DevelopmentTileData,
    stripper: MinimapShadowStripper,
) -> dict[str, Any] | None:
    """Extract the raw luma and alpha-decoupled shadow signal for one non-flat tile."""
    h = np.asarray(data.height_257, dtype=np.float32)
    rgb = np.asarray(data.minimap_rgb, dtype=np.float32)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    if h.shape != (257, 257) or rgb.shape != (256, 256, 3):
        return None
    if float(h.std()) < 1e-3 or not np.isfinite(h).all():
        return None

    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    shadow, attenuation = stripper.strip_and_inpaint(
        rgb,
        data.building_mask,
        normalize_albedo=True,
        alpha_mask=data.alpha_mask,
    )
    return {
        "tile_x": data.tile_x,
        "tile_y": data.tile_y,
        "has_alpha": data.alpha_mask is not None,
        "attenuation": float(attenuation),
        "_luma": luma,
        "_shadow": shadow,
        "_height": h[:256, :256],
    }


def score_tile(row: dict[str, Any], shade: np.ndarray) -> dict[str, Any]:
    """Fill raw and high-pass correlations for one tile against its rendered hillshade."""
    luma, shadow, height_256 = row["_luma"], row["_shadow"], row["_height"]
    luma_hp, shadow_hp = high_pass(luma), high_pass(shadow)
    shade_hp, height_hp = high_pass(shade), high_pass(height_256)
    row["_shade"] = shade
    row["luma_vs_shade_raw"] = pearson(luma, shade)
    row["luma_vs_shade_hp"] = pearson(luma_hp, shade_hp)
    row["luma_vs_height_raw"] = pearson(luma, height_256)
    row["luma_vs_height_hp"] = pearson(luma_hp, height_hp)
    row["shadow_vs_shade_raw"] = pearson(shadow, shade)
    row["shadow_vs_shade_hp"] = pearson(shadow_hp, shade_hp)
    row["shadow_vs_height_raw"] = pearson(shadow, height_256)
    row["shadow_vs_height_hp"] = pearson(shadow_hp, height_hp)
    return row


def aggregate(rows: list[dict[str, Any]], indices: list[int], gate: float = DEFAULT_GATE) -> dict[str, Any]:
    """Mean, median, and fraction above the gate for every metric on a subset."""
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


def compute_controls(rows: list[dict[str, Any]], indices: list[int], seed: int = 325) -> dict[str, float]:
    """Shuffled-pair and wrong-tile-pair controls for the shadow signal vs hillshade."""
    if len(indices) < 2:
        return {"shuffled_shadow_vs_shade": 0.0, "wrong_tile_shadow_vs_shade": 0.0}
    rng = np.random.default_rng(seed)
    shuffled = list(indices)
    rng.shuffle(shuffled)
    wrong_tile = indices[1:] + indices[:1]
    return {
        "shuffled_shadow_vs_shade": float(
            np.mean([pearson(rows[i]["_shadow"], rows[j]["_shade"]) for i, j in zip(indices, shuffled, strict=True)])
        ),
        "wrong_tile_shadow_vs_shade": float(
            np.mean([pearson(rows[i]["_shadow"], rows[j]["_shade"]) for i, j in zip(indices, wrong_tile, strict=True)])
        ),
    }


def apply_gate(held_out: dict[str, Any], gate: float = DEFAULT_GATE) -> dict[str, Any]:
    """Gate on the held-out shadow-signal correlation (raw or high-pass vs hillshade/height)."""
    candidates = {
        "shadow_vs_shade_raw": held_out["shadow_vs_shade_raw"]["mean"],
        "shadow_vs_shade_hp": held_out["shadow_vs_shade_hp"]["mean"],
        "shadow_vs_height_raw": held_out["shadow_vs_height_raw"]["mean"],
        "shadow_vs_height_hp": held_out["shadow_vs_height_hp"]["mean"],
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


def run_measurement(
    maps_dir: Path = DEFAULT_MAPS,
    minimaps_dir: Path = DEFAULT_MINIMAPS,
    *,
    limit: int | None = None,
    inpaint_scales: int = 3,
    iterations: int = 50,
    gate: float = DEFAULT_GATE,
    progress: bool = False,
) -> dict[str, Any]:
    """Run the full read-only measurement and return a JSON-serialisable result."""
    enumeration = enumerate_development_tiles(maps_dir, minimaps_dir)
    counts = summarize_enumeration(enumeration)
    extractor = DevelopmentGroundTruthExtractor(maps_dir, minimaps_dir)
    stripper = MinimapShadowStripper(inpaint_scales=inpaint_scales, iterations=iterations)

    paired = [e for e in enumeration.entries if e.has_minimap]
    if limit is not None:
        paired = paired[:limit]

    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {"load_failed": 0, "flat_or_invalid": 0}
    for n, entry in enumerate(paired, start=1):
        if progress and (n == 1 or n % 25 == 0):
            print(f"  measuring {n}/{len(paired)} ({entry.tile_x}_{entry.tile_y}) ...", flush=True)
        data = load_development_tile(entry, extractor)
        if data is None:
            skipped["load_failed"] += 1
            continue
        h = np.asarray(data.height_257, dtype=np.float32)
        if h.shape != (257, 257) or float(h.std()) < 1e-3 or not np.isfinite(h).all():
            skipped["flat_or_invalid"] += 1
            continue
        row = measure_tile(data, stripper)
        if row is None:
            skipped["flat_or_invalid"] += 1
            continue
        rows.append(row)

    if not rows:
        return {"counts": counts, "skipped": skipped, "measured": 0, "gate_decision": apply_gate(aggregate([], [], gate), gate)}

    # Deterministic 20% calibration / 80% held-out split by sorted tile order.
    calibration = [i for i in range(len(rows)) if i % 5 == 0]
    held_out = [i for i in range(len(rows)) if i % 5 != 0]
    az, el, cal_r = select_best_light(
        [r["_height"] for r in rows],
        [r["_luma"] for r in rows],
        calibration,
    )
    for row in rows:
        score_tile(row, render_hillshade(row["_height"], az, el))

    all_indices = list(range(len(rows)))
    with_alpha = [i for i in all_indices if rows[i]["has_alpha"]]
    without_alpha = [i for i in all_indices if not rows[i]["has_alpha"]]
    gate_decision = apply_gate(aggregate(rows, held_out, gate), gate)

    return {
        "counts": counts,
        "skipped": skipped,
        "measured": len(rows),
        "calibration_tiles": len(calibration),
        "held_out_tiles": len(held_out),
        "best_light": {"azimuth_deg": az, "elevation_deg": el, "calibration_luma_vs_shade": cal_r},
        "inpaint": {"scales": inpaint_scales, "iterations": iterations},
        "mean_attenuation": float(np.mean([r["attenuation"] for r in rows])),
        "with_alpha": aggregate(rows, with_alpha, gate) if with_alpha else None,
        "without_alpha": aggregate(rows, without_alpha, gate) if without_alpha else None,
        "full_set": aggregate(rows, all_indices, gate),
        "held_out": aggregate(rows, held_out, gate),
        "controls": compute_controls(rows, held_out),
        "gate_decision": gate_decision,
        "per_tile": [
            {k: v for k, v in row.items() if not k.startswith("_")}
            for row in rows
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-dir", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--minimaps-dir", type=Path, default=DEFAULT_MINIMAPS)
    parser.add_argument("--counts-only", action="store_true", help="Only enumerate and report counts")
    parser.add_argument("--limit", type=int, default=None, help="Bound the number of paired tiles")
    parser.add_argument("--inpaint-scales", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--gate", type=float, default=DEFAULT_GATE)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()

    if args.counts_only:
        enumeration = enumerate_development_tiles(args.maps_dir, args.minimaps_dir)
        result: dict[str, Any] = {
            "counts": summarize_enumeration(enumeration),
            "skipped": dict(enumeration.skipped),
        }
    else:
        result = run_measurement(
            args.maps_dir,
            args.minimaps_dir,
            limit=args.limit,
            inpaint_scales=args.inpaint_scales,
            iterations=args.iterations,
            gate=args.gate,
            progress=args.progress,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_tile"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
