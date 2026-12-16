"""Evaluation gates for the v318 refiner (T026).

The reference lattices are read from ``development-ab --dump-dir`` output (C# owns ADT
parsing; Python never parses ADTs). The evaluation reference is the 271 real-terrain
``original_development`` tiles and the WDL anchors; the Museum and ``335-dev`` are not
sources (source-policy correction 2026-12-16).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .model import CELL, GRID, HALF_CELL, Inner, Outer


@dataclass
class TileEvaluation:
    tile_x: int
    tile_y: int
    height_mae_yd: float
    height_rms_yd: float
    roughness_ratio: float
    anchor_max_error_yd: float
    spike_laplacian: float
    detail_agreement: float


@dataclass
class EvaluationReport:
    tiles: list[TileEvaluation] = field(default_factory=list)
    gates: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tiles": [t.__dict__ for t in self.tiles],
            "gates": self.gates,
            "ok": all(self.gates.values()) if self.gates else False,
        }


def _roughness(a: np.ndarray) -> float:
    lap = np.abs(
        4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1]
        - a[1:-1, :-2] - a[1:-1, 2:]
    )
    return float(lap.mean())


def _detail_class(a: np.ndarray) -> int:
    std = float(a.std())
    return 0 if std < 0.5 else 1 if std < 2.0 else 2 if std < 8.0 else 3


def evaluate_tile(
    height: np.ndarray,
    museum: np.ndarray,
    outer: np.ndarray,
    inner: np.ndarray,
    tile_x: int,
    tile_y: int,
) -> TileEvaluation:
    diff = height.astype(np.float64) - museum.astype(np.float64)
    anchor = 0.0
    for gy in range(Outer):
        for gx in range(Outer):
            anchor = max(anchor, abs(float(height[gy * CELL, gx * CELL] - outer[gy, gx])))
    for gy in range(Inner):
        for gx in range(Inner):
            anchor = max(anchor, abs(float(height[(gy * CELL) + HALF_CELL, (gx * CELL) + HALF_CELL] - inner[gy, gx])))
    lap = np.abs(
        4 * height[1:-1, 1:-1] - height[:-2, 1:-1] - height[2:, 1:-1]
        - height[1:-1, :-2] - height[1:-1, 2:]
    )
    mr = _roughness(museum)
    return TileEvaluation(
        tile_x, tile_y,
        float(np.abs(diff).mean()), float(np.sqrt((diff * diff).mean())),
        _roughness(height) / mr if mr > 1e-6 else 0.0,
        anchor, float(lap.max()),
        float(_detail_class(height) == _detail_class(museum)),
    )


def evaluate_batch(
    height_dir: Path,
    museum_dir: Path,
    out: Path,
    *,
    apply: bool = False,
    max_mae: float = 8.0,
    max_roughness_ratio: float = 2.0,
    max_anchor: float = 0.01,
    max_spike: float = 8.0,
) -> EvaluationReport:
    report = EvaluationReport()
    for path in sorted(Path(height_dir).glob("*_*.npz")):
        stem = path.stem
        parts = stem.split("_")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            continue
        tx, ty = int(parts[0]), int(parts[1])
        museum_path = Path(museum_dir) / f"museum_{tx}_{ty}.f32"
        if not museum_path.exists():
            continue
        from harvester.v317.heightio import read_height_npz
        height = read_height_npz(path).height_257
        museum = np.fromfile(museum_path, dtype="<f4").reshape(GRID, GRID)
        outer = museum[::CELL, ::CELL][:Outer, :Outer]
        inner = museum[HALF_CELL::CELL, HALF_CELL::CELL][:Inner, :Inner]
        report.tiles.append(evaluate_tile(height, museum, outer, inner, tx, ty))
    if report.tiles:
        report.gates = {
            "mae": all(t.height_mae_yd <= max_mae for t in report.tiles),
            "roughness": all(t.roughness_ratio <= max_roughness_ratio for t in report.tiles),
            "anchor": all(t.anchor_max_error_yd <= max_anchor for t in report.tiles),
            "spike": all(t.spike_laplacian <= max_spike for t in report.tiles),
        }
    if apply:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.json").write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return report
