"""Phase 2a: minimap -> 17x17 WDL helper (T013).

The helper is the cheap first proof of the estimator: downsample the depth map to the 17x17 WDL
lattice, fit the affine depth->yards map against the real anchors, and score the result. A bad coarse
MAE stops Phase 2b before any ADT is written (ADR 317 D10).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .comfy import ComfyClient, ComfyUnavailableError, load_workflow
from .curation import relief_class_for
from .pairing import read_pairing

OUTER = 17
FLAT_SPAN_YD = 1.0


class WdlHelperError(ValueError):
    """The WDL helper input violates the Spec 317 contract."""


@dataclass(frozen=True)
class WdlEstimate:
    outer_17: np.ndarray
    a: float
    b: float
    mae_yd: float
    kind: str


def downsample_to_grid(values: Any, size: int = OUTER) -> np.ndarray:
    """Block-mean downsample to ``size x size`` (uneven blocks are allowed)."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise WdlHelperError(f"expected a 2-D array, got shape {array.shape}")
    if array.shape[0] < size or array.shape[1] < size:
        raise WdlHelperError(f"cannot downsample {array.shape} to {size}x{size}")
    rows = np.array_split(array, size, axis=0)
    grid = np.empty((size, size), dtype=np.float64)
    for row_index, row_block in enumerate(rows):
        columns = np.array_split(row_block, size, axis=1)
        for column_index, block in enumerate(columns):
            grid[row_index, column_index] = float(block.mean())
    return grid


def fit_affine(depth_grid: Any, anchors: Any) -> tuple[float, float]:
    """Least-squares ``z = a*d + b``; a flat depth grid yields ``a = 0``."""
    depth = np.asarray(depth_grid, dtype=np.float64).reshape(-1)
    target = np.asarray(anchors, dtype=np.float64).reshape(-1)
    if depth.shape != target.shape:
        raise WdlHelperError(f"shape mismatch: depth {depth.shape} vs anchors {target.shape}")
    if float(depth.std()) < 1e-9:
        return 0.0, float(target.mean())
    a, b = np.polyfit(depth, target, 1)
    return float(a), float(b)


def estimate_wdl(depth_map: Any, anchors: Any) -> WdlEstimate:
    """Estimate the 17x17 lattice from a depth map and score it against the anchors."""
    anchor_grid = np.asarray(anchors, dtype=np.float64)
    if anchor_grid.shape != (OUTER, OUTER):
        raise WdlHelperError(f"anchors must be ({OUTER}, {OUTER}), got {anchor_grid.shape}")
    depth_grid = downsample_to_grid(depth_map, OUTER)
    span = float(anchor_grid.max() - anchor_grid.min())
    if span < FLAT_SPAN_YD:
        estimate = np.full((OUTER, OUTER), float(anchor_grid.mean()), dtype=np.float64)
        return WdlEstimate(estimate, 0.0, float(anchor_grid.mean()), 0.0, "profile")
    a, b = fit_affine(depth_grid, anchor_grid)
    estimate = a * depth_grid + b
    mae = float(np.abs(estimate - anchor_grid).mean())
    return WdlEstimate(estimate, a, b, mae, "anchors")


def score_wdl(estimate: Any, anchors: Any) -> float:
    return float(np.abs(np.asarray(estimate) - np.asarray(anchors)).mean())


def _schema() -> pa.Schema:
    return pa.schema(
        [
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("mae_yd", pa.float32()),
            ("a", pa.float32()),
            ("b", pa.float32()),
            ("kind", pa.string()),
            ("relief_class", pa.string()),
            ("status", pa.string()),
            ("reason", pa.string()),
        ]
    )


def run_wdl_stage(
    pairing_path: str | Path,
    minimap_dir: str | Path,
    client: ComfyClient,
    workflow: dict[str, Any],
    *,
    ckpt_name: str,
    resolution: int,
    out_dir: str | Path,
    apply: bool,
    limit: int | None = None,
    workers: int = 8,
) -> dict[str, Any]:
    """Run the helper over every paired tile and write ``wdl-estimate.parquet``.

    Depth requests run concurrently (``workers``); fusion and the ledger write stay on the caller
    thread. The output order is deterministic (sorted by tile) regardless of completion order.
    """
    rows = read_pairing(pairing_path)
    # A minimap-only tile (no base ADT) is still scored against its WDL anchors.
    work = [row for row in rows if row.get("wdl_outer_17")]
    if limit is not None:
        work = work[:limit]

    def run_one(row: dict[str, Any]) -> dict[str, Any]:
        try:
            depth = client.depth_map(
                Path(minimap_dir) / str(row["minimap_path"]),
                workflow,
                ckpt_name=ckpt_name,
                resolution=resolution,
            )
        except ComfyUnavailableError as error:
            return {
                "tile_x": int(row["tile_x"]),
                "tile_y": int(row["tile_y"]),
                "mae_yd": float("nan"),
                "a": 0.0,
                "b": 0.0,
                "kind": "unavailable",
                "relief_class": None,
                "status": "failed",
                "reason": f"depth_unavailable:{error}",
            }
        except Exception as error:  # noqa: BLE001 - name the tile failure, keep going
            return {
                "tile_x": int(row["tile_x"]),
                "tile_y": int(row["tile_y"]),
                "mae_yd": float("nan"),
                "a": 0.0,
                "b": 0.0,
                "kind": "unavailable",
                "relief_class": None,
                "status": "failed",
                "reason": f"error:{error}",
            }
        anchors = np.asarray(row["wdl_outer_17"], dtype=np.float64).reshape(OUTER, OUTER)
        estimate = estimate_wdl(depth, anchors)
        return {
            "tile_x": int(row["tile_x"]),
            "tile_y": int(row["tile_y"]),
            "mae_yd": estimate.mae_yd,
            "a": estimate.a,
            "b": estimate.b,
            "kind": estimate.kind,
            "relief_class": relief_class_for(anchors),
            "status": "ok",
            "reason": None,
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run_one, row) for row in work]
        for future in as_completed(futures):
            records.append(future.result())

    ok = [record for record in records if record["status"] == "ok"]
    summary = {
        "tiles": len(records),
        "ok": len(ok),
        "failed": len(records) - len(ok),
        "mae_mean_yd": float(np.mean([record["mae_yd"] for record in ok])) if ok else None,
        "mae_max_yd": float(np.max([record["mae_yd"] for record in ok])) if ok else None,
        "dry_run": not apply,
    }
    if apply:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        ordered = sorted(records, key=lambda record: (record["tile_y"], record["tile_x"]))
        pq.write_table(pa.Table.from_pylist(ordered, schema=_schema()), target / "wdl-estimate.parquet")
        (target / "wdl-estimate-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    return summary


def load_depth_workflow(path: str | Path) -> dict[str, Any]:
    return load_workflow(path)
