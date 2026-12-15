"""Phase 2b height stage for Spec 317 (T013b).

Runs the fused estimator over every paired tile and writes the interchange
artifact the C# writer consumes: ``height/<x>_<y>.npz`` plus
``height-index.parquet`` (contracts/height-estimate.md §2). A ``height`` run is
refused unless the Phase 2a ``wdl-estimate.parquet`` already exists, so a bad
coarse MAE stops the pipeline before any ADT is written (§3.3).

The stage batches ComfyUI depth prompts concurrently: each tile's depth request
runs in a worker thread while the main thread runs the numpy fusion and writes
the NPZ, so the GPU queue stays full and the numeric work overlaps inference.
An existing ``height/<x>_<y>.npz`` is reused on resume (a corrupt file is
rebuilt).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .comfy import ComfyClient, ComfyUnavailableError
from .depth_model import estimate_tile
from .heightio import TILE_CELLS, read_height_npz, write_height_index, write_height_npz
from .inpaint import DEFAULT_INPAINT_PROMPT, inpaint_image, make_comfy_inpaint
from .model_identity import model_key_for
from .objects import is_implausible, load_object_mask
from .pairing import read_pairing

OUTER = 17
INNER = 16
WDL_REPORT = "wdl-estimate.parquet"
DEFAULT_WORKERS = 8


class HeightStageError(ValueError):
    """The height stage input violates the Spec 317 contract."""


class _MaskImplausibleError(Exception):
    """The object mask covers too much of the tile (A1 gate)."""


def load_minimap_rgb(path: str | Path) -> np.ndarray:
    """Load a minimap PNG as an ``HxWx3`` float array in ``[0, 255]``."""
    with Image.open(Path(path)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def require_wdl_report(out_dir: str | Path) -> None:
    """Refuse a height run without the Phase 2a WDL report (contract §3.3)."""
    if not (Path(out_dir) / WDL_REPORT).exists():
        raise HeightStageError(
            f"height stage requires {WDL_REPORT}; run `estimate --stage wdl` first"
        )


def _index_row(
    field: Any,
    tile_x: int,
    tile_y: int,
    model_key: str,
    masked_fraction: float,
) -> dict[str, Any]:
    calibration = dict(field.calibration)
    return {
        "tile_x": tile_x,
        "tile_y": tile_y,
        "model_key": model_key,
        "calibration_kind": str(calibration.get("kind", "")),
        "a": float(calibration.get("a", 0.0)),
        "b": float(calibration.get("b", 0.0)),
        "anchor_max_error": float(calibration.get("anchor_max_error", 0.0)),
        "masked_fraction": float(masked_fraction),
        "confidence_mean": float(np.mean(field.confidence_257)),
        "sha256": field.sha256,
    }


def run_height_stage(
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
    workers: int = DEFAULT_WORKERS,
    object_masks_dir: str | Path | None = None,
    inpaint_workflow: dict[str, Any] | None = None,
    inpaint_prompt: str = DEFAULT_INPAINT_PROMPT,
) -> dict[str, Any]:
    """Estimate every paired tile and write the height artifacts.

    ComfyUI depth prompts run concurrently (``workers`` in flight); the main
    thread fuses and writes each result as it arrives. An existing
    ``height/<x>_<y>.npz`` is reused on resume.
    """
    require_wdl_report(out_dir)
    rows = read_pairing(pairing_path)
    model_key = model_key_for("depthanything-v2-comfyui", revision=Path(ckpt_name).stem)
    comfy_inpaint = (
        make_comfy_inpaint(
            client, inpaint_workflow, Path(out_dir) / "inpaint", prompt=inpaint_prompt
        )
        if inpaint_workflow is not None
        else None
    )
    index_rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    work_items: list[dict[str, Any]] = []

    for row in rows:
        # A minimap-only tile (no base ADT) is still rebuildable from its WDL anchors.
        if not row.get("wdl_outer_17") or not row.get("wdl_inner_16"):
            continue
        if limit is not None and len(records) + len(work_items) >= limit:
            break
        tile_x = int(row["tile_x"])
        tile_y = int(row["tile_y"])
        tile = f"{tile_x}_{tile_y}"
        if apply:
            npz_path = Path(out_dir) / "height" / f"{tile}.npz"
            if npz_path.exists():
                try:
                    field = read_height_npz(npz_path)
                except Exception:  # noqa: BLE001 - corrupt/partial file: rebuild it
                    field = None
                if field is not None:
                    masked_fraction = float(np.mean(field.mask_256 > 0.5))
                    index_rows.append(
                        _index_row(field, tile_x, tile_y, model_key, masked_fraction)
                    )
                    records.append(
                        {
                            "tile_x": tile_x,
                            "tile_y": tile_y,
                            "status": "ok",
                            "reason": None,
                            "anchor_max_error": float(
                                field.calibration.get("anchor_max_error", 0.0)
                            ),
                        }
                    )
                    continue
        work_items.append(
            {
                "row": row,
                "tile_x": tile_x,
                "tile_y": tile_y,
                "tile": tile,
                "minimap_path": Path(minimap_dir) / str(row["minimap_path"]),
            }
        )

    def prepare_depth(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, Any]:
        tile = item["tile"]
        object_mask = None
        if object_masks_dir is not None:
            object_mask = load_object_mask(Path(object_masks_dir) / f"object_mask_{tile}.npz")
        if object_mask is not None and is_implausible(object_mask.mask_256):
            raise _MaskImplausibleError()
        rgb = load_minimap_rgb(item["minimap_path"])
        depth_source = item["minimap_path"]
        if object_mask is not None:
            rgb, _inpaint_path = inpaint_image(
                rgb, object_mask.mask_256, comfy=comfy_inpaint
            )
            depth_source = Path(out_dir) / "inpaint" / f"{tile}.png"
            depth_source.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(
                np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB"
            ).save(depth_source)
        depth = client.depth_map(
            depth_source,
            workflow,
            ckpt_name=ckpt_name,
            resolution=resolution,
        )
        return rgb, depth, object_mask

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(prepare_depth, item): item for item in work_items}
        for future in as_completed(futures):
            item = futures[future]
            tile_x = item["tile_x"]
            tile_y = item["tile_y"]
            tile = item["tile"]
            try:
                rgb, depth, object_mask = future.result()
            except _MaskImplausibleError:
                records.append(
                    {
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "status": "failed",
                        "reason": "mask_implausible",
                        "anchor_max_error": None,
                    }
                )
                continue
            except ComfyUnavailableError as error:
                records.append(
                    {
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "status": "failed",
                        "reason": f"depth_unavailable:{error}",
                        "anchor_max_error": None,
                    }
                )
                continue
            except Exception as error:  # noqa: BLE001 - name the tile failure, keep going
                records.append(
                    {
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "status": "failed",
                        "reason": f"error:{error}",
                        "anchor_max_error": None,
                    }
                )
                continue

            row = item["row"]
            outer = np.asarray(row["wdl_outer_17"], dtype=np.float64).reshape(OUTER, OUTER)
            inner = np.asarray(row["wdl_inner_16"], dtype=np.float64).reshape(INNER, INNER)
            fused = estimate_tile(rgb, depth, outer, inner)
            mask_values = (
                object_mask.mask_256
                if object_mask is not None
                else np.zeros((TILE_CELLS, TILE_CELLS), dtype=np.float32)
            )
            masked_fraction = object_mask.masked_fraction if object_mask is not None else 0.0

            if apply:
                field = write_height_npz(
                    Path(out_dir) / "height" / f"{tile}.npz",
                    fused.height_257,
                    fused.confidence_257,
                    mask_values,
                    fused.calibration,
                )
                index_rows.append(
                    {
                        "tile_x": tile_x,
                        "tile_y": tile_y,
                        "model_key": model_key,
                        "calibration_kind": str(fused.calibration.get("kind", "")),
                        "a": float(fused.calibration.get("a", 0.0)),
                        "b": float(fused.calibration.get("b", 0.0)),
                        "anchor_max_error": float(
                            fused.calibration.get("anchor_max_error", 0.0)
                        ),
                        "masked_fraction": float(masked_fraction),
                        "confidence_mean": float(np.mean(fused.confidence_257)),
                        "sha256": field.sha256,
                    }
                )
            records.append(
                {
                    "tile_x": tile_x,
                    "tile_y": tile_y,
                    "status": "ok",
                    "reason": None,
                    "anchor_max_error": float(fused.anchor_max_error_yd),
                }
            )

    ok = [record for record in records if record["status"] == "ok"]
    summary = {
        "tiles": len(records),
        "ok": len(ok),
        "failed": len(records) - len(ok),
        "anchor_max_error_max": float(
            max((record["anchor_max_error"] for record in ok), default=0.0)
        ),
        "dry_run": not apply,
    }
    if apply:
        write_height_index(Path(out_dir) / "height-index.parquet", index_rows)
        (Path(out_dir) / "height-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    return summary
