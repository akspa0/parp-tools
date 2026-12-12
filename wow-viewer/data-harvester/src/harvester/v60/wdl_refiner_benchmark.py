"""Bounded donor evaluation and viewer interchange for the WDL refiner."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from harvester.v24.lattice import sample_lattice_from_height
from harvester.v60.wdl_refiner import DEFAULT_METHOD, METHOD_IDS, height_digest, refine_heightmap
from harvester.v60.wdl_store import TileKey, WdlStore, WdlTile

GRID_SHAPE = (257, 257)
SAMPLE_SPACING_YD = (1600 / 3) / 256
NATIVE_PARITY = np.equal.outer(np.arange(257) % 2, np.arange(257) % 2)
IS_WDL_KNOT = np.zeros(GRID_SHAPE, dtype=bool)
IS_WDL_KNOT[::16, ::16] = True
IS_WDL_KNOT[8::16, 8::16] = True


@dataclass(frozen=True)
class DonorTile:
    key: TileKey
    split: str
    store: Path
    index_sha256: str
    row: int
    height: np.ndarray
    dense_mask: np.ndarray
    vertex_mask: np.ndarray
    vertex_mask_source: str
    store_finalization: str | None


def donor_tiles(manifest_path: Path) -> Iterator[DonorTile]:
    """Stream declared rows, resolving identity through each store's Parquet index."""
    import pyarrow.parquet as pq
    import zarr

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "wdl-height-benchmark-v1" or not manifest.get("donors"):
        raise ValueError("expected a wdl-height-benchmark-v1 manifest with donor entries")
    seen = set()
    for donor in manifest["donors"]:
        path = (manifest_path.parent / donor["store"]).resolve()
        group = zarr.open_group(str(path), mode="r")
        index_path = path / "index.parquet"
        index_digest = sha256(index_path.read_bytes()).hexdigest()
        expected_digest = donor.get("index_sha256")
        if expected_digest and index_digest != expected_digest:
            raise ValueError(f"donor index fingerprint changed: {path}")
        parquet = pq.ParquetFile(index_path)
        build_column = next(
            (name for name in ("build_id", "build") if name in parquet.schema_arrow.names),
            None,
        )
        columns = ["map", "tile_x", "tile_y"]
        if build_column:
            columns.append(build_column)
        records = parquet.read(columns=columns).to_pylist()
        maps = defaultdict(list)
        store_build = group.attrs.get("build_id")
        for row, record in enumerate(records):
            if str(record["map"]).casefold() != donor["map"].casefold():
                continue
            row_build = record.get(build_column) if build_column else None
            if row_build in (None, "alpha", "standard"):
                row_build = store_build
            if row_build == donor["build"]:
                maps[record["tile_x"], record["tile_y"]].append(row)

        height_array = group["height_257"]
        expected_shape = (len(records), *GRID_SHAPE)
        if height_array.shape != expected_shape or height_array.dtype != np.dtype("float32"):
            raise ValueError(f"{path}: height_257 must be a row-aligned float32 {expected_shape}")
        mask_name = next(
            (
                name
                for name in ("mcvt_vertex_mask_257", "mcnr_mask_257", "normal_mask")
                if name in group
                and group[name].shape == expected_shape
                and group[name].dtype == np.dtype("bool")
            ),
            None,
        )
        if not donor["tiles"]:
            raise ValueError(f"no requested tiles for {path}")
        for request in donor["tiles"]:
            split = request["split"]
            if split not in ("calibration", "holdout", "challenge"):
                raise ValueError(f"invalid split {split}")
            key = TileKey(donor["build"], donor["map"], request["x"], request["y"])
            if key.prefix in seen:
                raise ValueError(f"duplicate requested tile {key.prefix}")
            seen.add(key.prefix)
            rows = maps[key.x, key.y]
            if len(rows) != 1:
                raise ValueError(f"{path}: {key.prefix} has {len(rows)} donor rows")
            row = rows[0]
            height = np.asarray(height_array[row], dtype="<f4")
            dense = np.isfinite(height)
            vertices = np.asarray(group[mask_name][row], dtype=bool) if mask_name else NATIVE_PARITY
            if not (dense & vertices).any():
                raise ValueError(f"{key.prefix}: donor target has no finite native vertices")
            yield DonorTile(
                key,
                split,
                path,
                index_digest,
                row,
                height,
                dense,
                dense & vertices,
                mask_name or "canonical-parity",
                group.attrs.get("finalization_state"),
            )


def write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_heightmap(output: Path, key: TileKey, height: np.ndarray) -> None:
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "height_257.npy", height, allow_pickle=False)
    minimum, maximum = float(height.min()), float(height.max())
    span = maximum - minimum
    if span:
        samples = np.rint((height.astype(np.float64) - minimum) * (65535 / span))
    else:
        samples = np.zeros(GRID_SHAPE)
    stem = f"tile_{key.x}_{key.y}_height_257"
    Image.fromarray(samples.astype(np.uint16)).save(output / f"{stem}.png")
    write_json(
        output / f"{stem}.json",
        {
            "Version": 1,
            "Resolution": 257,
            "MinHeight": minimum,
            "MaxHeight": maximum,
            "Normalization": "per_tile",
        },
    )


def read_timed(db: WdlStore, key: TileKey) -> tuple[WdlTile, dict]:
    start = perf_counter()
    tile = db.get(key)
    first_ms = (perf_counter() - start) * 1000
    warmed = []
    for _ in range(5):
        start = perf_counter()
        replay = db.get(key)
        warmed.append((perf_counter() - start) * 1000)
        if replay.digest != tile.digest:
            raise RuntimeError(f"{key.prefix}: digest changed on reread")
    return tile, {"first_ms": first_ms, "warm_median_ms": median(warmed)}


def _errors(error: np.ndarray) -> dict:
    if not error.size:
        return {"count": 0, "mae_yd": None, "rmse_yd": None, "p95_yd": None, "bias_yd": None}
    absolute = np.abs(error)
    return {
        "count": int(error.size),
        "mae_yd": float(absolute.mean()),
        "rmse_yd": float(np.sqrt(np.mean(np.square(error)))),
        "p95_yd": float(np.percentile(absolute, 95)),
        "bias_yd": float(error.mean()),
    }


def _surface_metrics(error: np.ndarray, mask: np.ndarray, stride: int) -> dict:
    report = _errors(error[mask])
    # Native vertices alternate in parity, so their axial links span two dense intervals.
    slopes = []
    for values, valid in ((error, mask), (error.T, mask.T)):
        use = valid[:, stride:] & valid[:, :-stride]
        end, start = values[:, stride:][use], values[:, :-stride][use]
        slopes.append(np.abs(end - start) / (stride * SAMPLE_SPACING_YD))
    slopes = np.concatenate(slopes)
    report.update(
        slope_count=int(slopes.size),
        slope_mae_yd_per_yd=float(slopes.mean()) if slopes.size else None,
    )
    return report


def _compare_method(
    prediction: np.ndarray,
    donor: DonorTile,
    outer: np.ndarray,
    inner: np.ndarray,
) -> dict:
    error = prediction.astype(np.float64) - donor.height
    outer_error = prediction[::16, ::16].astype(np.float64) - outer
    inner_error = prediction[8::16, 8::16].astype(np.float64) - inner
    return {
        "dense": _surface_metrics(error, donor.dense_mask, stride=1),
        "native_vertices": _surface_metrics(error, donor.vertex_mask, stride=2),
        "native_off_wdl_knots": _errors(error[donor.vertex_mask & ~IS_WDL_KNOT]),
        "anchor_max_yd": {
            "outer": float(np.abs(outer_error).max()),
            "inner": float(np.abs(inner_error).max()),
        },
        "sha256": height_digest(prediction),
    }


def _elevation_rgb(height: np.ndarray, low: float, high: float) -> np.ndarray:
    if high == low:
        return np.full((*GRID_SHAPE, 3), 127, dtype=np.uint8)
    shade = np.clip((np.nan_to_num(height, nan=low) - low) * (255.0 / (high - low)), 0, 255)
    return np.repeat(shade.astype(np.uint8)[..., None], 3, axis=2)


def _write_comparison(
    path: Path,
    donor: DonorTile,
    prediction: np.ndarray,
    method: str,
    lane: str,
) -> None:
    truth = donor.height
    low = float(min(truth[donor.dense_mask].min(), prediction.min()))
    high = float(max(truth[donor.dense_mask].max(), prediction.max()))
    error = np.zeros(GRID_SHAPE, dtype=np.float64)
    error[donor.dense_mask] = prediction[donor.dense_mask] - truth[donor.dense_mask]
    limit = float(np.percentile(np.abs(error[donor.dense_mask]), 99))
    # Error color clips at p99 so that a few outliers do not hide local structure.
    scale = np.clip(error / limit, -1, 1) if limit else np.zeros(GRID_SHAPE)
    error_rgb = np.stack((128 + 127 * scale, 128 - 100 * np.abs(scale), 128 - 127 * scale), axis=-1)
    truth_rgb = _elevation_rgb(truth, low, high)
    truth_rgb[~donor.dense_mask] = (30, 30, 30)
    error_rgb[~donor.dense_mask] = (30, 30, 30)
    panels = (truth_rgb, _elevation_rgb(prediction, low, high), error_rgb.astype(np.uint8))
    labels = ("Donor elevation", f"Refined ({method})", "Signed error (red high, blue low)")
    sheet = Image.new("RGB", (3 * 257 + 24, 328), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    key = donor.key
    draw.text(
        (6, 8),
        f"{key.build}  {key.map} ({key.x}, {key.y})   {lane}   {donor.split}",
        fill="white",
    )
    for i, (panel, label) in enumerate(zip(panels, labels, strict=True)):
        x = 6 + i * 263
        draw.text((x, 31), label, fill="white")
        sheet.paste(Image.fromarray(panel), (x, 50))
    draw.text(
        (6, 312),
        f"Common height range {low:.1f} to {high:.1f} yd   |   "
        f"Error brightness clips at +/- {limit:.2f} yd",
        fill="white",
    )
    sheet.save(path)


def _edges(grid: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "west": grid[:, 0].copy(),
        "east": grid[:, -1].copy(),
        "north": grid[0].copy(),
        "south": grid[-1].copy(),
    }


def _max_edge_difference(left: np.ndarray, right: np.ndarray) -> float | None:
    valid = np.isfinite(left) & np.isfinite(right)
    return float(np.max(np.abs(left[valid] - right[valid]))) if valid.any() else None


def _seam_report(edges: dict) -> list[dict]:
    seams = []
    for (key, split), left in edges.items():
        for axis, end, start, x, y in (
            ("x", "east", "west", key.x + 1, key.y),
            ("y", "south", "north", key.x, key.y + 1),
        ):
            if x > 63 or y > 63:
                continue
            other_key = replace(key, x=x, y=y)
            right = edges.get((other_key, split))
            if right is None:
                continue
            seam = {
                "build": key.build,
                "map": key.map,
                "lane": key.lane,
                "split": split,
                "axis": axis,
                "from": [key.x, key.y],
                "to": [x, y],
            }
            for name in left:
                seam[f"{name}_max_yd"] = _max_edge_difference(left[name][end], right[name][start])
            if seam["source_max_yd"] == 0 and any(
                seam[f"{method}_max_yd"] != 0 for method in ("fan-v1", "smooth-v1")
            ):
                raise RuntimeError(f"shared WDL edge violated: {seam}")
            seams.append(seam)
    return seams


def _summarize(records: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        for method, metrics in record["methods"].items():
            key = record["build"], record["lane"], record["split"], method
            groups[key].append(metrics)
    summary = []
    for (build, lane, split, method), rows in sorted(groups.items()):
        entry = {"build": build, "lane": lane, "split": split, "method": method, "tiles": len(rows)}
        for scope in ("dense", "native_vertices", "native_off_wdl_knots"):
            metrics = [row[scope] for row in rows]
            entry[scope] = {"points": sum(m["count"] for m in metrics)}
            for metric in ("mae_yd", "rmse_yd", "p95_yd", "slope_mae_yd_per_yd"):
                values = [row[metric] for row in metrics if row.get(metric) is not None]
                if values:
                    entry[scope][f"mean_tile_{metric}"] = fmean(values)
        entry["median_refine_ms"] = median(row["refine_ms"] for row in rows)
        summary.append(entry)
    return summary


def _analytic_controls() -> dict:
    y, x = np.indices(GRID_SHAPE)
    plane = (19 + x / 8 - y * 3 / 8).astype("<f4")
    # All WDL nodes fall at multiples of 8, where this inter-sample relief disappears.
    relief = (x % 8) * (8 - x % 8) * (y % 8) * (8 - y % 8) / 32
    outer, inner = sample_lattice_from_height(plane)
    hidden_outer, hidden_inner = sample_lattice_from_height(plane + relief)
    if not np.array_equal(outer, hidden_outer) or not np.array_equal(inner, hidden_inner):
        raise RuntimeError("analytic controls must have identical WDL inputs")
    results = {}
    for method in METHOD_IDS:
        prediction = refine_heightmap(outer, inner, method)
        error = prediction - plane
        results[method] = {
            "plane_max_error_yd": float(np.abs(error).max()),
            "hidden_detail": _errors((error - relief).ravel()),
        }
    return {
        "same_knots_different_fine_relief": True,
        "inter_sample_relief_max_yd": float(relief.max()),
        "methods": results,
    }


def run_benchmark(db: WdlStore, manifest: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    records, gaps, edge_cache = [], [], {}
    for donor in donor_tiles(manifest):
        key = donor.key
        target_digest = sha256(donor.height.tobytes(order="C")).hexdigest()
        derived = replace(key, lane="terrain-derived")
        source_keys = [key]
        if donor.vertex_mask[IS_WDL_KNOT].all():
            outer, inner = sample_lattice_from_height(donor.height)
            db.put(
                derived,
                outer,
                inner,
                source=f"{donor.store}::height_257[{donor.row}] (point sample)",
                source_sha256=target_digest,
            )
            source_keys.append(derived)
        else:
            gaps.append(
                {"key": derived.prefix, "split": donor.split, "reason": "missing_donor_knots"}
            )
        compared = False
        for source_key in source_keys:
            try:
                source, timings = read_timed(db, source_key)
            except KeyError:
                gaps.append(
                    {"key": source_key.prefix, "split": donor.split, "reason": "missing_wdl"}
                )
                continue
            methods = {}
            edge_row = {
                "source": _edges(source.outer.astype(np.float64)),
                "donor_dense": _edges(donor.height),
                "donor_valid_vertices": _edges(np.where(donor.vertex_mask, donor.height, np.nan)),
            }
            folder = output / source_key.lane / key.build / key.map / f"{key.x}_{key.y}"
            for method in METHOD_IDS:
                start = perf_counter()
                prediction = refine_heightmap(source.outer, source.inner, method)
                elapsed = (perf_counter() - start) * 1000
                metrics = _compare_method(prediction, donor, source.outer, source.inner)
                metrics["refine_ms"] = elapsed
                if method in ("fan-v1", "smooth-v1") and any(metrics["anchor_max_yd"].values()):
                    raise RuntimeError(f"{source_key.prefix}: {method} changed a WDL anchor")
                methods[method] = metrics
                edge_row[method] = _edges(prediction)
                if method == DEFAULT_METHOD:
                    write_heightmap(folder, source_key, prediction)
                    _write_comparison(
                        folder / "comparison.png", donor, prediction, method, source_key.lane
                    )
            edge_cache[source_key, donor.split] = edge_row
            target_outer, target_inner = sample_lattice_from_height(donor.height)
            outer_mask, inner_mask = sample_lattice_from_height(donor.vertex_mask)
            records.append(
                {
                    **asdict(source_key),
                    "split": donor.split,
                    "zarr": str(donor.store),
                    "index_sha256": donor.index_sha256,
                    "row": donor.row,
                    "target_sha256": target_digest,
                    "store_finalization": donor.store_finalization,
                    "vertex_mask_source": donor.vertex_mask_source,
                    "vertex_mask_sha256": sha256(donor.vertex_mask.tobytes(order="C")).hexdigest(),
                    "wdl_digest": source.digest,
                    "wdl_source": source.source,
                    "wdl_source_sha256": source.source_sha256,
                    "lookup_ms": timings,
                    "wdl_to_donor_anchors": {
                        "outer": _errors(
                            (source.outer.astype(np.float64) - target_outer)[
                                outer_mask.astype(bool)
                            ]
                        ),
                        "inner": _errors(
                            (source.inner.astype(np.float64) - target_inner)[
                                inner_mask.astype(bool)
                            ]
                        ),
                    },
                    "methods": methods,
                    "preview": (folder / "comparison.png").relative_to(output).as_posix(),
                }
            )
            compared = True
        if not compared:
            raise ValueError(f"{key.prefix}: no native or valid terrain-derived WDL input")

    native_calibration = [
        r for r in records if r["lane"] == "native" and r["split"] == "calibration"
    ]
    scores = (
        {
            method: fmean(
                r["methods"][method]["native_vertices"]["mae_yd"] for r in native_calibration
            )
            for method in ("fan-v1", "smooth-v1")
        }
        if native_calibration
        else {}
    )
    selected = min(scores, key=scores.__getitem__) if scores else DEFAULT_METHOD
    report = {
        "schema": "wdl-height-benchmark-result-v1",
        "preview_method": DEFAULT_METHOD,
        "calibration_candidate_mae_yd": scores,
        "selected_method": selected,
        "sample_spacing_yd": SAMPLE_SPACING_YD,
        "coverage": dict(Counter(record["lane"] for record in records)),
        "unavailable_pairs": gaps,
        "analytic_controls": _analytic_controls(),
        "summary": _summarize(records),
        "seams": _seam_report(edge_cache),
        "tiles": records,
    }
    write_json(output / "benchmark.json", report)
    return report
