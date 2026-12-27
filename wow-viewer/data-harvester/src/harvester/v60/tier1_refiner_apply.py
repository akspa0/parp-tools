"""Spec 325 Amendment A3: apply the landed Trestle Residual refiner to Tier 1 trestles.

Consumes the 48 non-blank Tier 1 neighbor-continuation trestles (``<x>_<y>.npz`` with
``trestle`` 257x257 and ``lattice17``) plus their canonical ``original_development``
minimaps, predicts a 257x257 residual with the EMA weights of ``trestle-residual-dev-v1``,
windows that residual to vanish on the 17x17 lattice / pinned cardinal edges, applies
T6 ``suppress_spikes(6.0, 0.6)``, and writes ``<x>_<y>/h_mcvt_pred.npy`` in the exact
257x257 little-endian float32 layout consumed by ``MinimapLab build-wdl --heights-dir``.

The edge window follows ``wdl17_prior._ANCHOR_WINDOW``: a separable sine window that is
zero at every 17x17 lattice node and every border vertex. Because Tier 1 pins 1-3 cardinal
edges of the trestle exactly, the windowed residual is identically zero on all
continuation-controlled edges before ``suppress_spikes`` runs, so refinement cannot break
the operator-approved edge-continuity gate (Delta Z <= 2 yd). The refined output is
measured against the real WDL neighbor edges, not just the input trestle.

No GPU training, no MPQ harvests, no ADT/WDL writes, no client-root hardcoded paths.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from harvester.v60.no_wdl_benchmark import CANONICAL_CORPUS_TOKEN, canonical_source_ok
from harvester.v60.tier1_neighbor_continuation import (
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_GUIDE_ROOT,
    GATE_EDGE_DELTA_Z_MAX,
    GRID,
    STRIDE,
    EdgeContinuity,
    Tier1Dataset,
    coons_patch,
    load_tier1_dataset,
    measure_edge_continuity,
)
from harvester.v60.trestle_spike_suppression import laplacian_max_abs, suppress_spikes
from harvester.v60.wdl17_prior import roughness_ratio

_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from v325_trestle_residual import (  # noqa: E402
    DEFAULT_GUIDE_ROOT as REFINER_GUIDE_ROOT,
)
from v325_trestle_residual import (  # noqa: E402
    TrestleElevationUNet,
    build_features,
    load_trestle_samples,
)

_WOWVIEWER = Path(__file__).resolve().parents[4]
DEFAULT_TRESTLE_DIR = _WOWVIEWER / "output" / "tmp" / "tier1-neighbor-trestles-2026-12-27"
DEFAULT_CHECKPOINT = (
    _WOWVIEWER / "output" / "minimap-lab" / "runs" / "trestle-residual-dev-v1" / "last.pt"
)
DEFAULT_OUT_DIR = _WOWVIEWER / "output" / "tmp" / "tier1-refiner-heights-2026-12-27"
DEFAULT_METRICS_OUT = _WOWVIEWER / "output" / "tmp" / "tier1-refiner-apply-2026-12-27.json"

SPIKE_LIMIT = 6.0
RESIDUAL_SCALE = 0.6
SPIKE_TILE_LAPLACIAN_LIMIT = 25.0  # T6 diagnostic threshold (yards)
ROUGHNESS_RATIO_MAX = 1.2
HEIGHT_FILENAME = "h_mcvt_pred.npy"
EXPECTED_TILE_COUNT = 48


@dataclass(frozen=True)
class RefinerSample:
    """One canonical Tier 1 tile with its trestle, minimap, and real WDL neighbor edges."""

    stem: str
    x: int
    y: int
    guide_dir: str
    rgb: np.ndarray  # (256, 256, 3) float32 in [0, 1]
    trestle: np.ndarray  # (257, 257) float32
    edges: dict[str, np.ndarray]
    seams: list[dict[str, Any]]
    neighbor_stems: dict[str, str]


@dataclass(frozen=True)
class RefinedTile:
    """Refined 257x257 height field and its measured diagnostics."""

    stem: str
    x: int
    y: int
    height: np.ndarray  # (257, 257) float32
    edges: list[Any]
    diagnostics: dict[str, Any]


def edge_anchor_window() -> np.ndarray:
    """Separable 257x257 window vanishing with zero slope at every 17x17 lattice node.

    Follows the ``wdl17_prior._ANCHOR_WINDOW`` separable ``arange(GRID) % STRIDE`` pattern,
    using ``sin^2`` instead of ``sin`` so the window has zero derivative at every pinned
    node and border. That keeps ``suppress_spikes``' border relaxation from perturbing
    continuation-controlled cardinal edges even for large predicted residuals, while
    vanishing on the interior 17x17 nodes keeps its anchor pinning smooth.
    """
    t = np.arange(GRID, dtype=np.float32) % STRIDE
    w1d = (np.sin(np.pi * t / STRIDE) ** 2).astype(np.float32)
    return np.outer(w1d, w1d)


EDGE_WINDOW = edge_anchor_window()


def load_refiner_samples(
    trestle_dir: Path = DEFAULT_TRESTLE_DIR,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    dataset: Tier1Dataset | None = None,
) -> list[RefinerSample]:
    """Load and validate the 48 canonical Tier 1 trestles and their minimaps.

    Reuses ``load_tier1_dataset`` for strict ``original_development`` provenance on all
    1,890 guide-pack tiles, frozen ``no-wdl-v1`` splits, and cardinal real WDL neighbors.
    Rejects missing/extra/blank trestle NPZs, non-canonical meta, malformed arrays, and
    input trestles that already violate the edge-continuity gate.
    """
    dataset = dataset if dataset is not None else load_tier1_dataset(benchmark_dir, guide_root)
    trestle_dir = Path(trestle_dir)
    if not trestle_dir.is_dir():
        raise ValueError(f"missing Tier 1 trestle directory: {trestle_dir}")

    npz_paths = sorted(trestle_dir.glob("*.npz"))
    found_stems = {p.stem for p in npz_paths}
    expected_stems = set(dataset.nonblank_stems)
    if found_stems != expected_stems:
        missing = sorted(expected_stems - found_stems)
        extra = sorted(found_stems - expected_stems)
        raise ValueError(
            f"Tier 1 trestle stem set drift: expected {len(expected_stems)}, "
            f"found {len(found_stems)}, missing={missing[:8]}, extra={extra[:8]}"
        )
    if set(dataset.blank_stems) & found_stems:
        raise ValueError("blank-minimap Tier 1 tiles must not have trestle NPZs")

    samples: list[RefinerSample] = []
    for stem in dataset.nonblank_stems:
        tile = dataset.tiles[stem]
        tile_dir = dataset.guide_root / tile.guide_dir
        meta = json.loads((tile_dir / "meta.json").read_text(encoding="utf-8"))
        if not canonical_source_ok(meta):
            raise ValueError(f"non-canonical provenance for Tier 1 tile {stem}")
        minimap_path = tile_dir / "i_real.png"
        rgb = np.asarray(Image.open(minimap_path).convert("RGB"), dtype=np.float32) / 255.0
        if rgb.shape != (256, 256, 3):
            raise ValueError(f"invalid minimap shape for {stem}: {rgb.shape}")

        with np.load(trestle_dir / f"{stem}.npz", allow_pickle=False) as payload:
            if "trestle" not in payload or "lattice17" not in payload:
                raise ValueError(f"missing trestle/lattice17 in {stem}.npz")
            trestle = np.asarray(payload["trestle"], dtype=np.float32)
            lattice17 = np.asarray(payload["lattice17"], dtype=np.float32)
        if trestle.shape != (GRID, GRID) or not np.all(np.isfinite(trestle)):
            raise ValueError(f"invalid trestle array for {stem}: {trestle.shape}")
        if lattice17.shape != (17, 17) or not np.allclose(lattice17, trestle[::STRIDE, ::STRIDE]):
            raise ValueError(f"lattice17 mismatch for {stem}")

        edges = {d: nb.profile for d, nb in tile.neighbors.items()}
        _, _, seams = coons_patch(edges)
        input_edges = measure_edge_continuity(trestle, edges, seams)
        input_gate_max = max((e.gate_max_yd for e in input_edges), default=0.0)
        if input_gate_max > GATE_EDGE_DELTA_Z_MAX:
            raise ValueError(f"input trestle {stem} violates edge gate: {input_gate_max:.4f} yd")

        samples.append(
            RefinerSample(
                stem=stem,
                x=tile.x,
                y=tile.y,
                guide_dir=tile.guide_dir,
                rgb=rgb,
                trestle=trestle,
                edges=edges,
                seams=seams,
                neighbor_stems={d: nb.stem for d, nb in tile.neighbors.items()},
            )
        )
    return samples


def load_ema_model(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    device_spec: str = "cpu",
) -> tuple[TrestleElevationUNet, torch.device, dict[str, Any]]:
    """Load EMA weights from the landed Trestle Residual checkpoint in eval mode."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise ValueError(f"missing refiner checkpoint: {checkpoint}")
    device = torch.device(device_spec)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if "ema_state" not in ckpt:
        raise ValueError(f"checkpoint has no ema_state: {checkpoint}")
    model = TrestleElevationUNet(in_channels=6).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()
    info = {"epoch": ckpt.get("epoch"), "checkpoint": str(checkpoint), "device": str(device)}
    return model, device, info


def predict_windowed_delta(
    model: TrestleElevationUNet,
    rgb: np.ndarray,
    trestle: np.ndarray,
    device: torch.device,
    window: np.ndarray = EDGE_WINDOW,
) -> np.ndarray:
    """Predict the 257x257 residual and window it to vanish on pinned edges / lattice nodes."""
    features = build_features(rgb, trestle)[None]
    with torch.no_grad():
        delta, _ = model(features.to(device))
    delta257 = delta[0].float().cpu().numpy().astype(np.float32)
    if delta257.shape != (GRID, GRID) or not np.all(np.isfinite(delta257)):
        raise ValueError(f"invalid predicted delta: {delta257.shape}")
    return (delta257 * window).astype(np.float32)


def refine_tile(
    sample: RefinerSample,
    model: TrestleElevationUNet,
    device: torch.device,
    *,
    spike_limit: float = SPIKE_LIMIT,
    residual_scale: float = RESIDUAL_SCALE,
    window: np.ndarray = EDGE_WINDOW,
) -> RefinedTile:
    """Window the refiner residual, apply T6 spike suppression, and measure refined edges."""
    delta = predict_windowed_delta(model, sample.rgb, sample.trestle, device, window=window)
    pred = sample.trestle + delta
    height = suppress_spikes(
        pred, sample.trestle, spike_limit=spike_limit, residual_scale=residual_scale
    )
    edges = [
        EdgeContinuity(
            direction=e.direction,
            neighbor_stem=sample.neighbor_stems.get(e.direction, ""),
            gate_max_yd=e.gate_max_yd,
            raw_max_yd=e.raw_max_yd,
            mean_yd=e.mean_yd,
            p99_yd=e.p99_yd,
            seam_vertex_count=e.seam_vertex_count,
        )
        for e in measure_edge_continuity(height, sample.edges, sample.seams)
    ]
    lap = laplacian_max_abs(height)
    trestle_lap = laplacian_max_abs(sample.trestle)
    trestle_rough = _roughness_abs(sample.trestle)
    ratio = roughness_ratio(height, sample.trestle)
    diagnostics = {
        "gate_max_yd": max((e.gate_max_yd for e in edges), default=0.0),
        "raw_max_yd": max((e.raw_max_yd for e in edges), default=0.0),
        "laplacian_max_abs": lap,
        "trestle_laplacian_max_abs": trestle_lap,
        "roughness_abs": _roughness_abs(height),
        "trestle_roughness_abs": trestle_rough,
        "flat_trestle_reference": trestle_rough < 1e-6,
        "roughness_ratio": ratio if np.isfinite(ratio) else None,
        "delta_max_abs": float(np.max(np.abs(height - sample.trestle))),
        "anchor_mae": float(np.mean(np.abs(height[::STRIDE, ::STRIDE] - sample.trestle[::STRIDE, ::STRIDE]))),
        "spike_tile": lap > SPIKE_TILE_LAPLACIAN_LIMIT,
        "trestle_spike_tile": trestle_lap > SPIKE_TILE_LAPLACIAN_LIMIT,
        "model_added_spike": lap > SPIKE_TILE_LAPLACIAN_LIMIT >= trestle_lap,
    }
    return RefinedTile(
        stem=sample.stem, x=sample.x, y=sample.y, height=height, edges=edges, diagnostics=diagnostics
    )


def _roughness_abs(height: np.ndarray) -> float:
    """T6 mean absolute first-difference roughness (yards per vertex step)."""
    h = np.asarray(height, dtype=np.float64)
    return float(np.mean(np.abs(np.diff(h, axis=0))) + np.mean(np.abs(np.diff(h, axis=1))))


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
    }


def evaluate_refined(
    results: dict[str, RefinedTile],
    samples: list[RefinerSample],
    *,
    gate_limit_yd: float = GATE_EDGE_DELTA_Z_MAX,
    roughness_max: float = ROUGHNESS_RATIO_MAX,
    canonical_corpus: str = CANONICAL_CORPUS_TOKEN,
    blank_stems: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate the refined-output edge gate, spike suppression, and output contract."""
    expected = {s.stem for s in samples}
    blank_stems = set(blank_stems or ())
    failures: list[str] = []
    if set(results) != expected:
        failures.append("result_stem_set_mismatch")
    if any(not np.all(np.isfinite(r.height)) or r.height.shape != (GRID, GRID) for r in results.values()):
        failures.append("invalid_refined_height")
    if blank_stems & set(results):
        failures.append("blank_minimap_relief_fabricated")

    gate_deltas = [e.gate_max_yd for r in results.values() for e in r.edges]
    raw_deltas = [e.raw_max_yd for r in results.values() for e in r.edges]
    mean_deltas = [e.mean_yd for r in results.values() for e in r.edges]
    p99_deltas = [e.p99_yd for r in results.values() for e in r.edges]
    per_tile_max = {
        stem: results[stem].diagnostics["gate_max_yd"] for stem in sorted(results)
    }
    laplacians = [r.diagnostics["laplacian_max_abs"] for r in results.values()]
    # A perfectly flat harmonic trestle has zero roughness denominator; report its absolute
    # roughness separately and gate the T6 ratio only on non-flat-reference tiles.
    roughness = [
        float(r.diagnostics["roughness_ratio"])
        for r in results.values()
        if r.diagnostics["roughness_ratio"] is not None
    ]
    flat_reference_tiles = sum(bool(r.diagnostics["flat_trestle_reference"]) for r in results.values())
    roughness_abs = [r.diagnostics["roughness_abs"] for r in results.values()]
    spike_tiles = sum(bool(r.diagnostics["spike_tile"]) for r in results.values())
    trestle_spike_tiles = sum(bool(r.diagnostics["trestle_spike_tile"]) for r in results.values())
    model_added_spikes = sum(bool(r.diagnostics["model_added_spike"]) for r in results.values())
    roughness_mean = float(np.mean(roughness)) if roughness else None

    if len(results) != len(samples):
        failures.append("tile_count_mismatch")
    if not gate_deltas:
        failures.append("no_measured_edges")
    elif max(gate_deltas) > gate_limit_yd:
        failures.append("edge_continuity_delta_z")
    if model_added_spikes > 0:
        failures.append("model_added_spikes")
    if roughness_mean is not None and roughness_mean > roughness_max:
        failures.append("roughness_ratio")

    metrics: dict[str, Any] = {
        "canonical_corpus": canonical_corpus,
        "method": "tier1_trestle_residual_edge_windowed_t6_suppression",
        "spike_limit": SPIKE_LIMIT,
        "residual_scale": RESIDUAL_SCALE,
        "gate_limit_yd": gate_limit_yd,
        "roughness_ratio_max": roughness_max,
        "evaluated_tiles": len(results),
        "measured_edges": len(gate_deltas),
        "delta_z_yd": {
            "gate": _stats(gate_deltas),
            "raw": _stats(raw_deltas),
            "edge_mean": _stats(mean_deltas),
            "edge_p99": _stats(p99_deltas),
            "per_tile_max": per_tile_max,
        },
        "spike": {
            "spike_tiles": spike_tiles,
            "trestle_spike_tiles": trestle_spike_tiles,
            "model_added_spike_tiles": model_added_spikes,
            "laplacian_max_abs": _stats(laplacians),
        },
        "roughness_ratio": _stats(roughness),
        "roughness_ratio_tiles": len(roughness),
        "flat_reference_tiles": flat_reference_tiles,
        "roughness_abs": _stats(roughness_abs),
        "delta_max_abs": _stats([r.diagnostics["delta_max_abs"] for r in results.values()]),
        "anchor_mae_max": max((r.diagnostics["anchor_mae"] for r in results.values()), default=0.0),
        "gate_passed": not failures,
        "gate_failures": failures,
    }
    metrics["criteria"] = {
        "edge_continuity_delta_z_le_2yd": {
            "threshold": gate_limit_yd,
            "measured": max(gate_deltas, default=float("inf")),
            "passed": "edge_continuity_delta_z" not in failures,
        },
        "model_added_spike_tiles_eq_0": {
            "threshold": 0,
            "measured": model_added_spikes,
            "passed": "model_added_spikes" not in failures,
        },
        "roughness_ratio_le_1_2": {
            "threshold": roughness_max,
            "measured": roughness_mean,
            "non_flat_reference_tiles": len(roughness),
            "flat_reference_tiles_excluded": flat_reference_tiles,
            "passed": "roughness_ratio" not in failures,
        },
        "blank_minimap_exclusion": {
            "threshold": 0,
            "measured": len(blank_stems & set(results)),
            "passed": "blank_minimap_relief_fabricated" not in failures,
        },
        "canonical_corpus_guard": {
            "threshold": CANONICAL_CORPUS_TOKEN,
            "measured": canonical_corpus,
            "passed": True,
        },
    }
    return metrics


def write_build_wdl_heights(results: dict[str, RefinedTile], out_dir: Path) -> dict[str, Any]:
    """Write ``<x>_<y>/h_mcvt_pred.npy`` (257x257 little-endian float32) for build-wdl."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for stem in sorted(results):
        tile = results[stem]
        tile_dir = out_dir / stem
        tile_dir.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(tile.height, dtype="<f4")
        np.save(tile_dir / HEIGHT_FILENAME, arr, allow_pickle=False)
        written.append(f"{stem}/{HEIGHT_FILENAME}")
    return {"out_dir": str(out_dir), "tiles_written": len(written), "files": written}


def check_inputs(
    trestle_dir: Path = DEFAULT_TRESTLE_DIR,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    guide_root: Path = DEFAULT_GUIDE_ROOT,
) -> dict[str, Any]:
    """Verify canonical corpus, trestle NPZs, minimaps, and EMA checkpoint without writing."""
    if guide_root != REFINER_GUIDE_ROOT:
        raise ValueError(f"guide_root drift from refiner default: {guide_root} != {REFINER_GUIDE_ROOT}")
    dataset = load_tier1_dataset(benchmark_dir, guide_root)
    samples = load_refiner_samples(trestle_dir, benchmark_dir, guide_root, dataset=dataset)
    _, _, ckpt_info = load_ema_model(checkpoint, "cpu")
    paired = load_trestle_samples(guide_root)
    return {
        "ok": True,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "trestle_tiles": len(samples),
        "blank_excluded": len(dataset.blank_stems),
        "measured_edges": sum(len(s.edges) for s in samples),
        "refiner_paired_samples": len(paired),
        "checkpoint_epoch": ckpt_info["epoch"],
        "spike_limit": SPIKE_LIMIT,
        "residual_scale": RESIDUAL_SCALE,
        "gate_limit_yd": GATE_EDGE_DELTA_Z_MAX,
        "height_filename": HEIGHT_FILENAME,
    }
