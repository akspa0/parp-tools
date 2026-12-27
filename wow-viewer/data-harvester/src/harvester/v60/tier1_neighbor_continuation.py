"""Spec 325 Wayfinder T4 / Q8: deterministic Tier 1 cardinal-neighbor continuation.

Covers the 59 ``original_development`` tiles that have no real WDL but 1-3 cardinal real WDL
neighbors (48 non-blank minimaps + 11 blank minimaps excluded by the Blank Minimap Exclusion).
A 257x257 trestle is produced by Coons transfinite interpolation from the known neighbor edge
profiles, followed by red-black SOR relaxation to the discrete harmonic solution (Dirichlet on
known cardinal edges, zero-flux Neumann on unknown edges). Known edges are pinned exactly, so
continuation-controlled edge continuity is exact (Delta Z = 0 yd); the operator-approved gate is
Delta Z <= 2 yd.

Where two adjacent real WDL neighbors disagree at their shared corner (a pre-existing corpus
seam, not introduced by continuation), horizontal (N/S) edges take deterministic precedence and
the disagreement is reported explicitly in ``preexisting_corner_seams``.

No GPU training, no MPQ harvests, no ADT/WDL writes, no client-root hardcoded paths.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from harvester.v60.no_wdl_benchmark import (
    BENCHMARK_VERSION,
    CANONICAL_CORPUS_TOKEN,
    canonical_source_ok,
)
from harvester.v60.wdl17_prior import load_frozen_benchmark

GRID = 257
STRIDE = 16
LATTICE = 17
GATE_EDGE_DELTA_Z_MAX = 2.0
CORNER_SEAM_EPS = 1e-6
DEFAULT_OMEGA = 1.98
DEFAULT_TOLERANCE = 1e-2
DEFAULT_MAX_ITER = 2000

# Direction -> (dx, dy, source edge of the neighbor WDL, target edge of this tile)
CARDINAL: dict[str, tuple[int, int, str, str]] = {
    "W": (-1, 0, "east", "west"),
    "E": (1, 0, "west", "east"),
    "N": (0, -1, "south", "north"),
    "S": (0, 1, "north", "south"),
}
# Horizontal edges take precedence at shared corners (deterministic seam policy).
EDGE_PRIORITY = ("W", "E", "N", "S")
CORNER_SOURCES: dict[str, tuple[tuple[str, int], tuple[str, int]]] = {
    "NW": (("N", 0), ("W", 0)),
    "NE": (("N", -1), ("E", 0)),
    "SW": (("S", 0), ("W", -1)),
    "SE": (("S", -1), ("E", -1)),
}

_WOWVIEWER = Path(__file__).resolve().parents[4]
DEFAULT_BENCHMARK_DIR = _WOWVIEWER / "output" / "minimap-lab" / "benchmarks" / BENCHMARK_VERSION
DEFAULT_GUIDE_ROOT = _WOWVIEWER / "output" / "minimap-lab" / "dev-guide-packs" / "development"


@dataclass(frozen=True)
class NeighborEdge:
    """One cardinal real WDL neighbor and the 257-sample edge profile it contributes."""

    direction: str
    stem: str
    path: Path
    profile: np.ndarray  # (257,) float64, indexed along the target edge


@dataclass(frozen=True)
class Tier1Tile:
    """One of the 59 no-WDL tiles with 1-3 cardinal real WDL neighbors."""

    stem: str
    x: int
    y: int
    guide_dir: str
    is_blank_minimap: bool
    luma_std: float
    role: str
    neighbors: dict[str, NeighborEdge]


@dataclass(frozen=True)
class Tier1Dataset:
    """Validated canonical Tier 1 dataset."""

    benchmark_dir: Path
    guide_root: Path
    tiles: dict[str, Tier1Tile]
    nonblank_stems: list[str]
    blank_stems: list[str]
    neighbor_counts: dict[int, int]
    canonical_corpus: str = CANONICAL_CORPUS_TOKEN
    benchmark_version: str = BENCHMARK_VERSION


@dataclass(frozen=True)
class EdgeContinuity:
    """Measured Delta Z between a generated edge and its real WDL neighbor edge."""

    direction: str
    neighbor_stem: str
    gate_max_yd: float
    raw_max_yd: float
    mean_yd: float
    p99_yd: float
    seam_vertex_count: int


@dataclass(frozen=True)
class ContinuationResult:
    """Deterministic continuation output and its edge-continuity measurement."""

    stem: str
    trestle: np.ndarray | None  # (257, 257) float32; None for blank minimaps
    edges: list[EdgeContinuity]
    preexisting_corner_seams: list[dict[str, Any]]
    harmonic_iterations: int
    harmonic_residual_yd: float
    excluded_reason: str | None = None

    @property
    def gate_max_yd(self) -> float:
        return max((e.gate_max_yd for e in self.edges), default=0.0)

    @property
    def raw_max_yd(self) -> float:
        return max((e.raw_max_yd for e in self.edges), default=0.0)


@dataclass(frozen=True)
class GateResult:
    """Explicit pass/fail verdict for the operator-approved Delta Z <= 2 yd gate."""

    passed: bool
    failures: list[str]
    criteria: dict[str, dict[str, Any]]
    metrics: dict[str, Any]
    results: dict[str, ContinuationResult] = field(repr=False)


def _neighbor_stem(x: int, y: int) -> str:
    return f"{x:02d}_{y:02d}"


def _edge_from_wdl(wdl: np.ndarray, direction: str) -> np.ndarray:
    """Extract the neighbor WDL edge that abuts the target tile on ``direction``."""
    source_edge = CARDINAL[direction][2]
    if source_edge == "east":
        return wdl[:, -1].astype(np.float64)
    if source_edge == "west":
        return wdl[:, 0].astype(np.float64)
    if source_edge == "south":
        return wdl[-1, :].astype(np.float64)
    return wdl[0, :].astype(np.float64)


def _target_edge(trestle: np.ndarray, direction: str) -> np.ndarray:
    target_edge = CARDINAL[direction][3]
    if target_edge == "west":
        return trestle[:, 0]
    if target_edge == "east":
        return trestle[:, -1]
    if target_edge == "north":
        return trestle[0, :]
    return trestle[-1, :]


def load_tier1_dataset(
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    guide_root: Path = DEFAULT_GUIDE_ROOT,
) -> Tier1Dataset:
    """Load and validate the 59 canonical Tier 1 tiles and their cardinal real WDL neighbors.

    Reuses ``load_frozen_benchmark`` for strict ``original_development`` provenance on all
    1,890 guide-pack tiles and frozen ``no-wdl-v1`` split verification, then checks each
    Tier 1 tile's neighbor count against the frozen manifest and loads each neighbor's
    ``h_wdl_257.npy``. Raises ``ValueError`` on any provenance, split, or neighbor drift.
    """
    frozen = load_frozen_benchmark(benchmark_dir, guide_root)
    manifest_guide = frozen.guide_root
    tier1_stems = sorted(
        stem
        for stem, row in frozen.tiles.items()
        if not row["has_real_wdl"] and int(row["cardinal_wdl_neighbors"]) >= 1
    )
    nonblank = [s for s in tier1_stems if not frozen.tiles[s]["is_blank_minimap"]]
    blank = [s for s in tier1_stems if frozen.tiles[s]["is_blank_minimap"]]
    expected_nonblank = (benchmark_dir / "splits" / "tier1_neighbor.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if nonblank != expected_nonblank:
        raise ValueError("Tier 1 non-blank stems drifted from frozen splits/tier1_neighbor.txt")
    if len(tier1_stems) != 59 or len(nonblank) != 48 or len(blank) != 11:
        raise ValueError(
            f"unexpected Tier 1 counts: total={len(tier1_stems)} "
            f"nonblank={len(nonblank)} blank={len(blank)}"
        )

    tiles: dict[str, Tier1Tile] = {}
    for stem in tier1_stems:
        row = frozen.tiles[stem]
        x, y = int(row["x"]), int(row["y"])
        neighbors: dict[str, NeighborEdge] = {}
        for direction, (dx, dy, _, _) in CARDINAL.items():
            nb_stem = _neighbor_stem(x + dx, y + dy)
            nb_row = frozen.tiles.get(nb_stem)
            if nb_row is None or not nb_row["has_real_wdl"]:
                continue
            nb_dir = manifest_guide / nb_row["guide_dir"]
            meta = json.loads((nb_dir / "meta.json").read_text(encoding="utf-8"))
            if not canonical_source_ok(meta):
                raise ValueError(f"non-canonical provenance for neighbor {nb_stem}")
            wdl_path = nb_dir / "h_wdl_257.npy"
            if not wdl_path.is_file():
                raise ValueError(f"missing real WDL for neighbor {nb_stem}: {wdl_path}")
            wdl = np.load(wdl_path).astype(np.float64)
            if wdl.shape != (GRID, GRID) or not np.all(np.isfinite(wdl)):
                raise ValueError(f"invalid real WDL for neighbor {nb_stem}: {wdl.shape}")
            neighbors[direction] = NeighborEdge(
                direction=direction,
                stem=nb_stem,
                path=wdl_path,
                profile=_edge_from_wdl(wdl, direction),
            )
        if len(neighbors) != int(row["cardinal_wdl_neighbors"]):
            raise ValueError(
                f"neighbor count drift for {stem}: discovered {len(neighbors)}, "
                f"manifest {row['cardinal_wdl_neighbors']}"
            )
        if not 1 <= len(neighbors) <= 3:
            raise ValueError(f"Tier 1 tile {stem} has {len(neighbors)} cardinal WDL neighbors")
        tiles[stem] = Tier1Tile(
            stem=stem,
            x=x,
            y=y,
            guide_dir=row["guide_dir"],
            is_blank_minimap=bool(row["is_blank_minimap"]),
            luma_std=float(row["luma_std"]),
            role=row["role"],
            neighbors=neighbors,
        )

    return Tier1Dataset(
        benchmark_dir=benchmark_dir,
        guide_root=manifest_guide,
        tiles=tiles,
        nonblank_stems=nonblank,
        blank_stems=blank,
        neighbor_counts=dict(sorted(Counter(len(t.neighbors) for t in tiles.values()).items())),
    )


def _corners_and_seams(
    edges: dict[str, np.ndarray],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Resolve the four corner heights with horizontal precedence; report real-corpus seams."""
    corners: dict[str, float] = {}
    seams: list[dict[str, Any]] = []
    for corner, candidates in CORNER_SOURCES.items():
        available = [(d, idx, float(edges[d][idx])) for d, idx in candidates if d in edges]
        if not available:
            continue
        corners[corner] = available[0][2]
        if len(available) == 2 and abs(available[0][2] - available[1][2]) > CORNER_SEAM_EPS:
            seams.append(
                {
                    "corner": corner,
                    "preferred_edge": available[0][0],
                    "other_edge": available[1][0],
                    "mismatch_yd": abs(available[0][2] - available[1][2]),
                }
            )

    known = set(edges)
    if len(known) == 1:
        only = next(iter(known))
        if only == "N":
            corners.setdefault("SW", corners["NW"])
            corners.setdefault("SE", corners["NE"])
        elif only == "S":
            corners.setdefault("NW", corners["SW"])
            corners.setdefault("NE", corners["SE"])
        elif only == "W":
            corners.setdefault("NE", corners["NW"])
            corners.setdefault("SE", corners["SW"])
        else:
            corners.setdefault("NW", corners["NE"])
            corners.setdefault("SW", corners["SE"])
    if len(corners) != 4:
        # Adjacent-pair extrapolation (N+E, N+W, S+E, S+W) for any remaining corner.
        if "SW" not in corners and {"NW", "NE", "SE"} <= corners.keys():
            corners["SW"] = corners["NW"] + corners["SE"] - corners["NE"]
        if "SE" not in corners and {"NW", "NE", "SW"} <= corners.keys():
            corners["SE"] = corners["NE"] + corners["SW"] - corners["NW"]
        if "NE" not in corners and {"NW", "SW", "SE"} <= corners.keys():
            corners["NE"] = corners["NW"] + corners["SE"] - corners["SW"]
        if "NW" not in corners and {"NE", "SW", "SE"} <= corners.keys():
            corners["NW"] = corners["NE"] + corners["SW"] - corners["SE"]
    if len(corners) != 4:
        raise ValueError(f"cannot resolve all four corners from edges {sorted(known)}")
    return corners, seams


def coons_patch(edges: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Coons transfinite interpolation from 1-3 cardinal edge profiles.

    Returns ``(patch, fixed_mask, preexisting_corner_seams)``. ``fixed_mask`` marks every
    continuation-controlled vertex (known edges, with horizontal precedence at shared corners).
    """
    if not 1 <= len(edges) <= 3:
        raise ValueError(f"expected 1-3 cardinal edges, got {len(edges)}")
    for direction, profile in edges.items():
        if direction not in CARDINAL or np.asarray(profile).shape != (GRID,):
            raise ValueError(f"invalid edge {direction}: {np.asarray(profile).shape}")
    e = {d: np.asarray(p, dtype=np.float64) for d, p in edges.items()}
    corners, seams = _corners_and_seams(e)

    t = np.linspace(0.0, 1.0, GRID, dtype=np.float64)
    u = t[None, :]
    v = t[:, None]
    c00, c10, c01, c11 = (corners[k] for k in ("NW", "NE", "SW", "SE"))

    top = e["N"] if "N" in e else (1.0 - t) * c00 + t * c10
    bottom = e["S"] if "S" in e else (1.0 - t) * c01 + t * c11
    left = e["W"] if "W" in e else (1.0 - t) * c00 + t * c01
    right = e["E"] if "E" in e else (1.0 - t) * c10 + t * c11

    corner_bilinear = (
        (1.0 - u) * (1.0 - v) * c00
        + u * (1.0 - v) * c10
        + (1.0 - u) * v * c01
        + u * v * c11
    )
    patch = (
        (1.0 - v) * top[None, :]
        + v * bottom[None, :]
        + (1.0 - u) * left[:, None]
        + u * right[:, None]
        - corner_bilinear
    )

    fixed = np.zeros((GRID, GRID), dtype=bool)
    # Vertical first, horizontal last: horizontal edges win at shared corners.
    for direction in EDGE_PRIORITY:
        if direction not in e:
            continue
        target_edge = CARDINAL[direction][3]
        if target_edge == "west":
            patch[:, 0] = e[direction]
            fixed[:, 0] = True
        elif target_edge == "east":
            patch[:, -1] = e[direction]
            fixed[:, -1] = True
        elif target_edge == "north":
            patch[0, :] = e[direction]
            fixed[0, :] = True
        else:
            patch[-1, :] = e[direction]
            fixed[-1, :] = True
    return patch, fixed, seams


def harmonic_residual(height: np.ndarray, fixed: np.ndarray) -> float:
    """Max absolute 5-point Laplacian residual on free vertices (Neumann mirror ghosts)."""
    p = np.pad(height, 1, mode="reflect")
    lap = 4.0 * height - (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    free = ~fixed
    return float(np.max(np.abs(lap[free]))) if np.any(free) else 0.0


def relax_harmonic(
    patch: np.ndarray,
    fixed: np.ndarray,
    *,
    omega: float = DEFAULT_OMEGA,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iter: int = DEFAULT_MAX_ITER,
) -> tuple[np.ndarray, int, float]:
    """Red-black SOR solve of the discrete harmonic equation on free vertices.

    Known edges are Dirichlet-pinned; unknown edges use zero-flux Neumann mirror ghosts.
    """
    h = np.asarray(patch, dtype=np.float64).copy()
    free = ~fixed
    if not np.any(free):
        return h, 0, 0.0
    yy, xx = np.indices((GRID, GRID))
    parity = ((yy + xx) & 1).astype(bool)
    masks = (free & parity, free & ~parity)
    iterations = 0
    residual = harmonic_residual(h, fixed)
    for step in range(1, max_iter + 1):
        iterations = step
        max_change = 0.0
        for mask in masks:
            p = np.pad(h, 1, mode="reflect")
            avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            updated = (1.0 - omega) * h[mask] + omega * avg[mask]
            max_change = max(max_change, float(np.max(np.abs(updated - h[mask]))))
            h[mask] = updated
        residual = harmonic_residual(h, fixed)
        if max_change < tolerance and residual < tolerance:
            break
    return h, iterations, residual


def measure_edge_continuity(
    trestle: np.ndarray,
    edges: dict[str, np.ndarray],
    seams: list[dict[str, Any]],
) -> list[EdgeContinuity]:
    """Measure Delta Z on every known cardinal edge, separating pre-existing corner seams."""
    seam_by_corner = {s["corner"]: s for s in seams}
    # Corner vertices of each target edge, and the corner name they correspond to.
    edge_corners = {
        "N": ((0, 0, "NW"), (0, -1, "NE")),
        "S": ((-1, 0, "SW"), (-1, -1, "SE")),
        "W": ((0, 0, "NW"), (-1, 0, "SW")),
        "E": ((0, -1, "NE"), (-1, -1, "SE")),
    }
    out: list[EdgeContinuity] = []
    for direction in EDGE_PRIORITY:
        if direction not in edges:
            continue
        delta = np.abs(_target_edge(trestle, direction) - np.asarray(edges[direction], dtype=np.float64))
        seam_mask = np.zeros(GRID, dtype=bool)
        for r, c, corner in edge_corners[direction]:
            if corner in seam_by_corner:
                seam_mask[r if direction in ("W", "E") else c] = True
        gate_values = delta[~seam_mask]
        out.append(
            EdgeContinuity(
                direction=direction,
                neighbor_stem="",  # filled by caller with NeighborEdge.stem
                gate_max_yd=float(np.max(gate_values)) if gate_values.size else 0.0,
                raw_max_yd=float(np.max(delta)),
                mean_yd=float(np.mean(delta)),
                p99_yd=float(np.percentile(delta, 99)),
                seam_vertex_count=int(np.count_nonzero(seam_mask)),
            )
        )
    return out


def continue_tile(
    tile: Tier1Tile,
    *,
    omega: float = DEFAULT_OMEGA,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iter: int = DEFAULT_MAX_ITER,
) -> ContinuationResult:
    """Deterministic Coons + harmonic continuation for one Tier 1 tile.

    Blank minimaps are excluded (``trestle=None``) so no fabricated relief is produced.
    """
    edges = {d: nb.profile for d, nb in tile.neighbors.items()}
    if tile.is_blank_minimap:
        return ContinuationResult(
            stem=tile.stem,
            trestle=None,
            edges=[],
            preexisting_corner_seams=[],
            harmonic_iterations=0,
            harmonic_residual_yd=0.0,
            excluded_reason="blank_minimap_exclusion",
        )
    patch, fixed, seams = coons_patch(edges)
    h, iterations, residual = relax_harmonic(
        patch, fixed, omega=omega, tolerance=tolerance, max_iter=max_iter
    )
    continuity = measure_edge_continuity(h, edges, seams)
    continuity = [
        EdgeContinuity(
            direction=c.direction,
            neighbor_stem=tile.neighbors[c.direction].stem,
            gate_max_yd=c.gate_max_yd,
            raw_max_yd=c.raw_max_yd,
            mean_yd=c.mean_yd,
            p99_yd=c.p99_yd,
            seam_vertex_count=c.seam_vertex_count,
        )
        for c in continuity
    ]
    return ContinuationResult(
        stem=tile.stem,
        trestle=h.astype(np.float32),
        edges=continuity,
        preexisting_corner_seams=seams,
        harmonic_iterations=iterations,
        harmonic_residual_yd=residual,
    )


def evaluate_gate(
    dataset: Tier1Dataset,
    results: dict[str, ContinuationResult],
    *,
    gate_limit_yd: float = GATE_EDGE_DELTA_Z_MAX,
) -> GateResult:
    """Evaluate the operator-approved edge-continuity gate over the 48 non-blank Tier 1 tiles."""
    failures: list[str] = []
    if set(results) != set(dataset.tiles):
        failures.append("result_stem_set_mismatch")
    blank_with_relief = [
        s for s in dataset.blank_stems if results.get(s) is not None and results[s].trestle is not None
    ]
    if blank_with_relief:
        failures.append("blank_minimap_relief_fabricated")

    evaluated = [results[s] for s in dataset.nonblank_stems if s in results]
    gate_deltas = [e.gate_max_yd for r in evaluated for e in r.edges]
    raw_deltas = [e.raw_max_yd for r in evaluated for e in r.edges]
    mean_deltas = [e.mean_yd for r in evaluated for e in r.edges]
    p99_deltas = [e.p99_yd for r in evaluated for e in r.edges]
    per_tile_max = {r.stem: r.gate_max_yd for r in evaluated}
    seams = [dict(s, stem=r.stem) for r in evaluated for s in r.preexisting_corner_seams]
    iterations = [r.harmonic_iterations for r in evaluated]
    residuals = [r.harmonic_residual_yd for r in evaluated]

    if len(evaluated) != 48:
        failures.append("nonblank_tile_count")
    if not gate_deltas:
        failures.append("no_measured_edges")
    elif max(gate_deltas) > gate_limit_yd:
        failures.append("edge_continuity_delta_z")
    if any(r.trestle is None or r.trestle.shape != (GRID, GRID) for r in evaluated):
        failures.append("invalid_trestle_shape")
    if any(not np.all(np.isfinite(r.trestle)) for r in evaluated if r.trestle is not None):
        failures.append("nonfinite_trestle")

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

    metrics: dict[str, Any] = {
        "benchmark_version": dataset.benchmark_version,
        "canonical_corpus": dataset.canonical_corpus,
        "method": "coons_initialized_harmonic_continuation",
        "gate_limit_yd": gate_limit_yd,
        "dataset": {
            "tier1_total": len(dataset.tiles),
            "nonblank": len(dataset.nonblank_stems),
            "blank_excluded": len(dataset.blank_stems),
            "blank_excluded_stems": dataset.blank_stems,
            "neighbor_counts": {str(k): v for k, v in dataset.neighbor_counts.items()},
            "measured_edges": len(gate_deltas),
        },
        "evaluated_tiles": len(evaluated),
        "delta_z_yd": {
            "gate": _stats(gate_deltas),
            "raw": _stats(raw_deltas),
            "edge_mean": _stats(mean_deltas),
            "edge_p99": _stats(p99_deltas),
            "per_tile_max": per_tile_max,
        },
        "preexisting_corner_seams": seams,
        "harmonic": {
            "iterations_max": max(iterations, default=0),
            "iterations_mean": float(np.mean(iterations)) if iterations else 0.0,
            "residual_max_yd": max(residuals, default=0.0),
        },
        "gate_passed": not failures,
        "gate_failures": failures,
    }
    criteria = {
        "edge_continuity_delta_z_le_2yd": {
            "threshold": gate_limit_yd,
            "measured": max(gate_deltas, default=float("inf")),
            "passed": "edge_continuity_delta_z" not in failures,
        },
        "nonblank_tile_count_48": {
            "threshold": 48,
            "measured": len(evaluated),
            "passed": "nonblank_tile_count" not in failures,
        },
        "blank_minimap_exclusion": {
            "threshold": 0,
            "measured": len(blank_with_relief),
            "passed": "blank_minimap_relief_fabricated" not in failures,
        },
        "canonical_corpus_guard": {
            "threshold": CANONICAL_CORPUS_TOKEN,
            "measured": dataset.canonical_corpus,
            "passed": True,
        },
    }
    return GateResult(
        passed=not failures,
        failures=failures,
        criteria=criteria,
        metrics=metrics,
        results=results,
    )


def run_evaluation(
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    *,
    omega: float = DEFAULT_OMEGA,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iter: int = DEFAULT_MAX_ITER,
) -> GateResult:
    """Load the canonical Tier 1 dataset, continue all 48 non-blank tiles, and apply the gate."""
    dataset = load_tier1_dataset(benchmark_dir, guide_root)
    results = {
        stem: continue_tile(tile, omega=omega, tolerance=tolerance, max_iter=max_iter)
        for stem, tile in sorted(dataset.tiles.items())
    }
    return evaluate_gate(dataset, results)
