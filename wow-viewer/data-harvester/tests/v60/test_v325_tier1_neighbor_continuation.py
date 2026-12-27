"""Focused tests for Spec 325 Wayfinder T4 / Q8 Tier 1 neighbor continuation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_HARVESTER = Path(__file__).resolve().parents[2] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.no_wdl_benchmark import (  # noqa: E402
    BENCHMARK_VERSION,
    CANONICAL_CORPUS_TOKEN,
    canonical_source_ok,
)
from harvester.v60.tier1_neighbor_continuation import (  # noqa: E402
    DEFAULT_BENCHMARK_DIR,
    DEFAULT_GUIDE_ROOT,
    GATE_EDGE_DELTA_Z_MAX,
    GRID,
    ContinuationResult,
    EdgeContinuity,
    NeighborEdge,
    Tier1Dataset,
    Tier1Tile,
    continue_tile,
    coons_patch,
    evaluate_gate,
    load_tier1_dataset,
    measure_edge_continuity,
    relax_harmonic,
)

CANONICAL_MINIMAP = (
    "I:/parp/parp-tools/wow-viewer/test_data/original_development/"
    "World/Textures/Minimap/development_0_0.png"
)


@pytest.fixture(scope="module")
def real_dataset() -> Tier1Dataset:
    return load_tier1_dataset(DEFAULT_BENCHMARK_DIR, DEFAULT_GUIDE_ROOT)


def _make_minimal_benchmark(tmp_path: Path, *, canonical: bool = True) -> Path:
    """Minimal frozen-benchmark-shaped fixture with one canonical neighbor and one Tier 1 tile."""
    guide = tmp_path / "guide"
    bench = tmp_path / "benchmark"
    (bench / "splits").mkdir(parents=True)
    source = CANONICAL_MINIMAP if canonical else "H:/CLIENTS/WoW335/World/Maps/development/development_0_0.adt"
    for stem, has_wdl in (("00_00", True), ("01_00", False)):
        tile = guide / stem
        tile.mkdir(parents=True)
        (tile / "meta.json").write_text(
            json.dumps(
                {
                    "map": "development",
                    "tile_x": int(stem[:2]),
                    "tile_y": int(stem[3:]),
                    "source_adt": None if canonical else source,
                    "source_minimap": CANONICAL_MINIMAP,
                }
            ),
            encoding="utf-8",
        )
        ramp = np.linspace(0.0, 40.0, 256, dtype=np.float32)[:, None]
        arr = np.broadcast_to(ramp, (256, 256, 3)).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(tile / "i_real.png")
        if has_wdl:
            np.save(tile / "h_wdl_257.npy", np.full((GRID, GRID), 100.0, dtype=np.float32))
    rows = [
        {
            "stem": "00_00",
            "x": 0,
            "y": 0,
            "block": [0, 0],
            "split": "train",
            "role": "paired_wdl",
            "tier": 2,
            "has_minimap": True,
            "has_real_wdl": True,
            "has_h_mcvt": False,
            "h_mcvt_std": 0.0,
            "luma_std": 0.1,
            "is_blank_minimap": False,
            "cardinal_wdl_neighbors": 0,
            "guide_dir": "00_00",
            "dxt1_endpoint_file": None,
        },
        {
            "stem": "01_00",
            "x": 1,
            "y": 0,
            "block": [0, 0],
            "split": "train",
            "role": "no_wdl_target",
            "tier": 1,
            "has_minimap": True,
            "has_real_wdl": False,
            "has_h_mcvt": False,
            "h_mcvt_std": 0.0,
            "luma_std": 0.1,
            "is_blank_minimap": False,
            "cardinal_wdl_neighbors": 1,
            "guide_dir": "01_00",
            "dxt1_endpoint_file": None,
        },
    ]
    manifest = {
        "version": BENCHMARK_VERSION,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "guide_root": str(guide),
        "split": {"block_size": 4, "val_fraction": 0.2, "seed": 325, "val_blocks": []},
        "tiles": rows,
    }
    (bench / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    splits = {
        "train.txt": ["00_00", "01_00"],
        "val.txt": [],
        "paired_wdl.txt": ["00_00"],
        "pseudo_wdl_eval.txt": [],
        "tier1_neighbor.txt": ["01_00"],
        "tier2_zero_neighbor.txt": [],
        "blank_minimap.txt": [],
    }
    for name, stems in splits.items():
        (bench / "splits" / name).write_text("\n".join(stems) + ("\n" if stems else ""), encoding="utf-8")
    return bench


def test_canonical_guard_rejects_noncanonical_provenance(tmp_path: Path) -> None:
    assert canonical_source_ok({"source_adt": None, "source_minimap": CANONICAL_MINIMAP})
    assert not canonical_source_ok(
        {"source_adt": "H:/CLIENTS/WoW335/World/Maps/development/development_0_0.adt", "source_minimap": None}
    )
    bench = _make_minimal_benchmark(tmp_path, canonical=False)
    with pytest.raises(ValueError, match="non-canonical provenance"):
        load_tier1_dataset(bench, tmp_path / "guide")
    # With canonical provenance the guard passes and only the 59-tile corpus count check fires.
    bench_ok = _make_minimal_benchmark(tmp_path / "ok", canonical=True)
    with pytest.raises(ValueError, match="unexpected Tier 1 counts"):
        load_tier1_dataset(bench_ok, tmp_path / "ok" / "guide")


def test_neighbor_discovery_on_frozen_benchmark(real_dataset: Tier1Dataset) -> None:
    assert real_dataset.benchmark_version == BENCHMARK_VERSION
    assert real_dataset.canonical_corpus == CANONICAL_CORPUS_TOKEN
    assert len(real_dataset.tiles) == 59
    assert len(real_dataset.nonblank_stems) == 48
    assert len(real_dataset.blank_stems) == 11
    assert real_dataset.neighbor_counts == {1: 56, 2: 2, 3: 1}
    assert sum(len(t.neighbors) for t in real_dataset.tiles.values()) == 63
    assert set(real_dataset.tiles["03_01"].neighbors) == {"W", "N", "S"}
    assert set(real_dataset.tiles["21_27"].neighbors) == {"E", "S"}
    assert set(real_dataset.tiles["12_48"].neighbors) == {"E"}
    assert set(real_dataset.tiles["51_43"].neighbors) == {"W", "N"}
    for tile in real_dataset.tiles.values():
        assert 1 <= len(tile.neighbors) <= 3
        for edge in tile.neighbors.values():
            assert edge.profile.shape == (GRID,)
            assert np.all(np.isfinite(edge.profile))


def test_exact_edge_continuity_synthetic() -> None:
    t = np.linspace(0.0, 1.0, GRID, dtype=np.float64)
    north = 100.0 + 30.0 * np.sin(2.0 * np.pi * t) + 10.0 * t
    south = 140.0 + 20.0 * np.cos(3.0 * np.pi * t) - 5.0 * t
    # Consistent corners: N[0]=100, N[-1]=110, S[0]=140, S[-1]=135.
    west = north[0] + (south[0] - north[0]) * t + 8.0 * np.sin(np.pi * t)
    east = north[-1] + (south[-1] - north[-1]) * t + 6.0 * np.sin(np.pi * t)
    west_consistent = west
    cases = [
        {"N": north},
        {"N": north, "S": south},
        {"N": north, "E": east},
        {"W": west_consistent, "N": north, "S": south},
    ]
    for edges in cases:
        patch, fixed, seams = coons_patch(edges)
        assert seams == []
        h, iterations, residual = relax_harmonic(patch, fixed)
        assert iterations >= 1
        assert residual <= 0.02
        assert np.all(np.isfinite(h))
        continuity = measure_edge_continuity(h, edges, seams)
        assert len(continuity) == len(edges)
        assert max(c.gate_max_yd for c in continuity) < 1e-6
        assert max(c.raw_max_yd for c in continuity) < 1e-6
        assert h[::16, ::16].shape == (17, 17)


def test_exact_edge_continuity_real_tiles(real_dataset: Tier1Dataset) -> None:
    for stem in ("12_48", "21_27", "03_01"):
        result = continue_tile(real_dataset.tiles[stem])
        assert result.trestle is not None
        assert result.trestle.shape == (GRID, GRID)
        assert np.all(np.isfinite(result.trestle))
        assert result.gate_max_yd <= GATE_EDGE_DELTA_Z_MAX
        assert result.gate_max_yd < 1e-4
        assert result.harmonic_residual_yd <= 0.02
        assert len(result.edges) == len(real_dataset.tiles[stem].neighbors)


def _synthetic_gate_inputs(delta: float) -> tuple[Tier1Dataset, dict[str, ContinuationResult]]:
    nonblank = [f"{i:02d}_00" for i in range(48)]
    blank = [f"{i:02d}_01" for i in range(11)]
    tiles = {
        stem: Tier1Tile(
            stem=stem,
            x=int(stem[:2]),
            y=int(stem[3:]),
            guide_dir=stem,
            is_blank_minimap=False,
            luma_std=0.1,
            role="no_wdl_target",
            neighbors={"W": NeighborEdge("W", "00_00", Path("x.npy"), np.zeros(GRID))},
        )
        for stem in nonblank
    }
    for stem in blank:
        tiles[stem] = Tier1Tile(
            stem=stem,
            x=int(stem[:2]),
            y=int(stem[3:]),
            guide_dir=stem,
            is_blank_minimap=True,
            luma_std=0.001,
            role="blank_minimap",
            neighbors={},
        )
    dataset = Tier1Dataset(
        benchmark_dir=Path("b"),
        guide_root=Path("g"),
        tiles=tiles,
        nonblank_stems=nonblank,
        blank_stems=blank,
        neighbor_counts={1: 59},
    )
    results: dict[str, ContinuationResult] = {}
    for stem in nonblank:
        results[stem] = ContinuationResult(
            stem=stem,
            trestle=np.zeros((GRID, GRID), dtype=np.float32),
            edges=[
                EdgeContinuity(
                    direction="W",
                    neighbor_stem="00_00",
                    gate_max_yd=delta,
                    raw_max_yd=delta,
                    mean_yd=delta,
                    p99_yd=delta,
                    seam_vertex_count=0,
                )
            ],
            preexisting_corner_seams=[],
            harmonic_iterations=1,
            harmonic_residual_yd=0.0,
        )
    for stem in blank:
        results[stem] = ContinuationResult(
            stem=stem,
            trestle=None,
            edges=[],
            preexisting_corner_seams=[],
            harmonic_iterations=0,
            harmonic_residual_yd=0.0,
            excluded_reason="blank_minimap_exclusion",
        )
    return dataset, results


def test_blank_exclusion(real_dataset: Tier1Dataset) -> None:
    blank_stem = "51_43"
    assert real_dataset.tiles[blank_stem].is_blank_minimap
    result = continue_tile(real_dataset.tiles[blank_stem])
    assert result.trestle is None
    assert result.excluded_reason == "blank_minimap_exclusion"
    assert result.edges == []

    # Injecting fabricated relief on a blank tile must fail the gate.
    dataset, results = _synthetic_gate_inputs(0.0)
    results[dataset.blank_stems[0]] = ContinuationResult(
        stem=dataset.blank_stems[0],
        trestle=np.zeros((GRID, GRID), dtype=np.float32),
        edges=[],
        preexisting_corner_seams=[],
        harmonic_iterations=0,
        harmonic_residual_yd=0.0,
    )
    gate = evaluate_gate(dataset, results)
    assert not gate.passed
    assert "blank_minimap_relief_fabricated" in gate.failures


def test_gate_pass_fail_on_delta_z() -> None:
    dataset, passed_results = _synthetic_gate_inputs(0.0)
    passed = evaluate_gate(dataset, passed_results)
    assert passed.passed
    assert passed.failures == []
    assert passed.criteria["edge_continuity_delta_z_le_2yd"]["passed"]
    _, failed_results = _synthetic_gate_inputs(GATE_EDGE_DELTA_Z_MAX + 0.5)
    failed = evaluate_gate(dataset, failed_results)
    assert not failed.passed
    assert "edge_continuity_delta_z" in failed.failures
    assert not failed.criteria["edge_continuity_delta_z_le_2yd"]["passed"]


def test_preexisting_corner_seams_reported(real_dataset: Tier1Dataset) -> None:
    result = continue_tile(real_dataset.tiles["03_01"])
    assert len(result.preexisting_corner_seams) == 2
    assert {s["corner"] for s in result.preexisting_corner_seams} == {"NW", "SW"}
    assert {s["mismatch_yd"] for s in result.preexisting_corner_seams} == {60.0, 11.0}
    assert result.raw_max_yd == 60.0
    assert result.gate_max_yd == 0.0
    # Horizontal precedence: N and S edges are exact at every vertex, W has 2 seam vertices.
    by_dir = {e.direction: e for e in result.edges}
    assert by_dir["N"].raw_max_yd == 0.0
    assert by_dir["S"].raw_max_yd == 0.0
    assert by_dir["W"].seam_vertex_count == 2
    assert by_dir["W"].gate_max_yd == 0.0
    assert result.harmonic_residual_yd <= 0.02
