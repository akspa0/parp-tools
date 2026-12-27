"""Focused tests for Spec 325 Amendment A3 Tier 1 refiner apply CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_HARVESTER = Path(__file__).resolve().parents[2] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.no_wdl_benchmark import CANONICAL_CORPUS_TOKEN  # noqa: E402
from harvester.v60.tier1_neighbor_continuation import (  # noqa: E402
    GRID,
    STRIDE,
    NeighborEdge,
    Tier1Dataset,
    Tier1Tile,
    coons_patch,
    measure_edge_continuity,
)
from harvester.v60.tier1_refiner_apply import (  # noqa: E402
    EDGE_WINDOW,
    HEIGHT_FILENAME,
    RESIDUAL_SCALE,
    SPIKE_LIMIT,
    RefinedTile,
    RefinerSample,
    edge_anchor_window,
    evaluate_refined,
    load_refiner_samples,
    predict_windowed_delta,
    refine_tile,
    write_build_wdl_heights,
)
from harvester.v60.trestle_spike_suppression import laplacian_max_abs  # noqa: E402
from harvester.v60.wdl17_prior import _ANCHOR_WINDOW  # noqa: E402

CANONICAL_MINIMAP = (
    "I:/parp/parp-tools/wow-viewer/test_data/original_development/"
    "World/Textures/Minimap/development_0_0.png"
)


class _StubModel(torch.nn.Module):
    """Deterministic refiner stub emitting a fixed (257, 257) delta in yards."""

    def __init__(self, delta: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("delta", torch.from_numpy(np.asarray(delta, dtype=np.float32)))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = features.shape[0]
        return self.delta[None].expand(batch, -1, -1), torch.zeros((batch, 2))


def _make_sample(
    *,
    edges: dict[str, np.ndarray] | None = None,
    trestle: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
) -> RefinerSample:
    if edges is None:
        edges = {"W": np.full((GRID,), 100.0, dtype=np.float64)}
    if trestle is None:
        patch, _, seams = coons_patch(edges)
        trestle = patch.astype(np.float32)
    else:
        _, _, seams = coons_patch(edges)
    if rgb is None:
        rgb = np.full((256, 256, 3), 0.5, dtype=np.float32)
    return RefinerSample(
        stem="01_00",
        x=1,
        y=0,
        guide_dir="01_00",
        rgb=rgb,
        trestle=trestle,
        edges=edges,
        seams=seams,
        neighbor_stems={d: f"nb_{d}" for d in edges},
    )


def test_edge_anchor_window_matches_wdl17_prior_and_vanishes_on_pinned_edges() -> None:
    # Same pinned-node support as wdl17_prior._ANCHOR_WINDOW, with zero slope at those nodes.
    np.testing.assert_allclose(EDGE_WINDOW[::STRIDE, ::STRIDE], _ANCHOR_WINDOW[::STRIDE, ::STRIDE], atol=0.0)
    assert np.all(EDGE_WINDOW <= _ANCHOR_WINDOW + 1e-7)
    np.testing.assert_allclose(EDGE_WINDOW[0, :], 0.0, atol=0.0)
    np.testing.assert_allclose(EDGE_WINDOW[-1, :], 0.0, atol=0.0)
    np.testing.assert_allclose(EDGE_WINDOW[:, 0], 0.0, atol=0.0)
    np.testing.assert_allclose(EDGE_WINDOW[:, -1], 0.0, atol=0.0)
    np.testing.assert_allclose(EDGE_WINDOW[::STRIDE, ::STRIDE], 0.0, atol=0.0)
    np.testing.assert_allclose(edge_anchor_window(), EDGE_WINDOW, atol=0.0)


def test_edge_windowing_keeps_pinned_cardinal_edges_unchanged_after_suppression() -> None:
    sample = _make_sample()
    model = _StubModel(np.full((GRID, GRID), 50.0, dtype=np.float32))
    delta = predict_windowed_delta(model, sample.rgb, sample.trestle, torch.device("cpu"))
    np.testing.assert_allclose(delta[:, 0], 0.0, atol=0.0)
    np.testing.assert_allclose(delta[0, :], 0.0, atol=0.0)

    refined = refine_tile(sample, model, torch.device("cpu"))
    continuity = measure_edge_continuity(refined.height, sample.edges, sample.seams)
    assert max(e.gate_max_yd for e in continuity) <= 2.0
    assert max(e.gate_max_yd for e in continuity) == 0.0
    assert refined.diagnostics["anchor_mae"] == 0.0
    assert np.all(np.isfinite(refined.height))


def test_spike_suppression_integration_clamps_and_scales_residual() -> None:
    sample = _make_sample()
    spiky = np.zeros((GRID, GRID), dtype=np.float32)
    spiky[128, 128] = 400.0
    model = _StubModel(spiky)
    refined = refine_tile(sample, model, torch.device("cpu"))
    assert laplacian_max_abs(refined.height) <= SPIKE_LIMIT + 1e-3
    assert not refined.diagnostics["spike_tile"]
    assert not refined.diagnostics["model_added_spike"]
    np.testing.assert_allclose(
        refined.height[::STRIDE, ::STRIDE], sample.trestle[::STRIDE, ::STRIDE], atol=0.0
    )
    assert refined.diagnostics["delta_max_abs"] < float(spiky.max()) * RESIDUAL_SCALE


def test_write_build_wdl_heights_layout_shape_dtype(tmp_path: Path) -> None:
    sample = _make_sample()
    model = _StubModel(np.full((GRID, GRID), 1.0, dtype=np.float32))
    refined = refine_tile(sample, model, torch.device("cpu"))
    out = write_build_wdl_heights({"01_00": refined}, tmp_path)
    assert out["tiles_written"] == 1
    path = tmp_path / "01_00" / HEIGHT_FILENAME
    assert path.is_file()
    arr = np.load(path, allow_pickle=False)
    assert arr.shape == (257, 257)
    assert arr.dtype == np.dtype("<f4")
    assert arr.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(arr))
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        "01_00/h_mcvt_pred.npy"
    ]


def test_blank_exclusion_and_canonical_guard(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    trestles = tmp_path / "trestles"
    for stem in ("00_00", "01_00"):
        (guide / stem).mkdir(parents=True)
        (guide / stem / "meta.json").write_text(
            json.dumps(
                {
                    "map": "development",
                    "tile_x": int(stem[:2]),
                    "tile_y": int(stem[3:]),
                    "source_adt": None,
                    "source_minimap": CANONICAL_MINIMAP,
                }
            ),
            encoding="utf-8",
        )
        Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8), mode="RGB").save(
            guide / stem / "i_real.png"
        )
    trestles.mkdir()
    profile = np.full((GRID,), 100.0, dtype=np.float64)
    patch, _, _ = coons_patch({"W": profile})
    np.savez(trestles / "01_00.npz", trestle=patch.astype(np.float32), lattice17=patch[::STRIDE, ::STRIDE].astype(np.float32))

    def _dataset() -> Tier1Dataset:
        return Tier1Dataset(
            benchmark_dir=tmp_path / "bench",
            guide_root=guide,
            tiles={
                "00_00": Tier1Tile("00_00", 0, 0, "00_00", True, 0.0, "blank", {}),
                "01_00": Tier1Tile(
                    "01_00",
                    1,
                    0,
                    "01_00",
                    False,
                    0.1,
                    "no_wdl_target",
                    {"W": NeighborEdge("W", "00_00", guide / "00_00" / "h_wdl_257.npy", profile)},
                ),
            },
            nonblank_stems=["01_00"],
            blank_stems=["00_00"],
            neighbor_counts={1: 1},
        )

    samples = load_refiner_samples(trestles, dataset=_dataset())
    assert [s.stem for s in samples] == ["01_00"]

    # A blank-minimap tile must never have a trestle NPZ.
    np.savez(trestles / "00_00.npz", trestle=patch.astype(np.float32), lattice17=patch[::STRIDE, ::STRIDE].astype(np.float32))
    with pytest.raises(ValueError, match="stem set drift"):
        load_refiner_samples(trestles, dataset=_dataset())
    (trestles / "00_00.npz").unlink()

    # Non-canonical provenance must be rejected.
    meta_path = guide / "01_00" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["source_minimap"] = "H:/CLIENTS/WoW335/World/Maps/development/development_1_0.png"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="non-canonical provenance"):
        load_refiner_samples(trestles, dataset=_dataset())

    # evaluate_refined must fail if a blank stem appears in results.
    sample = _make_sample()
    model = _StubModel(np.zeros((GRID, GRID), dtype=np.float32))
    clean = refine_tile(sample, model, torch.device("cpu"))
    assert evaluate_refined({"01_00": clean}, [sample], blank_stems={"00_00"})["gate_passed"]
    failed = evaluate_refined({"00_00": clean, "01_00": clean}, [sample], blank_stems={"00_00"})
    assert not failed["gate_passed"]
    assert "blank_minimap_relief_fabricated" in failed["gate_failures"]


def test_gate_pass_fail_on_refined_edge_continuity_and_spikes() -> None:
    sample = _make_sample()
    zero = _StubModel(np.zeros((GRID, GRID), dtype=np.float32))
    clean = refine_tile(sample, zero, torch.device("cpu"))
    passed = evaluate_refined({"01_00": clean}, [sample])
    assert passed["gate_passed"]
    assert passed["criteria"]["edge_continuity_delta_z_le_2yd"]["measured"] == 0.0
    assert passed["criteria"]["model_added_spike_tiles_eq_0"]["measured"] == 0

    broken = clean.height.copy()
    broken[:, 0] += 5.0  # break the pinned W cardinal edge by 5 yd
    bad_tile = RefinedTile(
        stem=clean.stem,
        x=clean.x,
        y=clean.y,
        height=broken,
        edges=[
            type(e)(
                direction=e.direction,
                neighbor_stem=e.neighbor_stem,
                gate_max_yd=max(e.gate_max_yd, 5.0),
                raw_max_yd=max(e.raw_max_yd, 5.0),
                mean_yd=e.mean_yd,
                p99_yd=e.p99_yd,
                seam_vertex_count=e.seam_vertex_count,
            )
            for e in clean.edges
        ],
        diagnostics=dict(clean.diagnostics, gate_max_yd=5.0, model_added_spike=True),
    )
    failed = evaluate_refined({"01_00": bad_tile}, [sample])
    assert not failed["gate_passed"]
    assert "edge_continuity_delta_z" in failed["gate_failures"]
    assert "model_added_spikes" in failed["gate_failures"]
    assert failed["canonical_corpus"] == CANONICAL_CORPUS_TOKEN
