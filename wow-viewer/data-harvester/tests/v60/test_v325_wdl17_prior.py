"""Focused tests for the Spec 325 Wayfinder T4/Q7 WDL17 Prior."""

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

from harvester.v60.no_wdl_benchmark import BENCHMARK_VERSION, build_benchmark  # noqa: E402
from harvester.v60.trestle_spike_suppression import laplacian_max_abs  # noqa: E402
from harvester.v60.wdl17_prior import (  # noqa: E402
    GATE_CONTROL_ABS_R_MAX,
    GATE_MAE_MAX,
    GATE_R_MIN,
    GATE_ROUGHNESS_MAX,
    LATTICE,
    MOSAIC_SIZE,
    Wdl17PriorNet,
    assemble_context,
    canonical_tile_ok,
    evaluate_gate,
    load_frozen_benchmark,
    roughness_ratio,
    suppress_wdl17_prediction,
    upsample_wdl17_to_257,
    verify_dataset,
)


def _make_tile(root: Path, x: int, y: int, *, source_adt: str | None = None, blank: bool = False) -> Path:
    stem = f"{x:02d}_{y:02d}"
    tile = root / stem
    tile.mkdir(parents=True, exist_ok=True)
    meta = {
        "map": "development",
        "tile_x": x,
        "tile_y": y,
        "source_adt": source_adt
        or f"I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development/development_{x}_{y}.adt",
        "source_minimap": f"I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap/development_{x}_{y}.png",
    }
    (tile / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    rng = np.random.default_rng(1000 + x * 31 + y)
    base = np.full((256, 256, 3), 128.0, dtype=np.float32)
    if not blank:
        ramp = np.linspace(-40.0, 40.0, 256, dtype=np.float32)[:, None, None]
        base = base + ramp + rng.normal(0, 4.0, (256, 256, 1)).astype(np.float32)
    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB").save(tile / "i_real.png")
    wdl17 = 100.0 + 20.0 * np.sin(0.4 * x + np.arange(LATTICE)[:, None]) + 15.0 * np.cos(
        0.3 * y + np.arange(LATTICE)[None, :]
    )
    wdl = upsample_wdl17_to_257(wdl17.astype(np.float32))
    np.save(tile / "h_wdl_257.npy", wdl)
    np.save(tile / "h_mcvt.npy", wdl + 2.0)
    return tile


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    guide = tmp_path / "guide"
    for x in range(8):
        for y in range(4):
            _make_tile(guide, x, y)
    anchors = tmp_path / "anchors.json"
    anchors.write_text(json.dumps({"Corpus": {"Pm4Files": 32}, "Coverage": {"ALL": {}}}), encoding="utf-8")
    out = tmp_path / "benchmark"
    build_benchmark(guide, anchors, out)
    return out, guide


def _synthetic_samples(n: int = 12) -> list[dict]:
    """Distinct smooth WDL17 fields, mutually orthogonal after centering (clean controls)."""
    rng = np.random.default_rng(325)
    basis: list[np.ndarray] = []
    samples = []
    for i in range(n):
        coarse = torch.from_numpy(rng.normal(0, 1, (1, 1, 5, 5)).astype(np.float32))
        field = torch.nn.functional.interpolate(
            coarse, size=(LATTICE, LATTICE), mode="bilinear", align_corners=True
        )[0, 0].numpy().astype(np.float64)
        field -= field.mean()
        for b in basis:
            field -= float(np.vdot(field, b)) * b
        field /= max(1e-12, np.linalg.norm(field))
        basis.append(field)
        wdl17 = (100.0 + 20.0 * field / max(1e-12, float(field.std()))).astype(np.float32)
        wdl257 = upsample_wdl17_to_257(wdl17)
        samples.append(
            {
                "stem": f"{i:02d}_00",
                "wdl17": wdl17,
                "wdl257": wdl257,
                "mcvt": wdl257 + rng.normal(0, 0.5, wdl257.shape).astype(np.float32),
            }
        )
    return samples


def test_canonical_corpus_guard() -> None:
    canonical = {
        "source_adt": "I:/x/test_data/original_development/World/Maps/development/development_0_0.adt",
        "source_minimap": "I:/x/test_data/original_development/World/Textures/Minimap/development_0_0.png",
    }
    assert canonical_tile_ok(canonical)
    assert canonical_tile_ok({"source_adt": None, "source_minimap": canonical["source_minimap"]})
    assert not canonical_tile_ok({"source_adt": None, "source_minimap": None})
    assert not canonical_tile_ok(
        {"source_adt": "H:/CLIENTS/WoW335/World/Maps/development/development_0_0.adt", "source_minimap": None}
    )
    assert not canonical_tile_ok(
        {"source_adt": "I:/x/test_data/development/World/Maps/development/development_0_0.adt", "source_minimap": None}
    )


def test_load_frozen_benchmark_rejects_non_canonical_provenance(tmp_path: Path) -> None:
    bench, guide = _fixture(tmp_path)
    frozen = load_frozen_benchmark(bench, guide)
    assert frozen.manifest["version"] == BENCHMARK_VERSION
    assert len(frozen.paired_train) == 16 and len(frozen.paired_val) == 16
    assert len(frozen.tier2_stems) == 0

    meta_path = guide / "00_00" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["source_adt"] = "H:/CLIENTS/WoW335/World/Maps/development/development_0_0.adt"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="non-canonical provenance"):
        load_frozen_benchmark(bench, guide)


def test_leak_free_split_parity_and_dataset_verification(tmp_path: Path) -> None:
    bench, guide = _fixture(tmp_path)
    frozen = load_frozen_benchmark(bench, guide)
    tr_blocks = {tuple(frozen.tiles[s]["block"]) for s in frozen.train_stems}
    val_blocks = {tuple(frozen.tiles[s]["block"]) for s in frozen.val_stems}
    assert tr_blocks.isdisjoint(val_blocks)
    assert len(val_blocks) == 1
    assert sorted(list(b) for b in val_blocks) == frozen.val_blocks
    assert len(frozen.val_blocks) == frozen.manifest["counts"]["val_blocks"]

    report = verify_dataset(bench, guide)
    assert report["ok"] is True
    assert report["paired_train_non_blank"] == 16
    assert report["paired_val_non_blank"] == 16
    assert report["context_shape"] == [3, MOSAIC_SIZE, MOSAIC_SIZE]

    # Drift detection: tamper with a frozen split file.
    (bench / "splits" / "val.txt").write_text("00_00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen split drifted"):
        load_frozen_benchmark(bench, guide)


def test_context_assembly_3x3_oob_and_blank_handling(tmp_path: Path) -> None:
    bench, guide = _fixture(tmp_path)
    frozen = load_frozen_benchmark(bench, guide)
    luma_cache = {stem: np.full((LATTICE, LATTICE), float(i + 1) / 100.0, dtype=np.float32)
                  for i, stem in enumerate(sorted(frozen.tiles))}
    # Mark one neighbor of 01_01 as blank minimap.
    tiles = dict(frozen.tiles)
    tiles["00_00"] = {**tiles["00_00"], "is_blank_minimap": True}

    features, valid_count = assemble_context("01_01", tiles, luma_cache)
    assert features.shape == (3, MOSAIC_SIZE, MOSAIC_SIZE)
    assert valid_count == 8  # 9 cells minus the blank 00_00 neighbor
    assert features[2, 0:LATTICE, 0:LATTICE].sum() == 0.0  # blank neighbor mask
    assert features[0, 0:LATTICE, 0:LATTICE].sum() == 0.0  # blank neighbor luma
    assert np.all(features[2, LATTICE : 2 * LATTICE, LATTICE : 2 * LATTICE] == 1.0)  # center valid
    assert np.allclose(
        features[0, LATTICE : 2 * LATTICE, LATTICE : 2 * LATTICE], luma_cache["01_01"]
    )
    assert np.all(features[1, LATTICE : 2 * LATTICE, LATTICE : 2 * LATTICE] >= 0.0)

    corner, corner_valid = assemble_context("00_00", frozen.tiles, luma_cache)
    assert corner_valid == 4  # 3x3 corner has 4 in-bounds cells
    assert corner[2, 0:LATTICE, 0:LATTICE].sum() == 0.0  # OOB top-left
    assert corner[2, 2 * LATTICE :, 2 * LATTICE :].sum() == float(LATTICE * LATTICE)


def test_model_forward_shape_and_compact_size() -> None:
    model = Wdl17PriorNet()
    assert model.parameter_count < 200_000
    x = torch.zeros(2, 3, MOSAIC_SIZE, MOSAIC_SIZE)
    out = model(x)
    assert out.shape == (2, LATTICE, LATTICE)
    assert torch.isfinite(out).all()


def test_gate_passes_on_perfect_predictions_with_clean_controls() -> None:
    samples = _synthetic_samples()
    preds = {s["stem"]: s["wdl17"] for s in samples}
    gate = evaluate_gate(preds, samples)
    assert gate.passed is True
    assert gate.failures == []
    assert gate.fail_closed_action is None
    assert gate.metrics["wdl17_r_mean"] == pytest.approx(1.0, abs=1e-5)
    assert gate.metrics["wdl17_mae_mean"] == pytest.approx(0.0, abs=1e-5)
    assert gate.metrics["roughness_ratio_mean"] == pytest.approx(1.0, abs=1e-5)
    assert gate.metrics["model_added_spike_tiles"] == 0
    assert gate.metrics["wdl_anchor_mae"] == 0.0
    assert abs(gate.controls["shuffled_control_r"]) <= GATE_CONTROL_ABS_R_MAX
    assert abs(gate.controls["wrong_tile_control_r"]) <= GATE_CONTROL_ABS_R_MAX
    assert gate.criteria["wdl17_r_mean"]["threshold"] == f">= {GATE_R_MIN}"
    assert gate.criteria["wdl17_mae_mean"]["threshold"] == f"<= {GATE_MAE_MAX} yd"
    assert gate.criteria["roughness_ratio_mean"]["threshold"] == f"<= {GATE_ROUGHNESS_MAX}"


def test_gate_fails_closed_on_degraded_predictions() -> None:
    samples = _synthetic_samples()
    preds = {s["stem"]: np.full((LATTICE, LATTICE), 200.0, dtype=np.float32) for s in samples}
    gate = evaluate_gate(preds, samples)
    assert gate.passed is False
    assert "wdl17_r_mean" in gate.failures
    assert "wdl17_mae_mean" in gate.failures
    assert "Museum/rebuild fallback" in (gate.fail_closed_action or "")


def test_controls_detect_wrong_tile_prediction_mapping() -> None:
    samples = _synthetic_samples()
    stems = [s["stem"] for s in samples]
    shift = len(stems) // 2
    preds = {stems[i]: samples[(i + shift) % len(stems)]["wdl17"] for i in range(len(stems))}
    gate = evaluate_gate(preds, samples)
    assert gate.passed is False
    assert "wrong_tile_control_r" in gate.failures
    assert abs(gate.controls["wrong_tile_control_r"]) > GATE_CONTROL_ABS_R_MAX


def test_spike_suppression_integration_and_anchor_exactness() -> None:
    samples = _synthetic_samples(n=4)
    preds = {}
    for s in samples:
        p = s["wdl17"].copy()
        p[8, 8] += 400.0  # isolated spike at a non-anchor lattice node
        preds[s["stem"]] = p
        assert laplacian_max_abs(upsample_wdl17_to_257(p)) > 25.0
        assert laplacian_max_abs(s["wdl257"]) < 25.0

    gate = evaluate_gate(preds, samples)
    assert gate.diagnostics["raw_model_added_spike_tiles"] == 4
    assert gate.metrics["model_added_spike_tiles"] == 0
    assert gate.metrics["wdl_anchor_mae"] == 0.0
    # The 400-yd raw lattice spike is caught by the roughness gate; the delivered trestle is clean.
    assert "roughness_ratio_mean" in gate.failures
    delivered = suppress_wdl17_prediction(preds[samples[0]["stem"]], samples[0]["wdl257"])
    assert laplacian_max_abs(delivered) <= 25.0
    assert np.array_equal(delivered[::16, ::16], samples[0]["wdl257"][::16, ::16])
    assert roughness_ratio(delivered, samples[0]["wdl257"]) <= GATE_ROUGHNESS_MAX

    moderate = {s["stem"]: s["wdl17"] + (30.0 if i == 0 else 0.0) * (
        np.abs(np.arange(LATTICE)[:, None] - 8) <= 1
    ) * (np.abs(np.arange(LATTICE)[None, :] - 8) <= 1) for i, s in enumerate(samples)}
    clean_gate = evaluate_gate(moderate, samples)
    assert clean_gate.passed is True
    assert clean_gate.metrics["model_added_spike_tiles"] == 0
    assert clean_gate.metrics["wdl_anchor_mae"] == 0.0
    assert clean_gate.metrics["roughness_ratio_mean"] <= GATE_ROUGHNESS_MAX
