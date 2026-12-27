"""Focused tests for the Spec 325 minimap -> MPRR-steep classifier and 7-channel ablation."""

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

from harvester.v60.mprr_steep_prior import (  # noqa: E402
    BASELINE_MAE_MEAN,
    BASELINE_VAL_TILES,
    CLASSIFIER_MAX_PARAMS,
    COS_STEEP_THRESHOLD,
    GRID,
    HEIGHT_GRID,
    SteepPriorNet,
    _iou,
    build_features_7ch,
    canonical_tile_ok,
    evaluate_ablation_gate,
    evaluate_classifier,
    evaluate_refiner,
    frozen_val_blocks,
    load_steep_samples,
    minimap_features,
    split_samples_by_blocks,
    steep_loss,
    steep_target_from_mcnr,
    steep_target_from_mprr,
)
from harvester.v60.trestle_spike_suppression import suppress_spikes  # noqa: E402
from scripts.v325_trestle_residual import build_features, spatial_block_split  # noqa: E402


def _canonical_meta(x: int, y: int) -> dict:
    return {
        "map": "development",
        "tile_x": x,
        "tile_y": y,
        "has_mprr": True,
        "has_wdl": True,
        "has_real_minimap": True,
        "source_adt": f"I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development/development_{x}_{y}.adt",
        "source_minimap": f"I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap/development_{x}_{y}.png",
    }


def test_canonical_guard_rejects_client_root_and_accepts_canonical() -> None:
    assert canonical_tile_ok(_canonical_meta(0, 0))
    bad = _canonical_meta(0, 0)
    bad["source_adt"] = "H:/CLIENTS/3.3.5a/World/Maps/development/development_0_0.adt"
    assert not canonical_tile_ok(bad)
    bad = _canonical_meta(0, 0)
    bad["source_minimap"] = "H:/CLIENTS/3.3.5a/World/Textures/Minimap/development_0_0.png"
    assert not canonical_tile_ok(bad)
    bad = _canonical_meta(0, 0)
    bad["map"] = "Azeroth"
    assert not canonical_tile_ok(bad)


def test_steep_target_from_mprr_channel0_and_mcnr_derivation(tmp_path: Path) -> None:
    masks = np.zeros((GRID, GRID, 4), dtype=np.float32)
    masks[10:20, 30:40, 0] = 0.75  # steep channel
    masks[50:60, 50:60, 1] = 1.0  # walkable channel must not leak
    path = tmp_path / "mprr_masks_256.npy"
    np.save(path, masks)
    steep = steep_target_from_mprr(path)
    assert steep.shape == (GRID, GRID)
    assert float(steep[15, 35]) == pytest.approx(0.75)
    assert float(steep[55, 55]) == 0.0

    normals = np.zeros((HEIGHT_GRID, HEIGHT_GRID, 3), dtype=np.float32)
    normals[..., 2] = 0.9
    normals[40:44, 40:44, 2] = COS_STEEP_THRESHOLD - 0.05
    derived = steep_target_from_mcnr(normals)
    assert derived.shape == (GRID, GRID)
    assert set(np.unique(derived).tolist()) == {0.0, 1.0}
    assert float(derived[41, 41]) == 1.0
    assert float(derived[100, 100]) == 0.0
    with pytest.raises(ValueError):
        steep_target_from_mcnr(np.zeros((16, 16, 3), dtype=np.float32))


def test_leak_free_split_parity_with_trestle_residual(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    for x in range(8):
        for y in range(8):
            d = guide / f"{x:02d}_{y:02d}"
            d.mkdir(parents=True)
            (d / "meta.json").write_text(json.dumps(_canonical_meta(x, y)), encoding="utf-8")
            wdl = np.full((HEIGHT_GRID, HEIGHT_GRID), 100.0, dtype=np.float32)
            ramp = np.linspace(0.0, 2.0, HEIGHT_GRID, dtype=np.float32)[:, None]
            np.save(d / "h_wdl_257.npy", wdl)
            np.save(d / "h_mcvt.npy", wdl + 1.0 + 0.01 * x + ramp)
            Image.fromarray(np.full((GRID, GRID, 3), 128, dtype=np.uint8)).save(d / "i_real.png")
            masks = np.zeros((GRID, GRID, 4), dtype=np.float32)
            masks[10:20, 10:20, 0] = 1.0
            np.save(d / "mprr_masks_256.npy", masks)

    val_blocks = frozen_val_blocks(guide)
    assert len(val_blocks) > 0
    samples = load_steep_samples(guide)
    assert len(samples) == 64
    train, val = split_samples_by_blocks(samples, val_blocks)
    assert train and val
    assert {(s["x"] // 4, s["y"] // 4) for s in train}.isdisjoint(
        {(s["x"] // 4, s["y"] // 4) for s in val}
    )
    # Exact parity with the landed 6-channel refiner split algorithm and seed.
    ref_train, ref_val = spatial_block_split(samples)
    assert {s["stem"] for s in val} == {s["stem"] for s in ref_val}
    assert {s["stem"] for s in train} == {s["stem"] for s in ref_train}


def test_load_steep_samples_rejects_non_canonical_provenance(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    for stem, meta in (
        ("00_00", _canonical_meta(0, 0)),
        ("00_01", {**_canonical_meta(0, 1), "source_adt": "H:/CLIENTS/development_0_1.adt"}),
    ):
        d = guide / stem
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        np.save(d / "h_wdl_257.npy", np.zeros((HEIGHT_GRID, HEIGHT_GRID), dtype=np.float32))
        Image.fromarray(np.full((GRID, GRID, 3), 128, dtype=np.uint8)).save(d / "i_real.png")
        masks = np.zeros((GRID, GRID, 4), dtype=np.float32)
        masks[0:8, 0:8, 0] = 1.0
        np.save(d / "mprr_masks_256.npy", masks)
    samples = load_steep_samples(guide)
    assert [s["stem"] for s in samples] == ["00_00"]


def _distinct_classifier_fixture(n: int = 12) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Distinct per-tile steep patterns so shuffled/wrong-tile controls sit near chance."""
    rng = np.random.default_rng(325)
    samples: list[dict] = []
    probs: dict[str, np.ndarray] = {}
    for i in range(n):
        coarse = rng.random((16, 16)).astype(np.float32)
        target = (np.repeat(np.repeat(coarse, 16, axis=0), 16, axis=1) > 0.85).astype(np.float32)
        stem = f"{i:02d}_00"
        samples.append({"stem": stem, "steep": target})
        probs[stem] = np.clip(target + rng.normal(0, 0.01, (GRID, GRID)), 0, 1).astype(np.float32)
    return samples, probs


def test_classifier_gate_and_controls_detect_mismatched_mapping() -> None:
    samples, probs = _distinct_classifier_fixture()
    gate = evaluate_classifier(probs, samples)
    assert gate.passed
    assert gate.metrics["iou_mean"] > 0.9
    assert gate.metrics["auc_mean"] > 0.99
    assert gate.controls["shuffled_auc"] < 0.55
    assert gate.controls["wrong_tile_auc"] < 0.55

    # Constant predictions collapse IoU/AUC and must fail the gate.
    flat = {s["stem"]: np.full((GRID, GRID), 0.05, dtype=np.float32) for s in samples}
    failed = evaluate_classifier(flat, samples)
    assert not failed.passed
    assert "auc_mean" in failed.failures


def test_build_features_7ch_extends_6ch() -> None:
    rgb = np.full((GRID, GRID, 3), 0.5, dtype=np.float32)
    wdl = np.full((HEIGHT_GRID, HEIGHT_GRID), 120.0, dtype=np.float32)
    steep = np.zeros((GRID, GRID), dtype=np.float32)
    steep[20:40, 20:40] = 0.8
    base = build_features(rgb, wdl)
    feats = build_features_7ch(rgb, wdl, steep)
    assert base.shape == (6, GRID, GRID)
    assert feats.shape == (7, GRID, GRID)
    assert torch.allclose(feats[:6], base)
    assert torch.allclose(feats[6], torch.from_numpy(steep))
    assert minimap_features(rgb).shape == (3, GRID, GRID)
    with pytest.raises(ValueError):
        build_features_7ch(rgb, wdl, np.zeros((16, 16), dtype=np.float32))


def test_classifier_net_forward_shape_and_compact_size() -> None:
    net = SteepPriorNet()
    assert net.parameter_count < CLASSIFIER_MAX_PARAMS
    out = net(torch.rand(2, 3, GRID, GRID))
    assert out.shape == (2, GRID, GRID)
    assert float(out.detach().min()) >= 0.0 and float(out.detach().max()) <= 1.0


def test_refiner_metrics_and_t6_spike_suppression() -> None:
    wdl = np.full((HEIGHT_GRID, HEIGHT_GRID), 100.0, dtype=np.float32)
    gt = wdl.copy()
    spiky = gt.copy()
    spiky[80, 80] += 200.0
    delivered = suppress_spikes(spiky, wdl, spike_limit=6.0, residual_scale=0.6)
    metrics = evaluate_refiner({"00_00": delivered}, [{"stem": "00_00", "h": gt, "w": wdl}])
    assert metrics["tile_count"] == 1
    assert metrics["model_added_spike_tiles"] == 0
    assert metrics["wdl_anchor_mae"] == 0.0
    assert metrics["roughness_ratio_mean"] <= 1.2
    assert metrics["mae_mean"] < 4.1395


def test_ablation_gate_pass_and_fail_closed() -> None:
    samples, probs = _distinct_classifier_fixture()
    clf_gate = evaluate_classifier(probs, samples)
    good_refiner = {
        "tile_count": BASELINE_VAL_TILES,
        "mae_mean": BASELINE_MAE_MEAN - 0.1,
        "roughness_ratio_mean": 1.1,
        "model_added_spike_tiles": 0,
        "wdl_anchor_mae": 0.0,
    }
    passed = evaluate_ablation_gate(clf_gate, good_refiner)
    assert passed.passed
    assert passed.fail_closed_action is None

    bad_refiner = {**good_refiner, "mae_mean": BASELINE_MAE_MEAN + 0.1, "roughness_ratio_mean": 1.5}
    failed = evaluate_ablation_gate(clf_gate, bad_refiner)
    assert not failed.passed
    assert "refiner_mae_beats_baseline" in failed.failures
    assert "refiner_roughness" in failed.failures
    assert failed.fail_closed_action is not None


def test_steep_loss_is_finite_under_bf16_autocast() -> None:
    """Regression: bf16 clamp upper 1.0-1e-6 rounds to 1.0, so sigmoid=1.0 -> log(0) -> NaN."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for bf16 autocast regression")
    pred = torch.full((2, 16, 16), 1.0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    target = torch.zeros((2, 16, 16), device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = steep_loss(pred, target, pos_weight=8.0)
    assert torch.isfinite(loss), f"steep_loss produced {loss.item()} under bf16 autocast"
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_iou_threshold_calibration_recovers_sub_half_probabilities() -> None:
    """Regression: pos_weight can push all probabilities below 0.5, making fixed-threshold IoU 0."""
    samples, probs = _distinct_classifier_fixture()
    scaled = {stem: (p * 0.35 + 0.05).astype(np.float32) for stem, p in probs.items()}
    assert max(float(p.max()) for p in scaled.values()) < 0.5
    assert _iou(next(iter(scaled.values())), samples[0]["steep"]) == 0.0

    gate = evaluate_classifier(scaled, samples)
    assert gate.metrics["iou_threshold"] < 0.5
    assert gate.metrics["iou_mean"] > 0.9
    assert gate.metrics["auc_mean"] > 0.99
    assert gate.controls["shuffled_iou"] < 0.2
    assert gate.controls["wrong_tile_iou"] < 0.2
    assert gate.passed
