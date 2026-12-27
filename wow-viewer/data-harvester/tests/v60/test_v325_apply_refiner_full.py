"""Focused tests for the Spec 325 full 1,241-tile Trestle Residual refiner apply."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import v325_trestle_residual as tr  # noqa: E402

from harvester.v60 import trestle_residual_apply as apply  # noqa: E402
from harvester.v60.no_wdl_benchmark import canonical_source_ok  # noqa: E402
from harvester.v60.trestle_spike_suppression import laplacian_max_abs, suppress_spikes  # noqa: E402

CANONICAL_ADT = r"I:\parp\parp-tools\wow-viewer\test_data\original_development\World\Maps\development\development_0_0.adt"
NONCANONICAL_ADT = r"H:\CLIENTS\WoW335\3.X_Retail\World\Maps\development\development_0_0.adt"


def _make_guide_tile(root: Path, stem: str, source_adt: str, *, with_gt: bool = True) -> Path:
    tile = root / stem
    tile.mkdir(parents=True, exist_ok=True)
    x, y = (int(v) for v in stem.split("_"))
    meta = {"map": "development", "tile_x": x, "tile_y": y, "source_adt": source_adt}
    (tile / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    yy, xx = np.mgrid[0:257, 0:257].astype(np.float32)
    wdl = (100.0 + 0.1 * xx + 0.05 * yy).astype(np.float32)
    np.save(tile / "h_wdl_257.npy", wdl)
    if with_gt:
        np.save(tile / "h_mcvt.npy", (wdl + 0.5 * np.sin(xx / 16.0)).astype(np.float32))
    Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8)).save(tile / "i_real.png")
    return tile


def _make_pred_tile(root: Path, stem: str, *, height_value: float = -999.0) -> Path:
    tile = root / apply.MAP_NAME / stem
    tile.mkdir(parents=True, exist_ok=True)
    np.save(tile / apply.HEIGHT_FILENAME, np.full((257, 257), height_value, dtype="<f4"))
    (tile / "n_mcnr_pred.npy").write_bytes(b"normal-bytes")
    (tile / "a_albedo_pred.png").write_bytes(b"albedo-bytes")
    (tile / "meta.json").write_text('{"stage": "stage3c"}', encoding="utf-8")
    return tile


class _ZeroDeltaModel(torch.nn.Module):
    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = features.shape[0]
        return torch.zeros((batch, 257, 257)), torch.zeros((batch, 2))


def test_canonical_guard_rejects_noncanonical_tile(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    pred = tmp_path / "pred"
    _make_guide_tile(guide, "00_00", CANONICAL_ADT)
    _make_guide_tile(guide, "00_01", NONCANONICAL_ADT)
    _make_pred_tile(pred, "00_00")
    _make_pred_tile(pred, "00_01")

    refs = apply.discover_wdl_tiles(guide, pred, expected_count=1)
    assert [r.stem for r in refs] == ["00_00"]
    assert all(canonical_source_ok({"source_adt": CANONICAL_ADT}) for _ in refs)
    with pytest.raises(ValueError, match="canonical WDL tile count drift"):
        apply.discover_wdl_tiles(guide, pred, expected_count=2)


def test_discover_1241_wdl_tiles() -> None:
    refs = apply.discover_wdl_tiles(apply.DEFAULT_GUIDE_ROOT, apply.DEFAULT_PRED_DIR)
    assert len(refs) == apply.EXPECTED_WDL_TILE_COUNT == 1241
    assert len({r.stem for r in refs}) == 1241
    assert all(r.pred_tile_dir is not None for r in refs)
    assert sum(r.has_gt for r in refs) == 292


def test_six_channel_feature_parity() -> None:
    refs = apply.discover_wdl_tiles(apply.DEFAULT_GUIDE_ROOT, apply.DEFAULT_PRED_DIR)
    sample = apply.load_apply_samples(refs, limit=1)[0]
    feats = tr.build_features(sample.rgb, sample.wdl)
    assert feats.shape == (6, 256, 256)
    assert torch.equal(feats, apply.build_features(sample.rgb, sample.wdl))
    assert torch.equal(feats[0], feats[1]) and torch.equal(feats[1], feats[2])


def test_t6_suppression_and_exact_anchors() -> None:
    refs = apply.discover_wdl_tiles(apply.DEFAULT_GUIDE_ROOT, apply.DEFAULT_PRED_DIR)
    sample = apply.load_apply_samples(refs, limit=1)[0]
    model, device, info = apply.load_ema_model(apply.DEFAULT_CHECKPOINT, "cpu")
    assert info["epoch"] == 60 and info["in_channels"] == 6

    height = apply.predict_refined_height(sample, model, device)
    with torch.no_grad():
        delta, _ = model(tr.build_features(sample.rgb, sample.wdl)[None].to(device))
    expected = suppress_spikes(
        sample.wdl + delta[0].float().cpu().numpy(),
        sample.wdl,
        spike_limit=6.0,
        residual_scale=0.6,
    )
    assert np.array_equal(height, expected)
    assert height.shape == (257, 257) and height.dtype == np.float32
    assert np.all(np.isfinite(height))
    assert np.array_equal(height[::16, ::16], sample.wdl[::16, ::16])
    assert not (laplacian_max_abs(height) > 25.0 >= laplacian_max_abs(sample.wdl))


def test_output_layout_shape_dtype_and_sibling_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    guide = tmp_path / "guide"
    pred = tmp_path / "pred"
    out = tmp_path / "out"
    _make_guide_tile(guide, "00_00", CANONICAL_ADT)
    _make_guide_tile(guide, "00_01", CANONICAL_ADT)
    src0 = _make_pred_tile(pred, "00_00")
    src1 = _make_pred_tile(pred, "00_01")
    _make_pred_tile(pred, "01_00")  # non-WDL factor tile, must be copied verbatim

    monkeypatch.setattr(
        apply,
        "load_ema_model",
        lambda *_args, **_kwargs: (
            _ZeroDeltaModel(),
            torch.device("cpu"),
            {"epoch": 60, "checkpoint": "stub", "device": "cpu", "in_channels": 6, "parameters": 0},
        ),
    )
    metrics_out = tmp_path / "metrics.json"
    metrics = apply.apply_refiner(
        guide_root=guide,
        pred_dir=pred,
        checkpoint=tmp_path / "unused.pt",
        out_dir=out,
        metrics_out=metrics_out,
        device_spec="cpu",
        copy_unrefined=True,
        expected_count=2,
    )

    for stem, src in (("00_00", src0), ("00_01", src1)):
        dst = out / apply.MAP_NAME / stem
        arr = np.load(dst / apply.HEIGHT_FILENAME)
        wdl = np.load(guide / stem / "h_wdl_257.npy")
        assert arr.shape == (257, 257) and arr.dtype == np.dtype("<f4")
        assert np.array_equal(arr, wdl)  # zero-delta stub + T6 suppression
        assert np.array_equal(arr[::16, ::16], wdl[::16, ::16])
        for name in ("n_mcnr_pred.npy", "a_albedo_pred.png", "meta.json"):
            assert (dst / name).read_bytes() == (src / name).read_bytes()
    assert (out / apply.MAP_NAME / "01_00" / "n_mcnr_pred.npy").read_bytes() == b"normal-bytes"
    assert metrics["tile_count"] == 2
    assert metrics["unrefined_tiles_copied"] == 1
    assert metrics["total_pred_tiles"] == 3
    assert metrics["sibling_files_copied"] == 6
    assert metrics_out.is_file()
    assert json.loads(metrics_out.read_text(encoding="utf-8"))["tile_count"] == 2


def test_metrics_json() -> None:
    guide = Path("I:/parp/parp-tools/wow-viewer/test_data/original_development")
    yy, xx = np.mgrid[0:257, 0:257].astype(np.float32)
    wdl = (100.0 + 0.1 * xx + 0.05 * yy).astype(np.float32)
    gt = wdl + 0.5 * np.sin(xx / 16.0)
    sample = apply.ApplySample("00_00", 0, 0, np.zeros((256, 256, 3), np.float32), wdl, gt, None)
    height = suppress_spikes(gt, wdl, spike_limit=6.0, residual_scale=0.6)
    metrics = apply.compute_metrics(
        [sample],
        {"00_00": height},
        tile_count=1,
        discovered_wdl_tiles=1,
        sibling_files_copied=7,
        unrefined_tiles_copied=0,
        total_pred_tiles=1,
        ckpt_info={
            "epoch": 60,
            "checkpoint": "ckpt.pt",
            "device": "cpu",
            "in_channels": 6,
            "parameters": 4698387,
        },
        spike_limit=6.0,
        residual_scale=0.6,
        guide_root=guide,
        pred_dir=guide,
        out_dir=guide,
    )
    assert metrics["canonical_corpus"] == "original_development"
    assert metrics["tile_count"] == 1 and metrics["gt_tiles"] == 1
    assert metrics["finite_heights"] is True
    assert metrics["anchor_mae"] == 0.0 and metrics["anchor_max_abs"] == 0.0
    assert metrics["anchor_exact"] is True
    assert metrics["spike_tiles"] == 0 and metrics["model_added_spike_tiles"] == 0
    assert metrics["mae_mean"] > 0.0 and 0.9 < metrics["r_mean"] <= 1.0
    assert metrics["roughness_ratio_mean"] is not None


def test_check_inputs_real_corpus() -> None:
    result = apply.check_inputs()
    assert result["ok"] is True
    assert result["wdl_tiles"] == 1241
    assert result["pred_tile_folders"] == 1890
    assert result["checkpoint_epoch"] == 60
    assert result["in_channels"] == 6
