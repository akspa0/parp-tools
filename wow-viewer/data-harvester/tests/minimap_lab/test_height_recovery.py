"""CPU unit and CLI smoke tests for Stage 3B Poisson height recovery, WDL extraction, and stitching."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from test_dataset_and_losses import write_synthetic_tile

from minimap_lab.checkpoint import CHECKPOINT_VERSION, atomic_torch_save
from minimap_lab.height_recovery import (
    WOW_TILE_SIZE_YARDS,
    evaluate_height_recovery,
    extract_wdl_grids,
    integrate_normals_poisson,
    save_height_preview,
    stitch_tile_heights,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "minimap_lab_recover_height.py"


def _analytic_hill_and_normals(
    tile_size_yards: float = WOW_TILE_SIZE_YARDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an analytic multi-hill/ridge heightfield `(257, 257)` and exact pixel-center `(256, 256, 3)` normals."""
    # Vertex grid coordinates in yards: [0, L] with 257 samples
    coords_257 = np.linspace(0.0, tile_size_yards, 257, dtype=np.float64)
    yy_v, xx_v = np.meshgrid(coords_257, coords_257, indexing="ij")

    # Pixel-center coordinates in yards: (i + 0.5) * dx for i = 0..255
    dx = tile_size_yards / 256.0
    coords_256 = (np.arange(256, dtype=np.float64) + 0.5) * dx
    yy_c, xx_c = np.meshgrid(coords_256, coords_256, indexing="ij")

    def eval_height_and_grad(
        y: np.ndarray,
        x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        l_yd = tile_size_yards
        # Smooth Gaussian hill + diagonal ridge + broad cosine slope (all finite, realistic WoW relief ~160 yd)
        cx1, cy1, s1, a1 = 0.38 * l_yd, 0.42 * l_yd, 0.18 * l_yd, 95.0
        g1 = a1 * np.exp(-(((x - cx1) ** 2 + (y - cy1) ** 2) / (2.0 * s1 * s1)))
        dg1_dx = g1 * (-(x - cx1) / (s1 * s1))
        dg1_dy = g1 * (-(y - cy1) / (s1 * s1))

        cx2, cy2, s2, a2 = 0.72 * l_yd, 0.65 * l_yd, 0.14 * l_yd, 65.0
        g2 = a2 * np.exp(-(((x - cx2) ** 2 + (y - cy2) ** 2) / (2.0 * s2 * s2)))
        dg2_dx = g2 * (-(x - cx2) / (s2 * s2))
        dg2_dy = g2 * (-(y - cy2) / (s2 * s2))

        kx = 2.0 * math.pi / l_yd
        ky = 2.0 * math.pi / l_yd
        ridge = 24.0 * np.sin(kx * x + 0.5 * ky * y)
        dridge_dx = 24.0 * kx * np.cos(kx * x + 0.5 * ky * y)
        dridge_dy = 24.0 * 0.5 * ky * np.cos(kx * x + 0.5 * ky * y)

        h = g1 + g2 + ridge
        dh_dx = dg1_dx + dg2_dx + dridge_dx
        dh_dy = dg1_dy + dg2_dy + dridge_dy
        return h, dh_dx, dh_dy

    h_gt_257, _, _ = eval_height_and_grad(yy_v, xx_v)
    _, dh_dx_c, dh_dy_c = eval_height_and_grad(yy_c, xx_c)

    # WoW MCNR convention: dh/dcol = +ny/nz, dh/drow = +nx/nz
    inv_len = 1.0 / np.sqrt(1.0 + dh_dx_c * dh_dx_c + dh_dy_c * dh_dy_c)
    nx = dh_dy_c * inv_len
    ny = dh_dx_c * inv_len
    nz = inv_len
    normals_256 = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    return h_gt_257.astype(np.float32), normals_256


def test_poisson_integrator_recovers_analytic_hill_heightfield() -> None:
    gt_h_257, normals_hw3 = _analytic_hill_and_normals()

    pred_hw3 = integrate_normals_poisson(normals_hw3)
    pred_chw = integrate_normals_poisson(np.transpose(normals_hw3, (2, 0, 1)))

    assert pred_hw3.shape == (257, 257)
    assert pred_hw3.dtype == np.float32
    assert abs(float(np.mean(pred_hw3))) < 1e-4
    np.testing.assert_allclose(pred_hw3, pred_chw, atol=1e-5)

    metrics = evaluate_height_recovery(pred_hw3, gt_h_257)
    assert metrics["height_corr"] > 0.998
    rel_mae = metrics["height_mae_yd"] / metrics["gt_range_yd"]
    assert rel_mae < 0.005
    assert metrics["scale_ratio"] == pytest.approx(1.0, abs=0.01)


def test_extract_wdl_grids_exact_indexing_and_int16_clamping() -> None:
    yy, xx = np.meshgrid(
        np.arange(257, dtype=np.float32),
        np.arange(257, dtype=np.float32),
        indexing="ij",
    )
    height_257 = (1.75 * xx - 0.85 * yy + 12.3).astype(np.float32)
    # Place extreme values on known WDL sample positions to verify int16 clamping
    height_257[0, 0] = 50000.0
    height_257[256, 256] = -50000.0
    height_257[8, 8] = 40000.0

    outer_17, inner_16 = extract_wdl_grids(height_257)

    assert outer_17.shape == (17, 17)
    assert outer_17.dtype == np.int16
    assert inner_16.shape == (16, 16)
    assert inner_16.dtype == np.int16

    expected_outer = np.clip(np.rint(height_257[::16, ::16]), -32768, 32767).astype(np.int16)
    expected_inner = np.clip(np.rint(height_257[8::16, 8::16]), -32768, 32767).astype(np.int16)
    np.testing.assert_array_equal(outer_17, expected_outer)
    np.testing.assert_array_equal(inner_16, expected_inner)
    assert int(outer_17[0, 0]) == 32767
    assert int(outer_17[16, 16]) == -32768
    assert int(inner_16[0, 0]) == 32767


def test_stitch_tile_heights_recovers_exact_known_offsets_on_2x2_grid() -> None:
    # Continuous 513x513 terrain split into a 2x2 grid of overlapping-border 257x257 tiles
    yy, xx = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, 513, dtype=np.float64),
        np.linspace(0.0, 2.0 * math.pi, 513, dtype=np.float64),
        indexing="ij",
    )
    full_terrain = (
        80.0 * np.sin(xx) * np.cos(yy)
        + 35.0 * np.cos(0.5 * xx + 0.7 * yy)
        + 15.0 * (xx / math.pi)
    ).astype(np.float32)

    true_tiles = {
        (0, 0): full_terrain[0:257, 0:257].copy(),
        (1, 0): full_terrain[0:257, 256:513].copy(),
        (0, 1): full_terrain[256:513, 0:257].copy(),
        (1, 1): full_terrain[256:513, 256:513].copy(),
    }
    known_offsets = {
        (0, 0): 0.0,
        (1, 0): 50.0,
        (0, 1): -30.0,
        (1, 1): 120.0,
    }
    # Shift each tile by -offset so stitching must add back +offset to restore continuity
    shifted_tiles = {
        coord: (tile - np.float32(known_offsets[coord])).astype(np.float32)
        for coord, tile in true_tiles.items()
    }

    stitched = stitch_tile_heights(shifted_tiles, anchor_offsets={(0, 0): 0.0})

    for coord, expected_offset in known_offsets.items():
        recovered_offset = float(np.mean(stitched[coord] - shifted_tiles[coord]))
        assert abs(recovered_offset - expected_offset) < 1e-4
        max_tile_err = float(np.max(np.abs(stitched[coord] - true_tiles[coord])))
        assert max_tile_err < 1e-4

    # Verify zero seam mismatch across all 4 shared borders
    assert float(np.max(np.abs(stitched[(0, 0)][:, -1] - stitched[(1, 0)][:, 0]))) < 1e-4
    assert float(np.max(np.abs(stitched[(0, 1)][:, -1] - stitched[(1, 1)][:, 0]))) < 1e-4
    assert float(np.max(np.abs(stitched[(0, 0)][-1, :] - stitched[(0, 1)][0, :]))) < 1e-4
    assert float(np.max(np.abs(stitched[(1, 0)][-1, :] - stitched[(1, 1)][0, :]))) < 1e-4


def test_save_height_preview_with_and_without_gt(tmp_path: Path) -> None:
    gt_h, normals = _analytic_hill_and_normals()
    pred_h = integrate_normals_poisson(normals)
    rgb = np.full((256, 256, 3), 0.4, dtype=np.float32)

    out_with_gt = save_height_preview(rgb, gt_h, pred_h, tmp_path / "preview_gt.png")
    out_no_gt = save_height_preview(rgb, None, pred_h, tmp_path / "preview_nogt.png")

    assert out_with_gt.is_file()
    assert out_no_gt.is_file()
    with Image.open(out_with_gt) as img_gt:
        assert img_gt.size[0] == 256 * 4
    with Image.open(out_no_gt) as img_nogt:
        assert img_nogt.size[0] == 256 * 2


def test_cli_end_to_end_smoke_with_tiny_cpu_stage2_checkpoint(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    ckpt_path = tmp_path / "stage2_tiny.pt"

    gt_h, _ = _analytic_hill_and_normals()
    coords = [(10, 20), (11, 20)]
    for idx, (tx, ty) in enumerate(coords):
        tile_dir = write_synthetic_tile(
            data_root,
            map_name="Azeroth",
            tile_x=tx,
            tile_y=ty,
            seed=300 + idx,
            include_real=True,
            include_masks=True,
        )
        np.save(tile_dir / "h_mcvt.npy", gt_h + np.float32(idx * 25.0))

    torch.manual_seed(123)
    model_cfg = IntrinsicDecompConfig(in_channels=3, base_channels=8, levels=2)
    model = IntrinsicDecompUNet(model_cfg)
    ckpt_payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config": {
            "data_roots": [str(data_root)],
            "input_mode": "clean",
            "in_channels": 3,
            "base_channels": 8,
            "levels": 2,
            "val_fraction": 0.5,
        },
        "epoch": 1,
        "global_step": 1,
        "model_state": model.state_dict(),
        "ema_state": model.state_dict(),
        "val_tile_ids": ["Azeroth/10_20", "Azeroth/11_20"],
    }
    atomic_torch_save(ckpt_payload, ckpt_path)

    cmd = [
        sys.executable,
        str(_SCRIPT_PATH),
        "--stage2-ckpt",
        str(ckpt_path),
        "--data-root",
        str(data_root),
        "--out",
        str(out_dir),
        "--input-mode",
        "clean",
        "--split",
        "all",
        "--stitch",
        "--device",
        "cpu",
        "--batch-size",
        "2",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_path = out_dir / "height_recovery_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["tile_count"] == 2
    assert summary["gt_tile_count"] == 2
    assert summary["stitched"] is True
    assert "mean_height_corr" in summary["aggregate_metrics"]
    assert "mean_height_mae_yd" in summary["aggregate_metrics"]

    for tx, ty in coords:
        tile_out = out_dir / "Azeroth" / f"{tx:02d}_{ty:02d}"
        h_path = tile_out / "h_mcvt_pred.npy"
        n_path = tile_out / "n_mcnr_pred.npy"
        w17_path = tile_out / "wdl_outer_17.npy"
        w16_path = tile_out / "wdl_inner_16.npy"
        prev_path = tile_out / "height_preview.png"

        assert h_path.is_file()
        assert n_path.is_file()
        assert w17_path.is_file()
        assert w16_path.is_file()
        assert prev_path.is_file()

        h_arr = np.load(h_path)
        n_arr = np.load(n_path)
        w17_arr = np.load(w17_path)
        w16_arr = np.load(w16_path)

        assert h_arr.shape == (257, 257) and h_arr.dtype == np.float32
        assert n_arr.shape == (257, 257, 3) and n_arr.dtype == np.float32
        assert w17_arr.shape == (17, 17) and w17_arr.dtype == np.int16
        assert w16_arr.shape == (16, 16) and w16_arr.dtype == np.int16
        assert np.all(np.isfinite(h_arr))
        assert np.all(np.isfinite(n_arr))

        with Image.open(prev_path) as img:
            assert img.size[0] == 256 * 4
