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
    feather_tile_seams,
    integrate_normals_poisson,
    save_height_preview,
    stitch_tile_heights,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from minimap_lab_recover_height import (  # noqa: E402
    InferenceTile,
    assemble_halo_input,
    discover_minimap_dir_tiles,
    run_height_recovery,
)

_SCRIPT_PATH = _SCRIPTS_DIR / "minimap_lab_recover_height.py"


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
    assert summary["halo_px"] == 0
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


def test_feather_tile_seams_exact_edges_and_4way_corner_on_2x2_grid() -> None:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, 257, dtype=np.float32),
        np.linspace(0.0, 1.0, 257, dtype=np.float32),
        indexing="ij",
    )
    # Four tiles with intentionally mismatched slopes, offsets, and curvature along shared seams
    tiles = {
        (0, 0): (20.0 * xx + 10.0 * yy + 5.0 * np.sin(6.0 * yy) + 3.0).astype(np.float32),
        (1, 0): (-14.0 * xx + 18.0 * yy + 7.0 * np.cos(5.0 * yy) + 12.0).astype(np.float32),
        (0, 1): (16.0 * xx - 12.0 * yy + 4.0 * np.cos(7.0 * xx) - 6.0).astype(np.float32),
        (1, 1): (-9.0 * xx - 15.0 * yy + 6.0 * np.sin(4.0 * xx) + 19.0).astype(np.float32),
    }

    expected_center = np.float32(
        np.mean(
            [
                float(tiles[(0, 0)][-1, -1]),
                float(tiles[(1, 0)][-1, 0]),
                float(tiles[(0, 1)][0, -1]),
                float(tiles[(1, 1)][0, 0]),
            ]
        )
    )

    feathered = feather_tile_seams(tiles, blend_width=8)

    assert set(feathered.keys()) == set(tiles.keys())
    for coord, arr in feathered.items():
        assert arr.shape == (257, 257)
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        # Deep interior away from blended edges must stay untouched
        np.testing.assert_allclose(arr[20:237, 20:237], tiles[coord][20:237, 20:237], atol=0.0)

    # All 4 interior shared seams must match bitwise in float32 (max abs diff == 0.0)
    assert float(np.max(np.abs(feathered[(0, 0)][:, -1] - feathered[(1, 0)][:, 0]))) == 0.0
    assert float(np.max(np.abs(feathered[(0, 1)][:, -1] - feathered[(1, 1)][:, 0]))) == 0.0
    assert float(np.max(np.abs(feathered[(0, 0)][-1, :] - feathered[(0, 1)][0, :]))) == 0.0
    assert float(np.max(np.abs(feathered[(1, 0)][-1, :] - feathered[(1, 1)][0, :]))) == 0.0

    # Shared 4-way center corner must match the exact 4-tile average across all 4 tiles
    assert feathered[(0, 0)][-1, -1] == expected_center
    assert feathered[(1, 0)][-1, 0] == expected_center
    assert feathered[(0, 1)][0, -1] == expected_center
    assert feathered[(1, 1)][0, 0] == expected_center


def test_discover_minimap_dir_tiles_naming_dedup_and_map_filter(tmp_path: Path) -> None:
    minimap_dir = tmp_path / "Minimap"
    minimap_dir.mkdir(parents=True)

    dummy = Image.new("RGB", (16, 16), color=(64, 128, 192))
    for name in (
        "development_0_0.png",
        "development_00_00.png",  # duplicate of (0, 0) -> deduplicated
        "development_10_18.png",
        "Development_1_2.PNG",
        "otherMap_5_6.png",
        "3_4.png",
        "development_64_1.png",  # out-of-range x -> skipped
        "not_a_tile.png",
    ):
        dummy.save(minimap_dir / name, format="PNG")

    all_discovered = discover_minimap_dir_tiles(minimap_dir)
    all_keys = [(t.map_name, t.tile_x, t.tile_y) for t in all_discovered]
    assert ("development", 0, 0) in all_keys
    assert ("development", 10, 18) in all_keys
    assert ("Development", 1, 2) in all_keys
    assert ("otherMap", 5, 6) in all_keys
    assert ("Minimap", 3, 4) in all_keys
    assert len(all_discovered) == 5

    filtered = discover_minimap_dir_tiles(minimap_dir, map_name="development")
    assert sorted((t.tile_x, t.tile_y) for t in filtered) == [
        (0, 0),
        (1, 2),
        (3, 4),
        (10, 18),
    ]
    assert all(t.map_name.lower() == "development" for t in filtered)
    bare_tile = next(t for t in filtered if (t.tile_x, t.tile_y) == (3, 4))
    assert bare_tile.map_name == "development"
    assert all(t.gt_height_path is None for t in filtered)


def test_run_height_recovery_minimap_dir_whiteplate_stitch_and_exports(tmp_path: Path) -> None:
    minimap_dir = tmp_path / "development_minimaps"
    minimap_dir.mkdir(parents=True)
    out_dir = tmp_path / "out_dev"
    ckpt_path = tmp_path / "stage2_tiny.pt"

    rng = np.random.default_rng(42)
    # 2 adjacent textured tiles + 1 uniform whiteplate tile (skipped) + 1 flat mid-gray tile (pinned flat)
    for tx, ty, seed_offset in ((10, 20, 0), (11, 20, 1)):
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, 64, dtype=np.float32),
            np.linspace(0.0, 1.0, 64, dtype=np.float32),
            indexing="ij",
        )
        r = np.clip(0.35 + 0.3 * np.sin(5.0 * xx + seed_offset) + 0.1 * rng.random((64, 64)), 0.0, 1.0)
        g = np.clip(0.45 + 0.25 * np.cos(4.0 * yy + seed_offset) + 0.1 * rng.random((64, 64)), 0.0, 1.0)
        b = np.clip(0.25 + 0.2 * xx * yy + 0.1 * rng.random((64, 64)), 0.0, 1.0)
        rgb_u8 = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
        Image.fromarray(rgb_u8, mode="RGB").save(minimap_dir / f"development_{tx}_{ty}.png", format="PNG")

    whiteplate = Image.new("RGB", (64, 64), color=(255, 255, 255))
    whiteplate.save(minimap_dir / "development_12_20.png", format="PNG")

    flat_gray = Image.new("RGB", (64, 64), color=(128, 128, 128))
    flat_gray.save(minimap_dir / "development_20_20.png", format="PNG")

    torch.manual_seed(77)
    model_cfg = IntrinsicDecompConfig(in_channels=3, base_channels=8, levels=2)
    model = IntrinsicDecompUNet(model_cfg)
    ckpt_payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config": {
            "in_channels": 3,
            "base_channels": 8,
            "levels": 2,
        },
        "epoch": 1,
        "global_step": 1,
        "model_state": model.state_dict(),
        "ema_state": model.state_dict(),
    }
    atomic_torch_save(ckpt_payload, ckpt_path)

    summary = run_height_recovery(
        stage2_ckpt=ckpt_path,
        out_dir=out_dir,
        minimap_dir=minimap_dir,
        map_name="development",
        skip_whiteplates=True,
        stitch=True,
        preview_limit=1,
        device="cpu",
        batch_size=2,
    )

    assert summary["tile_count"] == 3
    assert summary["gt_tile_count"] == 0
    assert summary["skipped_whiteplates"] == 1
    assert summary["halo_px"] == 64
    assert summary["stitched"] is True
    assert summary["seam_feathered"] is True
    assert summary["preview_count"] == 1
    assert not (out_dir / "development" / "12_20").exists()

    preview_found = 0
    loaded_heights: dict[tuple[int, int], np.ndarray] = {}
    for tx, ty in ((10, 20), (11, 20), (20, 20)):
        tile_out = out_dir / "development" / f"{tx:02d}_{ty:02d}"
        for fname in (
            "h_mcvt_pred.npy",
            "n_mcnr_pred.npy",
            "wdl_outer_17.npy",
            "wdl_inner_16.npy",
            "a_albedo_pred.png",
            "s_shade_pred.png",
            "i_input.png",
            "meta.json",
        ):
            assert (tile_out / fname).is_file(), f"Missing {fname} in {tile_out}"

        h_arr = np.load(tile_out / "h_mcvt_pred.npy")
        n_arr = np.load(tile_out / "n_mcnr_pred.npy")
        assert h_arr.shape == (257, 257) and h_arr.dtype == np.float32
        assert n_arr.shape == (257, 257, 3) and n_arr.dtype == np.float32
        loaded_heights[(tx, ty)] = h_arr

        with Image.open(tile_out / "a_albedo_pred.png") as img_a:
            assert img_a.size == (256, 256) and img_a.mode == "RGB"
        with Image.open(tile_out / "s_shade_pred.png") as img_s:
            assert img_s.size == (256, 256) and img_s.mode == "L"
        with Image.open(tile_out / "i_input.png") as img_i:
            assert img_i.size == (256, 256) and img_i.mode == "RGB"

        meta = json.loads((tile_out / "meta.json").read_text(encoding="utf-8"))
        assert meta["map"] == "development"
        assert meta["tile_x"] == tx
        assert meta["tile_y"] == ty
        assert Path(meta["source_minimap"]).name == f"development_{tx}_{ty}.png"

        if (tile_out / "height_preview.png").is_file():
            preview_found += 1

    assert preview_found == 1

    # Flat isolated mid-gray tile (20, 20) must be pinned to zero height and (0, 0, 1) normal
    np.testing.assert_array_equal(loaded_heights[(20, 20)], np.zeros((257, 257), dtype=np.float32))
    flat_n = np.load(out_dir / "development" / "20_20" / "n_mcnr_pred.npy")
    expected_up = np.zeros((257, 257, 3), dtype=np.float32)
    expected_up[..., 2] = 1.0
    np.testing.assert_array_equal(flat_n, expected_up)

    # Stitched + feathered seam between (10, 20) and (11, 20) must be exact 0.0 diff
    seam_diff = float(np.max(np.abs(loaded_heights[(10, 20)][:, -1] - loaded_heights[(11, 20)][:, 0])))
    assert seam_diff == 0.0


def test_assemble_halo_input_stitches_all_8_neighbors_and_reflects_missing(tmp_path: Path) -> None:
    halo = 32
    rows = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None], (256, 256))
    cols = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :], (256, 256))

    tile_arrays: dict[tuple[int, int], np.ndarray] = {}
    neighbor_lookup: dict[tuple[str, int, int], Path] = {}

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tx, ty = 10 + dx, 20 + dy
            tag = ((dy + 1) * 3 + (dx + 1) + 1) * 25
            rgb_u8 = np.stack([np.full((256, 256), tag, dtype=np.uint8), rows, cols], axis=-1)
            path = tmp_path / f"development_{tx}_{ty}.png"
            Image.fromarray(rgb_u8, mode="RGB").save(path, format="PNG")
            tile_arrays[(dx, dy)] = rgb_u8.astype(np.float32) / 255.0
            neighbor_lookup[("development", tx, ty)] = path

    center_rgb = tile_arrays[(0, 0)]
    center_tile = InferenceTile(
        tile_id="Development/10_20",
        map_name="Development",
        tile_x=10,
        tile_y=20,
        tile_dir=tmp_path,
        input_path=neighbor_lookup[("development", 10, 20)],
        gt_height_path=None,
    )

    # halo == 0 returns unpadded center tile directly
    no_halo = assemble_halo_input(center_rgb, center_tile, neighbor_lookup, halo=0)
    assert no_halo.shape == (256, 256, 3)
    np.testing.assert_array_equal(no_halo, center_rgb)

    # Full 8-neighbor stitching checks exact orientation of all 4 edges and 4 corners
    full_canvas = assemble_halo_input(center_rgb, center_tile, neighbor_lookup, halo=halo)
    assert full_canvas.shape == (256 + 2 * halo, 256 + 2 * halo, 3)
    assert full_canvas.dtype == np.float32

    np.testing.assert_allclose(full_canvas[halo : halo + 256, halo : halo + 256], center_rgb)
    # 4 cardinal edges
    np.testing.assert_allclose(full_canvas[halo : halo + 256, 0:halo], tile_arrays[(-1, 0)][:, 256 - halo : 256])
    np.testing.assert_allclose(
        full_canvas[halo : halo + 256, halo + 256 : 256 + 2 * halo], tile_arrays[(1, 0)][:, 0:halo]
    )
    np.testing.assert_allclose(full_canvas[0:halo, halo : halo + 256], tile_arrays[(0, -1)][256 - halo : 256, :])
    np.testing.assert_allclose(
        full_canvas[halo + 256 : 256 + 2 * halo, halo : halo + 256], tile_arrays[(0, 1)][0:halo, :]
    )
    # 4 diagonal corners
    np.testing.assert_allclose(
        full_canvas[0:halo, 0:halo], tile_arrays[(-1, -1)][256 - halo : 256, 256 - halo : 256]
    )
    np.testing.assert_allclose(
        full_canvas[0:halo, halo + 256 : 256 + 2 * halo], tile_arrays[(1, -1)][256 - halo : 256, 0:halo]
    )
    np.testing.assert_allclose(
        full_canvas[halo + 256 : 256 + 2 * halo, 0:halo], tile_arrays[(-1, 1)][0:halo, 256 - halo : 256]
    )
    np.testing.assert_allclose(
        full_canvas[halo + 256 : 256 + 2 * halo, halo + 256 : 256 + 2 * halo],
        tile_arrays[(1, 1)][0:halo, 0:halo],
    )

    # Missing neighbors must fall back to reflect padding of center_rgb
    partial_lookup = dict(neighbor_lookup)
    del partial_lookup[("development", 11, 20)]  # missing right edge
    del partial_lookup[("development", 9, 19)]  # missing top-left corner
    reflected_expected = np.pad(center_rgb, ((halo, halo), (halo, halo), (0, 0)), mode="reflect")
    partial_canvas = assemble_halo_input(center_rgb, center_tile, partial_lookup, halo=halo)

    np.testing.assert_allclose(
        partial_canvas[halo : halo + 256, halo + 256 : 256 + 2 * halo],
        reflected_expected[halo : halo + 256, halo + 256 : 256 + 2 * halo],
    )
    np.testing.assert_allclose(partial_canvas[0:halo, 0:halo], reflected_expected[0:halo, 0:halo])
    # Present neighbor (left edge) still stitched
    np.testing.assert_allclose(partial_canvas[halo : halo + 256, 0:halo], tile_arrays[(-1, 0)][:, 256 - halo : 256])


def test_run_height_recovery_minimap_dir_halo_32_adjacent_pair(tmp_path: Path) -> None:
    minimap_dir = tmp_path / "minimap_halo"
    minimap_dir.mkdir(parents=True)
    out_dir = tmp_path / "out_halo"
    ckpt_path = tmp_path / "stage2_4level.pt"

    rng = np.random.default_rng(99)
    for tx, ty, phase in ((4, 7, 0.0), (5, 7, 1.2)):
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, 256, dtype=np.float32),
            np.linspace(0.0, 1.0, 256, dtype=np.float32),
            indexing="ij",
        )
        r = np.clip(0.4 + 0.25 * np.sin(4.0 * xx + phase) + 0.05 * rng.random((256, 256)), 0.0, 1.0)
        g = np.clip(0.5 + 0.2 * np.cos(3.0 * yy + phase) + 0.05 * rng.random((256, 256)), 0.0, 1.0)
        b = np.clip(0.3 + 0.2 * xx * yy + 0.05 * rng.random((256, 256)), 0.0, 1.0)
        rgb_u8 = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
        Image.fromarray(rgb_u8, mode="RGB").save(minimap_dir / f"development_{tx}_{ty}.png", format="PNG")

    torch.manual_seed(321)
    model_cfg = IntrinsicDecompConfig(in_channels=3, base_channels=8, levels=4)
    model = IntrinsicDecompUNet(model_cfg)
    atomic_torch_save(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "config": {"in_channels": 3, "base_channels": 8, "levels": 4},
            "epoch": 1,
            "global_step": 1,
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
        },
        ckpt_path,
    )

    with pytest.raises(ValueError, match="multiple of 16"):
        run_height_recovery(
            stage2_ckpt=ckpt_path,
            out_dir=out_dir,
            minimap_dir=minimap_dir,
            halo=10,
            device="cpu",
        )

    summary = run_height_recovery(
        stage2_ckpt=ckpt_path,
        out_dir=out_dir,
        minimap_dir=minimap_dir,
        map_name="development",
        halo=32,
        device="cpu",
        batch_size=2,
    )

    assert summary["halo_px"] == 32
    assert summary["tile_count"] == 2
    saved_summary = json.loads((out_dir / "height_recovery_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["halo_px"] == 32

    for tx, ty in ((4, 7), (5, 7)):
        tile_out = out_dir / "development" / f"{tx:02d}_{ty:02d}"
        n_arr = np.load(tile_out / "n_mcnr_pred.npy")
        assert n_arr.shape == (257, 257, 3)
        assert n_arr.dtype == np.float32
        assert np.all(np.isfinite(n_arr))

        with Image.open(tile_out / "a_albedo_pred.png") as img_a:
            assert img_a.size == (256, 256)
            assert img_a.mode == "RGB"
