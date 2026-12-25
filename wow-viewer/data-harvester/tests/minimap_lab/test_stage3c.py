"""Comprehensive unit & end-to-end tests for Stage 3C Multi-Signal Terrain Refiner."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from minimap_lab.dataset import CurationFilter
from minimap_lab.height_recovery import WOW_TILE_SIZE_YARDS, extract_wdl_grids
from minimap_lab.stage3c.dataset import (
    Stage3CDataset,
    apply_d4_to_sample,
    compute_central_diff_normals_257,
    compute_height_gradients_2d,
    discover_stage3c_tiles,
    expand_wdl_float,
    resample_257_to_256_align_corners,
    simulate_donor_patches,
    smooth_wdl_grid,
    split_stage3c_tiles,
)
from minimap_lab.stage3c.losses import (
    Stage3CLossConfig,
    compute_stage3c_generator_losses,
    compute_stage3c_metrics,
    feature_matching_loss,
    hinge_d_loss,
    hinge_g_loss,
)
from minimap_lab.stage3c.model import (
    TerrainGeometryDiscriminator,
    TerrainRefinerConfig,
    TerrainRefinerUNet,
    assemble_height_257,
    compute_adt_4facet_normals,
    extract_geometry_features,
    render_4facet_hillshades,
    render_4facet_per_facet_hillshades,
)
from minimap_lab.stage3c.trainer import (
    Stage3CTrainConfig,
    _select_stratified_gallery_ids,
    train_stage3c,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import minimap_lab_stage3c_infer as stage3c_infer  # noqa: E402
import minimap_lab_stage3c_train as stage3c_train_cli  # noqa: E402


def _write_stage3c_synthetic_tile(
    root: Path,
    map_name: str,
    tile_x: int,
    tile_y: int,
    seed: int,
    include_wdl_and_mprr: bool = True,
    include_curation: bool = False,
    height_offset: float = 120.0,
) -> Path:
    rng = np.random.default_rng(seed)
    tile_dir = root / map_name / f"{tile_x:02d}_{tile_y:02d}"
    tile_dir.mkdir(parents=True, exist_ok=True)

    # Smooth terrain + steep cliff ridge + explicit inner diamond micro-relief
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, 257, dtype=np.float32),
        np.linspace(0.0, 1.0, 257, dtype=np.float32),
        indexing="ij",
    )
    phase = float(seed % 11) * 0.25
    cliff = 45.0 * np.tanh((xx - 0.52 + 0.08 * np.sin(2.0 * np.pi * yy + phase)) * 18.0)
    hills = 18.0 * np.sin(2.0 * np.pi * xx + phase) * np.cos(2.0 * np.pi * yy)
    h_257 = (height_offset + cliff + hills).astype(np.float32)

    # Add realistic inner diamond micro-relief on odd/odd vertices
    h_257[1::2, 1::2] += rng.normal(0.0, 0.45, size=(128, 128)).astype(np.float32)
    np.save(tile_dir / "h_mcvt.npy", h_257)

    normals_257 = compute_central_diff_normals_257(h_257)
    np.save(tile_dir / "n_mcnr.npy", normals_257)

    # Shaded RGB minimap
    shade = np.clip(0.35 + 0.65 * normals_257[:256, :256, 2], 0.0, 1.0)
    rgb = np.stack(
        [
            np.clip(0.55 * shade + 0.15 * xx[:256, :256], 0.0, 1.0),
            np.clip(0.62 * shade + 0.10 * yy[:256, :256], 0.0, 1.0),
            np.clip(0.42 * shade + 0.12 * (1.0 - xx[:256, :256]), 0.0, 1.0),
        ],
        axis=-1,
    )
    Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(
        tile_dir / "i_real.png"
    )
    Image.fromarray(np.clip(rgb * 245.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(
        tile_dir / "i_clean.png"
    )

    if include_wdl_and_mprr:
        o17, i16 = extract_wdl_grids(h_257)
        wdl_257 = expand_wdl_float(o17, i16)
        np.save(tile_dir / "h_wdl_257.npy", wdl_257)

        n_256 = 0.25 * (
            normals_257[:-1, :-1] + normals_257[:-1, 1:] + normals_257[1:, :-1] + normals_257[1:, 1:]
        )
        steep = (n_256[..., 2] < 0.6018).astype(np.float32)
        walkable = (n_256[..., 2] >= 0.6018).astype(np.float32)
        liquid = np.zeros((256, 256), dtype=np.float32)
        obj = np.zeros((256, 256), dtype=np.float32)
        mprr = np.stack([steep, walkable, liquid, obj], axis=-1)
        np.save(tile_dir / "mprr_masks_256.npy", mprr)

    meta: dict = {
        "map": map_name,
        "tile_x": tile_x,
        "tile_y": tile_y,
        "height_stats": {
            "min": float(np.min(h_257)),
            "max": float(np.max(h_257)),
            "mean": float(np.mean(h_257)),
        },
    }
    if include_curation:
        meta["curation"] = {
            "water_fraction": 0.05,
            "is_whiteplate": False,
            "untextured_chunk_fraction": 0.0,
            "height_range": float(np.max(h_257) - np.min(h_257)),
            "flat_chunk_fraction": 0.0,
            "shade_std": 0.08,
        }
    (tile_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tile_dir


def test_terrain_refiner_unet_shapes_256_and_halo_384() -> None:
    cfg = TerrainRefinerConfig(in_channels=13, base_channels=16, levels=4)
    model = TerrainRefinerUNet(cfg)

    x_256 = torch.randn(2, 13, 256, 256)
    x_256[:, 6:7] = 1.0  # has_wdl active
    out_256 = model(x_256)
    assert out_256["outer_129"].shape == (2, 1, 129, 129)
    assert out_256["inner_dev_128"].shape == (2, 1, 128, 128)
    assert out_256["height_257"].shape == (2, 1, 257, 257)
    assert out_256["normal_256"].shape == (2, 3, 256, 256)
    assert torch.all(out_256["normal_256"][:, 2] > 0.0)
    assert float(out_256["inner_dev_128"].abs().max().item()) <= cfg.max_inner_dev_yards + 1e-4

    # Halo-padded 384x384 (halo=64)
    x_384 = torch.randn(1, 13, 384, 384)
    out_384 = model(x_384)
    assert out_384["outer_129"].shape == (1, 1, 193, 193)
    assert out_384["inner_dev_128"].shape == (1, 1, 192, 192)
    assert out_384["height_257"].shape == (1, 1, 385, 385)
    assert out_384["normal_256"].shape == (1, 3, 384, 384)

    # Cropping center from 384 matches assemble_height_257 bitwise
    cropped_outer = out_384["outer_129"][:, :, 32 : 32 + 129, 32 : 32 + 129]
    cropped_inner = out_384["inner_dev_128"][:, :, 32 : 32 + 128, 32 : 32 + 128]
    rebuilt_257 = assemble_height_257(cropped_outer, cropped_inner)
    direct_crop_257 = out_384["height_257"][:, :, 64 : 64 + 257, 64 : 64 + 257]
    assert torch.allclose(rebuilt_257, direct_crop_257, atol=1e-6)


def test_replicate_padding_has_no_corner_artifact_on_flat_constant_input() -> None:
    torch.manual_seed(7)
    cfg = TerrainRefinerConfig(in_channels=13, base_channels=48, levels=4)
    model = TerrainRefinerUNet(cfg)
    model.eval()

    x = torch.zeros(1, 13, 256, 256, dtype=torch.float32)
    x[:, 0] = 0.08
    x[:, 1] = 0.16
    x[:, 2] = 0.34
    x[:, 3] = -2.0  # wdl_norm = -200 yd flat ocean
    x[:, 6] = 1.0  # wdl_mask active
    x[:, 9] = 1.0  # liquid_mask active

    with torch.no_grad():
        out = model(x)

    # Normalized outer_delta and inner_dev_128 must be spatially uniform (< 1e-4), and outer_129
    # (scaled by 100 yd) must have zero corner spike (< 1e-3 yd vs > 100 yd with zero-padding).
    for key, tol in (("outer_delta", 1e-4), ("inner_dev_128", 1e-4), ("outer_129", 1e-3)):
        arr = out[key][0, 0]
        corner = arr[:16, :16]
        center_val = arr[arr.shape[0] // 2, arr.shape[1] // 2]
        corner_std = float(corner.std().item())
        max_corner_minus_center = float((corner - center_val).abs().max().item())
        assert corner_std < tol, f"{key} corner_std={corner_std}"
        assert max_corner_minus_center < tol, (
            f"{key} max_corner_minus_center={max_corner_minus_center}"
        )


def test_4facet_normals_and_hillshades_differentiable_into_outer_and_inner() -> None:
    torch.manual_seed(11)
    outer = (torch.randn(2, 1, 17, 17, dtype=torch.float32) * 5.0).requires_grad_(True)
    inner = (torch.randn(2, 1, 16, 16, dtype=torch.float32) * 0.8).requires_grad_(True)

    normals = compute_adt_4facet_normals(outer, inner)
    assert normals.shape == (2, 4, 3, 16, 16)
    norms = torch.linalg.norm(normals, dim=2)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert torch.all(normals[:, :, 2] > 0.0)

    # DC shift invariance (float32 subtraction precision after +321.5 shift)
    normals_shifted = compute_adt_4facet_normals(outer + 321.5, inner)
    assert torch.allclose(normals, normals_shifted, atol=2e-4)

    hs_pf = render_4facet_per_facet_hillshades(normals)
    assert hs_pf.shape == (2, 4, 4, 16, 16)
    assert float(hs_pf.min().item()) >= 0.0
    assert float(hs_pf.max().item()) <= 1.0

    hs4 = render_4facet_hillshades(normals)
    assert hs4.shape == (2, 4, 16, 16)
    assert torch.allclose(hs4, hs_pf.mean(dim=1), atol=1e-6)

    loss = (hs4.pow(2).mean() + hs_pf.mean() + normals[:, :, 0].pow(2).mean())
    loss.backward()
    assert outer.grad is not None and torch.isfinite(outer.grad).all()
    assert inner.grad is not None and torch.isfinite(inner.grad).all()
    assert float(outer.grad.abs().max().item()) > 1e-4
    assert float(inner.grad.abs().max().item()) > 1e-4


def test_geometry_discriminator_and_hinge_losses() -> None:
    disc = TerrainGeometryDiscriminator(in_channels=6, base_channels=16)
    real_outer = torch.randn(2, 1, 129, 129) * 15.0
    real_inner = torch.randn(2, 1, 128, 128) * 0.5
    fake_outer = torch.randn(2, 1, 129, 129) * 15.0
    fake_inner = torch.randn(2, 1, 128, 128) * 0.5

    real_geom = extract_geometry_features(real_outer, real_inner)
    fake_geom = extract_geometry_features(fake_outer, fake_inner)
    assert real_geom.shape == (2, 6, 128, 128)

    # Geometry features must be strictly invariant to global DC elevation offset
    shifted_geom = extract_geometry_features(real_outer + 543.21, real_inner)
    assert torch.allclose(real_geom, shifted_geom, atol=1e-4)

    disc.eval()
    real_logits, real_feats = disc(real_geom, return_features=True)
    fake_logits, fake_feats = disc(fake_geom, return_features=True)
    assert real_logits.shape == (2, 1, 16, 16)
    assert len(real_feats) == 4 and len(fake_feats) == 4
    assert torch.allclose(disc(real_geom), real_logits, atol=1e-6)

    d_loss = hinge_d_loss(real_logits, fake_logits)
    g_loss = hinge_g_loss(fake_logits)
    fm_loss = feature_matching_loss(real_feats, fake_feats)
    assert torch.isfinite(d_loss)
    assert torch.isfinite(g_loss)
    assert torch.isfinite(fm_loss) and float(fm_loss.item()) >= 0.0


def test_stage3c_dataset_d4_consistency_and_modality_dropout(tmp_path: Path) -> None:
    # Mix tiles with and without precomputed WDL+MPRR and curation blocks
    _write_stage3c_synthetic_tile(
        tmp_path / "data", "development", 29, 41, seed=1, include_wdl_and_mprr=True, include_curation=False
    )
    _write_stage3c_synthetic_tile(
        tmp_path / "data", "Azeroth", 10, 20, seed=2, include_wdl_and_mprr=False, include_curation=True
    )

    tiles = discover_stage3c_tiles([tmp_path / "data"])
    assert len(tiles) == 2

    val_ds = Stage3CDataset(tiles, is_train=False, d4_augment=False)
    sample = val_ds[0]
    assert sample["input"].shape == (13, 256, 256)
    assert sample["gt_outer_129"].shape == (1, 129, 129)
    assert sample["gt_inner_dev_128"].shape == (1, 128, 128)
    assert sample["gt_height_257"].shape == (1, 257, 257)
    assert sample["gt_normal_256"].shape == (3, 256, 256)
    assert sample["gt_wdl_outer_17"].shape == (1, 17, 17)
    assert sample["gt_steep_128"].shape == (1, 128, 128)
    assert sample["gt_walkable_128"].shape == (1, 128, 128)

    # Verify exact 8-way D4 dihedral gradient & normal transform against finite differences!
    # Both ch 3 (wdl_norm) and ch 4..5 (wdl_grad) come from 2-pass smoothed WDL.
    if tiles[0].wdl_path is not None:
        wdl_raw_257 = np.load(tiles[0].wdl_path).astype(np.float32)
    else:
        h_full = np.load(tiles[0].height_path).astype(np.float32)
        o17, i16 = extract_wdl_grids(h_full)
        wdl_raw_257 = expand_wdl_float(o17, i16)
    wdl_smooth_256 = torch.from_numpy(
        resample_257_to_256_align_corners(
            smooth_wdl_grid(wdl_raw_257 - float(sample["z_ref"].item()), passes=2)
        )
    )
    pixel_ds = WOW_TILE_SIZE_YARDS / 255.0
    for flip_c in (False, True):
        for rot_k in range(4):
            aug = apply_d4_to_sample(sample, flip_c=flip_c, rot_k=rot_k)
            wdl_rot = torch.flip(wdl_smooth_256, dims=(-1,)) if flip_c else wdl_smooth_256
            if rot_k % 4 > 0:
                wdl_rot = torch.rot90(wdl_rot, k=rot_k % 4, dims=(-2, -1))
            gr_expected, gc_expected = compute_height_gradients_2d(
                wdl_rot.numpy(), pixel_spacing_yards=pixel_ds
            )
            gr_aug = aug["input"][4].numpy()
            gc_aug = aug["input"][5].numpy()
            # Interior pixels should match exact finite-difference gradients
            assert np.allclose(gr_aug[4:-4, 4:-4], gr_expected[4:-4, 4:-4], atol=1e-4)
            assert np.allclose(gc_aug[4:-4, 4:-4], gc_expected[4:-4, 4:-4], atol=1e-4)

            # Normals (nx, ny, nz) must remain unit-length with nz > 0 and match rotated height normals
            n_aug = aug["gt_normal_256"].numpy()
            n_norms = np.linalg.norm(n_aug, axis=0)
            assert np.allclose(n_norms, 1.0, atol=1e-4)
            assert float(np.min(n_aug[2])) > 0.0
            rot_h_257 = aug["gt_height_257"][0].numpy()
            n_from_h_257 = compute_central_diff_normals_257(rot_h_257)
            n_from_h_256 = 0.25 * (
                n_from_h_257[:-1, :-1]
                + n_from_h_257[:-1, 1:]
                + n_from_h_257[1:, :-1]
                + n_from_h_257[1:, 1:]
            )
            n_from_h_256 /= np.maximum(np.linalg.norm(n_from_h_256, axis=-1, keepdims=True), 1e-6)
            assert np.allclose(
                n_aug[:, 4:-4, 4:-4],
                n_from_h_256.transpose(2, 0, 1)[:, 4:-4, 4:-4],
                atol=1e-4,
            )

    # Verify modality dropout actually exercises WDL drop, MPRR drop, and donor activation
    torch.manual_seed(123)
    train_ds = Stage3CDataset(
        tiles,
        is_train=True,
        wdl_drop_prob=0.5,
        mprr_drop_prob=0.5,
        donor_drop_prob=0.5,
        d4_augment=True,
    )
    saw_wdl_dropped = False
    saw_mprr_dropped = False
    saw_donor_active = False
    for _ in range(30):
        s = train_ds[0]
        if float(s["has_wdl"].item()) == 0.0:
            saw_wdl_dropped = True
            assert float(s["input"][3:7].abs().max().item()) == 0.0
        if float(s["input"][7:11].abs().max().item()) == 0.0:
            saw_mprr_dropped = True
        if float(s["input"][12].max().item()) > 0.5:
            saw_donor_active = True
    assert saw_wdl_dropped
    assert saw_mprr_dropped
    assert saw_donor_active


def test_loose_export_curation_filters_stubs_and_keeps_sculpted_tiles(tmp_path: Path) -> None:
    root = tmp_path / "loose"
    # 1. Valid sculpted tile with a single-row border weld spike (must be KEPT)
    good_dir = _write_stage3c_synthetic_tile(
        root, "development", 29, 41, seed=1, include_wdl_and_mprr=True, include_curation=False
    )
    h_good = np.load(good_dir / "h_mcvt.npy")
    h_good[0, :] += 250.0  # border weld spike
    np.save(good_dir / "h_mcvt.npy", h_good)

    # 2. Whiteplate stub (must be DROPPED)
    wp_dir = _write_stage3c_synthetic_tile(
        root, "development", 17, 33, seed=2, include_wdl_and_mprr=True, include_curation=False
    )
    Image.fromarray(np.full((256, 256, 3), 252, dtype=np.uint8), mode="RGB").save(
        wp_dir / "i_real.png"
    )

    # 3. Blackplate stub (must be DROPPED)
    bp_dir = _write_stage3c_synthetic_tile(
        root, "development", 17, 35, seed=3, include_wdl_and_mprr=True, include_curation=False
    )
    Image.fromarray(np.full((256, 256, 3), 5, dtype=np.uint8), mode="RGB").save(
        bp_dir / "i_real.png"
    )

    # 4. Dead-flat void tile with huge border spike (must be DROPPED)
    flat_dir = _write_stage3c_synthetic_tile(
        root, "development", 17, 34, seed=4, include_wdl_and_mprr=True, include_curation=False
    )
    h_flat = np.full((257, 257), 100.0, dtype=np.float32)
    h_flat[0, 0] = 600.0
    np.save(flat_dir / "h_mcvt.npy", h_flat)

    # 5. Solid-blue ocean minimap even when meta.json says curation.accepted=true (like Northrend/15_12!)
    ocean_dir = _write_stage3c_synthetic_tile(
        root, "Northrend", 15, 12, seed=5, include_wdl_and_mprr=False, include_curation=True
    )
    ocean_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    ocean_rgb[..., 0] = 30
    ocean_rgb[..., 1] = 56
    ocean_rgb[..., 2] = 94
    Image.fromarray(ocean_rgb, mode="RGB").save(ocean_dir / "i_real.png")

    stats: dict[str, int] = {}
    kept = discover_stage3c_tiles([root], curation=CurationFilter(enabled=True), curation_stats=stats)
    assert [t.tile_id for t in kept] == ["development/29_41"]
    assert stats["kept"] == 1
    assert stats["dropped"] == 4
    assert stats["blank_minimap"] >= 3


def test_stage3c_losses_and_metrics_finite(tmp_path: Path) -> None:
    _write_stage3c_synthetic_tile(tmp_path / "d", "development", 29, 41, seed=5)
    tiles = discover_stage3c_tiles([tmp_path / "d"])
    ds = Stage3CDataset(tiles, is_train=False)
    sample = ds[0]
    batch = {
        k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
        for k, v in sample.items()
    }

    model = TerrainRefinerUNet(TerrainRefinerConfig(in_channels=13, base_channels=8, levels=2))
    disc = TerrainGeometryDiscriminator(in_channels=6, base_channels=8)
    preds = model(batch["input"])
    real_geom = extract_geometry_features(batch["gt_outer_129"], batch["gt_inner_dev_128"])
    fake_geom = extract_geometry_features(preds["outer_129"], preds["inner_dev_128"])
    _, real_feats = disc(real_geom, return_features=True)
    fake_logits, fake_feats = disc(fake_geom, return_features=True)
    losses = compute_stage3c_generator_losses(
        preds,
        batch,
        Stage3CLossConfig(),
        fake_logits=fake_logits,
        real_feats=[f.detach() for f in real_feats],
        fake_feats=fake_feats,
        use_adv=True,
    )
    for expected_key in ("total", "mesh_normal", "hillshade", "fm", "adv"):
        assert expected_key in losses
    for name, val in losses.items():
        assert torch.isfinite(val), f"Non-finite loss {name}: {val}"

    metrics = compute_stage3c_metrics(preds, batch)
    for name in (
        "height_mae_yd",
        "height_corr",
        "slope_corr",
        "inner_dev_ratio",
        "hillshade_corr",
        "steep_recall",
    ):
        assert math.isfinite(metrics[name]), f"Non-finite metric {name}: {metrics[name]}"


def test_stage3c_train_checkpoint_resume_and_preview(tmp_path: Path) -> None:
    data_root = tmp_path / "corpus"
    for idx in range(4):
        _write_stage3c_synthetic_tile(
            data_root,
            map_name="development" if idx < 2 else "Azeroth",
            tile_x=20 + idx,
            tile_y=30,
            seed=100 + idx,
            include_wdl_and_mprr=(idx < 2),
            include_curation=(idx >= 2),
        )

    # Confirm stratified split places held-out val tiles from both maps
    all_tiles = discover_stage3c_tiles([data_root])
    tr_tiles, va_tiles = split_stage3c_tiles(all_tiles, val_fraction=0.5)
    assert len(tr_tiles) == 2 and len(va_tiles) == 2
    assert {t.map_name for t in va_tiles} == {"development", "Azeroth"}
    gallery_ids = _select_stratified_gallery_ids(va_tiles, gallery_size=2)
    assert {tid.split("/")[0] for tid in gallery_ids} == {"development", "Azeroth"}

    run_dir = tmp_path / "run_stage3c"
    cfg = Stage3CTrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        epochs=2,
        batch_size=2,
        lr=1e-3,
        d_lr=5e-4,
        warmup_epochs=1,
        base_channels=8,
        levels=2,
        disc_base_channels=8,
        val_fraction=0.5,
        val_every=1,
        save_every=2,
        gallery_size=2,
        device="cpu",
        no_amp=True,
        loss_config={
            **Stage3CLossConfig(w_adv=0.01, adv_start_epoch=2).__dict__,
        },
    )
    res1 = train_stage3c(cfg)
    assert res1["final_epoch"] == 2
    assert res1["global_step"] > 0
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "epoch_0002.pt").is_file()
    preview_2 = run_dir / "val_previews" / "epoch_0002.png"
    assert preview_2.is_file()
    with Image.open(preview_2) as img:
        assert img.size[0] == 256 * 4

    for key in (
        "height_mae_yd",
        "height_corr",
        "slope_corr",
        "inner_dev_ratio",
        "hillshade_corr",
        "steep_recall",
    ):
        assert math.isfinite(res1["last_val_metrics"][key])

    # Resume with --resume auto to epoch 3
    cfg_resume = Stage3CTrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        epochs=3,
        batch_size=2,
        lr=1e-3,
        d_lr=5e-4,
        warmup_epochs=1,
        base_channels=8,
        levels=2,
        disc_base_channels=8,
        val_fraction=0.5,
        val_every=1,
        save_every=2,
        gallery_size=2,
        device="cpu",
        no_amp=True,
        loss_config={
            **Stage3CLossConfig(w_adv=0.01, adv_start_epoch=2).__dict__,
        },
    )
    res2 = train_stage3c(cfg_resume, resume="auto")
    assert res2["final_epoch"] == 3
    assert res2["global_step"] > res1["global_step"]
    assert (run_dir / "val_previews" / "epoch_0003.png").is_file()


def test_stage3c_infer_halo32_and_zero_seam_diff(tmp_path: Path) -> None:
    guide_root = tmp_path / "guide_pack"
    # Create 2 horizontally adjacent tiles (30, 40) and (31, 40)
    _write_stage3c_synthetic_tile(
        guide_root, "development", 30, 40, seed=10, include_wdl_and_mprr=True, height_offset=100.0
    )
    _write_stage3c_synthetic_tile(
        guide_root, "development", 31, 40, seed=11, include_wdl_and_mprr=True, height_offset=105.0
    )

    # Save a lightweight Stage 3C checkpoint
    ckpt_path = tmp_path / "stage3c_tiny.pt"
    model_cfg = TerrainRefinerConfig(in_channels=13, base_channels=8, levels=2)
    model = TerrainRefinerUNet(model_cfg)
    torch.save(
        {
            "stage": "stage3c",
            "config": {
                "in_channels": 13,
                "base_channels": 8,
                "levels": 2,
                "height_norm_yards": 100.0,
                "max_inner_dev_yards": 6.0,
            },
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "pred_out"
    summary = stage3c_infer.run_stage3c_inference(
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        guide_pack_dir=guide_root,
        halo=32,
        batch_size=2,
        device="cpu",
        no_amp=True,
        stitch=True,
        seam_feather=True,
        preview_limit=1,
    )
    assert summary["tile_count"] == 2
    assert summary["halo_px"] == 32
    assert summary["stitched"] is True

    t0_dir = out_dir / "development" / "30_40"
    t1_dir = out_dir / "development" / "31_40"
    for td in (t0_dir, t1_dir):
        assert (td / "h_mcvt_pred.npy").is_file()
        assert (td / "n_mcnr_pred.npy").is_file()
        assert (td / "wdl_outer_17.npy").is_file()
        assert (td / "wdl_inner_16.npy").is_file()
        assert (td / "a_albedo_pred.png").is_file()
        assert (td / "i_input.png").is_file()
        assert (td / "meta.json").is_file()

    h0 = np.load(t0_dir / "h_mcvt_pred.npy")
    h1 = np.load(t1_dir / "h_mcvt_pred.npy")
    n0 = np.load(t0_dir / "n_mcnr_pred.npy")
    assert h0.shape == (257, 257) and h0.dtype == np.float32
    assert h1.shape == (257, 257) and h1.dtype == np.float32
    assert n0.shape == (257, 257, 3) and n0.dtype == np.float32
    assert np.all(np.isfinite(h0)) and np.all(np.isfinite(n0))

    # Bitwise zero seam diff across shared border (right edge of 30_40 == left edge of 31_40)
    max_seam_diff = float(np.max(np.abs(h0[:, -1] - h1[:, 0])))
    assert max_seam_diff == 0.0


def test_donor_prior_shortcut_tracks_donor_and_matches_baseline_without_donor() -> None:
    torch.manual_seed(21)
    cfg = TerrainRefinerConfig(in_channels=13, base_channels=16, levels=4, height_norm_yards=100.0)
    model = TerrainRefinerUNet(cfg)
    model.eval()

    x_base = torch.zeros(1, 13, 256, 256, dtype=torch.float32)
    x_base[:, 0] = 0.25
    x_base[:, 1] = 0.45
    x_base[:, 2] = 0.20
    x_base[:, 3] = 0.30  # wdl_norm = +30 yd
    x_base[:, 6] = 1.0  # has_wdl = 1
    x_base[:, 11] = 0.0
    x_base[:, 12] = 0.0  # donor_mask = 0

    with torch.no_grad():
        out_no_donor = model(x_base)

    # When donor_mask == 0, base_outer is strictly wdl_base (matches exact formula)
    expected_no_donor = (0.30 + out_no_donor["outer_delta"]) * 100.0
    assert torch.allclose(out_no_donor["outer_129"], expected_no_donor, atol=1e-5)

    # When donor_mask == 1 with a shifted donor height (+1.75 => +175 yd), outer_129 directly
    # anchors on donor_outer_norm without corner artifacts.
    x_donor = x_base.clone()
    x_donor[:, 11] = 1.75
    x_donor[:, 12] = 1.0
    with torch.no_grad():
        out_donor = model(x_donor)

    expected_donor = (1.75 + out_donor["outer_delta"]) * 100.0
    assert torch.allclose(out_donor["outer_129"], expected_donor, atol=1e-5)

    # Verify zero corner artifact on constant donor input (within float32 FMA tolerance)
    arr = out_donor["outer_129"][0, 0]
    center_val = arr[64, 64]
    assert float((arr[:16, :16] - center_val).abs().max().item()) < 1e-2
    assert float(arr[:16, :16].std().item()) < 1e-2

    # Verify blended mask (donor_mask == 0.5) with matching WDL & donor produces exact blend
    x_blend = x_base.clone()
    x_blend[:, 3] = -1.2
    x_blend[:, 11] = -1.2
    x_blend[:, 12] = 0.5
    with torch.no_grad():
        out_blend = model(x_blend)
    expected_blend = (-1.2 + out_blend["outer_delta"]) * 100.0
    assert torch.allclose(out_blend["outer_129"], expected_blend, atol=1e-5)


def test_donor_patch_simulation_all_four_regimes_and_d4_consistency(tmp_path: Path) -> None:
    _write_stage3c_synthetic_tile(
        tmp_path / "data", "development", 29, 41, seed=31, include_wdl_and_mprr=True
    )
    tiles = discover_stage3c_tiles([tmp_path / "data"])
    assert len(tiles) == 1

    # Verify lowered default donor_drop_prob == 0.35 on both dataset and train config
    default_ds = Stage3CDataset(tiles, is_train=True)
    assert math.isclose(default_ds.donor_drop_prob, 0.35, rel_tol=0.0, abs_tol=1e-9)
    default_cfg = Stage3CTrainConfig(data_roots=[str(tmp_path / "data")], out_dir=str(tmp_path / "o"))
    assert math.isclose(default_cfg.donor_drop_prob, 0.35, rel_tol=0.0, abs_tol=1e-9)

    h_raw = np.load(tiles[0].height_path).astype(np.float32)
    h_rel_256 = resample_257_to_256_align_corners(h_raw - float(np.mean(h_raw)))

    torch.manual_seed(99)
    for regime in ("2x2", "4x4", "half_quadrant", "whole_tile"):
        dh_norm, dmask = simulate_donor_patches(h_rel_256, height_norm_yards=100.0, regime=regime)
        assert dh_norm.shape == (256, 256) and dh_norm.dtype == np.float32
        assert dmask.shape == (256, 256) and dmask.dtype == np.float32
        assert np.all(np.isfinite(dh_norm)) and np.all(np.isfinite(dmask))
        assert float(dmask.min()) >= 0.0 and float(dmask.max()) <= 1.0
        assert float(dmask.max()) >= 0.45

        uncovered = dmask <= 1e-4
        if np.any(uncovered):
            assert float(np.max(np.abs(dh_norm[uncovered]))) == 0.0

        covered = dmask > 1e-4
        if regime == "whole_tile":
            assert bool(np.all(covered))
            # Uniform confidence across whole tile (no internal border feathering)
            assert float(dmask.max() - dmask.min()) < 1e-6
        else:
            # Partial regimes must have both covered interior and internal seam transition values
            assert bool(np.any(covered)) and bool(np.any(uncovered))
            assert bool(np.any((dmask > 0.02) & (dmask < dmask.max() - 1e-3)))

    # Verify exact D4 augmentation consistency for donor channels (11 & 12)
    val_ds = Stage3CDataset(tiles, is_train=False, d4_augment=False)
    sample = val_ds[0]
    torch.manual_seed(77)
    dh_norm, dmask = simulate_donor_patches(h_rel_256, height_norm_yards=100.0, regime="half_quadrant")
    sample["input"][11] = torch.from_numpy(dh_norm)
    sample["input"][12] = torch.from_numpy(dmask)

    for flip_c in (False, True):
        for rot_k in range(4):
            aug = apply_d4_to_sample(sample, flip_c=flip_c, rot_k=rot_k)
            exp_dh = torch.from_numpy(dh_norm)
            exp_dm = torch.from_numpy(dmask)
            if flip_c:
                exp_dh = torch.flip(exp_dh, dims=(-1,))
                exp_dm = torch.flip(exp_dm, dims=(-1,))
            if rot_k % 4 > 0:
                exp_dh = torch.rot90(exp_dh, k=rot_k % 4, dims=(-2, -1))
                exp_dm = torch.rot90(exp_dm, k=rot_k % 4, dims=(-2, -1))
            assert torch.allclose(aug["input"][11], exp_dh, atol=1e-6)
            assert torch.allclose(aug["input"][12], exp_dm, atol=1e-6)


def test_donor_seam_loss_and_wdl_less_donor_inference(tmp_path: Path) -> None:
    # 1. Verify l_donor_seam behavior on no-donor, whole-tile, and partial-donor seam error
    guide_root = tmp_path / "guide_donor"
    t0_dir = _write_stage3c_synthetic_tile(
        guide_root, "development", 30, 40, seed=40, include_wdl_and_mprr=False, height_offset=420.0
    )
    t1_dir = _write_stage3c_synthetic_tile(
        guide_root, "development", 31, 40, seed=41, include_wdl_and_mprr=True, height_offset=425.0
    )

    # Write real donor_height_257.npy + feathered partial donor_mask_256.npy onto WDL-less tile (30, 40)
    # and whole-tile donor onto neighbor tile (31, 40).
    h0_gt = np.load(t0_dir / "h_mcvt.npy").astype(np.float32)
    h1_gt = np.load(t1_dir / "h_mcvt.npy").astype(np.float32)

    dmask_0 = np.zeros((256, 256), dtype=np.float32)
    dmask_0[:, :128] = 1.0
    # 4-px cosine feather along internal col 124..127
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, 5, dtype=np.float32) / 5.0))
    dmask_0[:, 124:128] = ramp[::-1][None, :]
    np.save(t0_dir / "donor_height_257.npy", h0_gt)
    np.save(t0_dir / "donor_mask_256.npy", dmask_0)

    dmask_1 = np.full((256, 256), 0.9, dtype=np.float32)
    np.save(t1_dir / "donor_height_257.npy", h1_gt)
    np.save(t1_dir / "donor_mask_256.npy", dmask_1)

    tiles = discover_stage3c_tiles([guide_root])
    ds = Stage3CDataset(tiles, is_train=False, d4_augment=False)
    sample_partial = ds[0]  # (30, 40) partial feathered donor
    batch_partial = {
        k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
        for k, v in sample_partial.items()
    }

    # Exact match -> l_donor_seam == 0
    preds_exact = {
        "outer_129": batch_partial["gt_outer_129"].clone(),
        "inner_dev_128": batch_partial["gt_inner_dev_128"].clone(),
        "normal_256": batch_partial["gt_normal_256"].clone(),
    }
    losses_exact = compute_stage3c_generator_losses(preds_exact, batch_partial, Stage3CLossConfig())
    assert "donor_seam" in losses_exact
    assert float(losses_exact["donor_seam"].item()) == 0.0

    # Introduce a step error across the donor seam -> l_donor_seam > 0 and differentiable
    pred_outer_err = batch_partial["gt_outer_129"].clone()
    pred_outer_err[:, :, :, 64:] += 8.0
    pred_outer_err.requires_grad_(True)
    preds_err = {
        "outer_129": pred_outer_err,
        "inner_dev_128": batch_partial["gt_inner_dev_128"].clone(),
        "normal_256": batch_partial["gt_normal_256"].clone(),
    }
    losses_err = compute_stage3c_generator_losses(preds_err, batch_partial, Stage3CLossConfig())
    assert torch.isfinite(losses_err["donor_seam"])
    assert float(losses_err["donor_seam"].item()) > 0.5
    losses_err["donor_seam"].backward()
    assert pred_outer_err.grad is not None and float(pred_outer_err.grad.abs().max().item()) > 0.0

    # No donor or uniform whole-tile donor -> l_donor_seam == 0
    batch_no_donor = dict(batch_partial)
    inp_zero = batch_partial["input"].clone()
    inp_zero[:, 12] = 0.0
    batch_no_donor["input"] = inp_zero
    losses_no_donor = compute_stage3c_generator_losses(preds_err, batch_no_donor, Stage3CLossConfig())
    assert float(losses_no_donor["donor_seam"].item()) == 0.0

    batch_whole = dict(batch_partial)
    inp_whole = batch_partial["input"].clone()
    inp_whole[:, 12] = 0.85
    batch_whole["input"] = inp_whole
    losses_whole = compute_stage3c_generator_losses(preds_err, batch_whole, Stage3CLossConfig())
    assert float(losses_whole["donor_seam"].item()) == 0.0

    # 2. Verify assemble_halo_13ch & run_stage3c_inference with WDL-less donor tile + neighbor donor
    guide_tiles = stage3c_infer.discover_guide_pack_tiles(guide_root)
    assert len(guide_tiles) == 2
    nbr_lookup = {(t.map_name.lower(), t.tile_x, t.tile_y): t for t in guide_tiles}
    tile_30 = next(t for t in guide_tiles if t.tile_x == 30)

    inp_13, z_ref_30, has_wdl_30 = stage3c_infer.assemble_halo_13ch(
        tile_30, nbr_lookup, halo=32, height_norm_yards=100.0
    )
    assert has_wdl_30 is False
    # WDL-less tile must anchor z_ref to covered donor pixels (~420 yd), NOT 0.0!
    expected_dh_256 = resample_257_to_256_align_corners(h0_gt)
    expected_z_ref = float(np.mean(expected_dh_256[dmask_0 > 1e-4]))
    assert abs(z_ref_30 - expected_z_ref) < 1e-3
    assert z_ref_30 > 350.0
    # Right halo (cols 32+256 .. 32+256+32) must contain neighbor (31, 40) donor mask == 0.9
    right_halo_dm = inp_13[12, 32 : 32 + 256, 32 + 256 :]
    assert np.allclose(right_halo_dm, 0.9, atol=1e-5)

    # End-to-end inference writes summary with donor_tile_count and preserves real world Z (~420 yd)
    ckpt_path = tmp_path / "stage3c_donor_tiny.pt"
    model_cfg = TerrainRefinerConfig(in_channels=13, base_channels=8, levels=2)
    model = TerrainRefinerUNet(model_cfg)
    torch.save(
        {
            "stage": "stage3c",
            "config": {
                "in_channels": 13,
                "base_channels": 8,
                "levels": 2,
                "height_norm_yards": 100.0,
                "max_inner_dev_yards": 12.0,
            },
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "pred_donor_out"
    summary = stage3c_infer.run_stage3c_inference(
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        guide_pack_dir=guide_root,
        halo=32,
        batch_size=2,
        device="cpu",
        no_amp=True,
        stitch=True,
    )
    assert summary["tile_count"] == 2
    assert summary["donor_tile_count"] == 2
    assert math.isclose(summary["mean_donor_coverage"], 0.75, rel_tol=0.0, abs_tol=1e-3)

    summary_disk = json.loads((out_dir / "stage3c_infer_summary.json").read_text(encoding="utf-8"))
    assert summary_disk["donor_tile_count"] == 2
    assert math.isclose(summary_disk["mean_donor_coverage"], 0.75, rel_tol=0.0, abs_tol=1e-3)

    h0_pred = np.load(out_dir / "development" / "30_40" / "h_mcvt_pred.npy")
    assert np.all(np.isfinite(h0_pred))
    assert float(np.mean(h0_pred)) > 300.0


def test_stage3c_infer_parallel_prefetch_and_disk_write_parity(tmp_path: Path) -> None:
    parser = stage3c_infer.build_parser()
    parsed = parser.parse_args(["--ckpt", "m.pt", "--out", "o", "--guide-pack-dir", "g"])
    assert parsed.batch_size == 16
    assert parsed.io_workers == 8

    guide_root = tmp_path / "guide_parallel"
    for idx, tx in enumerate((20, 21, 22)):
        _write_stage3c_synthetic_tile(
            guide_root,
            "development",
            tx,
            30,
            seed=70 + idx,
            include_wdl_and_mprr=True,
            height_offset=100.0 + 4.0 * idx,
        )

    ckpt_path = tmp_path / "stage3c_parallel_tiny.pt"
    torch.manual_seed(1234)
    model_cfg = TerrainRefinerConfig(in_channels=13, base_channels=8, levels=2)
    model = TerrainRefinerUNet(model_cfg)
    torch.save(
        {
            "stage": "stage3c",
            "config": {
                "in_channels": 13,
                "base_channels": 8,
                "levels": 2,
                "height_norm_yards": 100.0,
                "max_inner_dev_yards": 6.0,
            },
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
        },
        ckpt_path,
    )

    out_serial = tmp_path / "pred_serial"
    out_parallel = tmp_path / "pred_parallel"

    # Use batch_size=2 across 3 tiles so multi-batch prefetching executes in both modes.
    s_serial = stage3c_infer.run_stage3c_inference(
        ckpt_path=ckpt_path,
        out_dir=out_serial,
        guide_pack_dir=guide_root,
        halo=32,
        batch_size=2,
        io_workers=0,  # clamps cleanly to 1
        device="cpu",
        no_amp=True,
        stitch=True,
        seam_feather=True,
    )
    s_parallel = stage3c_infer.run_stage3c_inference(
        ckpt_path=ckpt_path,
        out_dir=out_parallel,
        guide_pack_dir=guide_root,
        halo=32,
        batch_size=2,
        io_workers=4,
        device="cpu",
        no_amp=True,
        stitch=True,
        seam_feather=True,
    )

    assert [t["tile_id"] for t in s_serial["tiles"]] == [
        "development/20_30",
        "development/21_30",
        "development/22_30",
    ]
    assert [t["tile_id"] for t in s_parallel["tiles"]] == [t["tile_id"] for t in s_serial["tiles"]]
    assert s_parallel["aggregate_metrics"] == s_serial["aggregate_metrics"]

    for tx in (20, 21, 22):
        sub = Path("development") / f"{tx:02d}_30"
        for fname in ("h_mcvt_pred.npy", "n_mcnr_pred.npy", "wdl_outer_17.npy", "wdl_inner_16.npy"):
            a = np.load(out_serial / sub / fname)
            b = np.load(out_parallel / sub / fname)
            assert np.array_equal(a, b), f"Mismatch in {sub / fname}"


def test_stage3c_infer_stage1_dir_integration_and_channel10_merge(tmp_path: Path) -> None:
    parser = stage3c_infer.build_parser()
    parsed = parser.parse_args(
        ["--ckpt", "m.pt", "--out", "o", "--guide-pack-dir", "g", "--stage1-dir", "s1"]
    )
    assert parsed.stage1_dir == "s1"
    assert parsed.stage1_mode == "masked-inpaint"

    guide_root = tmp_path / "guide_s1"
    _write_stage3c_synthetic_tile(
        guide_root, "development", 30, 40, seed=80, include_wdl_and_mprr=True, height_offset=100.0
    )
    _write_stage3c_synthetic_tile(
        guide_root, "development", 31, 40, seed=81, include_wdl_and_mprr=True, height_offset=104.0
    )

    # Create synthetic Stage 1 outputs for both adjacent tiles
    stage1_root = tmp_path / "stage1_out"
    s1_t0 = stage1_root / "development" / "30_40"
    s1_t1 = stage1_root / "development" / "31_40"
    s1_t0.mkdir(parents=True, exist_ok=True)
    s1_t1.mkdir(parents=True, exist_ok=True)

    # Distinct clean RGB (bright green) vs real minimap so blending is unambiguously verifiable
    clean_rgb_u8 = np.zeros((256, 256, 3), dtype=np.uint8)
    clean_rgb_u8[..., 0] = 20
    clean_rgb_u8[..., 1] = 230
    clean_rgb_u8[..., 2] = 40
    Image.fromarray(clean_rgb_u8, mode="RGB").save(s1_t0 / "i_clean_pred.png")
    Image.fromarray(clean_rgb_u8, mode="RGB").save(s1_t1 / "i_clean_pred.png")

    # Center tile (30, 40): object patch at [60:90, 60:90]
    obj_0 = np.zeros((256, 256), dtype=np.uint8)
    obj_0[60:90, 60:90] = 255
    Image.fromarray(obj_0, mode="L").save(s1_t0 / "m_obj_pred.png")

    # Right neighbor tile (31, 40): object patch near left edge [80:120, 0:24] inside 32px halo
    obj_1 = np.zeros((256, 256), dtype=np.uint8)
    obj_1[80:120, 0:24] = 204  # ~0.8
    Image.fromarray(obj_1, mode="L").save(s1_t1 / "m_obj_pred.png")

    guide_tiles = stage3c_infer.discover_guide_pack_tiles(guide_root)
    nbr_lookup = {(t.map_name.lower(), t.tile_x, t.tile_y): t for t in guide_tiles}
    tile_30 = next(t for t in guide_tiles if t.tile_x == 30)

    inp_no_s1, _, _ = stage3c_infer.assemble_halo_13ch(
        tile_30, nbr_lookup, halo=32, height_norm_yards=100.0
    )
    inp_masked, _, _ = stage3c_infer.assemble_halo_13ch(
        tile_30,
        nbr_lookup,
        halo=32,
        height_norm_yards=100.0,
        stage1_dir=stage1_root,
        stage1_mode="masked-inpaint",
    )
    inp_full, _, _ = stage3c_infer.assemble_halo_13ch(
        tile_30,
        nbr_lookup,
        halo=32,
        height_norm_yards=100.0,
        stage1_dir=stage1_root,
        stage1_mode="full-clean",
    )

    clean_norm = clean_rgb_u8.astype(np.float32).transpose(2, 0, 1) / 255.0

    # 1. Masked-inpaint: object interior gets Stage 1 clean RGB; far background stays exact real RGB
    assert np.allclose(
        inp_masked[:3, 32 + 65 : 32 + 85, 32 + 65 : 32 + 85],
        clean_norm[:, 65:85, 65:85],
        atol=1e-4,
    )
    assert np.allclose(
        inp_masked[:3, 32 + 150 : 32 + 200, 32 + 150 : 32 + 200],
        inp_no_s1[:3, 32 + 150 : 32 + 200, 32 + 150 : 32 + 200],
        atol=1e-6,
    )
    # 2. Full-clean replaces the entire center tile RGB with i_clean_pred
    assert np.allclose(
        inp_full[:3, 32 : 32 + 256, 32 : 32 + 256],
        clean_norm,
        atol=1e-4,
    )
    # 3. Channel 10 merges m_obj_pred for both center tile AND right-neighbor halo!
    assert float(np.max(inp_no_s1[10])) == 0.0
    assert np.allclose(inp_masked[10, 32 + 60 : 32 + 90, 32 + 60 : 32 + 90], 1.0, atol=1e-4)
    assert np.allclose(inp_masked[10, 32 + 80 : 32 + 120, 32 + 256 : 32 + 256 + 24], 204.0 / 255.0, atol=1e-4)

    # 4. End-to-end run_stage3c_inference copies m_obj_pred.png and logs stage1_tiles_used
    ckpt_path = tmp_path / "stage3c_s1_tiny.pt"
    torch.manual_seed(91)
    model = TerrainRefinerUNet(TerrainRefinerConfig(in_channels=13, base_channels=8, levels=2))
    torch.save(
        {
            "stage": "stage3c",
            "config": {
                "in_channels": 13,
                "base_channels": 8,
                "levels": 2,
                "height_norm_yards": 100.0,
                "max_inner_dev_yards": 6.0,
            },
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "pred_with_s1"
    summary = stage3c_infer.run_stage3c_inference(
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        guide_pack_dir=guide_root,
        halo=32,
        batch_size=2,
        io_workers=2,
        device="cpu",
        no_amp=True,
        stage1_dir=stage1_root,
        stage1_mode="masked-inpaint",
    )
    assert summary["stage1_tiles_used"] == 2
    assert summary["stage1_mode"] == "masked-inpaint"

    disk_summary = json.loads((out_dir / "stage3c_infer_summary.json").read_text(encoding="utf-8"))
    assert disk_summary["stage1_tiles_used"] == 2
    assert disk_summary["stage1_mode"] == "masked-inpaint"

    for tx, expected_obj in ((30, obj_0), (31, obj_1)):
        td = out_dir / "development" / f"{tx:02d}_40"
        obj_out = td / "m_obj_pred.png"
        assert obj_out.is_file()
        with Image.open(obj_out) as img:
            assert img.mode == "L"
            assert img.size == (256, 256)
            assert np.array_equal(np.asarray(img, dtype=np.uint8), expected_obj)
        tile_meta = json.loads((td / "meta.json").read_text(encoding="utf-8"))
        assert tile_meta["used_stage1"] is True


def test_stage3c_train_with_coreset_manifest_end_to_end(tmp_path: Path) -> None:
    data_root = tmp_path / "packs"
    t0 = _write_stage3c_synthetic_tile(data_root, "Azeroth", 12, 20, seed=501)
    t1 = _write_stage3c_synthetic_tile(data_root, "Azeroth", 20, 28, seed=502)
    t2 = _write_stage3c_synthetic_tile(data_root, "Kalimdor", 16, 24, seed=503)
    t3 = _write_stage3c_synthetic_tile(data_root, "Kalimdor", 32, 40, seed=504)

    manifest_path = tmp_path / "coreset-manifest.json"
    manifest_payload = {
        "version": 1,
        "stats": {"selected": 4, "brush_clusters": 2},
        "train": [
            {"tile_dir": str(t0.resolve()), "map": "Azeroth", "tile_x": 12, "tile_y": 20},
            {"tile_dir": t1.relative_to(tmp_path).as_posix(), "map": "Azeroth", "tile_x": 20, "tile_y": 28},
            {"tile_dir": t2.relative_to(tmp_path).as_posix(), "map": "Kalimdor", "tile_x": 16, "tile_y": 24},
        ],
        "val": [
            {"tile_dir": t3.relative_to(tmp_path).as_posix(), "map": "Kalimdor", "tile_x": 32, "tile_y": 40},
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    run_dir = tmp_path / "stage3c_manifest_run"
    rc = stage3c_train_cli.main(
        [
            "--manifest",
            str(manifest_path),
            "--out",
            str(run_dir),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--base-channels",
            "8",
            "--levels",
            "2",
            "--adv-weight",
            "0",
            "--fm-weight",
            "0",
            "--device",
            "cpu",
            "--no-amp",
            "--num-workers",
            "0",
        ]
    )
    assert rc == 0
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "config.json").is_file()

    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["manifest"] == str(manifest_path)

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["config"]["manifest"] == str(manifest_path)
    assert ckpt["val_tile_ids"] == ["Kalimdor/32_40"]
    # 3 training tiles with batch_size=2 -> 2 optimizer steps in 1 epoch
    assert ckpt["global_step"] == 2

    # Standalone --eval-only without --data-root uses manifest from checkpoint cleanly
    eval_out = tmp_path / "stage3c_manifest_eval"
    rc_eval = stage3c_train_cli.main(
        [
            "--eval-only",
            str(run_dir / "best.pt"),
            "--out",
            str(eval_out),
            "--device",
            "cpu",
            "--no-amp",
            "--num-workers",
            "0",
        ]
    )
    assert rc_eval == 0
    eval_payload = json.loads((eval_out / "eval_metrics.json").read_text(encoding="utf-8"))
    assert eval_payload["tile_count"] == 1
    assert math.isfinite(eval_payload["metrics"]["height_mae_yd"])
    assert (eval_out / "eval_preview.png").is_file()

