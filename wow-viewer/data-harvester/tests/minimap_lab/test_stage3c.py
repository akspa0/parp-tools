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
