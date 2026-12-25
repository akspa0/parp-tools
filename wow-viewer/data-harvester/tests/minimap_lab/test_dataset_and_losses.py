"""Tests for FactorTileDataset, IntrinsicDecompUNet, and physics-coupled losses."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from minimap_lab.dataset import (
    CurationFilter,
    FactorTileDataset,
    discover_tiles,
    fit_real_sun_direction,
    load_coreset_manifest,
    split_tiles,
)
from minimap_lab.losses import (
    IntrinsicLossWeights,
    adt_normal_to_renderer,
    compose_shaded_srgb,
    compute_intrinsic_losses,
)
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet


def write_synthetic_tile(
    root: Path,
    map_name: str,
    tile_x: int,
    tile_y: int,
    seed: int,
    include_real: bool = True,
    include_masks: bool = True,
) -> Path:
    """Create a synthetic tile folder matching FactorExportWriter.cs schema 100%."""
    tile_dir = root / map_name / f"{map_name}_{tile_x}_{tile_y}"
    tile_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, 257, dtype=np.float32),
        np.linspace(0.0, 2.0 * math.pi, 257, dtype=np.float32),
        indexing="ij",
    )
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    nx = 0.25 * np.sin(xx + phase)
    ny = 0.25 * np.cos(yy - phase)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    normals_257 = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    np.save(tile_dir / "n_mcnr.npy", normals_257)

    # Pixel-center normals matching FactorTileDataset downsampling
    n256 = 0.25 * (
        normals_257[:-1, :-1] + normals_257[:-1, 1:] + normals_257[1:, :-1] + normals_257[1:, 1:]
    )
    n256 = n256 / np.linalg.norm(n256, axis=-1, keepdims=True)

    light_raw = np.array([0.45, 0.55, 0.70], dtype=np.float32)
    light_unit = light_raw / np.linalg.norm(light_raw)
    ambient_rgb = [0.28, 0.30, 0.32]
    ambient_scalar = float(np.mean(ambient_rgb))

    # Match TerrainNormalGeometry.TransformAdtNormalToRenderer: (nx, ny, nz) -> (-ny, -nx, nz)
    n256_world = np.stack([-n256[..., 1], -n256[..., 0], n256[..., 2]], axis=-1)
    ndotl = np.clip(np.sum(n256_world * light_unit[None, None, :], axis=-1), 0.0, 1.0)
    shade = np.clip(ambient_scalar + ndotl, 0.0, 1.0).astype(np.float32)
    np.save(tile_dir / "s_shade.npy", shade)

    gy, gx = np.meshgrid(
        np.linspace(0.2, 0.85, 256, dtype=np.float32),
        np.linspace(0.15, 0.80, 256, dtype=np.float32),
        indexing="ij",
    )
    albedo = np.stack(
        [
            np.clip(gx + 0.05 * np.sin(4.0 * gy + phase), 0.05, 0.95),
            np.clip(gy + 0.05 * np.cos(3.0 * gx - phase), 0.05, 0.95),
            np.clip(0.35 + 0.25 * np.sin(gx + gy + phase), 0.05, 0.95),
        ],
        axis=-1,
    )
    albedo_u8 = np.clip(albedo * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(albedo_u8, mode="RGB").save(tile_dir / "a_albedo.png")

    # Match TerrainMinimapCompositor.ApplyAlbedo linear-space shading -> i_clean.png
    albedo_q = torch.from_numpy((albedo_u8.astype(np.float32) / 255.0).transpose(2, 0, 1))
    shade_t = torch.from_numpy(shade[None, :, :])
    clean = compose_shaded_srgb(albedo_q, shade_t, ambient_scalar).numpy().transpose(1, 2, 0)
    clean_u8 = np.clip(clean * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(clean_u8, mode="RGB").save(tile_dir / "i_clean.png")

    if include_real:
        real_u8 = np.clip(clean_u8.astype(np.int32) + 2, 0, 255).astype(np.uint8)
        Image.fromarray(real_u8, mode="RGB").save(tile_dir / "i_real.png")

    if include_masks:
        water = np.zeros((256, 256, 4), dtype=np.uint8)
        water[0:16, 0:16, 0] = 255  # R channel = water coverage
        water[0:16, 0:16, 1] = 1    # G channel = basic type + 1
        water[:, :, 3] = 255
        Image.fromarray(water, mode="RGBA").save(tile_dir / "m_water.png")

        obj = np.zeros((256, 256, 4), dtype=np.uint8)
        obj[20:36, 20:36, :3] = 200
        obj[:, :, 3] = 255
        Image.fromarray(obj, mode="RGBA").save(tile_dir / "m_obj.png")

    meta = {
        "map": map_name,
        "tile_name": f"{map_name}_{tile_x}_{tile_y}",
        "tile_x": tile_x,
        "tile_y": tile_y,
        "format": "StandardLK",
        "build_version": "3.3.5.12340",
        "era_profile": "wotlk_335",
        "era_label": "WotLK 3.3.5",
        "exact_era_match": True,
        "detail_texels": False,
        "light_direction": [float(v) for v in light_unit],
        "ambient_color": ambient_rgb,
        "cast_shadows_enabled": True,
        "mtex_names": ["tileset/test/grass.blp"],
        "decoded_texture_count": 1,
        "height_stats": {"min": 0.0, "max": 100.0, "mean": 50.0},
        "liquid_pixel_count": 256 if include_masks else 0,
        "water_mask_pixel_count": 256 if include_masks else 0,
        "object_pixel_count": 256 if include_masks else 0,
        "has_i_real": include_real,
        "i_real_source": "test" if include_real else None,
        "has_mcnr": True,
        "has_height": True,
        "has_mcal": True,
        "placement_mddf_count": 1,
        "placement_modf_count": 0,
    }
    (tile_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tile_dir


def test_dataset_discovery_shapes_and_deterministic_split(tmp_path: Path) -> None:
    for idx in range(5):
        write_synthetic_tile(
            tmp_path,
            map_name="Azeroth",
            tile_x=30 + idx,
            tile_y=40 + idx,
            seed=100 + idx,
            include_real=(idx % 2 == 0),
            include_masks=(idx != 4),
        )

    clean_tiles = discover_tiles([tmp_path], input_mode="clean")
    real_tiles = discover_tiles([tmp_path], input_mode="real")
    assert len(clean_tiles) == 5
    assert len(real_tiles) == 3

    train_a, val_a = split_tiles(clean_tiles, val_fraction=0.2)
    train_b, val_b = split_tiles(list(reversed(clean_tiles)), val_fraction=0.2)
    assert [t.tile_id for t in train_a] == [t.tile_id for t in train_b]
    assert [t.tile_id for t in val_a] == [t.tile_id for t in val_b]
    assert len(train_a) >= 1 and len(val_a) >= 1
    assert {t.tile_id for t in train_a}.isdisjoint(t.tile_id for t in val_a)

    overfit_train, overfit_val = split_tiles(clean_tiles, val_fraction=0.2, overfit_n=2)
    assert len(overfit_train) == 2
    assert [t.tile_id for t in overfit_train] == [t.tile_id for t in overfit_val]

    ds = FactorTileDataset(clean_tiles, crop_size=256, is_train=False)
    sample = ds[0]
    assert sample["input"].shape == (3, 256, 256)
    assert sample["albedo"].shape == (3, 256, 256)
    assert sample["shade"].shape == (1, 256, 256)
    assert sample["normal"].shape == (3, 256, 256)
    assert sample["water_mask"].shape == (1, 256, 256)
    assert sample["obj_mask"].shape == (1, 256, 256)
    assert sample["light_dir"].shape == (3,)
    assert sample["ambient"].shape == (1,)
    assert sample["tile_id"] == "Azeroth/30_40"

    assert float(sample["input"].min()) >= 0.0 and float(sample["input"].max()) <= 1.0
    assert float(sample["albedo"].min()) >= 0.0 and float(sample["albedo"].max()) <= 1.0
    assert float(sample["shade"].min()) >= 0.0
    norms = torch.linalg.norm(sample["normal"], dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    assert torch.isclose(torch.linalg.norm(sample["light_dir"]), torch.tensor(1.0), atol=1e-5)
    assert math.isclose(float(sample["ambient"].item()), 0.30, abs_tol=1e-5)

    # Missing masks fall back cleanly to zeros (tile index 4 had include_masks=False)
    sample_no_mask = ds[4]
    assert float(sample_no_mask["water_mask"].abs().max()) == 0.0
    assert float(sample_no_mask["obj_mask"].abs().max()) == 0.0


def test_model_forward_output_ranges() -> None:
    cfg = IntrinsicDecompConfig(in_channels=3, base_channels=8, levels=2)
    model = IntrinsicDecompUNet(cfg)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)

    assert set(out.keys()) == {"albedo", "shade", "normal"}
    assert out["albedo"].shape == (2, 3, 64, 64)
    assert out["shade"].shape == (2, 1, 64, 64)
    assert out["normal"].shape == (2, 3, 64, 64)

    assert float(out["albedo"].min()) >= 0.0 and float(out["albedo"].max()) <= 1.0
    assert float(out["shade"].min()) > 0.0 and float(out["shade"].max()) < 2.0
    assert float(out["normal"][:, 2].min()) > 0.0

    norms = torch.linalg.norm(out["normal"], dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_losses_near_zero_on_exact_ground_truth(tmp_path: Path) -> None:
    write_synthetic_tile(tmp_path, map_name="Kalimdor", tile_x=22, tile_y=33, seed=7)
    tiles = discover_tiles([tmp_path], input_mode="clean")
    ds = FactorTileDataset(tiles, crop_size=256, is_train=False)
    item = ds[0]

    batch = {
        k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
        for k, v in item.items()
    }
    preds = {
        "albedo": batch["albedo"].clone(),
        "shade": batch["shade"].clone(),
        "normal": batch["normal"].clone(),
    }
    losses = compute_intrinsic_losses(preds, batch, IntrinsicLossWeights())

    assert float(losses["l1_albedo"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["grad_albedo"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["l1_shade"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["grad_shade"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["normal_cos"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["normal_l1"]) == pytest.approx(0.0, abs=1e-6)
    # Verify ADT -> renderer normal axis mapping (-ny, -nx, nz)
    n_test = torch.tensor([[[[0.2]], [[0.4]], [[0.8]]]], dtype=torch.float32)
    n_world = adt_normal_to_renderer(n_test)
    assert torch.allclose(n_world, torch.tensor([[[[-0.4]], [[-0.2]], [[0.8]]]]))
    assert float(losses["phys_lambert"]) < 0.01
    # 8-bit PNG quantization on i_clean.png introduces <= 0.5/255 (~0.002) reconstruction residual
    assert float(losses["phys_recon"]) < 0.005
    assert float(losses["total"]) < 0.01


def test_curation_filter_drops_ocean_whiteplate_and_flat_tiles(tmp_path: Path) -> None:
    good_dir = write_synthetic_tile(tmp_path, map_name="Northrend", tile_x=31, tile_y=19, seed=1)
    ocean_dir = write_synthetic_tile(tmp_path, map_name="Northrend", tile_x=25, tile_y=13, seed=2)
    wp_dir = write_synthetic_tile(tmp_path, map_name="Northrend", tile_x=10, tile_y=10, seed=3)
    flat_dir = write_synthetic_tile(tmp_path, map_name="Northrend", tile_x=11, tile_y=10, seed=4)

    def _patch_meta(tile_dir: Path, extra: dict) -> None:
        p = tile_dir / "meta.json"
        meta = json.loads(p.read_text(encoding="utf-8"))
        meta.update(extra)
        p.write_text(json.dumps(meta), encoding="utf-8")

    _patch_meta(
        good_dir,
        {
            "decoded_texture_count": 6,
            "mtex_names": ["rock.blp", "snow.blp"],
            "water_mask_pixel_count": 0,
            "height_stats": {"min": 100.0, "max": 420.0, "mean": 250.0},
        },
    )
    _patch_meta(
        ocean_dir,
        {
            "decoded_texture_count": 3,
            "mtex_names": ["sand.blp"],
            "water_mask_pixel_count": 65536,
            "height_stats": {"min": -652.9, "max": -652.9, "mean": -652.9},
        },
    )
    _patch_meta(
        wp_dir,
        {
            "decoded_texture_count": 0,
            "mtex_names": [],
            "water_mask_pixel_count": 0,
            "height_stats": {"min": 0.0, "max": 25.0, "mean": 10.0},
        },
    )
    _patch_meta(
        flat_dir,
        {
            "decoded_texture_count": 2,
            "mtex_names": ["grass.blp"],
            "water_mask_pixel_count": 0,
            "height_stats": {"min": 10.0, "max": 10.05, "mean": 10.02},
        },
    )

    stats: dict[str, int] = {}
    kept = discover_tiles([tmp_path], input_mode="clean", curation=CurationFilter(), curation_stats=stats)
    assert [t.tile_id for t in kept] == ["Northrend/31_19"]
    assert stats["total"] == 4
    assert stats["kept"] == 1
    assert stats["dropped"] == 3
    assert stats["ocean"] == 1
    assert stats["whiteplate"] == 1
    assert stats["flat"] == 2  # ocean tile + flat tile both have near-zero height range

    unfiltered = discover_tiles([tmp_path], input_mode="clean", curation=CurationFilter(enabled=False))
    assert len(unfiltered) == 4


def test_real_matched_sun_direction_and_mix_mode(tmp_path: Path) -> None:
    write_synthetic_tile(tmp_path, map_name="Azeroth", tile_x=30, tile_y=44, seed=9, include_real=True)
    tiles = discover_tiles([tmp_path], input_mode="mix", map_filter=["Azeroth"])
    assert len(tiles) == 1
    assert discover_tiles([tmp_path], input_mode="mix", map_filter=["Northrend"]) == []

    ds_val = FactorTileDataset(tiles, crop_size=256, is_train=False, input_mode="mix", sun_mode="real_matched")
    sample = ds_val[0]
    # Val in mix mode always evaluates on real i_real.png
    assert float(sample["is_real"].item()) == 1.0
    assert torch.isclose(torch.linalg.norm(sample["light_dir"]), torch.tensor(1.0), atol=1e-5)

    # Fit sun direction directly on synthetic tile whose i_real matches light_unit
    fitted = fit_real_sun_direction(
        sample["input"],
        sample["albedo"],
        sample["normal"],
        sample["water_mask"],
        sample["obj_mask"],
        map_name="Azeroth",
    )
    assert math.isclose(math.sqrt(sum(v * v for v in fitted)), 1.0, abs_tol=1e-4)


def test_split_tiles_spatial_block_prevents_adjacent_and_cross_root_leakage(tmp_path: Path) -> None:
    root_a = tmp_path / "root_301"
    root_b = tmp_path / "root_335"

    # Overlapping identical (Azeroth, 10, 10) in BOTH roots + adjacent neighbors inside block (2, 2)
    write_synthetic_tile(root_a, map_name="Azeroth", tile_x=10, tile_y=10, seed=1)
    write_synthetic_tile(root_b, map_name="Azeroth", tile_x=10, tile_y=10, seed=2)
    write_synthetic_tile(root_a, map_name="Azeroth", tile_x=11, tile_y=10, seed=3)
    write_synthetic_tile(root_a, map_name="Azeroth", tile_x=10, tile_y=11, seed=4)

    # Additional distinct 4x4 spatial blocks on Azeroth and Kalimdor
    other_coords = [
        ("Azeroth", 16, 16, 5),
        ("Azeroth", 17, 16, 6),
        ("Azeroth", 24, 24, 7),
        ("Azeroth", 25, 25, 8),
        ("Azeroth", 32, 32, 9),
        ("Azeroth", 40, 40, 10),
        ("Kalimdor", 10, 10, 11),
        ("Kalimdor", 11, 10, 12),
    ]
    for map_name, tx, ty, seed in other_coords:
        write_synthetic_tile(root_a, map_name=map_name, tile_x=tx, tile_y=ty, seed=seed)

    tiles = discover_tiles([root_a, root_b], input_mode="clean")
    assert len(tiles) == 12
    dup_copies = [t for t in tiles if t.map_name == "Azeroth" and t.tile_x == 10 and t.tile_y == 10]
    assert len(dup_copies) == 2

    for seed in (7, 42, 99, 2026):
        train_tiles, val_tiles = split_tiles(tiles, val_fraction=0.25, seed=seed, block_size=4)
        assert len(train_tiles) >= 1 and len(val_tiles) >= 1
        assert len(train_tiles) + len(val_tiles) == len(tiles)

        train_blocks = {(t.map_name.lower(), t.tile_x // 4, t.tile_y // 4) for t in train_tiles}
        val_blocks = {(t.map_name.lower(), t.tile_x // 4, t.tile_y // 4) for t in val_tiles}
        assert train_blocks.isdisjoint(val_blocks)

        # Identical (Azeroth, 10, 10) from root_a and root_b must ALWAYS land on the same side
        in_train = [t for t in train_tiles if t.tile_id == "Azeroth/10_10"]
        in_val = [t for t in val_tiles if t.tile_id == "Azeroth/10_10"]
        assert (len(in_train) == 2 and len(in_val) == 0) or (len(in_train) == 0 and len(in_val) == 2)

    # Order independence check
    tr1, va1 = split_tiles(tiles, val_fraction=0.25, seed=42, block_size=4)
    tr2, va2 = split_tiles(list(reversed(tiles)), val_fraction=0.25, seed=42, block_size=4)
    assert [t.tile_dir for t in tr1] == [t.tile_dir for t in tr2]
    assert [t.tile_dir for t in va1] == [t.tile_dir for t in va2]

    # Single-block fallback: 4 tiles inside one 4x4 block still yield non-empty train and val
    tiny_root = tmp_path / "single_block"
    for dx in range(4):
        write_synthetic_tile(tiny_root, map_name="Azeroth", tile_x=dx, tile_y=0, seed=50 + dx)
    tiny_tiles = discover_tiles([tiny_root], input_mode="clean")
    tiny_tr, tiny_va = split_tiles(tiny_tiles, val_fraction=0.25, seed=42, block_size=4)
    assert len(tiny_tr) >= 1 and len(tiny_va) >= 1
    assert {t.tile_id for t in tiny_tr}.isdisjoint(t.tile_id for t in tiny_va)


def test_load_coreset_manifest_resolves_paths_and_fails_on_missing(tmp_path: Path) -> None:
    root = tmp_path / "packs"
    t0 = write_synthetic_tile(root, map_name="Azeroth", tile_x=12, tile_y=20, seed=1)
    t1 = write_synthetic_tile(root, map_name="Azeroth", tile_x=20, tile_y=28, seed=2)
    t2 = write_synthetic_tile(root, map_name="Kalimdor", tile_x=30, tile_y=36, seed=3)

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "coreset-manifest.json"
    rel_t1 = Path("..") / "packs" / "Azeroth" / "Azeroth_20_28"
    rel_t2 = Path("..") / "packs" / "Kalimdor" / "Kalimdor_30_36"

    payload = {
        "version": 1,
        "stats": {"selected": 3, "brush_clusters": 2, "explained_variance_r2": 0.87},
        "train": [
            {"tile_dir": str(t0.resolve()), "map": "Azeroth", "tile_x": 12, "tile_y": 20},
            {"tile_dir": rel_t1.as_posix(), "map": "Azeroth", "tile_x": 20, "tile_y": 28},
        ],
        "val": [
            {"tile_dir": rel_t2.as_posix(), "map": "Kalimdor", "tile_x": 30, "tile_y": 36},
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    train_dirs, val_dirs, meta = load_coreset_manifest(manifest_path)
    assert [p.resolve() for p in train_dirs] == [t0.resolve(), t1.resolve()]
    assert [p.resolve() for p in val_dirs] == [t2.resolve()]
    assert meta["version"] == 1
    assert meta["train_count"] == 2
    assert meta["val_count"] == 1
    assert meta["stats"]["selected"] == 3

    # Missing tile_dir must fail loudly with FileNotFoundError naming the exact missing path
    missing_dir = tmp_path / "packs" / "Azeroth" / "Azeroth_99_99"
    bad_manifest = manifest_dir / "missing.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "train": [{"tile_dir": str(t0.resolve())}],
                "val": [{"tile_dir": str(missing_dir)}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        load_coreset_manifest(bad_manifest)
    assert "Azeroth_99_99" in str(exc_info.value)

    # Unsupported version fails with ValueError
    bad_ver = manifest_dir / "bad_version.json"
    bad_ver.write_text(json.dumps({"version": 2, "train": [], "val": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        load_coreset_manifest(bad_ver)
