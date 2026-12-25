"""CPU-only tests for Spec 326 Stage 1 Canonicalizer (dataset, model, losses, train/resume/eval)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from minimap_lab.dataset import CurationFilter
from minimap_lab.stage1 import (
    CanonicalizerConfig,
    CanonicalizerUNet,
    Stage1LossWeights,
    Stage1TileDataset,
    Stage1TrainConfig,
    compute_stage1_losses,
    discover_stage1_tiles,
    evaluate_stage1_checkpoint,
    save_stage1_contact_sheet,
    train_stage1,
)
from scripts.minimap_lab_stage1_train import build_parser as stage1_train_build_parser
from scripts.minimap_lab_stage1_train import main as stage1_cli_main

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import minimap_lab_stage1_infer as stage1_infer  # noqa: E402


def _write_stage1_synthetic_tile(
    root: Path,
    map_name: str,
    tile_x: int,
    tile_y: int,
    seed: int,
    include_real: bool = True,
    include_masks: bool = True,
    water_pixels: int = 256,
) -> Path:
    """Create a synthetic FactorExportWriter tile folder for Stage 1 tests."""
    tile_dir = root / map_name / f"{map_name}_{tile_x}_{tile_y}"
    tile_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    # Minimal valid Stage 2 factor files required by discover_tiles()
    normals_257 = np.zeros((257, 257, 3), dtype=np.float32)
    normals_257[..., 2] = 1.0
    np.save(tile_dir / "n_mcnr.npy", normals_257)

    yy, xx = np.meshgrid(
        np.linspace(0.15, 0.85, 256, dtype=np.float32),
        np.linspace(0.20, 0.80, 256, dtype=np.float32),
        indexing="ij",
    )
    shade = np.clip(0.55 + 0.15 * np.sin(3.0 * xx + phase), 0.1, 1.0).astype(np.float32)
    np.save(tile_dir / "s_shade.npy", shade)

    texture = rng.normal(0.0, 0.035, size=(256, 256, 3)).astype(np.float32)
    clean = np.stack(
        [
            np.clip(xx + 0.05 * np.sin(4.0 * yy + phase), 0.08, 0.92),
            np.clip(yy + 0.05 * np.cos(3.0 * xx - phase), 0.08, 0.92),
            np.clip(0.35 + 0.25 * np.sin(xx + yy + phase), 0.08, 0.92),
        ],
        axis=-1,
    )
    clean = np.clip(clean + texture, 0.05, 0.95)
    clean_u8 = np.clip(clean * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(clean_u8, mode="RGB").save(tile_dir / "a_albedo.png")
    Image.fromarray(clean_u8, mode="RGB").save(tile_dir / "i_clean.png")

    if include_real:
        # Simulate a darker baked object patch + slight lighting tint on i_real.png
        real = clean.copy()
        real[20:44, 20:44, :] = np.array([0.65, 0.25, 0.20], dtype=np.float32)
        real = np.clip(real * 0.95 + 0.02, 0.0, 1.0)
        real_u8 = np.clip(real * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(real_u8, mode="RGB").save(tile_dir / "i_real.png")

    if include_masks:
        water = np.zeros((256, 256, 4), dtype=np.uint8)
        water[0:16, 0:16, 0] = 255
        water[0:16, 0:16, 1] = 1
        water[:, :, 3] = 255
        Image.fromarray(water, mode="RGBA").save(tile_dir / "m_water.png")

        obj = np.zeros((256, 256, 4), dtype=np.uint8)
        obj[20:44, 20:44, :3] = 255
        obj[:, :, 3] = 255
        Image.fromarray(obj, mode="RGBA").save(tile_dir / "m_obj.png")

    meta = {
        "map": map_name,
        "tile_name": f"{map_name}_{tile_x}_{tile_y}",
        "tile_x": tile_x,
        "tile_y": tile_y,
        "mtex_names": ["tileset/test/grass.blp"],
        "decoded_texture_count": 1,
        "height_stats": {"min": 0.0, "max": 80.0, "mean": 40.0},
        "liquid_pixel_count": water_pixels if include_masks else 0,
        "water_mask_pixel_count": water_pixels if include_masks else 0,
        "object_pixel_count": 576 if include_masks else 0,
        "has_i_real": include_real,
        "has_mcnr": True,
        "has_height": True,
        "has_mcal": True,
    }
    (tile_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return tile_dir


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_stage1_dataset_loading_curation_and_photometric_jitter(tmp_path: Path) -> None:
    _write_stage1_synthetic_tile(tmp_path, "Azeroth", 30, 40, seed=1, include_real=True, include_masks=True)
    _write_stage1_synthetic_tile(tmp_path, "Azeroth", 31, 40, seed=2, include_real=False, include_masks=True)
    _write_stage1_synthetic_tile(tmp_path, "Azeroth", 32, 40, seed=3, include_real=True, include_masks=False)
    # Ocean tile dropped by CurationFilter
    _write_stage1_synthetic_tile(
        tmp_path, "Azeroth", 33, 40, seed=4, include_real=True, include_masks=True, water_pixels=65536
    )

    stats: dict[str, int] = {}
    tiles = discover_stage1_tiles([tmp_path], curation=CurationFilter(), curation_stats=stats)
    assert [t.tile_id for t in tiles] == ["Azeroth/30_40", "Azeroth/32_40"]
    assert stats["dropped"] == 1
    assert stats["ocean"] == 1

    eval_ds = Stage1TileDataset(tiles, crop_size=256, is_train=False, photometric_jitter=True)
    sample_a = eval_ds[0]
    sample_b = eval_ds[0]
    assert set(sample_a.keys()) == {"i_real", "i_clean", "m_obj", "m_water", "tile_id"}
    assert sample_a["i_real"].shape == (3, 256, 256)
    assert sample_a["i_clean"].shape == (3, 256, 256)
    assert sample_a["m_obj"].shape == (1, 256, 256)
    assert sample_a["m_water"].shape == (1, 256, 256)
    assert sample_a["tile_id"] == "Azeroth/30_40"
    assert torch.equal(sample_a["i_real"], sample_b["i_real"])

    # Missing masks fall back cleanly to zeros
    sample_no_mask = eval_ds[1]
    assert float(sample_no_mask["m_obj"].abs().max()) == 0.0
    assert float(sample_no_mask["m_water"].abs().max()) == 0.0

    # Training-only photometric jitter modifies i_real only, never targets, and preserves [0, 1]
    torch.manual_seed(123)
    train_ds = Stage1TileDataset(
        tiles, crop_size=256, is_train=True, photometric_jitter=True, jitter_strength=0.08
    )
    train_sample = train_ds[0]
    assert float(train_sample["i_real"].min()) >= 0.0
    assert float(train_sample["i_real"].max()) <= 1.0
    assert not torch.equal(train_sample["i_real"], sample_a["i_real"])
    assert torch.equal(train_sample["i_clean"], sample_a["i_clean"])
    assert torch.equal(train_sample["m_obj"], sample_a["m_obj"])
    assert torch.equal(train_sample["m_water"], sample_a["m_water"])


def test_canonicalizer_model_output_shapes_and_ranges() -> None:
    cfg = CanonicalizerConfig(in_channels=3, base_channels=8, levels=2)
    model = CanonicalizerUNet(cfg)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)

    assert set(out.keys()) == {"clean", "obj_logits", "water_logits"}
    assert out["clean"].shape == (2, 3, 64, 64)
    assert out["obj_logits"].shape == (2, 1, 64, 64)
    assert out["water_logits"].shape == (2, 1, 64, 64)
    assert out["clean"].dtype == torch.float32
    assert out["obj_logits"].dtype == torch.float32
    assert out["water_logits"].dtype == torch.float32
    assert float(out["clean"].min()) >= 0.0 and float(out["clean"].max()) <= 1.0
    assert torch.isfinite(out["obj_logits"]).all()
    assert torch.isfinite(out["water_logits"]).all()


def test_stage1_losses_near_zero_on_exact_ground_truth_and_object_weighting(tmp_path: Path) -> None:
    _write_stage1_synthetic_tile(tmp_path, "Kalimdor", 22, 33, seed=7)
    tiles = discover_stage1_tiles([tmp_path], curation=CurationFilter(enabled=False))
    ds = Stage1TileDataset(tiles, crop_size=256, is_train=False)
    item = ds[0]

    batch = {
        k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else [v])
        for k, v in item.items()
    }
    preds = {
        "clean": batch["i_clean"].clone(),
        "obj_logits": torch.where(batch["m_obj"] >= 0.5, torch.tensor(20.0), torch.tensor(-20.0)),
        "water_logits": torch.where(batch["m_water"] >= 0.5, torch.tensor(20.0), torch.tensor(-20.0)),
    }
    losses = compute_stage1_losses(preds, batch, Stage1LossWeights())

    assert float(losses["clean_l1"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["clean_grad"]) == pytest.approx(0.0, abs=1e-6)
    assert float(losses["obj_bce"]) < 1e-5
    assert float(losses["obj_dice"]) < 1e-5
    assert float(losses["water_bce"]) < 1e-5
    assert float(losses["water_dice"]) < 1e-5
    assert float(losses["total"]) < 1e-4

    # Verify object pixels receive 3x weight (1 + 2 * 1) vs background pixels (1 + 2 * 0)
    err_on_obj = batch["i_clean"].clone()
    err_on_obj[:, :, 20:44, 20:44] = (err_on_obj[:, :, 20:44, 20:44] + 0.1).clamp(0.0, 1.0)
    err_on_bg = batch["i_clean"].clone()
    err_on_bg[:, :, 100:124, 100:124] = (err_on_bg[:, :, 100:124, 100:124] + 0.1).clamp(0.0, 1.0)

    loss_obj = compute_stage1_losses({**preds, "clean": err_on_obj}, batch)["clean_l1"]
    loss_bg = compute_stage1_losses({**preds, "clean": err_on_bg}, batch)["clean_l1"]
    assert float(loss_obj) > float(loss_bg) * 2.5


def test_stage1_train_resume_eval_only_and_contact_sheet_end_to_end(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    for idx in range(4):
        _write_stage1_synthetic_tile(
            data_root,
            map_name="Azeroth",
            tile_x=10 + idx,
            tile_y=20 + idx,
            seed=300 + idx,
            include_real=True,
            include_masks=True,
        )

    run_dir = tmp_path / "stage1_run"

    # 1. Train for 2 epochs
    cfg = Stage1TrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        epochs=2,
        batch_size=2,
        lr=1e-3,
        warmup_epochs=1,
        base_channels=8,
        levels=2,
        crop_size=64,
        num_workers=0,
        seed=42,
        val_fraction=0.25,
        val_every=1,
        save_every=2,
        gallery_size=4,
        device="cpu",
        no_amp=True,
    )
    summary_1 = train_stage1(cfg)
    assert summary_1["final_epoch"] == 2
    assert summary_1["global_step"] > 0

    assert (run_dir / "config.json").is_file()
    assert (run_dir / "last.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "epoch_0002.pt").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    assert (run_dir / "metrics.csv").is_file()

    preview_1 = run_dir / "previews" / "val_epoch_0001.png"
    preview_2 = run_dir / "previews" / "val_epoch_0002.png"
    assert preview_1.is_file()
    assert preview_2.is_file()
    with Image.open(preview_1) as img1, Image.open(preview_2) as img2:
        assert img1.size[0] == 256 * 6
        assert img2.size[0] == 256 * 6

    rows_1 = _read_jsonl(run_dir / "metrics.jsonl")
    assert [r["epoch"] for r in rows_1] == [1, 2]
    step_at_epoch_2 = rows_1[-1]["global_step"]

    # 2. Resume from last.pt and extend to 4 epochs
    cfg_resume = Stage1TrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        epochs=4,
        batch_size=2,
        lr=1e-3,
        warmup_epochs=1,
        base_channels=8,
        levels=2,
        crop_size=64,
        num_workers=0,
        seed=42,
        val_fraction=0.25,
        val_every=1,
        save_every=2,
        gallery_size=4,
        device="cpu",
        no_amp=True,
    )
    summary_2 = train_stage1(cfg_resume, resume=str(run_dir / "last.pt"))
    assert summary_2["final_epoch"] == 4
    assert summary_2["global_step"] > step_at_epoch_2

    rows_2 = _read_jsonl(run_dir / "metrics.jsonl")
    assert [r["epoch"] for r in rows_2] == [1, 2, 3, 4]
    steps = [r["global_step"] for r in rows_2]
    assert steps == sorted(steps) and len(set(steps)) == 4
    assert rows_2[2]["global_step"] > step_at_epoch_2

    # 3. Standalone --eval-only via CLI without touching checkpoints
    best_mtime_before = (run_dir / "best.pt").stat().st_mtime_ns
    last_mtime_before = (run_dir / "last.pt").stat().st_mtime_ns
    eval_out = tmp_path / "eval_out"
    rc = stage1_cli_main(
        [
            "--eval-only",
            str(run_dir / "best.pt"),
            "--out",
            str(eval_out),
            "--device",
            "cpu",
            "--no-amp",
            "--gallery-size",
            "4",
        ]
    )
    assert rc == 0
    assert (eval_out / "eval_metrics.json").is_file()
    assert (eval_out / "eval_contact_sheet.png").is_file()
    assert (run_dir / "best.pt").stat().st_mtime_ns == best_mtime_before
    assert (run_dir / "last.pt").stat().st_mtime_ns == last_mtime_before

    eval_payload = json.loads((eval_out / "eval_metrics.json").read_text(encoding="utf-8"))
    eval_metrics = eval_payload["metrics"]
    for key in ("clean_l1", "clean_psnr", "obj_iou", "water_iou", "loss_total"):
        assert key in eval_metrics
        assert math.isfinite(eval_metrics[key])

    with Image.open(eval_out / "eval_contact_sheet.png") as eval_img:
        assert eval_img.size[0] == 256 * 6

    # Also verify direct evaluate_stage1_checkpoint API and contact sheet NaN safety
    direct_out = tmp_path / "eval_direct"
    direct_metrics = evaluate_stage1_checkpoint(
        ckpt_path=run_dir / "best.pt",
        out_dir=direct_out,
        device="cpu",
        no_amp=True,
    )
    assert math.isfinite(direct_metrics["loss_total"])

    nan_sheet = save_stage1_contact_sheet(
        [
            {
                "tile_id": "nan_check/0_0",
                "i_real": np.full((3, 32, 32), np.nan, dtype=np.float32),
                "i_clean_gt": np.zeros((3, 32, 32), dtype=np.float32),
                "i_clean_pred": np.full((3, 32, 32), np.inf, dtype=np.float32),
                "m_obj_gt": np.zeros((1, 32, 32), dtype=np.float32),
                "m_obj_pred": np.full((1, 32, 32), np.nan, dtype=np.float32),
                "m_water_gt": np.zeros((1, 32, 32), dtype=np.float32),
                "m_water_pred": np.zeros((1, 32, 32), dtype=np.float32),
            }
        ],
        tmp_path / "nan_sheet.png",
    )
    assert nan_sheet.is_file()
    with Image.open(nan_sheet) as nan_img:
        assert nan_img.size == (256 * 6, 32 + 24 + 256)


def test_stage1_replicate_padding_zero_corner_artifact_and_worker_defaults() -> None:
    # Verify CLI default is 4 workers while Stage1TrainConfig stays 0 for fast CPU tests
    train_args = stage1_train_build_parser().parse_args([])
    assert train_args.num_workers == 4
    cfg_default = Stage1TrainConfig(data_roots=["dummy"], out_dir="dummy_out")
    assert cfg_default.num_workers == 0

    torch.manual_seed(7)
    cfg = CanonicalizerConfig(in_channels=3, base_channels=32, levels=4)
    model = CanonicalizerUNet(cfg)
    model.eval()

    # Every padded Conv2d in CanonicalizerUNet must use replicate padding
    padded_convs = [
        m for m in model.modules() if isinstance(m, nn.Conv2d) and m.padding != (0, 0)
    ]
    assert len(padded_convs) > 0
    assert all(m.padding_mode == "replicate" for m in padded_convs)

    # Constant flat ocean input must produce spatially uniform outputs with zero corner glitch
    x = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    x[:, 0] = 0.08
    x[:, 1] = 0.16
    x[:, 2] = 0.34
    with torch.no_grad():
        out = model(x)

    for key in ("clean", "obj_logits", "water_logits"):
        arr = out[key][0]
        corner = arr[:, :16, :16]
        center_val = arr[:, 128:129, 128:129]
        spatial_std = float(corner.std(dim=(1, 2)).max().item())
        assert spatial_std < 1e-4, f"{key} corner_spatial_std={spatial_std}"
        max_diff = float((corner - center_val).abs().max().item())
        assert max_diff < 1e-4, f"{key} max_corner_minus_center={max_diff}"


def test_stage1_discover_drops_solid_blue_ocean_even_with_curation_accepted(tmp_path: Path) -> None:
    _write_stage1_synthetic_tile(tmp_path, "Azeroth", 30, 40, seed=10)

    # Hidden-island solid-blue ocean tile (Northrend/15_12) with curation.accepted=true in meta.json
    ocean_dir = _write_stage1_synthetic_tile(tmp_path, "Northrend", 15, 12, seed=11)
    ocean_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    ocean_rgb[..., 0] = 30
    ocean_rgb[..., 1] = 56
    ocean_rgb[..., 2] = 94
    Image.fromarray(ocean_rgb, mode="RGB").save(ocean_dir / "i_real.png")
    meta = json.loads((ocean_dir / "meta.json").read_text(encoding="utf-8"))
    meta["curation"] = {
        "accepted": True,
        "water_fraction": 0.02,
        "is_whiteplate": False,
        "untextured_chunk_fraction": 0.0,
        "height_range": 40.0,
        "flat_chunk_fraction": 0.0,
        "shade_std": 0.08,
    }
    (ocean_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Solid-black Outland void tile (Expansion01/12_30) with curation.accepted=true
    void_dir = _write_stage1_synthetic_tile(tmp_path, "Expansion01", 12, 30, seed=12)
    Image.fromarray(np.full((256, 256, 3), 4, dtype=np.uint8), mode="RGB").save(
        void_dir / "i_real.png"
    )
    meta_void = json.loads((void_dir / "meta.json").read_text(encoding="utf-8"))
    meta_void["curation"] = {
        "accepted": True,
        "water_fraction": 0.0,
        "is_whiteplate": False,
        "untextured_chunk_fraction": 0.0,
        "height_range": 35.0,
        "flat_chunk_fraction": 0.0,
        "shade_std": 0.05,
    }
    (void_dir / "meta.json").write_text(json.dumps(meta_void, indent=2), encoding="utf-8")

    stats: dict[str, int] = {}
    kept = discover_stage1_tiles([tmp_path], curation=CurationFilter(enabled=True), curation_stats=stats)
    assert [t.tile_id for t in kept] == ["Azeroth/30_40"]
    assert stats["kept"] == 1
    assert stats["dropped"] == 2
    assert stats["blank_minimap"] == 2
    assert stats["blackplate"] == 1


def test_stage1_infer_halo32_parallel_end_to_end(tmp_path: Path) -> None:
    guide_root = tmp_path / "guide_pack"
    for idx, tx in enumerate((29, 30, 31)):
        _write_stage1_synthetic_tile(guide_root, "development", tx, 40, seed=50 + idx)

    ckpt_path = tmp_path / "stage1_tiny.pt"
    torch.manual_seed(17)
    model_cfg = CanonicalizerConfig(in_channels=3, base_channels=8, levels=2)
    model = CanonicalizerUNet(model_cfg)
    torch.save(
        {
            "stage": 1,
            "config": {"in_channels": 3, "base_channels": 8, "levels": 2},
            "model_state": model.state_dict(),
            "ema_state": model.state_dict(),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "stage1_pred"
    rc = stage1_infer.main(
        [
            "--ckpt",
            str(ckpt_path),
            "--guide-pack-dir",
            str(guide_root),
            "--out",
            str(out_dir),
            "--halo",
            "32",
            "--batch-size",
            "2",
            "--io-workers",
            "4",
            "--device",
            "cpu",
            "--no-amp",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "stage1_infer_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["tile_count"] == 3
    assert summary["halo_px"] == 32
    assert [t["tile_id"] for t in summary["tiles"]] == [
        "development/29_40",
        "development/30_40",
        "development/31_40",
    ]

    for tx in (29, 30, 31):
        td = out_dir / "development" / f"{tx:02d}_40"
        clean_path = td / "i_clean_pred.png"
        obj_path = td / "m_obj_pred.png"
        water_path = td / "m_water_pred.png"
        meta_path = td / "meta.json"
        assert clean_path.is_file()
        assert obj_path.is_file()
        assert water_path.is_file()
        assert meta_path.is_file()

        with Image.open(clean_path) as c_img:
            assert c_img.mode == "RGB"
            assert c_img.size == (256, 256)
        with Image.open(obj_path) as o_img:
            assert o_img.mode == "L"
            assert o_img.size == (256, 256)
        with Image.open(water_path) as w_img:
            assert w_img.mode == "L"
            assert w_img.size == (256, 256)

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["map"] == "development"
        assert meta["tile_x"] == tx
        assert meta["tile_y"] == 40
        assert 0.0 <= float(meta["obj_fraction"]) <= 1.0
        assert 0.0 <= float(meta["water_fraction"]) <= 1.0
        assert Path(meta["source_input"]).is_file()


def test_stage1_train_with_coreset_manifest_end_to_end(tmp_path: Path) -> None:
    data_root = tmp_path / "packs"
    t0 = _write_stage1_synthetic_tile(data_root, "Azeroth", 12, 20, seed=401)
    t1 = _write_stage1_synthetic_tile(data_root, "Azeroth", 20, 28, seed=402)
    t2 = _write_stage1_synthetic_tile(data_root, "Kalimdor", 16, 24, seed=403)
    t3 = _write_stage1_synthetic_tile(data_root, "Kalimdor", 32, 40, seed=404)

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

    run_dir = tmp_path / "stage1_manifest_run"
    rc = stage1_cli_main(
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
            "--crop-size",
            "64",
            "--device",
            "cpu",
            "--no-amp",
            "--num-workers",
            "0",
        ]
    )
    assert rc == 0
    assert (run_dir / "last.pt").is_file()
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
    eval_out = tmp_path / "stage1_manifest_eval"
    rc_eval = stage1_cli_main(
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
    assert math.isfinite(eval_payload["metrics"]["loss_total"])
