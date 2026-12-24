"""End-to-end CPU tests for training, atomic checkpoints, resume, eval-only, and overfit sanity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from PIL import Image
from test_dataset_and_losses import write_synthetic_tile

from minimap_lab.checkpoint import capture_rng_state, restore_rng_state
from minimap_lab.trainer import TrainConfig, evaluate_checkpoint, train


def _make_dataset(root: Path, count: int = 4) -> Path:
    for idx in range(count):
        write_synthetic_tile(
            root,
            map_name="Azeroth",
            tile_x=10 + idx,
            tile_y=20 + idx,
            seed=200 + idx,
            include_real=True,
            include_masks=True,
        )
    return root


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_train_resume_and_eval_only_end_to_end(tmp_path: Path) -> None:
    data_root = _make_dataset(tmp_path / "data", count=4)
    run_dir = tmp_path / "run_01"

    # 1. Train for 2 epochs
    cfg = TrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        input_mode="clean",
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
    summary_1 = train(cfg)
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
        assert img1.size[0] == 256 * 8
        assert img2.size[0] == 256 * 8

    rows_1 = _read_jsonl(run_dir / "metrics.jsonl")
    assert [r["epoch"] for r in rows_1] == [1, 2]
    step_at_epoch_2 = rows_1[-1]["global_step"]

    # 2. Resume from last.pt and extend to 4 epochs
    cfg_resume = TrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        input_mode="clean",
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
    summary_2 = train(cfg_resume, resume=str(run_dir / "last.pt"))
    assert summary_2["final_epoch"] == 4
    assert summary_2["global_step"] > step_at_epoch_2

    rows_2 = _read_jsonl(run_dir / "metrics.jsonl")
    assert [r["epoch"] for r in rows_2] == [1, 2, 3, 4]
    steps = [r["global_step"] for r in rows_2]
    assert steps == sorted(steps) and len(set(steps)) == 4
    assert rows_2[2]["global_step"] > step_at_epoch_2

    # 3. Standalone --eval-only on best.pt without touching checkpoints
    best_mtime_before = (run_dir / "best.pt").stat().st_mtime_ns
    last_mtime_before = (run_dir / "last.pt").stat().st_mtime_ns
    eval_out = tmp_path / "eval_out"
    eval_metrics = evaluate_checkpoint(
        ckpt_path=run_dir / "best.pt",
        out_dir=eval_out,
        device="cpu",
        gallery_size=4,
        no_amp=True,
    )
    assert (eval_out / "eval_metrics.json").is_file()
    assert (eval_out / "eval_contact_sheet.png").is_file()
    assert (run_dir / "best.pt").stat().st_mtime_ns == best_mtime_before
    assert (run_dir / "last.pt").stat().st_mtime_ns == last_mtime_before

    for key in (
        "albedo_l1",
        "albedo_psnr",
        "shade_l1",
        "shade_pearson_r",
        "shade_hp_r",
        "normal_ang_deg",
        "phys_recon_l1",
        "loss_total",
    ):
        assert key in eval_metrics
        assert math.isfinite(eval_metrics[key])

    with Image.open(eval_out / "eval_contact_sheet.png") as eval_img:
        assert eval_img.size[0] == 256 * 8


def test_overfit_sanity_converges(tmp_path: Path) -> None:
    data_root = _make_dataset(tmp_path / "data_overfit", count=4)
    run_dir = tmp_path / "run_overfit"

    cfg = TrainConfig(
        data_roots=[str(data_root)],
        out_dir=str(run_dir),
        input_mode="clean",
        epochs=8,
        batch_size=2,
        lr=5e-3,
        warmup_epochs=1,
        base_channels=8,
        levels=2,
        crop_size=64,
        num_workers=0,
        seed=7,
        val_fraction=0.25,
        val_every=4,
        save_every=8,
        gallery_size=2,
        device="cpu",
        no_amp=True,
        overfit_n=2,
    )
    train(cfg)

    rows = _read_jsonl(run_dir / "metrics.jsonl")
    assert len(rows) == 8
    initial_loss = float(rows[0]["train_loss"])
    final_loss = float(rows[-1]["train_loss"])
    assert final_loss < initial_loss


def test_restore_rng_state_normalizes_non_byte_tensor_to_cpu_uint8() -> None:
    state = capture_rng_state()
    expected = torch.rand(4)

    # Simulate a checkpoint where torch.load(..., map_location=device) or dtype conversion
    # leaves torch_cpu / torch_cuda as a non-ByteTensor (e.g., int64 or non-CPU tensor).
    mutated = dict(state)
    mutated["torch_cpu"] = state["torch_cpu"].to(dtype=torch.int64)
    if "torch_cuda" in state:
        mutated["torch_cuda"] = [s.to(dtype=torch.int64) for s in state["torch_cuda"]]

    restore_rng_state(mutated)
    restored = torch.rand(4)
    assert torch.equal(expected, restored)
