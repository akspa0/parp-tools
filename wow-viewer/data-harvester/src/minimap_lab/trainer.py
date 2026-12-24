"""CUDA/CPU training loop, resume handling, and standalone checkpoint evaluation (Spec 326)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from minimap_lab.checkpoint import (
    CHECKPOINT_VERSION,
    ModelEMA,
    atomic_json_save,
    atomic_torch_save,
    build_scheduler,
    capture_rng_state,
    load_existing_history,
    resolve_amp,
    resolve_device,
    resolve_resume_path,
    restore_rng_state,
    seed_everything,
    write_history,
)
from minimap_lab.dataset import (
    CurationFilter,
    FactorTileDataset,
    TileRecord,
    discover_tiles,
    split_tiles,
)
from minimap_lab.losses import IntrinsicLossWeights, compute_intrinsic_losses
from minimap_lab.metrics import MetricTracker
from minimap_lab.model import IntrinsicDecompConfig, IntrinsicDecompUNet
from minimap_lab.visuals import save_validation_contact_sheet

__all__ = ["CHECKPOINT_VERSION", "ModelEMA", "TrainConfig", "evaluate_checkpoint", "resolve_device", "train"]


@dataclass
class TrainConfig:
    """Serializable configuration for an intrinsic decomposition training run."""

    data_roots: list[str]
    out_dir: str
    input_mode: str = "clean"
    sun_mode: str = "meta"
    map_filter: list[str] = field(default_factory=list)
    epochs: int = 50
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    base_channels: int = 48
    levels: int = 4
    crop_size: int = 256
    num_workers: int = 0
    seed: int = 42
    val_fraction: float = 0.1
    val_every: int = 5
    save_every: int = 10
    gallery_size: int = 8
    device: str = "auto"
    no_amp: bool = False
    amp_mode: str = "auto"
    ema_decay: float = 0.995
    overfit_n: int = 0
    curate: bool = True
    max_water_fraction: float = 0.90
    min_height_range: float = 1.0
    min_shade_std: float = 0.008
    loss_weights: dict[str, float] = field(default_factory=lambda: asdict(IntrinsicLossWeights()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    non_blocking = device.type == "cuda"
    return {
        k: (v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


@torch.no_grad()
def _run_validation(
    model: nn.Module,
    val_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    loss_weights: IntrinsicLossWeights,
    amp_dtype: torch.dtype | None,
    gallery_size: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    tracker = MetricTracker()
    gallery: list[dict[str, Any]] = []

    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, device)
        ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        with ctx:
            preds = model(batch["input"])
        losses = compute_intrinsic_losses(preds, batch, loss_weights)
        per_tile = tracker.update(preds, batch, losses)

        if len(gallery) < gallery_size:
            tile_ids = batch["tile_id"]
            for idx, tm in enumerate(per_tile):
                if len(gallery) >= gallery_size:
                    break
                gallery.append(
                    {
                        "tile_id": tile_ids[idx],
                        "input": batch["input"][idx].detach().cpu(),
                        "albedo_gt": batch["albedo"][idx].detach().cpu(),
                        "albedo_pred": preds["albedo"][idx].detach().float().cpu(),
                        "shade_gt": batch["shade"][idx].detach().cpu(),
                        "shade_pred": preds["shade"][idx].detach().float().cpu(),
                        "normal_gt": batch["normal"][idx].detach().cpu(),
                        "normal_pred": preds["normal"][idx].detach().float().cpu(),
                        "ambient": float(batch["ambient"][idx].detach().item()),
                        "normal_ang_deg": tm["normal_ang_deg"],
                        "shade_pearson_r": tm["shade_pearson_r"],
                    }
                )

    return tracker.compute(), gallery


def train(
    config: TrainConfig,
    resume: str | None = None,
    init_from: str | None = None,
) -> dict[str, Any]:
    """Run full intrinsic decomposition training with EMA, atomic checkpoints, and resume."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(config.device)
    amp_dtype, scaler = resolve_amp(device, config.no_amp, config.amp_mode)
    seed_everything(config.seed)

    curation_filter = CurationFilter(
        enabled=config.curate,
        max_water_fraction=config.max_water_fraction,
        min_height_range=config.min_height_range,
        min_shade_std=config.min_shade_std,
    )
    curation_stats: dict[str, int] = {}
    all_tiles = discover_tiles(
        config.data_roots,
        input_mode=config.input_mode,
        curation=curation_filter,
        curation_stats=curation_stats,
        map_filter=config.map_filter or None,
    )
    if config.curate:
        print(
            f"[minimap_lab] Curation: kept={curation_stats.get('kept', 0)}/{curation_stats.get('total', 0)} "
            f"(dropped={curation_stats.get('dropped', 0)}: ocean={curation_stats.get('ocean', 0)}, "
            f"whiteplate={curation_stats.get('whiteplate', 0)}, flat={curation_stats.get('flat', 0)})"
        )
    if not all_tiles:
        raise RuntimeError(f"No valid factor tiles discovered under {config.data_roots} (mode={config.input_mode}).")

    train_tiles, val_tiles = split_tiles(all_tiles, val_fraction=config.val_fraction, overfit_n=config.overfit_n)
    val_tile_ids = [t.tile_id for t in val_tiles]

    train_ds = FactorTileDataset(
        train_tiles,
        crop_size=config.crop_size,
        is_train=True,
        input_mode=config.input_mode,
        sun_mode=config.sun_mode,
    )
    val_ds = FactorTileDataset(
        val_tiles,
        crop_size=config.crop_size,
        is_train=False,
        input_mode=config.input_mode,
        sun_mode=config.sun_mode,
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers, pin_memory=pin)

    model_cfg = IntrinsicDecompConfig(in_channels=3, base_channels=config.base_channels, levels=config.levels)
    model = IntrinsicDecompUNet(model_cfg).to(device)
    ema = ModelEMA(model, decay=config.ema_decay)
    ema.module.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = build_scheduler(optimizer, config.epochs, config.warmup_epochs)
    loss_weights = IntrinsicLossWeights(**config.loss_weights)

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    last_val_metrics: dict[str, float] = {}
    history_rows: list[dict[str, Any]] = []

    metrics_jsonl = out_dir / "metrics.jsonl"
    metrics_csv = out_dir / "metrics.csv"

    resume_path = resolve_resume_path(out_dir, resume)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("ema_state") is not None:
            ema.load_state_dict(ckpt["ema_state"])
            ema.num_updates = int(ckpt.get("ema_num_updates", ckpt.get("global_step", 0)))
        optimizer.load_state_dict(ckpt["optimizer_state"])
        ckpt_epoch = int(ckpt["epoch"])
        ckpt_orig_epochs = int(ckpt.get("config", {}).get("epochs", ckpt_epoch))
        if config.epochs > ckpt_orig_epochs:
            scheduler = build_scheduler(optimizer, config.epochs, config.warmup_epochs, last_epoch=ckpt_epoch - 1)
        elif ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        restore_rng_state(ckpt.get("rng_state"))
        start_epoch = ckpt_epoch + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        last_val_metrics = dict(ckpt.get("last_val_metrics", {}))
        history_rows = load_existing_history(metrics_jsonl, max_epoch=ckpt_epoch)
        print(f"[minimap_lab] Resumed from {resume_path} at epoch {ckpt_epoch} (global_step={global_step})")
    elif init_from is not None:
        init_path = Path(init_from)
        if not init_path.is_file():
            raise FileNotFoundError(f"Init checkpoint not found: {init_path}")
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        init_weights = init_ckpt.get("ema_state") or init_ckpt["model_state"]
        model.load_state_dict(init_weights)
        ema.load_state_dict(init_weights)
        ema.num_updates = 0
        print(f"[minimap_lab] Warm-started weights from {init_path} (fresh optimizer & schedule)")

    atomic_json_save(config.to_dict(), out_dir / "config.json")
    print(
        f"[minimap_lab] Tiles: total={len(all_tiles)} train={len(train_tiles)} val={len(val_tiles)} | "
        f"input={config.input_mode} sun={config.sun_mode} | epochs={start_epoch}..{config.epochs} | amp={amp_dtype}"
    )
    print(
        f"{'Epoch':>7} {'LR':>10} {'TrLoss':>9} {'ValLoss':>9} {'AlbPSNR':>8} "
        f"{'ShR':>7} {'ShHPR':>7} {'AngDeg':>7} {'RecL1':>7} {'Sec':>6}"
    )

    for epoch in range(start_epoch, config.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        skipped_nonfinite = 0
        consecutive_nonfinite = 0

        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
            with ctx:
                preds = model(batch["input"])
            losses = compute_intrinsic_losses(preds, batch, loss_weights)
            loss = losses["total"]

            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                consecutive_nonfinite += 1
                bad_terms = {k: float(v.detach().item()) for k, v in losses.items()}
                tile_sample = list(batch.get("tile_id", []))[:4]
                print(
                    f"[minimap_lab] WARNING: non-finite loss at epoch {epoch} step {global_step + 1} "
                    f"(tiles={tile_sample}): {bad_terms} — skipping step"
                )
                optimizer.zero_grad(set_to_none=True)
                if consecutive_nonfinite >= 20:
                    raise RuntimeError(
                        f"Aborting: {consecutive_nonfinite} consecutive non-finite training steps at epoch {epoch}."
                    )
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if torch.isfinite(grad_norm):
                    scaler.step(optimizer)
                    scaler.update()
                    ema.update(model)
                    consecutive_nonfinite = 0
                else:
                    bad_params = [
                        n for n, p in model.named_parameters()
                        if p.grad is not None and not torch.isfinite(p.grad).all()
                    ][:4]
                    skipped_nonfinite += 1
                    consecutive_nonfinite += 1
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        f"[minimap_lab] WARNING: non-finite grad_norm={float(grad_norm):.4g} at epoch {epoch} "
                        f"step {global_step + 1} (bad_params={bad_params}) — skipping step"
                    )
                    if consecutive_nonfinite >= 20:
                        raise RuntimeError(
                            f"Aborting: {consecutive_nonfinite} consecutive non-finite gradient steps at epoch {epoch}."
                        )
                    continue
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(grad_norm):
                    bad_params = [
                        n for n, p in model.named_parameters()
                        if p.grad is not None and not torch.isfinite(p.grad).all()
                    ][:4]
                    skipped_nonfinite += 1
                    consecutive_nonfinite += 1
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        f"[minimap_lab] WARNING: non-finite grad_norm={float(grad_norm):.4g} at epoch {epoch} "
                        f"step {global_step + 1} (bad_params={bad_params}) — skipping step"
                    )
                    if consecutive_nonfinite >= 20:
                        raise RuntimeError(
                            f"Aborting: {consecutive_nonfinite} consecutive non-finite gradient steps at epoch {epoch}."
                        )
                    continue
                optimizer.step()
                ema.update(model)
                consecutive_nonfinite = 0

            bsz = int(batch["input"].shape[0])
            train_loss_sum += float(loss.detach().item()) * bsz
            train_samples += bsz
            global_step += 1

        if skipped_nonfinite > 0:
            print(f"[minimap_lab] Note: skipped {skipped_nonfinite} non-finite step(s) in epoch {epoch}.")

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)

        do_val = (epoch == 1) or (epoch == config.epochs) or (config.val_every > 0 and epoch % config.val_every == 0)
        is_best = False
        if do_val:
            val_metrics, gallery = _run_validation(
                ema.module, val_loader, device, loss_weights, amp_dtype, config.gallery_size
            )
            last_val_metrics = val_metrics
            val_loss = float(val_metrics.get("loss_total", float("inf")))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                is_best = True
            save_validation_contact_sheet(
                gallery, previews_dir / f"val_epoch_{epoch:04d}.png", max_tiles=config.gallery_size
            )

        elapsed = time.perf_counter() - t0
        row: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": current_lr,
            "train_loss": train_loss,
            "val_ran": do_val,
            "elapsed_sec": elapsed,
        }
        for key, val in last_val_metrics.items():
            row[f"val_{key}"] = val
        history_rows.append(row)
        write_history(history_rows, metrics_jsonl, metrics_csv)

        val_loss_disp = last_val_metrics.get("loss_total", float("nan"))
        print(
            f"{epoch:4d}/{config.epochs:<2d} {current_lr:10.2e} {train_loss:9.4f} {val_loss_disp:9.4f} "
            f"{last_val_metrics.get('albedo_psnr', float('nan')):8.2f} "
            f"{last_val_metrics.get('shade_pearson_r', float('nan')):7.3f} "
            f"{last_val_metrics.get('shade_hp_r', float('nan')):7.3f} "
            f"{last_val_metrics.get('normal_ang_deg', float('nan')):7.2f} "
            f"{last_val_metrics.get('phys_recon_l1', float('nan')):7.4f} {elapsed:6.1f}"
        )

        ckpt_payload: dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "config": config.to_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "model_state": model.state_dict(),
            "ema_state": ema.state_dict(),
            "ema_num_updates": ema.num_updates,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "rng_state": capture_rng_state(),
            "val_tile_ids": val_tile_ids,
            "last_val_metrics": last_val_metrics,
        }
        atomic_torch_save(ckpt_payload, out_dir / "last.pt")
        if is_best:
            atomic_torch_save(ckpt_payload, out_dir / "best.pt")
        if config.save_every > 0 and epoch % config.save_every == 0:
            atomic_torch_save(ckpt_payload, out_dir / f"epoch_{epoch:04d}.pt")

    return {
        "out_dir": str(out_dir),
        "final_epoch": config.epochs,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "last_val_metrics": last_val_metrics,
    }


def evaluate_checkpoint(
    ckpt_path: str | Path,
    data_roots: Sequence[str | Path] | None = None,
    out_dir: str | Path | None = None,
    device: str = "auto",
    input_mode: str | None = None,
    batch_size: int | None = None,
    num_workers: int = 0,
    gallery_size: int = 8,
    val_fraction: float | None = None,
    overfit_n: int | None = None,
    no_amp: bool = False,
) -> dict[str, float]:
    """Standalone checkpoint evaluation writing eval_metrics.json and eval_contact_sheet.png."""
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    exec_device = resolve_device(device)
    amp_dtype, _ = resolve_amp(exec_device, no_amp)
    ckpt = torch.load(ckpt_file, map_location=exec_device, weights_only=False)
    ckpt_cfg = TrainConfig.from_dict(ckpt["config"])

    roots = [str(r) for r in data_roots] if data_roots else ckpt_cfg.data_roots
    eff_mode = input_mode or ckpt_cfg.input_mode
    eff_batch = batch_size or ckpt_cfg.batch_size
    eff_val_frac = ckpt_cfg.val_fraction if val_fraction is None else val_fraction
    eff_overfit = ckpt_cfg.overfit_n if overfit_n is None else overfit_n

    eval_curation = CurationFilter(
        enabled=ckpt_cfg.curate,
        max_water_fraction=ckpt_cfg.max_water_fraction,
        min_height_range=ckpt_cfg.min_height_range,
        min_shade_std=ckpt_cfg.min_shade_std,
    )
    all_tiles = discover_tiles(
        roots,
        input_mode=eff_mode,
        curation=eval_curation,
        map_filter=ckpt_cfg.map_filter or None,
    )
    if not all_tiles:
        raise RuntimeError(f"No valid factor tiles discovered under {roots} (mode={eff_mode}).")

    ckpt_val_ids = set(ckpt.get("val_tile_ids") or [])
    matched: list[TileRecord] = [t for t in all_tiles if t.tile_id in ckpt_val_ids]
    if matched and not data_roots:
        val_tiles = matched
    else:
        _, val_tiles = split_tiles(all_tiles, val_fraction=eff_val_frac, overfit_n=eff_overfit)

    val_ds = FactorTileDataset(
        val_tiles,
        crop_size=ckpt_cfg.crop_size,
        is_train=False,
        input_mode=eff_mode,
        sun_mode=ckpt_cfg.sun_mode,
    )
    val_loader = DataLoader(val_ds, batch_size=eff_batch, shuffle=False, num_workers=num_workers)

    model_cfg = IntrinsicDecompConfig(
        in_channels=3, base_channels=ckpt_cfg.base_channels, levels=ckpt_cfg.levels
    )
    model = IntrinsicDecompUNet(model_cfg).to(exec_device)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)

    loss_weights = IntrinsicLossWeights(**ckpt_cfg.loss_weights)
    metrics, gallery = _run_validation(model, val_loader, exec_device, loss_weights, amp_dtype, gallery_size)

    dest_dir = Path(out_dir) if out_dir is not None else ckpt_file.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint": str(ckpt_file),
        "epoch": int(ckpt.get("epoch", 0)),
        "tile_count": len(val_tiles),
        "metrics": metrics,
    }
    atomic_json_save(payload, dest_dir / "eval_metrics.json")
    save_validation_contact_sheet(gallery, dest_dir / "eval_contact_sheet.png", max_tiles=gallery_size)
    print(f"[minimap_lab] Eval complete ({len(val_tiles)} tiles) -> {dest_dir / 'eval_metrics.json'}")
    return metrics
