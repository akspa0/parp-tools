"""CUDA/CPU training loop, resume handling, and evaluation for Stage 1 Canonicalizer (Spec 326)."""

from __future__ import annotations

import math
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
from minimap_lab.dataset import CurationFilter, TileRecord, split_tiles
from minimap_lab.stage1.dataset import (
    Stage1TileDataset,
    discover_stage1_tiles,
    load_stage1_manifest_splits,
)
from minimap_lab.stage1.losses import Stage1LossWeights, compute_stage1_losses
from minimap_lab.stage1.model import CanonicalizerConfig, CanonicalizerUNet
from minimap_lab.stage1.visuals import save_stage1_contact_sheet

__all__ = [
    "Stage1MetricTracker",
    "Stage1TrainConfig",
    "compute_stage1_tile_metrics",
    "evaluate_stage1_checkpoint",
    "train_stage1",
]


@dataclass
class Stage1TrainConfig:
    """Serializable configuration for a Stage 1 Canonicalizer training run."""

    data_roots: list[str] = field(default_factory=list)
    out_dir: str = ""
    manifest: str | None = None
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
    photometric_jitter: bool = True
    jitter_strength: float = 0.08
    loss_weights: dict[str, float] = field(default_factory=lambda: asdict(Stage1LossWeights()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Stage1TrainConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def _binary_iou(pred_prob: torch.Tensor, gt_mask: torch.Tensor, threshold: float = 0.5) -> float:
    pred_bin = pred_prob >= threshold
    gt_bin = gt_mask >= threshold
    union = int((pred_bin | gt_bin).sum().item())
    if union == 0:
        return 1.0
    inter = int((pred_bin & gt_bin).sum().item())
    return float(inter) / float(union)


def compute_stage1_tile_metrics(
    pred_clean: torch.Tensor,
    pred_obj_logits: torch.Tensor,
    pred_water_logits: torch.Tensor,
    gt_clean: torch.Tensor,
    gt_obj: torch.Tensor,
    gt_water: torch.Tensor,
) -> dict[str, float]:
    """Compute per-tile Stage 1 metrics on single (C, H, W) tensors."""
    pc = pred_clean.detach().float().cpu()
    gc = gt_clean.detach().float().cpu()
    po = torch.sigmoid(pred_obj_logits.detach().float().cpu())
    pw = torch.sigmoid(pred_water_logits.detach().float().cpu())
    go = gt_obj.detach().float().cpu()
    gw = gt_water.detach().float().cpu()

    clean_l1 = float((pc - gc).abs().mean().item())
    clean_mse = float(((pc - gc) ** 2).mean().item())
    clean_psnr = float(10.0 * math.log10(1.0 / max(clean_mse, 1e-10)))

    obj_region = go >= 0.5
    if bool(obj_region.any().item()):
        expanded = obj_region.expand_as(pc)
        clean_obj_l1 = float((pc - gc).abs()[expanded].mean().item())
    else:
        clean_obj_l1 = float("nan")

    obj_iou = _binary_iou(po, go)
    water_iou = _binary_iou(pw, gw)

    return {
        "clean_l1": clean_l1,
        "clean_psnr": clean_psnr,
        "clean_obj_l1": clean_obj_l1,
        "obj_iou": obj_iou,
        "water_iou": water_iou,
    }


class Stage1MetricTracker:
    """Streaming accumulator for Stage 1 validation metrics and losses."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tile_count = 0
        self._sum_clean_l1 = 0.0
        self._sum_clean_psnr = 0.0
        self._sum_clean_obj_l1 = 0.0
        self._count_clean_obj_l1 = 0
        self._sum_obj_iou = 0.0
        self._sum_water_iou = 0.0
        self._loss_sums: dict[str, float] = {}
        self._loss_weight_sum = 0.0

    def update(
        self,
        preds: dict[str, torch.Tensor],
        batch: dict[str, Any],
        loss_dict: dict[str, torch.Tensor] | None = None,
    ) -> list[dict[str, float]]:
        bsz = int(preds["clean"].shape[0])
        per_tile: list[dict[str, float]] = []

        for idx in range(bsz):
            tm = compute_stage1_tile_metrics(
                pred_clean=preds["clean"][idx],
                pred_obj_logits=preds["obj_logits"][idx],
                pred_water_logits=preds["water_logits"][idx],
                gt_clean=batch["i_clean"][idx],
                gt_obj=batch["m_obj"][idx],
                gt_water=batch["m_water"][idx],
            )
            per_tile.append(tm)
            self._tile_count += 1
            self._sum_clean_l1 += tm["clean_l1"]
            self._sum_clean_psnr += tm["clean_psnr"]
            self._sum_obj_iou += tm["obj_iou"]
            self._sum_water_iou += tm["water_iou"]
            if math.isfinite(tm["clean_obj_l1"]):
                self._sum_clean_obj_l1 += tm["clean_obj_l1"]
                self._count_clean_obj_l1 += 1

        if loss_dict is not None:
            self._loss_weight_sum += float(bsz)
            for key, val in loss_dict.items():
                scalar = float(val.detach().item())
                self._loss_sums[key] = self._loss_sums.get(key, 0.0) + scalar * float(bsz)

        return per_tile

    def compute(self) -> dict[str, float]:
        denom = max(self._tile_count, 1)
        result: dict[str, float] = {
            "clean_l1": self._sum_clean_l1 / denom,
            "clean_psnr": self._sum_clean_psnr / denom,
            "clean_obj_l1": (
                self._sum_clean_obj_l1 / self._count_clean_obj_l1
                if self._count_clean_obj_l1 > 0
                else 0.0
            ),
            "obj_iou": self._sum_obj_iou / denom,
            "water_iou": self._sum_water_iou / denom,
        }
        if self._loss_weight_sum > 0.0:
            for key, total in self._loss_sums.items():
                result[f"loss_{key}"] = total / self._loss_weight_sum
        return result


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
    loss_weights: Stage1LossWeights,
    amp_dtype: torch.dtype | None,
    gallery_size: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    tracker = Stage1MetricTracker()
    gallery: list[dict[str, Any]] = []

    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, device)
        ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            preds = model(batch["i_real"])
        losses = compute_stage1_losses(preds, batch, loss_weights)
        per_tile = tracker.update(preds, batch, losses)

        if len(gallery) < gallery_size:
            tile_ids = batch["tile_id"]
            obj_probs = torch.sigmoid(preds["obj_logits"].detach().float())
            water_probs = torch.sigmoid(preds["water_logits"].detach().float())
            for idx, tm in enumerate(per_tile):
                if len(gallery) >= gallery_size:
                    break
                gallery.append(
                    {
                        "tile_id": tile_ids[idx],
                        "i_real": batch["i_real"][idx].detach().cpu(),
                        "i_clean_gt": batch["i_clean"][idx].detach().cpu(),
                        "i_clean_pred": preds["clean"][idx].detach().float().cpu(),
                        "m_obj_gt": batch["m_obj"][idx].detach().cpu(),
                        "m_obj_pred": obj_probs[idx].cpu(),
                        "m_water_gt": batch["m_water"][idx].detach().cpu(),
                        "m_water_pred": water_probs[idx].cpu(),
                        "clean_psnr": tm["clean_psnr"],
                        "obj_iou": tm["obj_iou"],
                        "water_iou": tm["water_iou"],
                    }
                )

    return tracker.compute(), gallery


def train_stage1(config: Stage1TrainConfig, resume: str | None = None) -> dict[str, Any]:
    """Run Stage 1 Canonicalizer training with EMA, atomic checkpoints, and resume."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(config.device)
    amp_dtype, scaler = resolve_amp(device, config.no_amp, config.amp_mode)
    seed_everything(config.seed)

    if config.manifest:
        train_tiles, val_tiles, manifest_meta = load_stage1_manifest_splits(config.manifest)
        if config.overfit_n > 0:
            subset = train_tiles[: config.overfit_n]
            train_tiles, val_tiles = list(subset), list(subset)
        if not train_tiles:
            raise RuntimeError(f"Coreset manifest {config.manifest} contains no Stage 1 training tiles.")
        if not val_tiles:
            raise RuntimeError(f"Coreset manifest {config.manifest} contains no Stage 1 validation tiles.")
        total_tile_count = len(train_tiles) + len(val_tiles)
        stats = manifest_meta.get("stats") if isinstance(manifest_meta.get("stats"), dict) else {}
        stats_suffix = f", stats={stats}" if stats else ""
        print(
            f"[stage1] Loaded coreset manifest {config.manifest}: "
            f"train={len(train_tiles)}, val={len(val_tiles)}{stats_suffix}"
        )
    else:
        curation_filter = CurationFilter(
            enabled=config.curate,
            max_water_fraction=config.max_water_fraction,
            min_height_range=config.min_height_range,
            min_shade_std=config.min_shade_std,
        )
        curation_stats: dict[str, int] = {}
        all_tiles = discover_stage1_tiles(
            config.data_roots,
            curation=curation_filter,
            curation_stats=curation_stats,
        )
        if config.curate:
            print(
                f"[minimap_lab.stage1] Curation: kept={curation_stats.get('kept', 0)}/{curation_stats.get('total', 0)} "
                f"(dropped={curation_stats.get('dropped', 0)}: ocean={curation_stats.get('ocean', 0)}, "
                f"whiteplate={curation_stats.get('whiteplate', 0)}, "
                f"blackplate={curation_stats.get('blackplate', 0)}, "
                f"blank_minimap={curation_stats.get('blank_minimap', 0)}, "
                f"flat={curation_stats.get('flat', 0)})"
            )
        if not all_tiles:
            raise RuntimeError(
                f"No valid Stage 1 tiles (with i_real.png and i_clean.png) discovered under {config.data_roots}."
            )

        train_tiles, val_tiles = split_tiles(
            all_tiles,
            val_fraction=config.val_fraction,
            seed=config.seed,
            overfit_n=config.overfit_n,
        )
        total_tile_count = len(all_tiles)
    val_tile_ids = [t.tile_id for t in val_tiles]

    train_ds = Stage1TileDataset(
        train_tiles,
        crop_size=config.crop_size,
        is_train=True,
        photometric_jitter=config.photometric_jitter,
        jitter_strength=config.jitter_strength,
    )
    val_ds = Stage1TileDataset(
        val_tiles,
        crop_size=config.crop_size,
        is_train=False,
        photometric_jitter=False,
    )
    pin = device.type == "cuda"
    persistent = config.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin,
        persistent_workers=persistent,
    )

    model_cfg = CanonicalizerConfig(
        in_channels=3,
        base_channels=config.base_channels,
        levels=config.levels,
    )
    model = CanonicalizerUNet(model_cfg).to(device)
    ema = ModelEMA(model, decay=config.ema_decay)
    ema.module.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = build_scheduler(optimizer, config.epochs, config.warmup_epochs)
    loss_weights = Stage1LossWeights(**config.loss_weights)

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
            scheduler = build_scheduler(
                optimizer,
                config.epochs,
                config.warmup_epochs,
                last_epoch=ckpt_epoch - 1,
            )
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
        print(
            f"[minimap_lab.stage1] Resumed from {resume_path} at epoch {ckpt_epoch} "
            f"(global_step={global_step})"
        )

    atomic_json_save(config.to_dict(), out_dir / "config.json")
    print(
        f"[minimap_lab.stage1] Tiles: total={total_tile_count} train={len(train_tiles)} val={len(val_tiles)} | "
        f"epochs={start_epoch}..{config.epochs} | amp={amp_dtype}"
    )
    print(
        f"{'Epoch':>7} {'LR':>10} {'TrLoss':>9} {'ValLoss':>9} {'CleanPSNR':>10} "
        f"{'ObjIoU':>7} {'WatIoU':>7} {'Sec':>6}"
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
            ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                preds = model(batch["i_real"])
            losses = compute_stage1_losses(preds, batch, loss_weights)
            loss = losses["total"]

            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                consecutive_nonfinite += 1
                bad_terms = {k: float(v.detach().item()) for k, v in losses.items()}
                tile_sample = list(batch.get("tile_id", []))[:4]
                print(
                    f"[minimap_lab.stage1] WARNING: non-finite loss at epoch {epoch} "
                    f"step {global_step + 1} (tiles={tile_sample}): {bad_terms} — skipping step"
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
                        f"[minimap_lab.stage1] WARNING: non-finite grad_norm={float(grad_norm):.4g} "
                        f"at epoch {epoch} step {global_step + 1} (bad_params={bad_params}) — skipping step"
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
                        f"[minimap_lab.stage1] WARNING: non-finite grad_norm={float(grad_norm):.4g} "
                        f"at epoch {epoch} step {global_step + 1} (bad_params={bad_params}) — skipping step"
                    )
                    if consecutive_nonfinite >= 20:
                        raise RuntimeError(
                            f"Aborting: {consecutive_nonfinite} consecutive non-finite gradient steps at epoch {epoch}."
                        )
                    continue
                optimizer.step()
                ema.update(model)
                consecutive_nonfinite = 0

            bsz = int(batch["i_real"].shape[0])
            train_loss_sum += float(loss.detach().item()) * bsz
            train_samples += bsz
            global_step += 1

        if skipped_nonfinite > 0:
            print(
                f"[minimap_lab.stage1] Note: skipped {skipped_nonfinite} non-finite step(s) in epoch {epoch}."
            )

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = train_loss_sum / max(train_samples, 1)

        do_val = (
            (epoch == 1)
            or (epoch == config.epochs)
            or (config.val_every > 0 and epoch % config.val_every == 0)
        )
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
            save_stage1_contact_sheet(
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
            f"{last_val_metrics.get('clean_psnr', float('nan')):10.2f} "
            f"{last_val_metrics.get('obj_iou', float('nan')):7.3f} "
            f"{last_val_metrics.get('water_iou', float('nan')):7.3f} {elapsed:6.1f}"
        )

        ckpt_payload: dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "stage": 1,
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


def evaluate_stage1_checkpoint(
    ckpt_path: str | Path,
    data_roots: Sequence[str | Path] | None = None,
    out_dir: str | Path | None = None,
    device: str = "auto",
    batch_size: int | None = None,
    num_workers: int = 0,
    gallery_size: int = 8,
    val_fraction: float | None = None,
    overfit_n: int | None = None,
    no_amp: bool = False,
    amp_mode: str = "auto",
    manifest: str | Path | None = None,
) -> dict[str, float]:
    """Standalone Stage 1 checkpoint evaluation writing eval_metrics.json and eval_contact_sheet.png."""
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    exec_device = resolve_device(device)
    amp_dtype, _ = resolve_amp(exec_device, no_amp, amp_mode)
    ckpt = torch.load(ckpt_file, map_location=exec_device, weights_only=False)
    ckpt_cfg = Stage1TrainConfig.from_dict(ckpt["config"])

    eff_batch = batch_size or ckpt_cfg.batch_size
    eff_val_frac = ckpt_cfg.val_fraction if val_fraction is None else val_fraction
    eff_overfit = ckpt_cfg.overfit_n if overfit_n is None else overfit_n
    eff_manifest: str | Path | None = (
        manifest if manifest is not None else (None if data_roots else ckpt_cfg.manifest)
    )

    if eff_manifest:
        train_tiles, val_tiles, _ = load_stage1_manifest_splits(eff_manifest)
        if eff_overfit > 0:
            val_tiles = list(train_tiles[:eff_overfit])
        if not val_tiles:
            raise RuntimeError(f"Coreset manifest {eff_manifest} contains no Stage 1 validation tiles.")
    else:
        roots = [str(r) for r in data_roots] if data_roots else ckpt_cfg.data_roots
        eval_curation = CurationFilter(
            enabled=ckpt_cfg.curate,
            max_water_fraction=ckpt_cfg.max_water_fraction,
            min_height_range=ckpt_cfg.min_height_range,
            min_shade_std=ckpt_cfg.min_shade_std,
        )
        all_tiles = discover_stage1_tiles(roots, curation=eval_curation)
        if not all_tiles:
            raise RuntimeError(f"No valid Stage 1 tiles discovered under {roots}.")

        ckpt_val_ids = set(ckpt.get("val_tile_ids") or [])
        matched: list[TileRecord] = [t for t in all_tiles if t.tile_id in ckpt_val_ids]
        if matched and not data_roots:
            val_tiles = matched
        else:
            _, val_tiles = split_tiles(
                all_tiles,
                val_fraction=eff_val_frac,
                seed=ckpt_cfg.seed,
                overfit_n=eff_overfit,
            )

    val_ds = Stage1TileDataset(
        val_tiles,
        crop_size=ckpt_cfg.crop_size,
        is_train=False,
        photometric_jitter=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eff_batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(exec_device.type == "cuda"),
    )

    model_cfg = CanonicalizerConfig(
        in_channels=3,
        base_channels=ckpt_cfg.base_channels,
        levels=ckpt_cfg.levels,
    )
    model = CanonicalizerUNet(model_cfg).to(exec_device)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)

    loss_weights = Stage1LossWeights(**ckpt_cfg.loss_weights)
    metrics, gallery = _run_validation(
        model, val_loader, exec_device, loss_weights, amp_dtype, gallery_size
    )

    dest_dir = Path(out_dir) if out_dir is not None else ckpt_file.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint": str(ckpt_file),
        "stage": 1,
        "epoch": int(ckpt.get("epoch", 0)),
        "tile_count": len(val_tiles),
        "metrics": metrics,
    }
    atomic_json_save(payload, dest_dir / "eval_metrics.json")
    save_stage1_contact_sheet(
        gallery, dest_dir / "eval_contact_sheet.png", max_tiles=gallery_size
    )
    print(
        f"[minimap_lab.stage1] Eval complete ({len(val_tiles)} tiles) -> {dest_dir / 'eval_metrics.json'}"
    )
    return metrics
