"""CUDA/CPU training loop, Spectral-Norm PatchGAN adversarial step, resume, and hillshade previews."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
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
    restore_rng_state,
    seed_everything,
    write_history,
)
from minimap_lab.dataset import CurationFilter
from minimap_lab.stage3c.dataset import (
    Stage3CDataset,
    Stage3CTileRecord,
    compute_central_diff_normals_257,
    discover_stage3c_tiles,
    load_stage3c_manifest_splits,
    split_stage3c_tiles,
)
from minimap_lab.stage3c.losses import (
    Stage3CLossConfig,
    Stage3CMetricTracker,
    compute_stage3c_generator_losses,
    hinge_d_loss,
)
from minimap_lab.stage3c.model import (
    TerrainGeometryDiscriminator,
    TerrainRefinerConfig,
    TerrainRefinerUNet,
    extract_geometry_features,
)

__all__ = [
    "Stage3CTrainConfig",
    "evaluate_stage3c_checkpoint",
    "resolve_stage3c_resume_path",
    "save_stage3c_val_preview",
    "train_stage3c",
]

_PREVIEW_PANEL_SIZE = 256
_PREVIEW_HEADER_HEIGHT = 28
_PREVIEW_SUBHEADER_HEIGHT = 22
_SUN_DIR_HILLSHADE = np.array([-0.5, -0.5, 0.70710678], dtype=np.float32)

# Diverging blue -> white -> red colormap for signed height error
_DIVERGING_STOPS = np.array(
    [
        [0.00, 22.0, 58.0, 168.0],
        [0.25, 92.0, 154.0, 232.0],
        [0.50, 244.0, 245.0, 248.0],
        [0.75, 236.0, 128.0, 96.0],
        [1.00, 178.0, 24.0, 42.0],
    ],
    dtype=np.float64,
)


@dataclass
class Stage3CTrainConfig:
    """Serializable configuration for a Stage 3C terrain refiner training run."""

    data_roots: list[str] = field(default_factory=list)
    out_dir: str = ""
    manifest: str | None = None
    map_filter: list[str] = field(default_factory=list)
    epochs: int = 80
    batch_size: int = 8
    lr: float = 3e-4
    d_lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    base_channels: int = 48
    levels: int = 4
    height_norm_yards: float = 100.0
    max_inner_dev_yards: float = 12.0
    disc_base_channels: int = 32
    num_workers: int = 0
    seed: int = 42
    val_fraction: float = 0.1
    val_every: int = 5
    save_every: int = 10
    gallery_size: int = 6
    device: str = "auto"
    no_amp: bool = False
    amp_mode: str = "auto"
    ema_decay: float = 0.995
    overfit_n: int = 0
    curate: bool = True
    max_water_fraction: float = 0.90
    min_height_range: float = 1.0
    min_shade_std: float = 0.008
    wdl_drop_prob: float = 0.35
    mprr_drop_prob: float = 0.40
    donor_drop_prob: float = 0.35
    d4_augment: bool = True
    loss_config: dict[str, Any] = field(default_factory=lambda: asdict(Stage3CLossConfig()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Stage3CTrainConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def resolve_stage3c_resume_path(out_dir: Path, resume: str | None) -> Path | None:
    """Resolve `--resume auto|<path>` checking `latest.pt` first then `last.pt`."""
    if not resume:
        return None
    if resume == "auto":
        for name in ("latest.pt", "last.pt"):
            candidate = out_dir / name
            if candidate.is_file():
                return candidate
        return None
    path = Path(resume)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    non_blocking = device.type == "cuda"
    return {
        k: (v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def _render_hillshade_rgb(height_257: np.ndarray) -> Image.Image:
    """Render crisp 3D directional Lambertian hillshade RGB from `(257, 257)` heightfield."""
    h = np.nan_to_num(np.asarray(height_257, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    normals = compute_central_diff_normals_257(h)
    # Match world-axis orientation (-ny, -nx, nz) for intuitive NW sunlight
    world_n = np.stack([-normals[..., 1], -normals[..., 0], normals[..., 2]], axis=-1)
    lam = np.clip(np.sum(world_n * _SUN_DIR_HILLSHADE[None, None, :], axis=-1), 0.0, 1.0)
    # Ambient + directional contrast + subtle elevation tint so ridges & cliffs pop clearly
    shade = np.clip(0.20 + 0.85 * lam, 0.0, 1.0)
    h_min = float(np.percentile(h, 2.0))
    h_max = float(np.percentile(h, 98.0))
    elev = np.clip((h - h_min) / max(h_max - h_min, 1e-3), 0.0, 1.0)
    r = np.clip((0.76 + 0.24 * elev) * shade * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    g = np.clip((0.78 + 0.18 * elev) * shade * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    b = np.clip((0.80 + 0.14 * elev) * shade * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE):
        img = img.resize((_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _render_signed_error_rgb(pred_257: np.ndarray, gt_257: np.ndarray) -> Image.Image:
    pred = np.nan_to_num(np.asarray(pred_257, dtype=np.float64), nan=0.0)
    gt = np.nan_to_num(np.asarray(gt_257, dtype=np.float64), nan=0.0)
    diff = (pred - np.mean(pred)) - (gt - np.mean(gt))
    lim = max(float(np.percentile(np.abs(diff), 98.0)), 2.0)
    t = np.clip(0.5 + 0.5 * (diff / lim), 0.0, 1.0)
    pos = _DIVERGING_STOPS[:, 0]
    rgb = np.stack(
        [np.interp(t, pos, _DIVERGING_STOPS[:, ch + 1]) for ch in range(3)],
        axis=-1,
    )
    u8 = np.clip(rgb + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if img.size != (_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE):
        img = img.resize((_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def _rgb_chw_to_pil(rgb_chw: torch.Tensor) -> Image.Image:
    arr = rgb_chw.detach().float().cpu().numpy().transpose(1, 2, 0)
    u8 = np.clip(np.nan_to_num(arr, nan=0.0) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if img.size != (_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE):
        img = img.resize((_PREVIEW_PANEL_SIZE, _PREVIEW_PANEL_SIZE), Image.Resampling.BILINEAR)
    return img


def save_stage3c_val_preview(
    gallery: list[dict[str, Any]],
    out_path: Path,
    summary_text: str = "",
    max_tiles: int = 6,
) -> Path:
    """Save 4-panel visual strip `(Minimap RGB | GT 3D Hillshade | Pred 3D Hillshade | Signed Error)`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = gallery[: max(1, int(max_tiles))]
    if not items:
        img = Image.new("RGB", (_PREVIEW_PANEL_SIZE * 4, _PREVIEW_PANEL_SIZE), color=(18, 20, 24))
        tmp = out_path.with_name(out_path.name + ".tmp")
        img.save(tmp, format="PNG")
        os.replace(tmp, out_path)
        return out_path

    cols = 4
    width = cols * _PREVIEW_PANEL_SIZE
    row_h = _PREVIEW_SUBHEADER_HEIGHT + _PREVIEW_PANEL_SIZE
    top_h = _PREVIEW_HEADER_HEIGHT + (_PREVIEW_SUBHEADER_HEIGHT if summary_text else 0)
    total_h = top_h + len(items) * row_h

    canvas = Image.new("RGB", (width, total_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    titles = ("Minimap RGB", "GT 3D Hillshade", "Pred 3D Hillshade", "Signed Error (B-/R+)")
    draw.rectangle([0, 0, width, _PREVIEW_HEADER_HEIGHT], fill=(28, 32, 40))
    for col_idx, title in enumerate(titles):
        x0 = col_idx * _PREVIEW_PANEL_SIZE
        draw.text((x0 + 8, 8), title, fill=(235, 240, 248), font=font)
        if col_idx > 0:
            draw.line([(x0, 0), (x0, total_h)], fill=(45, 50, 60), width=1)

    if summary_text:
        draw.rectangle([0, _PREVIEW_HEADER_HEIGHT, width, top_h], fill=(22, 26, 34))
        draw.text((8, _PREVIEW_HEADER_HEIGHT + 5), summary_text, fill=(210, 224, 242), font=font)

    for row_idx, item in enumerate(items):
        y0 = top_h + row_idx * row_h
        draw.rectangle([0, y0, width, y0 + _PREVIEW_SUBHEADER_HEIGHT], fill=(24, 28, 36))
        gt_h = item["gt_height_257"]
        pred_h = item["pred_height_257"]
        diff_zm = (pred_h - float(np.mean(pred_h))) - (gt_h - float(np.mean(gt_h)))
        tile_mae = float(np.mean(np.abs(diff_zm)))
        label = (
            f"{item['tile_id']}  |  MAE={tile_mae:.2f} yd  |  "
            f"GT range={float(np.max(gt_h) - np.min(gt_h)):.1f} yd  |  "
            f"Pred range={float(np.max(pred_h) - np.min(pred_h)):.1f} yd"
        )
        draw.text((8, y0 + 5), label, fill=(220, 228, 240), font=font)

        panels = (
            _rgb_chw_to_pil(item["rgb"]),
            _render_hillshade_rgb(gt_h),
            _render_hillshade_rgb(pred_h),
            _render_signed_error_rgb(pred_h, gt_h),
        )
        py = y0 + _PREVIEW_SUBHEADER_HEIGHT
        for col_idx, panel in enumerate(panels):
            canvas.paste(panel, (col_idx * _PREVIEW_PANEL_SIZE, py))

    tmp = out_path.with_name(out_path.name + ".tmp")
    canvas.save(tmp, format="PNG")
    os.replace(tmp, out_path)
    return out_path


def _select_stratified_gallery_ids(
    val_tiles: Sequence[Stage3CTileRecord],
    gallery_size: int,
) -> list[str]:
    """Round-robin pick up to `gallery_size` tile IDs across all maps present in `val_tiles`."""
    limit = max(0, int(gallery_size))
    if limit == 0 or not val_tiles:
        return []
    by_map: dict[str, list[Stage3CTileRecord]] = {}
    for tile in val_tiles:
        by_map.setdefault(tile.map_name.lower(), []).append(tile)

    map_keys = sorted(by_map.keys())
    selected: list[str] = []
    round_idx = 0
    while len(selected) < limit:
        added_any = False
        for key in map_keys:
            group = by_map[key]
            if round_idx < len(group):
                selected.append(group[round_idx].tile_id)
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        round_idx += 1
    return selected


@torch.no_grad()
def _run_validation(
    model: nn.Module,
    val_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    loss_cfg: Stage3CLossConfig,
    amp_dtype: torch.dtype | None,
    gallery_tile_ids: Sequence[str],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    tracker = Stage3CMetricTracker(inner_clamp_yards=loss_cfg.inner_clamp_yards)
    wanted_ids = set(gallery_tile_ids)
    gallery_by_id: dict[str, dict[str, Any]] = {}

    for raw_batch in val_loader:
        batch = _move_batch(raw_batch, device)
        ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            preds = model(batch["input"])
        losses = compute_stage3c_generator_losses(preds, batch, loss_cfg, use_adv=False)
        tracker.update(preds, batch, losses)

        if len(gallery_by_id) < len(wanted_ids):
            tile_ids = batch["tile_id"]
            for idx in range(int(batch["input"].shape[0])):
                tid = tile_ids[idx]
                if tid in wanted_ids and tid not in gallery_by_id:
                    gallery_by_id[tid] = {
                        "tile_id": tid,
                        "rgb": batch["input"][idx, :3].detach().cpu(),
                        "gt_height_257": batch["gt_height_257"][idx, 0].detach().float().cpu().numpy(),
                        "pred_height_257": preds["height_257"][idx, 0].detach().float().cpu().numpy(),
                    }

    gallery = [gallery_by_id[tid] for tid in gallery_tile_ids if tid in gallery_by_id]
    return tracker.compute(), gallery


def train_stage3c(
    config: Stage3CTrainConfig,
    resume: str | None = None,
) -> dict[str, Any]:
    """Run full Stage 3C terrain refiner training with EMA, PatchGAN D, atomic checkpoints, and resume."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = out_dir / "val_previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(config.device)
    amp_dtype, scaler = resolve_amp(device, config.no_amp, config.amp_mode)
    seed_everything(config.seed)

    if config.manifest:
        train_tiles, val_tiles, manifest_meta = load_stage3c_manifest_splits(config.manifest)
        if config.overfit_n > 0:
            subset = train_tiles[: config.overfit_n]
            train_tiles, val_tiles = list(subset), list(subset)
        if not train_tiles:
            raise RuntimeError(
                f"Coreset manifest {config.manifest} contains no Stage 3C training tiles."
            )
        if not val_tiles:
            raise RuntimeError(
                f"Coreset manifest {config.manifest} contains no Stage 3C validation tiles."
            )
        total_tile_count = len(train_tiles) + len(val_tiles)
        stats = manifest_meta.get("stats") if isinstance(manifest_meta.get("stats"), dict) else {}
        stats_suffix = f", stats={stats}" if stats else ""
        print(
            f"[stage3c] Loaded coreset manifest {config.manifest}: "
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
        all_tiles = discover_stage3c_tiles(
            config.data_roots,
            curation=curation_filter,
            curation_stats=curation_stats,
            map_filter=config.map_filter or None,
        )
        if config.curate:
            print(
                f"[stage3c] Curation: kept={curation_stats.get('kept', 0)}/{curation_stats.get('total', 0)} "
                f"(dropped={curation_stats.get('dropped', 0)}: ocean={curation_stats.get('ocean', 0)}, "
                f"whiteplate={curation_stats.get('whiteplate', 0)}, "
                f"blackplate={curation_stats.get('blackplate', 0)}, "
                f"blank_minimap={curation_stats.get('blank_minimap', 0)}, "
                f"flat={curation_stats.get('flat', 0)})"
            )
        if not all_tiles:
            raise RuntimeError(f"No valid Stage 3C tiles discovered under {config.data_roots}.")

        train_tiles, val_tiles = split_stage3c_tiles(
            all_tiles,
            val_fraction=config.val_fraction,
            seed=config.seed,
            overfit_n=config.overfit_n,
        )
        total_tile_count = len(all_tiles)
    val_tile_ids = [t.tile_id for t in val_tiles]
    gallery_tile_ids = _select_stratified_gallery_ids(val_tiles, config.gallery_size)

    train_ds = Stage3CDataset(
        train_tiles,
        is_train=True,
        height_norm_yards=config.height_norm_yards,
        wdl_drop_prob=config.wdl_drop_prob,
        mprr_drop_prob=config.mprr_drop_prob,
        donor_drop_prob=config.donor_drop_prob,
        d4_augment=config.d4_augment,
    )
    val_ds = Stage3CDataset(
        val_tiles,
        is_train=False,
        height_norm_yards=config.height_norm_yards,
        d4_augment=False,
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

    model_cfg = TerrainRefinerConfig(
        in_channels=13,
        base_channels=config.base_channels,
        levels=config.levels,
        height_norm_yards=config.height_norm_yards,
        max_inner_dev_yards=config.max_inner_dev_yards,
    )
    model = TerrainRefinerUNet(model_cfg).to(device)
    ema = ModelEMA(model, decay=config.ema_decay)
    ema.module.to(device)

    disc = TerrainGeometryDiscriminator(in_channels=6, base_channels=config.disc_base_channels).to(
        device
    )

    optimizer_g = torch.optim.AdamW(
        model.parameters(), lr=config.lr, betas=(0.9, 0.99), weight_decay=config.weight_decay
    )
    optimizer_d = torch.optim.AdamW(
        disc.parameters(), lr=config.d_lr, betas=(0.5, 0.999), weight_decay=config.weight_decay
    )
    scheduler_g = build_scheduler(optimizer_g, config.epochs, config.warmup_epochs)
    scheduler_d = build_scheduler(optimizer_d, config.epochs, config.warmup_epochs)
    valid_loss_fields = set(Stage3CLossConfig.__dataclass_fields__.keys())
    loss_cfg = Stage3CLossConfig(
        **{k: v for k, v in config.loss_config.items() if k in valid_loss_fields}
    )

    start_epoch = 1
    global_step = 0
    best_val_mae = float("inf")
    last_val_metrics: dict[str, float] = {}
    history_rows: list[dict[str, Any]] = []
    d_loss_ema: float | None = None

    metrics_jsonl = out_dir / "metrics.jsonl"
    metrics_csv = out_dir / "metrics.csv"

    resume_path = resolve_stage3c_resume_path(out_dir, resume)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("ema_state") is not None:
            ema.load_state_dict(ckpt["ema_state"])
            ema.num_updates = int(ckpt.get("ema_num_updates", ckpt.get("global_step", 0)))
        if ckpt.get("disc_state") is not None:
            disc.load_state_dict(ckpt["disc_state"])
        optimizer_g.load_state_dict(ckpt["optimizer_g_state"])
        if ckpt.get("optimizer_d_state") is not None:
            optimizer_d.load_state_dict(ckpt["optimizer_d_state"])

        ckpt_epoch = int(ckpt["epoch"])
        ckpt_orig_epochs = int(ckpt.get("config", {}).get("epochs", ckpt_epoch))
        if config.epochs > ckpt_orig_epochs:
            scheduler_g = build_scheduler(
                optimizer_g, config.epochs, config.warmup_epochs, last_epoch=ckpt_epoch - 1
            )
            scheduler_d = build_scheduler(
                optimizer_d, config.epochs, config.warmup_epochs, last_epoch=ckpt_epoch - 1
            )
        else:
            if ckpt.get("scheduler_g_state") is not None:
                scheduler_g.load_state_dict(ckpt["scheduler_g_state"])
            if ckpt.get("scheduler_d_state") is not None:
                scheduler_d.load_state_dict(ckpt["scheduler_d_state"])

        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        restore_rng_state(ckpt.get("rng_state"))
        start_epoch = ckpt_epoch + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
        last_val_metrics = dict(ckpt.get("last_val_metrics", {}))
        saved_d_ema = ckpt.get("d_loss_ema")
        d_loss_ema = float(saved_d_ema) if isinstance(saved_d_ema, (int, float)) else None
        history_rows = load_existing_history(metrics_jsonl, max_epoch=ckpt_epoch)
        print(f"[stage3c] Resumed from {resume_path} at epoch {ckpt_epoch} (global_step={global_step})")

    atomic_json_save(config.to_dict(), out_dir / "config.json")
    print(
        f"[stage3c] Tiles: total={total_tile_count} train={len(train_tiles)} val={len(val_tiles)} | "
        f"epochs={start_epoch}..{config.epochs} | amp={amp_dtype} | "
        f"adv={loss_cfg.w_adv} fm={loss_cfg.w_fm} (start_ep={loss_cfg.adv_start_epoch})"
    )
    print(
        f"{'Epoch':>7} {'LR':>10} {'TrLoss':>8} {'ValMAE':>8} {'H_r':>7} "
        f"{'SlopeR':>7} {'HsCorr':>7} {'InnerR':>7} {'SteepRec':>8} {'D_loss':>8} {'Sec':>6}"
    )

    for epoch in range(start_epoch, config.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        disc.train()

        train_loss_sum = 0.0
        d_loss_sum = 0.0
        d_steps = 0
        train_samples = 0
        skipped_nonfinite = 0
        consecutive_nonfinite = 0
        adv_active = (loss_cfg.w_adv > 0.0 or loss_cfg.w_fm > 0.0) and (
            epoch >= loss_cfg.adv_start_epoch
        )

        for step_idx, raw_batch in enumerate(train_loader):
            batch = _move_batch(raw_batch, device)
            bsz = int(batch["input"].shape[0])

            # Forward generator once under AMP
            ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                preds = model(batch["input"])

            real_geom: torch.Tensor | None = None
            # Step 1: Discriminator update (float32, with adaptive D gating when D is too strong)
            if adv_active:
                gt_inner_clamped = batch["gt_inner_dev_128"].clamp(
                    -loss_cfg.inner_clamp_yards, loss_cfg.inner_clamp_yards
                )
                real_geom = extract_geometry_features(batch["gt_outer_129"], gt_inner_clamped)
                skip_d_step = (
                    (d_loss_ema is not None) and (d_loss_ema < 0.55) and (step_idx % 2 == 1)
                )
                if not skip_d_step:
                    _set_requires_grad(disc, True)
                    optimizer_d.zero_grad(set_to_none=True)
                    fake_geom_det = extract_geometry_features(
                        preds["outer_129"].detach(), preds["inner_dev_128"].detach()
                    )
                    d_loss = hinge_d_loss(disc(real_geom), disc(fake_geom_det))
                    if torch.isfinite(d_loss):
                        d_loss.backward()
                        d_grad_norm = torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
                        if torch.isfinite(d_grad_norm):
                            optimizer_d.step()
                            d_val = float(d_loss.detach().item())
                            d_loss_sum += d_val
                            d_steps += 1
                            d_loss_ema = (
                                d_val if d_loss_ema is None else (0.9 * d_loss_ema + 0.1 * d_val)
                            )
                        else:
                            optimizer_d.zero_grad(set_to_none=True)
                    else:
                        optimizer_d.zero_grad(set_to_none=True)

            # Step 2: Generator update (with hinge G loss + Pix2PixHD feature matching)
            optimizer_g.zero_grad(set_to_none=True)
            fake_logits: torch.Tensor | None = None
            real_feats_det: list[torch.Tensor] | None = None
            fake_feats: list[torch.Tensor] | None = None
            if adv_active:
                assert real_geom is not None
                _set_requires_grad(disc, False)
                with torch.no_grad():
                    _, real_feats_raw = disc(real_geom, return_features=True)
                    real_feats_det = [f.detach() for f in real_feats_raw]
                fake_geom = extract_geometry_features(preds["outer_129"], preds["inner_dev_128"])
                fake_logits, fake_feats = disc(fake_geom, return_features=True)

            losses = compute_stage3c_generator_losses(
                preds,
                batch,
                loss_cfg,
                fake_logits=fake_logits,
                real_feats=real_feats_det,
                fake_feats=fake_feats,
                use_adv=adv_active,
            )
            loss = losses["total"]

            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                consecutive_nonfinite += 1
                optimizer_g.zero_grad(set_to_none=True)
                if adv_active:
                    _set_requires_grad(disc, True)
                print(
                    f"[stage3c] WARNING: non-finite loss at epoch {epoch} step {global_step + 1} — skipping step"
                )
                if consecutive_nonfinite >= 20:
                    raise RuntimeError(
                        f"Aborting: {consecutive_nonfinite} consecutive non-finite steps at epoch {epoch}."
                    )
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer_g)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if torch.isfinite(grad_norm):
                    scaler.step(optimizer_g)
                    scaler.update()
                    ema.update(model)
                    consecutive_nonfinite = 0
                else:
                    skipped_nonfinite += 1
                    consecutive_nonfinite += 1
                    scaler.update()
                    optimizer_g.zero_grad(set_to_none=True)
                    if adv_active:
                        _set_requires_grad(disc, True)
                    if consecutive_nonfinite >= 20:
                        raise RuntimeError(
                            f"Aborting: {consecutive_nonfinite} consecutive non-finite grad steps at epoch {epoch}."
                        )
                    continue
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(grad_norm):
                    skipped_nonfinite += 1
                    consecutive_nonfinite += 1
                    optimizer_g.zero_grad(set_to_none=True)
                    if adv_active:
                        _set_requires_grad(disc, True)
                    if consecutive_nonfinite >= 20:
                        raise RuntimeError(
                            f"Aborting: {consecutive_nonfinite} consecutive non-finite grad steps at epoch {epoch}."
                        )
                    continue
                optimizer_g.step()
                ema.update(model)
                consecutive_nonfinite = 0

            if adv_active:
                _set_requires_grad(disc, True)

            train_loss_sum += float(loss.detach().item()) * bsz
            train_samples += bsz
            global_step += 1

        if skipped_nonfinite > 0:
            print(f"[stage3c] Note: skipped {skipped_nonfinite} non-finite step(s) in epoch {epoch}.")

        current_lr = float(optimizer_g.param_groups[0]["lr"])
        scheduler_g.step()
        if d_steps > 0:
            scheduler_d.step()
        train_loss = train_loss_sum / max(train_samples, 1)
        mean_d_loss = d_loss_sum / max(d_steps, 1) if d_steps > 0 else float("nan")

        do_val = (
            (epoch == 1)
            or (epoch == config.epochs)
            or (config.val_every > 0 and epoch % config.val_every == 0)
        )
        is_best = False
        if do_val:
            val_metrics, gallery = _run_validation(
                ema.module, val_loader, device, loss_cfg, amp_dtype, gallery_tile_ids
            )
            last_val_metrics = val_metrics
            val_mae = float(val_metrics.get("height_mae_yd", float("inf")))
            if math.isfinite(val_mae) and val_mae < best_val_mae:
                best_val_mae = val_mae
                is_best = True

            summary_line = (
                f"Epoch {epoch}/{config.epochs} | TrLoss={train_loss:.3f} | "
                f"ValMAE={val_metrics.get('height_mae_yd', float('nan')):.2f} yd | "
                f"H_r={val_metrics.get('height_corr', float('nan')):.3f} | "
                f"SlopeR={val_metrics.get('slope_corr', float('nan')):.3f} | "
                f"HsCorr={val_metrics.get('hillshade_corr', float('nan')):.3f} | "
                f"InnerR={val_metrics.get('inner_dev_ratio', float('nan')):.2f} | "
                f"SteepRec={val_metrics.get('steep_recall', float('nan')):.3f}"
            )
            save_stage3c_val_preview(
                gallery,
                previews_dir / f"epoch_{epoch:04d}.png",
                summary_text=summary_line,
                max_tiles=config.gallery_size,
            )

        elapsed = time.perf_counter() - t0
        row: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": current_lr,
            "train_loss": train_loss,
            "d_loss": None if math.isnan(mean_d_loss) else mean_d_loss,
            "val_ran": do_val,
            "elapsed_sec": elapsed,
        }
        for key, val in last_val_metrics.items():
            row[f"val_{key}"] = val
        history_rows.append(row)
        write_history(history_rows, metrics_jsonl, metrics_csv)

        d_disp = f"{mean_d_loss:8.4f}" if not math.isnan(mean_d_loss) else f"{'-':>8}"
        print(
            f"{epoch:4d}/{config.epochs:<2d} {current_lr:10.2e} {train_loss:8.4f} "
            f"{last_val_metrics.get('height_mae_yd', float('nan')):8.2f} "
            f"{last_val_metrics.get('height_corr', float('nan')):7.3f} "
            f"{last_val_metrics.get('slope_corr', float('nan')):7.3f} "
            f"{last_val_metrics.get('hillshade_corr', float('nan')):7.3f} "
            f"{last_val_metrics.get('inner_dev_ratio', float('nan')):7.3f} "
            f"{last_val_metrics.get('steep_recall', float('nan')):8.3f} "
            f"{d_disp} {elapsed:6.1f}"
        )

        ckpt_payload: dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "stage": "stage3c",
            "config": config.to_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_mae": best_val_mae,
            "d_loss_ema": d_loss_ema,
            "model_state": model.state_dict(),
            "ema_state": ema.state_dict(),
            "ema_num_updates": ema.num_updates,
            "disc_state": disc.state_dict(),
            "optimizer_g_state": optimizer_g.state_dict(),
            "optimizer_d_state": optimizer_d.state_dict(),
            "scheduler_g_state": scheduler_g.state_dict(),
            "scheduler_d_state": scheduler_d.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "rng_state": capture_rng_state(),
            "val_tile_ids": val_tile_ids,
            "last_val_metrics": last_val_metrics,
        }
        atomic_torch_save(ckpt_payload, out_dir / "latest.pt")
        if is_best:
            atomic_torch_save(ckpt_payload, out_dir / "best.pt")
        if config.save_every > 0 and epoch % config.save_every == 0:
            atomic_torch_save(ckpt_payload, out_dir / f"epoch_{epoch:04d}.pt")

    return {
        "out_dir": str(out_dir),
        "final_epoch": config.epochs,
        "global_step": global_step,
        "best_val_mae": best_val_mae,
        "last_val_metrics": last_val_metrics,
    }


def evaluate_stage3c_checkpoint(
    ckpt_path: str | Path,
    data_roots: Sequence[str | Path] | None = None,
    out_dir: str | Path | None = None,
    device: str = "auto",
    batch_size: int | None = None,
    num_workers: int = 0,
    gallery_size: int = 6,
    val_fraction: float | None = None,
    overfit_n: int | None = None,
    no_amp: bool = False,
    amp_mode: str = "auto",
    manifest: str | Path | None = None,
) -> dict[str, float]:
    """Standalone Stage 3C checkpoint evaluation writing eval_metrics.json and eval_preview.png."""
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    exec_device = resolve_device(device)
    amp_dtype, _ = resolve_amp(exec_device, no_amp, amp_mode)
    ckpt = torch.load(ckpt_file, map_location=exec_device, weights_only=False)
    ckpt_cfg = Stage3CTrainConfig.from_dict(ckpt["config"])

    eff_batch = batch_size or ckpt_cfg.batch_size
    eff_val_frac = ckpt_cfg.val_fraction if val_fraction is None else val_fraction
    eff_overfit = ckpt_cfg.overfit_n if overfit_n is None else overfit_n
    eff_manifest: str | Path | None = (
        manifest if manifest is not None else (None if data_roots else ckpt_cfg.manifest)
    )

    if eff_manifest:
        train_tiles, val_tiles, _ = load_stage3c_manifest_splits(eff_manifest)
        if eff_overfit > 0:
            val_tiles = list(train_tiles[:eff_overfit])
        if not val_tiles:
            raise RuntimeError(
                f"Coreset manifest {eff_manifest} contains no Stage 3C validation tiles."
            )
    else:
        roots = [str(r) for r in data_roots] if data_roots else ckpt_cfg.data_roots
        eval_curation = CurationFilter(
            enabled=ckpt_cfg.curate,
            max_water_fraction=ckpt_cfg.max_water_fraction,
            min_height_range=ckpt_cfg.min_height_range,
            min_shade_std=ckpt_cfg.min_shade_std,
        )
        all_tiles = discover_stage3c_tiles(
            roots,
            curation=eval_curation,
            map_filter=ckpt_cfg.map_filter or None,
        )
        if not all_tiles:
            raise RuntimeError(f"No valid Stage 3C tiles discovered under {roots}.")

        ckpt_val_ids = set(ckpt.get("val_tile_ids") or [])
        matched: list[Stage3CTileRecord] = [t for t in all_tiles if t.tile_id in ckpt_val_ids]
        if matched and not data_roots:
            val_tiles = matched
        else:
            _, val_tiles = split_stage3c_tiles(
                all_tiles,
                val_fraction=eff_val_frac,
                seed=ckpt_cfg.seed,
                overfit_n=eff_overfit,
            )

    gallery_tile_ids = _select_stratified_gallery_ids(val_tiles, gallery_size)
    val_ds = Stage3CDataset(
        val_tiles,
        is_train=False,
        height_norm_yards=ckpt_cfg.height_norm_yards,
        d4_augment=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eff_batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(exec_device.type == "cuda"),
    )

    model_cfg = TerrainRefinerConfig(
        in_channels=13,
        base_channels=ckpt_cfg.base_channels,
        levels=ckpt_cfg.levels,
        height_norm_yards=ckpt_cfg.height_norm_yards,
        max_inner_dev_yards=ckpt_cfg.max_inner_dev_yards,
    )
    model = TerrainRefinerUNet(model_cfg).to(exec_device)
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state)

    valid_loss_fields = set(Stage3CLossConfig.__dataclass_fields__.keys())
    loss_cfg = Stage3CLossConfig(
        **{k: v for k, v in ckpt_cfg.loss_config.items() if k in valid_loss_fields}
    )
    metrics, gallery = _run_validation(
        model, val_loader, exec_device, loss_cfg, amp_dtype, gallery_tile_ids
    )

    dest_dir = Path(out_dir) if out_dir is not None else ckpt_file.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint": str(ckpt_file),
        "stage": "stage3c",
        "epoch": int(ckpt.get("epoch", 0)),
        "tile_count": len(val_tiles),
        "metrics": metrics,
    }
    atomic_json_save(payload, dest_dir / "eval_metrics.json")
    save_stage3c_val_preview(
        gallery,
        dest_dir / "eval_preview.png",
        max_tiles=gallery_size,
    )
    print(f"[stage3c] Eval complete ({len(val_tiles)} tiles) -> {dest_dir / 'eval_metrics.json'}")
    return metrics
