"""Train the minimap → height correlation model on the 0.5.3 paired supervision.

Operator-owned GPU job. Reads ``minimap_rgb`` + ``height_257`` from the Spec 316
donor archive (0.5.3 is the only paired revision), trains ``MinimapHeightUNet``,
writes PyTorch checkpoints and an ONNX model.

Training stack (mirrors the v16.1/v19 trainer conventions):

* the 1,758 paired tiles are preloaded into RAM (~0.8 GB) and batches are built
  on a worker thread with pinned memory, so the GPU never waits on host work;
* AMP (bf16 on Ada+, fp16 + GradScaler otherwise), ``channels_last`` and
  ``torch.compile`` (with an eager fallback);
* startup batch-size autotune against a VRAM target (default 90% of the card);
* AdamW + weight decay, linear warmup + cosine decay, gradient clipping and
  gradient accumulation;
* EMA weights evaluated for validation and saved as the best checkpoint;
* full resume (model, optimizer, scaler, EMA, RNG, best/epoch counters) from
  ``last.pt`` or an explicit ``--resume-checkpoint``; weights-only checkpoints
  (the old ``model.pt``) resume as well;
* per-epoch metrics (loss decomposition, MAE in yards, gradient correlation),
  ``training_log.json``, ``config.json``, validation previews, early stopping
  and ONNX export.

Example (operator):

    cd wow-viewer/data-harvester
    uv run python scripts/v318_minimap_to_height_train.py `
      --archive ../output/zarr/donor-archive `
      --out ../models/v318-minimap-to-height `
      --epochs 200 --device auto
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import random
import shutil
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harvester.v316.plainfile import PlainZarrArray  # noqa: E402
from harvester.v318.minimap_to_height import (  # noqa: E402
    HEIGHT_SCALE,
    MODEL_IDENTITY,
    NET_SIZE,
    MinimapHeightConfig,
    MinimapHeightUNet,
    d4_augment,
    height_loss_terms,
    lr_at,
)

DEFAULT_REV = "01M9Q6PN7KG4SZ52Q2EQY2XEXE"  # 0_5_3_3368
DEFAULT_SEED = 1337
DEFAULT_BATCH_CANDIDATES = (8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 128)
DEFAULT_BASE = 64
DEFAULT_LEVELS = 4


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def paired_tiles(archive: Path, rev_id: str) -> list[tuple[str, int, int]]:
    """Tiles with both ``minimap_rgb`` and ``height_257`` present."""
    dataset = ds.dataset(str(archive / "catalog.parquet"), format="parquet")
    base = (ds.field("rev_id") == rev_id) & (ds.field("present") == True)  # noqa: E712

    def tiles_for(kind: str) -> set[tuple[str, int, int]]:
        table = dataset.to_table(
            columns=["map", "tile_x", "tile_y"],
            filter=base & (ds.field("kind") == kind),
        )
        return {
            (str(r["map"]), int(r["tile_x"]), int(r["tile_y"]))
            for r in table.to_pylist()
        }

    return sorted(tiles_for("minimap_rgb") & tiles_for("height_257"))


def load_pair(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> tuple[np.ndarray, np.ndarray] | None:
    signals = archive / "revisions" / rev_id / "signals" / map_name
    try:
        rgb = np.asarray(
            PlainZarrArray(signals / "minimap_rgb").read_prefix((tile_y, tile_x))
        )
        height = np.asarray(
            PlainZarrArray(signals / "height_257").read_prefix((tile_y, tile_x)),
            dtype=np.float32,
        )
    except Exception:  # noqa: BLE001 - skip unreadable tiles, counted by caller
        return None
    if rgb.shape != (256, 256, 3) or height.shape != (257, 257):
        return None
    if not np.isfinite(height).all():
        return None
    return rgb, height


def is_validation(map_name: str, tile_x: int, tile_y: int) -> bool:
    digest = hashlib.sha256(f"{map_name}_{tile_x}_{tile_y}".encode()).digest()
    return digest[0] < 26  # ~10%


@dataclass
class PairStore:
    """All paired tiles in RAM: uint8 minimap + normalised 256×256 height."""

    rgb: np.ndarray  # (N, 256, 256, 3) uint8
    height: np.ndarray  # (N, 256, 256) float32, already / HEIGHT_SCALE
    tiles: list[tuple[str, int, int]]

    def __len__(self) -> int:
        return int(self.rgb.shape[0])


def load_store(
    archive: Path, rev_id: str, tiles: list[tuple[str, int, int]]
) -> tuple[PairStore, int]:
    rgbs: list[np.ndarray] = []
    heights: list[np.ndarray] = []
    kept: list[tuple[str, int, int]] = []
    skipped = 0
    for index, (map_name, tile_x, tile_y) in enumerate(tiles, start=1):
        pair = load_pair(archive, rev_id, map_name, tile_x, tile_y)
        if pair is None:
            skipped += 1
            continue
        rgb, height = pair
        rgbs.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        # The network works at 256×256; the 257th row/column is edge-padded at inference.
        heights.append(np.ascontiguousarray(height[:NET_SIZE, :NET_SIZE] / HEIGHT_SCALE))
        kept.append((map_name, tile_x, tile_y))
        if index % 250 == 0:
            print(f"  loaded {index}/{len(tiles)} tiles", flush=True)
    if not rgbs:
        raise RuntimeError("no readable paired tiles")
    return (
        PairStore(
            rgb=np.stack(rgbs, axis=0),
            height=np.stack(heights, axis=0).astype(np.float32, copy=False),
            tiles=kept,
        ),
        skipped,
    )


def _build_batch(
    store: PairStore, indices: list[int], *, pin: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    rgb = store.rgb[indices]
    height = store.height[indices]
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255.0)
    y = torch.from_numpy(height).unsqueeze(1)
    if pin:
        x = x.pin_memory()
        y = y.pin_memory()
    return x, y


class _BatchPrefetcher:
    """Builds batches on a worker thread so the GPU never waits on host work."""

    def __init__(
        self,
        store: PairStore,
        order: list[int],
        batch_size: int,
        *,
        pin: bool,
        drop_last: bool,
    ) -> None:
        self._store = store
        self._order = order
        self._batch_size = batch_size
        self._pin = pin
        self._drop_last = drop_last
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _starts(self) -> list[int]:
        starts = list(range(0, len(self._order), self._batch_size))
        if self._drop_last and len(starts) > 1 and len(self._order) % self._batch_size:
            starts = starts[:-1]
        return starts

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        starts = self._starts()
        if not starts:
            self._executor.shutdown(wait=False)
            return
        futures = [self._executor.submit(self._build, starts[0])]
        for i in range(len(starts)):
            if i + 1 < len(starts):
                futures.append(self._executor.submit(self._build, starts[i + 1]))
            yield futures[i].result()
        self._executor.shutdown(wait=False)

    def _build(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self._order[start : start + self._batch_size]
        return _build_batch(self._store, indices, pin=self._pin)


def _augment_batch(
    x: torch.Tensor, y: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random D4 symmetry applied identically to the minimap and the height."""
    k = int(torch.randint(0, 8, (1,), generator=generator).item())
    return d4_augment(x, y, k)


# --------------------------------------------------------------------------- #
# Training helpers
# --------------------------------------------------------------------------- #


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_amp(device: torch.device, requested: str) -> tuple[torch.dtype | None, bool]:
    """Return ``(autocast_dtype, needs_grad_scaler)``."""
    if device.type != "cuda" or requested == "off":
        return None, False
    if requested == "auto":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif requested == "bf16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    return dtype, dtype == torch.float16


def _autocast(amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast("cuda", dtype=amp_dtype)


class _Ema:
    """Exponential moving average of the floating-point model state.

    The decay ramps in (``min(decay, (1 + step) / (10 + step))``) so the shadow
    tracks the raw weights during the first steps instead of lagging behind an
    untrained model for thousands of steps.
    """

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.step = 0
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }
        self._backup: dict[str, torch.Tensor] | None = None

    def _effective_decay(self) -> float:
        return min(self.decay, (1.0 + self.step) / (10.0 + self.step))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        decay = self._effective_decay()
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "shadow": {k: v.detach().clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        shadow = state.get("shadow", state)
        self.step = int(state.get("step", 0))
        for k, v in shadow.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device))

    @torch.no_grad()
    def swap_in(self, model: torch.nn.Module) -> None:
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v.to(sd[k].dtype))

    @torch.no_grad()
    def swap_out(self, model: torch.nn.Module) -> None:
        if self._backup is None:
            return
        sd = model.state_dict()
        for k, v in self._backup.items():
            sd[k].copy_(v)
        self._backup = None


def _grad_correlation(pred: torch.Tensor, target: torch.Tensor) -> float:
    gx_p = pred[..., :, 1:] - pred[..., :, :-1]
    gx_t = target[..., :, 1:] - target[..., :, :-1]
    gy_p = pred[..., 1:, :] - pred[..., :-1, :]
    gy_t = target[..., 1:, :] - target[..., :-1, :]
    a = torch.cat([gx_p.reshape(-1), gy_p.reshape(-1)])
    b = torch.cat([gx_t.reshape(-1), gy_t.reshape(-1)])
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-8)
    return float(((a * b).sum() / denom).item())


def _evaluate(
    forward_model: torch.nn.Module,
    store: PairStore,
    indices: list[int],
    device: torch.device,
    *,
    batch_size: int,
    amp_dtype: torch.dtype | None,
    loss_kwargs: dict[str, float],
    preview_count: int = 0,
) -> tuple[dict[str, float], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Validate; returns mean metrics and up to ``preview_count`` (rgb, target, pred)."""
    forward_model.eval()
    sums: dict[str, float] = {}
    seen = 0
    previews: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            x, y = _build_batch(store, chunk, pin=False)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast(amp_dtype):
                pred = forward_model(x)
                terms = height_loss_terms(pred.float(), y, **loss_kwargs)
            b = len(chunk)
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + float(value.item()) * b
            mae = (pred - y).abs().mean() * HEIGHT_SCALE
            pred_c = pred - pred.mean(dim=(-2, -1), keepdim=True)
            target_c = y - y.mean(dim=(-2, -1), keepdim=True)
            shape_mae = (pred_c - target_c).abs().mean() * HEIGHT_SCALE
            sums["mae_yards"] = sums.get("mae_yards", 0.0) + float(mae.item()) * b
            sums["shape_mae_yards"] = sums.get("shape_mae_yards", 0.0) + float(shape_mae.item()) * b
            sums["grad_corr"] = sums.get("grad_corr", 0.0) + _grad_correlation(pred, y) * b
            seen += b
            if len(previews) < preview_count:
                take = min(preview_count - len(previews), b)
                pred_np = pred[:take, 0].float().cpu().numpy() * HEIGHT_SCALE
                target_np = y[:take, 0].float().cpu().numpy() * HEIGHT_SCALE
                rgb_np = store.rgb[chunk[:take]]
                for i in range(take):
                    previews.append((rgb_np[i], target_np[i], pred_np[i]))
    return {k: v / max(seen, 1) for k, v in sums.items()}, previews


def _height_to_rgb(height: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    t = np.clip((height - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    stops = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.0, 0.6, 1.0],
            [0.0, 0.8, 0.2],
            [1.0, 0.9, 0.0],
            [0.8, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    pos = t * (len(stops) - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, len(stops) - 1)
    frac = (pos - lo)[..., None]
    rgb = stops[lo] * (1.0 - frac) + stops[hi] * frac
    return (rgb * 255.0).astype(np.uint8)


def _save_preview(
    path: Path,
    previews: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Rows = tiles; columns = minimap | target | prediction | abs error."""
    if not previews:
        return
    panels: list[list[np.ndarray]] = []
    for rgb, target, pred in previews:
        vmin = float(min(target.min(), pred.min()))
        vmax = float(max(target.max(), pred.max()))
        err = np.abs(pred - target)
        err_rgb = np.repeat(
            (np.clip(err / max(float(err.max()), 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)[..., None],
            3,
            axis=-1,
        )
        panels.append(
            [
                np.asarray(rgb, dtype=np.uint8),
                _height_to_rgb(target, vmin, vmax),
                _height_to_rgb(pred, vmin, vmax),
                err_rgb,
            ]
        )
    rows = [np.concatenate(row, axis=1) for row in panels]
    grid = np.concatenate(rows, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(path)


def _autotune_batch_size(
    *,
    config: MinimapHeightConfig,
    store: PairStore,
    device: torch.device,
    args: argparse.Namespace,
    amp_dtype: torch.dtype | None,
    needs_scaler: bool,
    loss_kwargs: dict[str, float],
    out_dir: Path,
) -> dict[str, Any] | None:
    """Probe a batch-size ladder against the VRAM target and pick the largest fit."""
    if not args.autotune_batch_size:
        return None
    if device.type != "cuda":
        print("Autotune: skipped (device is not CUDA).", flush=True)
        return None
    if len(store) <= 0:
        return None

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    target_vram_gb = float(args.target_vram_gb) if args.target_vram_gb > 0 else total_vram_gb * 0.9
    safety = float(args.autotune_safety_factor) if args.autotune_safety_factor > 0 else 0.80
    effective_target = target_vram_gb * safety

    candidates = sorted(
        {
            int(c)
            for c in (args.autotune_batch_candidates or DEFAULT_BATCH_CANDIDATES)
            if int(c) >= int(args.batch_size) and int(c) <= len(store)
        }
    )
    if not candidates:
        return None

    print(
        f"Autotune: probing {candidates} against target_vram_gb={target_vram_gb:.2f} "
        f"(effective={effective_target:.2f}GB, safety={safety:.2f})",
        flush=True,
    )

    warmup_steps = max(1, int(args.autotune_probe_warmup_steps))
    measure_steps = max(1, int(args.autotune_probe_measure_steps))
    results: list[dict[str, Any]] = []
    chosen = int(args.batch_size)
    reached_limit = False

    def _cleanup() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    for candidate in candidates:
        probe_batch = min(int(candidate), len(store))
        status = "ok"
        fits = False
        measured_reserved_gb: float | None = None
        peak_reserved_gb: float | None = None
        _cleanup()
        probe_model = None
        probe_optimizer = None
        probe_scaler = None
        try:
            probe_model = MinimapHeightUNet(config).to(device)
            if args.channels_last:
                probe_model = probe_model.to(memory_format=torch.channels_last)
            probe_optimizer = torch.optim.AdamW(
                probe_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            probe_scaler = torch.amp.GradScaler("cuda", enabled=needs_scaler)
            probe_model.train()
            measured: list[float] = []
            for step in range(warmup_steps + measure_steps):
                indices = [(step * probe_batch + i) % len(store) for i in range(probe_batch)]
                x, y = _build_batch(store, indices, pin=False)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                if args.channels_last:
                    x = x.to(memory_format=torch.channels_last)
                probe_optimizer.zero_grad(set_to_none=True)
                with _autocast(amp_dtype):
                    loss = height_loss_terms(probe_model(x).float(), y, **loss_kwargs)["total"]
                if probe_scaler.is_enabled():
                    probe_scaler.scale(loss).backward()
                    probe_scaler.unscale_(probe_optimizer)
                    torch.nn.utils.clip_grad_norm_(probe_model.parameters(), args.grad_clip)
                    probe_scaler.step(probe_optimizer)
                    probe_scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(probe_model.parameters(), args.grad_clip)
                    probe_optimizer.step()
                del x, y, loss
                torch.cuda.synchronize(device)
                reserved = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
                peak_reserved_gb = reserved if peak_reserved_gb is None else max(peak_reserved_gb, reserved)
                if step + 1 == warmup_steps:
                    torch.cuda.reset_peak_memory_stats(device)
                elif step >= warmup_steps:
                    measured.append(reserved)
            if measured:
                measured_reserved_gb = max(measured)
            decision = measured_reserved_gb if measured_reserved_gb is not None else peak_reserved_gb
            fits = bool(decision is not None and decision <= effective_target)
            if fits:
                chosen = int(candidate)
            else:
                status = "above_target"
                reached_limit = True
        except RuntimeError as ex:
            if "out of memory" in str(ex).lower():
                status = "oom"
                reached_limit = True
            else:
                raise
        finally:
            del probe_scaler, probe_optimizer, probe_model
            _cleanup()
        results.append(
            {
                "candidate_batch_size": int(candidate),
                "probe_batch_size": int(probe_batch),
                "status": status,
                "fits_target": bool(fits),
                "peak_reserved_gb": peak_reserved_gb,
                "measured_reserved_gb": measured_reserved_gb,
            }
        )
        print(
            f"Autotune: batch {candidate} -> {status} "
            f"peak_reserved={peak_reserved_gb if peak_reserved_gb is None else round(peak_reserved_gb, 2)}GB "
            f"measured={measured_reserved_gb if measured_reserved_gb is None else round(measured_reserved_gb, 2)}GB",
            flush=True,
        )
        if reached_limit:
            break

    payload = {
        "enabled": True,
        "total_vram_gb": total_vram_gb,
        "target_vram_gb": target_vram_gb,
        "effective_target_vram_gb": effective_target,
        "safety_factor": safety,
        "original_batch_size": int(args.batch_size),
        "chosen_batch_size": int(chosen),
        "candidate_results": results,
    }
    (out_dir / "batch_autotune.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Autotune: selected batch-size={chosen}", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def _serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        elif isinstance(value, (list, tuple)):
            out[key] = [str(v) if isinstance(v, Path) else v for v in value]
        else:
            out[key] = value
    return out


def _checkpoint_payload(
    *,
    epoch: int,
    model_state: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    ema: _Ema | None,
    best_val: float,
    best_epoch: int | None,
    non_best_val_epochs: int,
    config: MinimapHeightConfig,
    args: argparse.Namespace,
    generator: torch.Generator,
    val_loss: float | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val": float(best_val),
        "best_epoch": best_epoch,
        "non_best_val_epochs": int(non_best_val_epochs),
        "config": dataclasses.asdict(config),
        "identity": MODEL_IDENTITY,
        "height_scale": HEIGHT_SCALE,
        "val_loss": None if val_loss is None else float(val_loss),
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "generator": generator.get_state(),
        },
        "args": _serializable_args(args),
    }
    if ema is not None:
        payload["ema_state_dict"] = ema.state_dict()
    return payload


def _strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}


def _apply_resume(
    ckpt: dict[str, Any],
    *,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    ema: _Ema | None,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, Any]:
    """Restore a checkpoint; supports full and weights-only checkpoints."""
    raw_model.load_state_dict(_strip_compile_prefix(ckpt["model_state_dict"]))
    full = ckpt.get("optimizer_state_dict") is not None
    if full:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ema is not None and ckpt.get("ema_state_dict"):
            ema.load_state_dict(ckpt["ema_state_dict"])
        rng = ckpt.get("rng_state") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        if rng.get("numpy") is not None:
            np.random.set_state(rng["numpy"])
        if rng.get("python") is not None:
            random.setstate(rng["python"])
        if rng.get("generator") is not None:
            generator.set_state(rng["generator"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", float("inf")))
        best_epoch = ckpt.get("best_epoch")
        non_best = int(ckpt.get("non_best_val_epochs", 0) or 0)
        mode = "full"
    else:
        # Weights-only checkpoint (the old model.pt): keep the weights, start a
        # fresh optimizer, and continue the epoch counter from the checkpoint.
        # The old val_loss was computed with the old loss, so it is not
        # comparable — reset the best tracking.
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val = float("inf")
        best_epoch = None
        non_best = 0
        mode = "weights-only"
    return {
        "mode": mode,
        "start_epoch": start_epoch,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "non_best_val_epochs": non_best,
    }


def _export_onnx(
    raw_model: torch.nn.Module, path: Path, device: torch.device
) -> None:
    raw_model.eval()
    dummy = torch.zeros(1, 3, NET_SIZE, NET_SIZE, device=device)
    path.parent.mkdir(parents=True, exist_ok=True)
    # torch's exporter prints emoji progress lines; cp1252 consoles choke on them.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - best effort
        pass
    torch.onnx.export(
        raw_model,
        dummy,
        str(path),
        input_names=["minimap"],
        output_names=["height"],
        dynamic_axes={"minimap": {0: "batch"}, "height": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--rev-id", type=str, default=DEFAULT_REV)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Micro-batch size; defaults to the resumed checkpoint's value, else 8.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.02)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--base", type=int, default=DEFAULT_BASE)
    parser.add_argument("--levels", type=int, default=DEFAULT_LEVELS)
    parser.add_argument("--norm", choices=["batch", "group"], default="group")
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--early-stop-min-improvement", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--target-vram-gb", type=float, default=0.0)
    parser.add_argument("--autotune-batch-size", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--autotune-batch-candidates", nargs="+", type=int, default=None)
    parser.add_argument("--autotune-safety-factor", type=float, default=0.0)
    parser.add_argument("--autotune-probe-warmup-steps", type=int, default=2)
    parser.add_argument("--autotune-probe-measure-steps", type=int, default=3)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--onnx-out", type=Path, default=None)
    parser.add_argument("--abs-weight", type=float, default=0.25)
    parser.add_argument("--shape-weight", type=float, default=1.0)
    parser.add_argument("--grad-weight", type=float, default=1.0)
    parser.add_argument("--lap-weight", type=float, default=0.5)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.grad_accum_steps < 1:
        raise SystemExit("--grad-accum-steps must be >= 1")
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if args.val_every < 1:
        raise SystemExit("--val-every must be >= 1")

    archive = args.archive.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    _seed_all(args.seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    amp_dtype, needs_scaler = _resolve_amp(device, args.amp_dtype)
    loss_kwargs = {
        "abs_weight": args.abs_weight,
        "shape_weight": args.shape_weight,
        "grad_weight": args.grad_weight,
        "lap_weight": args.lap_weight,
    }

    # ---- data -------------------------------------------------------------
    tiles = paired_tiles(archive, args.rev_id)
    if args.max_tiles is not None:
        tiles = tiles[: args.max_tiles]
    train_tiles = [t for t in tiles if not is_validation(*t)]
    val_tiles = [t for t in tiles if is_validation(*t)]
    if not val_tiles and len(train_tiles) >= 2:
        val_tiles = [train_tiles.pop()]
    if not train_tiles:
        raise SystemExit("no training tiles after the validation split")
    print(
        f"paired tiles: {len(tiles)} (train {len(train_tiles)}, val {len(val_tiles)})",
        flush=True,
    )
    print("loading paired tiles into RAM ...", flush=True)
    store, skipped = load_store(archive, args.rev_id, train_tiles + val_tiles)
    if skipped:
        print(f"  skipped {skipped} unreadable tiles", flush=True)
    n_train = len(train_tiles)
    train_indices = list(range(n_train))
    val_indices = list(range(n_train, len(store)))
    print(
        f"in RAM: {len(store)} tiles ({store.rgb.nbytes / 1e6:.0f} MB minimap, "
        f"{store.height.nbytes / 1e6:.0f} MB height)",
        flush=True,
    )

    # ---- resume + config --------------------------------------------------
    resume_path = args.resume_checkpoint
    if resume_path is None and args.auto_resume:
        candidate = out_dir / "last.pt"
        if candidate.exists():
            resume_path = candidate
    resume_ckpt: dict[str, Any] | None = None
    if resume_path is not None:
        if not resume_path.exists():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        print(f"Resume checkpoint: {resume_path}", flush=True)

    if args.batch_size is None:
        resumed_batch = None
        if resume_ckpt is not None:
            resumed_batch = (resume_ckpt.get("args") or {}).get("batch_size")
        args.batch_size = int(resumed_batch) if resumed_batch else 8
        if resumed_batch:
            print(f"Resume: batch-size={args.batch_size} from checkpoint", flush=True)

    config = MinimapHeightConfig(base=args.base, levels=args.levels, norm=args.norm)
    if resume_ckpt is not None and resume_ckpt.get("config"):
        ckpt_config = MinimapHeightConfig(**resume_ckpt["config"])
        if ckpt_config != config:
            print(f"Resume: checkpoint config {ckpt_config} overrides CLI {config}", flush=True)
            config = ckpt_config

    # ---- autotune ---------------------------------------------------------
    autotune_result = _autotune_batch_size(
        config=config,
        store=store,
        device=device,
        args=args,
        amp_dtype=amp_dtype,
        needs_scaler=needs_scaler,
        loss_kwargs=loss_kwargs,
        out_dir=out_dir,
    )
    if autotune_result is not None:
        args.batch_size = int(autotune_result["chosen_batch_size"])

    # ---- model / optimizer ------------------------------------------------
    raw_model = MinimapHeightUNet(config).to(device)
    if args.channels_last:
        raw_model = raw_model.to(memory_format=torch.channels_last)
    forward_model: torch.nn.Module = raw_model
    compile_status = "disabled"
    if args.compile and device.type == "cuda":
        try:
            forward_model = torch.compile(raw_model)
            compile_status = "enabled"
        except Exception as ex:  # noqa: BLE001 - compile is optional
            forward_model = raw_model
            compile_status = f"disabled ({type(ex).__name__}: {ex})"

    optimizer = torch.optim.AdamW(
        raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=needs_scaler)
    ema = None if args.no_ema else _Ema(raw_model, args.ema_decay)

    best_val = float("inf")
    best_epoch: int | None = None
    non_best_val_epochs = 0
    start_epoch = 1
    resume_mode = "fresh"
    if resume_ckpt is not None:
        state = _apply_resume(
            resume_ckpt,
            raw_model=raw_model,
            optimizer=optimizer,
            scaler=scaler,
            ema=ema,
            generator=generator,
            device=device,
        )
        start_epoch = int(state["start_epoch"])
        best_val = float(state["best_val"])
        best_epoch = state["best_epoch"]
        non_best_val_epochs = int(state["non_best_val_epochs"])
        resume_mode = str(state["mode"])
        print(
            f"Resume: mode={resume_mode} start_epoch={start_epoch} "
            f"best_val={best_val:.4f} best_epoch={best_epoch}",
            flush=True,
        )
    if start_epoch > args.epochs:
        print(f"Nothing to do: start_epoch={start_epoch} > epochs={args.epochs}", flush=True)
        return 0

    n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    print(f"Device: {device} | amp={amp_dtype} | scaler={needs_scaler}", flush=True)
    print(
        f"Model: base={config.base} levels={config.levels} norm={config.norm} "
        f"params={n_params:,}",
        flush=True,
    )
    print(
        f"torch.compile: {compile_status}"
        + (" (first epoch includes compile time)" if compile_status == "enabled" else ""),
        flush=True,
    )
    print(
        f"Batching: micro={args.batch_size} accum={args.grad_accum_steps} "
        f"effective={args.batch_size * args.grad_accum_steps}",
        flush=True,
    )
    print(
        f"Optimizer: AdamW lr={args.lr} wd={args.weight_decay} warmup={args.warmup_epochs} "
        f"min_lr_ratio={args.min_lr_ratio} clip={args.grad_clip}",
        flush=True,
    )
    print(
        f"Loss: abs={args.abs_weight} shape={args.shape_weight} "
        f"grad={args.grad_weight} lap={args.lap_weight}",
        flush=True,
    )
    print(
        f"EMA: {'off' if ema is None else f'decay={args.ema_decay}'} | "
        f"augment={not args.no_augment} | channels_last={args.channels_last}",
        flush=True,
    )

    config_payload = {
        "identity": MODEL_IDENTITY,
        "rev_id": args.rev_id,
        "archive": str(archive),
        "out": str(out_dir),
        "tiles": len(tiles),
        "train": len(train_indices),
        "val": len(val_indices),
        "skipped": skipped,
        "model": dataclasses.asdict(config),
        "model_params": n_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "min_lr_ratio": args.min_lr_ratio,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "amp_dtype": str(amp_dtype),
        "needs_scaler": needs_scaler,
        "channels_last": args.channels_last,
        "compile_status": compile_status,
        "ema_decay": None if ema is None else args.ema_decay,
        "augment": not args.no_augment,
        "loss": loss_kwargs,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_improvement": args.early_stop_min_improvement,
        "resume_mode": resume_mode,
        "resume_checkpoint": None if resume_path is None else str(resume_path),
        "autotune": autotune_result,
        "started_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    log_entries: list[dict[str, Any]] = []
    log_path = out_dir / "training_log.json"
    if resume_ckpt is not None and log_path.exists():
        try:
            log_entries = json.loads(log_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log_entries = []

    pin = device.type == "cuda"
    last_completed_epoch = start_epoch - 1
    early_stop_triggered = False
    best_metrics: dict[str, float] | None = None

    for epoch in range(start_epoch, args.epochs + 1):
        lr = lr_at(epoch, args.lr, args.epochs, args.warmup_epochs, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        raw_model.train()
        order = torch.randperm(len(train_indices), generator=generator).tolist()
        order = [train_indices[i] for i in order]
        prefetcher = _BatchPrefetcher(
            store, order, args.batch_size, pin=pin, drop_last=len(order) >= args.batch_size
        )
        sums: dict[str, float] = {}
        seen = 0
        optimizer_steps = 0
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for x, y in prefetcher:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if not args.no_augment:
                x, y = _augment_batch(x, y, generator)
            if args.channels_last:
                x = x.to(memory_format=torch.channels_last)
            try:
                with _autocast(amp_dtype):
                    pred = forward_model(x)
                    terms = height_loss_terms(pred.float(), y, **loss_kwargs)
                    loss = terms["total"] / args.grad_accum_steps
            except Exception as ex:  # noqa: BLE001 - compile runtime fallback
                if compile_status == "enabled":
                    print(
                        f"torch.compile failed at runtime ({type(ex).__name__}: {ex}); "
                        "falling back to eager",
                        flush=True,
                    )
                    forward_model = raw_model
                    compile_status = "disabled (runtime fallback)"
                    with _autocast(amp_dtype):
                        pred = forward_model(x)
                        terms = height_loss_terms(pred.float(), y, **loss_kwargs)
                        loss = terms["total"] / args.grad_accum_steps
                else:
                    raise
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            pending += 1
            b = int(x.shape[0])
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + float(value.item()) * b
            seen += b
            if pending >= args.grad_accum_steps:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(raw_model)
                optimizer_steps += 1
                pending = 0
        if pending > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(raw_model)
            optimizer_steps += 1

        elapsed = time.perf_counter() - t0
        entry: dict[str, Any] = {
            "epoch": epoch,
            "lr": lr,
            "elapsed_s": elapsed,
            "optimizer_steps": optimizer_steps,
            "train_tiles": seen,
        }
        for key, value in sums.items():
            entry[f"train_{key}"] = value / max(seen, 1)
        if device.type == "cuda":
            entry["cuda_peak_alloc_gb"] = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
            entry["cuda_peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
        print(
            f"epoch {epoch}/{args.epochs} lr={lr:.2e} "
            f"train={entry.get('train_total', float('nan')):.4f} "
            f"(abs={entry.get('train_l1_abs', float('nan')):.4f} "
            f"shape={entry.get('train_l1_shape', float('nan')):.4f} "
            f"grad={entry.get('train_grad_rel', float('nan')):.4f} "
            f"lap={entry.get('train_lap_rel', float('nan')):.4f}) "
            f"{elapsed:.1f}s",
            flush=True,
        )
        if device.type == "cuda":
            print(
                f"        cuda_mem | alloc_peak={entry['cuda_peak_alloc_gb']:.2f}GB "
                f"reserved_peak={entry['cuda_peak_reserved_gb']:.2f}GB",
                flush=True,
            )

        val_metrics: dict[str, float] | None = None
        if epoch % args.val_every == 0 and val_indices:
            if ema is not None:
                ema.swap_in(raw_model)
            val_metrics, previews = _evaluate(
                forward_model,
                store,
                val_indices,
                device,
                batch_size=args.batch_size,
                amp_dtype=amp_dtype,
                loss_kwargs=loss_kwargs,
                preview_count=args.preview_count,
            )
            if ema is not None:
                ema.swap_out(raw_model)
            for key, value in val_metrics.items():
                entry[f"val_{key}"] = value
            print(
                f"        val | total={val_metrics['total']:.4f} "
                f"mae={val_metrics['mae_yards']:.1f}yd "
                f"shape_mae={val_metrics['shape_mae_yards']:.1f}yd "
                f"grad_corr={val_metrics['grad_corr']:.3f} "
                f"(abs={val_metrics['l1_abs']:.4f} shape={val_metrics['l1_shape']:.4f} "
                f"grad={val_metrics['grad_rel']:.4f} lap={val_metrics['lap_rel']:.4f})",
                flush=True,
            )
            improved = val_metrics["total"] < best_val - args.early_stop_min_improvement
            if improved:
                best_val = float(val_metrics["total"])
                best_epoch = int(epoch)
                best_metrics = dict(val_metrics)
                non_best_val_epochs = 0
                entry["is_new_best"] = True
                if ema is not None:
                    ema.swap_in(raw_model)
                best_payload = _checkpoint_payload(
                    epoch=epoch,
                    model_state=raw_model.state_dict(),
                    optimizer=optimizer,
                    scaler=scaler,
                    ema=ema,
                    best_val=best_val,
                    best_epoch=best_epoch,
                    non_best_val_epochs=non_best_val_epochs,
                    config=config,
                    args=args,
                    generator=generator,
                    val_loss=val_metrics["total"],
                )
                if ema is not None:
                    ema.swap_out(raw_model)
                torch.save(best_payload, out_dir / "best.pt")
                shutil.copy2(out_dir / "best.pt", out_dir / "model.pt")
                print(f"        *** new best val={best_val:.4f} (epoch {epoch})", flush=True)
                if previews:
                    _save_preview(out_dir / "val" / f"best_epoch_{epoch:04d}.png", previews)
            else:
                non_best_val_epochs += 1
                entry["non_best_val_epochs"] = non_best_val_epochs
                print(
                    f"        plateau | best_epoch={best_epoch} best_val={best_val:.4f} "
                    f"stale_val_epochs={non_best_val_epochs}",
                    flush=True,
                )

        log_entries.append(entry)
        last_completed_epoch = epoch
        last_payload = _checkpoint_payload(
            epoch=epoch,
            model_state=raw_model.state_dict(),
            optimizer=optimizer,
            scaler=scaler,
            ema=ema,
            best_val=best_val,
            best_epoch=best_epoch,
            non_best_val_epochs=non_best_val_epochs,
            config=config,
            args=args,
            generator=generator,
            val_loss=None if val_metrics is None else val_metrics["total"],
        )
        torch.save(last_payload, out_dir / "last.pt")
        log_path.write_text(json.dumps(log_entries, indent=2), encoding="utf-8")

        if args.early_stop_patience > 0 and non_best_val_epochs >= args.early_stop_patience:
            early_stop_triggered = True
            print(
                f"        early-stop | no new best for {non_best_val_epochs} validation epochs; "
                f"stopping at epoch {epoch}",
                flush=True,
            )
            break

    # ---- finalize ---------------------------------------------------------
    final_payload = _checkpoint_payload(
        epoch=last_completed_epoch,
        model_state=raw_model.state_dict(),
        optimizer=optimizer,
        scaler=scaler,
        ema=ema,
        best_val=best_val,
        best_epoch=best_epoch,
        non_best_val_epochs=non_best_val_epochs,
        config=config,
        args=args,
        generator=generator,
        val_loss=None,
    )
    torch.save(final_payload, out_dir / "final.pt")

    best_path = out_dir / "best.pt"
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(_strip_compile_prefix(best_ckpt["model_state_dict"]))
    if args.onnx_out is not None:
        _export_onnx(raw_model, args.onnx_out, device)
        print(f"ONNX exported: {args.onnx_out}", flush=True)

    summary = {
        "identity": MODEL_IDENTITY,
        "rev_id": args.rev_id,
        "tiles": len(tiles),
        "train": len(train_indices),
        "val": len(val_indices),
        "epochs": args.epochs,
        "last_completed_epoch": last_completed_epoch,
        "best_val": best_val if math.isfinite(best_val) else None,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "early_stop_triggered": early_stop_triggered,
        "batch_size": args.batch_size,
        "model": dataclasses.asdict(config),
        "model_params": n_params,
        "compile_status": compile_status,
        "resume_mode": resume_mode,
        "finished_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "train-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. best_val={summary['best_val']} best_epoch={best_epoch}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
