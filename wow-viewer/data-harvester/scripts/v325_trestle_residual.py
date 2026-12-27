"""Spec 325 Amendment A2: modern efficient WDL-trestle residual elevation trainer.

Inputs (6 channels, matching TrestleElevationUNet):
  ch 0..2: grayscale minimap luma repeated 3x (no RGB albedo — operator directive 2026-12-27)
  ch 3   : normalised WDL trestle (z_trestle - 150) / 350
  ch 4..5: 2-channel photometric normals from grayscale luma (compute_photometric_normals)

Target: delta_z = h_mcvt - h_wdl_257, with Z_final = h_wdl_257 + delta_z and an auxiliary
[Z_min, Z_max] bounds head. All tiles are read from the C# loose guide packs whose meta.json
provenance points at test_data/original_development (no client-root loose files).

Trainer features: 4x4 spatial-block leak-free split, AMP bf16, EMA, warmup+cosine, resume,
Laplacian spike gate, WDL 17x17 anchor exactness, and roughness-ratio evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

HARVESTER_SRC = Path(__file__).resolve().parents[1] / "src"
if str(HARVESTER_SRC) not in sys.path:
    sys.path.insert(0, str(HARVESTER_SRC))

from harvester.v60.trestle_dataset import compute_photometric_normals  # noqa: E402
from harvester.v60.trestle_elevation_model import TrestleElevationUNet  # noqa: E402

DEFAULT_GUIDE_ROOT = (
    Path(__file__).resolve().parents[2] / "output" / "minimap-lab" / "dev-guide-packs" / "development"
)
SPIKE_LAPLACIAN_LIMIT = 25.0  # yards; authentic original_development MCVT Laplacian is far below this


def load_trestle_samples(guide_root: Path = DEFAULT_GUIDE_ROOT) -> list[dict[str, Any]]:
    samples = []
    for tile_dir in sorted(guide_root.glob("*_*")):
        if not tile_dir.is_dir():
            continue
        meta_path = tile_dir / "meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        src = str(meta.get("source_adt", ""))
        if "original_development" not in src.replace("/", "\\"):
            continue  # strict canonical corpus guard
        hp, wp, npth, ip = (
            tile_dir / "h_mcvt.npy", tile_dir / "h_wdl_257.npy",
            tile_dir / "n_mcnr.npy", tile_dir / "i_real.png",
        )
        if not all(p.is_file() for p in (hp, wp, npth, ip)):
            continue
        h = np.load(hp).astype(np.float32)
        w = np.load(wp).astype(np.float32)
        if h.shape != (257, 257) or w.shape != (257, 257) or float(h.std()) < 1e-3:
            continue
        rgb = np.asarray(Image.open(ip).convert("RGB"), dtype=np.float32) / 255.0
        if rgb.shape != (256, 256, 3):
            continue
        parts = tile_dir.name.split("_")
        if len(parts) != 2:
            continue
        samples.append({"stem": tile_dir.name, "x": int(parts[0]), "y": int(parts[1]), "h": h, "w": w, "rgb": rgb})
    return samples


def spatial_block_split(
    samples: list[dict[str, Any]], val_fraction: float = 0.2, block_size: int = 4, seed: int = 325
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Leak-free 4x4 spatial-block split: no two tiles in the same block cross train/val."""
    blocks: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for s in samples:
        blocks.setdefault((s["x"] // block_size, s["y"] // block_size), []).append(s)
    keys = sorted(blocks)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    target = max(1, int(len(samples) * val_fraction))
    val_keys: set[tuple[int, int]] = set()
    count = 0
    for idx in order:
        if count >= target:
            break
        val_keys.add(keys[idx])
        count += len(blocks[keys[idx]])
    val = [s for k in sorted(val_keys) for s in blocks[k]]
    train = [s for k in keys if k not in val_keys for s in blocks[k]]
    return train, val


def build_features(rgb: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Build (6, 256, 256) grayscale + WDL trestle + photometric normal features."""
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gray3 = np.stack([gray, gray, gray], axis=-1)
    w256 = functional.interpolate(
        torch.from_numpy(w)[None, None], size=(256, 256), mode="bilinear", align_corners=False
    )[0, 0].numpy()
    norm_trestle = ((w256 - 150.0) / 350.0).astype(np.float32)
    normals = compute_photometric_normals(gray3)
    feats = np.concatenate([gray3, norm_trestle[..., None], normals], axis=-1)
    return torch.from_numpy(feats).permute(2, 0, 1).float()


class TrestleResidualDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        return {
            "features": build_features(s["rgb"], s["w"]),
            "z_trestle": torch.from_numpy(s["w"]).float(),
            "delta_z": torch.from_numpy(s["h"] - s["w"]).float(),
            "bounds": torch.tensor([float(s["h"].min()), float(s["h"].max())], dtype=torch.float32),
            "stem": s["stem"],
        }


def residual_loss(
    pred_delta: torch.Tensor,
    gt_delta: torch.Tensor,
    pred_bounds: torch.Tensor,
    gt_bounds: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    l1 = functional.l1_loss(pred_delta, gt_delta)
    gx_p = pred_delta[..., 1:] - pred_delta[..., :-1]
    gx_g = gt_delta[..., 1:] - gt_delta[..., :-1]
    gy_p = pred_delta[:, 1:, :] - pred_delta[:, :-1, :]
    gy_g = gt_delta[:, 1:, :] - gt_delta[:, :-1, :]
    grad = functional.l1_loss(gx_p, gx_g) + functional.l1_loss(gy_p, gy_g)
    bounds = functional.l1_loss(pred_bounds, gt_bounds)

    def lap(a: torch.Tensor) -> torch.Tensor:
        return 4.0 * a[..., 1:-1, 1:-1] - a[..., :-2, 1:-1] - a[..., 2:, 1:-1] - a[..., 1:-1, :-2] - a[..., 1:-1, 2:]

    lap_loss = functional.l1_loss(lap(pred_delta), lap(gt_delta))
    total = l1 + 0.5 * grad + 0.1 * bounds + 0.25 * lap_loss
    return total, {
        "l1": float(l1.item()), "grad": float(grad.item()),
        "bounds": float(bounds.item()), "lap": float(lap_loss.item()),
    }


def laplacian_max_abs(height: np.ndarray) -> float:
    h = np.asarray(height, dtype=np.float64)
    lap = 4.0 * h[1:-1, 1:-1] - h[:-2, 1:-1] - h[2:, 1:-1] - h[1:-1, :-2] - h[1:-1, 2:]
    return float(np.max(np.abs(lap)))


def roughness_ratio(pred: np.ndarray, gt: np.ndarray) -> float:
    def rough(a: np.ndarray) -> float:
        return float(np.mean(np.abs(np.diff(a, axis=0))) + np.mean(np.abs(np.diff(a, axis=1))))
    gt_rough = rough(gt)
    if gt_rough < 1e-6:
        return 1.0 if rough(pred) < 1e-6 else float("inf")
    return rough(pred) / gt_rough


def wdl_anchor_error(pred: np.ndarray, wdl: np.ndarray) -> float:
    """Mean absolute error on the 17x17 WDL lattice nodes (every 16th vertex)."""
    return float(np.mean(np.abs(pred[::16, ::16] - wdl[::16, ::16])))


def evaluate_predictions(
    preds: dict[str, np.ndarray], samples: list[dict[str, Any]], spike_limit: float = SPIKE_LAPLACIAN_LIMIT
) -> dict[str, Any]:
    maes, corrs, spikes, ratios, anchors = [], [], 0, [], []
    for s in samples:
        p = preds[s["stem"]]
        g = s["h"]
        maes.append(float(np.mean(np.abs(p - g))))
        x = (p - p.mean()).reshape(-1)
        y = (g - g.mean()).reshape(-1)
        d = float(np.linalg.norm(x) * np.linalg.norm(y))
        corrs.append(float((x @ y) / d) if d > 1e-12 else 0.0)
        if laplacian_max_abs(p) > spike_limit:
            spikes += 1
        ratios.append(roughness_ratio(p, g))
        anchors.append(wdl_anchor_error(p, s["w"]))
    return {
        "tile_count": len(samples),
        "mae_mean": float(np.mean(maes)),
        "mae_median": float(np.median(maes)),
        "r_mean": float(np.mean(corrs)),
        "r_median": float(np.median(corrs)),
        "spike_tiles": spikes,
        "roughness_ratio_mean": float(np.mean(ratios)),
        "wdl_anchor_mae": float(np.mean(anchors)),
    }


def train_trestle_residual(
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    out_dir: Path | None = None,
    *,
    epochs: int = 60,
    batch_size: int = 8,
    lr: float = 3e-4,
    val_fraction: float = 0.2,
    device_spec: str = "auto",
    seed: int = 325,
    amp: bool = True,
    ema_decay: float = 0.995,
    resume: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    samples = load_trestle_samples(guide_root)
    if len(samples) < 10:
        raise RuntimeError(f"Need >=10 canonical development tiles, found {len(samples)}")
    train_samples, val_samples = spatial_block_split(samples, val_fraction, seed=seed)

    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model = TrestleElevationUNet(in_channels=6).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * math.ceil(len(train_samples) / batch_size))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    train_loader = DataLoader(TrestleResidualDataset(train_samples), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TrestleResidualDataset(val_samples), batch_size=batch_size, shuffle=False)

    start_epoch = 1
    history: list[dict[str, Any]] = []
    if resume and out_dir is not None and (out_dir / "last.pt").is_file():
        ckpt = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("ema_state") is not None:
            ema.load_state_dict(ckpt["ema_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        tr_loss = 0.0
        for step, batch in enumerate(train_loader):
            gstep = (epoch - 1) * len(train_loader) + step
            for group in optimizer.param_groups:
                group["lr"] = lr_at(gstep)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                delta, bounds = model(batch["features"].to(device))
                loss, _ = residual_loss(delta, batch["delta_z"].to(device), bounds, batch["bounds"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                d = min(ema_decay, (1.0 + gstep) / (10.0 + gstep))
                for ep, p in zip(ema.parameters(), model.parameters(), strict=True):
                    ep.mul_(d).add_(p.detach().float(), alpha=1.0 - d)
            tr_loss += float(loss.item()) * len(batch["stem"])
        tr_loss /= len(train_samples)

        ema.eval()
        val_loss = 0.0
        preds: dict[str, np.ndarray] = {}
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            for batch in val_loader:
                delta, bounds = ema(batch["features"].to(device))
                loss, _ = residual_loss(delta, batch["delta_z"].to(device), bounds, batch["bounds"].to(device))
                val_loss += float(loss.item()) * len(batch["stem"])
                z = batch["z_trestle"].to(device) + delta.float()
                for i, stem in enumerate(batch["stem"]):
                    preds[stem] = z[i].float().cpu().numpy()
        val_loss /= len(val_samples)
        metrics = evaluate_predictions(preds, val_samples)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, **metrics})
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  {epoch:3d}/{epochs} train={tr_loss:.4f} val={val_loss:.4f} "
                f"mae={metrics['mae_mean']:.2f} r={metrics['r_mean']:.4f} spikes={metrics['spike_tiles']}",
                flush=True,
            )
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(), "ema_state": ema.state_dict(),
                "optimizer_state": optimizer.state_dict(), "history": history,
                "config": {"in_channels": 6, "epochs": epochs, "lr": lr, "batch_size": batch_size},
            }, out_dir / "last.pt")

    result = {
        "guide_root": str(guide_root),
        "device": str(device),
        "amp": use_amp,
        "train_tiles": len(train_samples),
        "val_tiles": len(val_samples),
        "parameters": model.parameter_count,
        "final_val": history[-1] if history else None,
    }
    if out_dir is not None:
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = train_trestle_residual(
        args.guide_root, args.out, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, val_fraction=args.val_fraction, device_spec=args.device,
        amp=not args.no_amp, resume=args.resume,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
