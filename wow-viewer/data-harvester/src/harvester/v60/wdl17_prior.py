"""Spec 325 Wayfinder T4/Q7: WDL17 Prior dataset, compact model, and acceptance gate.

The WDL17 Prior predicts the 17x17 WDL lattice (``h_wdl_257[::16, ::16]``) from a tile's
minimap with explicit 3x3 tile-neighborhood context, learning the tile-dependent luma/WDL
sign inversion from adjacent tiles. It is trained and gated exclusively on the frozen
``no-wdl-v1`` benchmark built from the canonical ``original_development`` corpus.

Delivered predictions are upsampled to 257x257 with corner-aligned bilinear interpolation
and passed through ``suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)``
before feeding the landed Trestle Residual refiner. The gate fails closed to the
Museum/rebuild fallback when any criterion is missed.

No datastores, no client-root loose ``development`` files, no GPU work in this module.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

from harvester.v60.no_wdl_benchmark import (
    BENCHMARK_VERSION,
    BLOCK_SIZE,
    CANONICAL_CORPUS_TOKEN,
    FLAT_HEIGHT_STD,
    SPLIT_SEED,
    VAL_FRACTION,
    canonical_source_ok,
    freeze_split,
)
from harvester.v60.trestle_spike_suppression import (
    laplacian_max_abs,
    suppress_spikes,
)

LATTICE = 17
GRID = 257
STRIDE = 16
CONTEXT_SIZE = 3  # 3x3 tile neighborhood
MOSAIC_SIZE = LATTICE * CONTEXT_SIZE  # 51
Z_CENTER = 150.0
Z_SCALE = 350.0
SPIKE_LAPLACIAN_LIMIT = 25.0
SUPPRESS_SPIKE_LIMIT = 6.0
SUPPRESS_RESIDUAL_SCALE = 0.6
# Pre-upsample guard on the 17x17 lattice: bounds isolated lattice spikes so the 257x257
# Jacobi relaxation in suppress_spikes converges with exact WDL anchors pinned.
LATTICE_SPIKE_LIMIT = 200.0
LATTICE_MAX_PASSES = 256

GATE_R_MIN = 0.7
GATE_MAE_MAX = 25.0
GATE_ROUGHNESS_MAX = 1.2
GATE_CONTROL_ABS_R_MAX = 0.05
GATE_MODEL_ADDED_SPIKES_MAX = 0
GATE_ANCHOR_MAE_MAX = 0.0

SPLIT_FILES = (
    "train.txt",
    "val.txt",
    "paired_wdl.txt",
    "pseudo_wdl_eval.txt",
    "tier2_zero_neighbor.txt",
    "blank_minimap.txt",
)


@dataclass(frozen=True)
class FrozenBenchmark:
    """Validated view of the frozen ``no-wdl-v1`` benchmark."""

    benchmark_dir: Path
    guide_root: Path
    manifest: dict[str, Any]
    tiles: dict[str, dict[str, Any]]
    train_stems: list[str]
    val_stems: list[str]
    paired_train: list[str]
    paired_val: list[str]
    tier2_stems: list[str]
    blank_stems: list[str]
    val_blocks: list[list[int]]


@dataclass(frozen=True)
class GateResult:
    """Explicit pass/fail against the operator-approved WDL17 Prior gate."""

    metrics: dict[str, Any]
    criteria: dict[str, dict[str, Any]]
    controls: dict[str, float]
    diagnostics: dict[str, Any]
    passed: bool
    failures: list[str]
    fail_closed_action: str | None


def canonical_tile_ok(meta: dict[str, Any]) -> bool:
    """Strict canonical-corpus provenance guard for one guide-pack tile."""
    return canonical_source_ok(meta)


def _read_split(benchmark_dir: Path, name: str) -> list[str]:
    path = benchmark_dir / "splits" / name
    if not path.is_file():
        raise ValueError(f"missing frozen split file: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def load_frozen_benchmark(
    benchmark_dir: Path,
    guide_root: Path,
) -> FrozenBenchmark:
    """Load and validate the frozen ``no-wdl-v1`` benchmark and canonical provenance.

    Raises ``ValueError`` on version drift, split drift, block leakage, or any tile whose
    ``meta.json`` provenance is not strictly ``original_development``.
    """
    manifest_path = benchmark_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing frozen benchmark manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != BENCHMARK_VERSION:
        raise ValueError(f"expected benchmark {BENCHMARK_VERSION}, got {manifest.get('version')}")
    if manifest.get("canonical_corpus") != CANONICAL_CORPUS_TOKEN:
        raise ValueError(f"non-canonical corpus: {manifest.get('canonical_corpus')}")
    split_cfg = manifest.get("split", {})
    if (
        split_cfg.get("block_size") != BLOCK_SIZE
        or split_cfg.get("val_fraction") != VAL_FRACTION
        or split_cfg.get("seed") != SPLIT_SEED
    ):
        raise ValueError("frozen split parameters drifted")

    tiles = {row["stem"]: row for row in manifest.get("tiles", [])}
    if not tiles:
        raise ValueError("empty frozen benchmark manifest")

    expected_splits = {
        "train.txt": sorted(s for s, t in tiles.items() if t["split"] == "train"),
        "val.txt": sorted(s for s, t in tiles.items() if t["split"] == "val"),
        "paired_wdl.txt": sorted(s for s, t in tiles.items() if t["has_real_wdl"]),
        "pseudo_wdl_eval.txt": sorted(
            s for s, t in tiles.items() if t["has_h_mcvt"] and t["h_mcvt_std"] >= FLAT_HEIGHT_STD
        ),
        "tier2_zero_neighbor.txt": sorted(
            s for s, t in tiles.items() if t["tier"] == 2 and t["role"] == "no_wdl_target"
        ),
        "blank_minimap.txt": sorted(s for s, t in tiles.items() if t["is_blank_minimap"]),
    }
    for name in SPLIT_FILES:
        if _read_split(benchmark_dir, name) != expected_splits[name]:
            raise ValueError(f"frozen split drifted: splits/{name}")

    train_stems = expected_splits["train.txt"]
    val_stems = expected_splits["val.txt"]
    tr_blocks = {tuple(tiles[s]["block"]) for s in train_stems}
    val_blocks = {tuple(tiles[s]["block"]) for s in val_stems}
    if tr_blocks & val_blocks:
        raise ValueError("4x4 spatial-block split leaks across train/val")
    if sorted(list(b) for b in val_blocks) != sorted(split_cfg.get("val_blocks", [])):
        raise ValueError("val_blocks drifted from frozen manifest")

    # Exact parity with the landed trestle residual split anchor (266 non-flat h_mcvt tiles).
    anchor = [
        {"x": t["x"], "y": t["y"], "stem": s}
        for s, t in tiles.items()
        if t["has_h_mcvt"] and t["h_mcvt_std"] >= FLAT_HEIGHT_STD
    ]
    _, anchor_val = freeze_split(anchor)
    anchor_val_blocks = {(int(s["x"]) // BLOCK_SIZE, int(s["y"]) // BLOCK_SIZE) for s in anchor_val}
    if anchor_val_blocks != val_blocks:
        raise ValueError("frozen split does not match 212/54 h_mcvt split anchor")

    paired = set(expected_splits["paired_wdl.txt"])
    blank = set(expected_splits["blank_minimap.txt"])
    paired_train = sorted(s for s in train_stems if s in paired and s not in blank)
    paired_val = sorted(s for s in val_stems if s in paired and s not in blank)

    for stem, row in tiles.items():
        tile_dir = guide_root / row["guide_dir"]
        meta_path = tile_dir / "meta.json"
        if not meta_path.is_file():
            raise ValueError(f"missing canonical tile meta: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not canonical_tile_ok(meta):
            raise ValueError(f"non-canonical provenance for {stem}: {meta}")
        if not (tile_dir / "i_real.png").is_file():
            raise ValueError(f"missing minimap for canonical tile {stem}")

    return FrozenBenchmark(
        benchmark_dir=benchmark_dir,
        guide_root=guide_root,
        manifest=manifest,
        tiles=tiles,
        train_stems=train_stems,
        val_stems=val_stems,
        paired_train=paired_train,
        paired_val=paired_val,
        tier2_stems=expected_splits["tier2_zero_neighbor.txt"],
        blank_stems=expected_splits["blank_minimap.txt"],
        val_blocks=sorted(list(b) for b in val_blocks),
    )


def luma17_from_png(path: Path) -> np.ndarray:
    """Area-averaged 17x17 grayscale luma in [0, 1] from a 256x256 minimap."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    if rgb.shape != (256, 256, 3):
        raise ValueError(f"expected (256, 256, 3) minimap, got {rgb.shape}: {path}")
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    small = Image.fromarray((gray * 255.0).astype(np.uint8), mode="L").resize(
        (LATTICE, LATTICE), resample=Image.Resampling.BOX
    )
    return np.asarray(small, dtype=np.float32) / 255.0


def gradient_magnitude17(luma: np.ndarray) -> np.ndarray:
    """Sign-invariant 17x17 gradient magnitude of a luma lattice."""
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


def load_luma_cache(frozen: FrozenBenchmark) -> dict[str, np.ndarray]:
    """Load 17x17 luma for every canonical tile once (needed for 3x3 context assembly)."""
    return {
        stem: luma17_from_png(frozen.guide_root / row["guide_dir"] / "i_real.png")
        for stem, row in sorted(frozen.tiles.items())
    }


def _neighbor_stem(x: int, y: int) -> str:
    return f"{x:02d}_{y:02d}"


def assemble_context(
    stem: str,
    tiles: dict[str, dict[str, Any]],
    luma_cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, int]:
    """Assemble a (3, 51, 51) 3x3 tile-neighborhood mosaic and valid-cell count.

    Channels: [0] luma17, [1] sign-invariant gradient magnitude, [2] explicit validity mask.
    Out-of-bounds, missing, and blank-minimap neighbors have zeroed features and mask 0.0;
    the center cell is always valid for non-blank paired tiles.
    """
    row = tiles[stem]
    x, y = int(row["x"]), int(row["y"])
    luma_mosaic = np.zeros((MOSAIC_SIZE, MOSAIC_SIZE), dtype=np.float32)
    grad_mosaic = np.zeros((MOSAIC_SIZE, MOSAIC_SIZE), dtype=np.float32)
    valid_mosaic = np.zeros((MOSAIC_SIZE, MOSAIC_SIZE), dtype=np.float32)
    valid_count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb_stem = _neighbor_stem(x + dx, y + dy)
            nb = tiles.get(nb_stem)
            if nb is None or nb["is_blank_minimap"] or nb_stem not in luma_cache:
                continue  # explicit out-of-bounds / blank / missing handling
            r0, c0 = (dy + 1) * LATTICE, (dx + 1) * LATTICE
            luma = luma_cache[nb_stem]
            luma_mosaic[r0 : r0 + LATTICE, c0 : c0 + LATTICE] = luma
            grad_mosaic[r0 : r0 + LATTICE, c0 : c0 + LATTICE] = gradient_magnitude17(luma)
            valid_mosaic[r0 : r0 + LATTICE, c0 : c0 + LATTICE] = 1.0
            valid_count += 1
    features = np.stack([luma_mosaic, grad_mosaic, valid_mosaic], axis=0)
    return features, valid_count


def _context_stats(features: torch.Tensor) -> torch.Tensor:
    """Per-cell (mean luma, std luma, mean grad, valid) descriptors: (B, 9*4)."""
    b = features.shape[0]
    cells = features.view(b, 3, CONTEXT_SIZE, CONTEXT_SIZE, LATTICE, LATTICE)
    luma = cells[:, 0]  # (B, 3, 3, 17, 17)
    grad = cells[:, 1]
    valid = cells[:, 2, :, :, 0, 0]  # (B, 3, 3)
    mean = luma.mean(dim=(-2, -1))
    std = luma.std(dim=(-2, -1), unbiased=False)
    gmean = grad.mean(dim=(-2, -1))
    return torch.stack([mean, std, gmean, valid], dim=-1).reshape(b, -1)


class Wdl17PriorNet(nn.Module):
    """Compact minimap->WDL17 CNN with 3x3 tile context and global context fusion."""

    def __init__(self, in_channels: int = 3, base: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            _conv(in_channels, base),
            _conv(base, base * 2, stride=2),  # 51 -> 26
            _conv(base * 2, base * 2, stride=2),  # 26 -> 13
            _conv(base * 2, base),  # 13 -> 13
        )
        self.context_mlp = nn.Sequential(
            nn.Linear(CONTEXT_SIZE * CONTEXT_SIZE * 4, 64),
            nn.SiLU(),
            nn.Linear(64, base),
        )
        self.upsample = nn.Upsample(size=(LATTICE, LATTICE), mode="bilinear", align_corners=False)
        self.head = nn.Sequential(
            _conv(base, base),
            nn.Conv2d(base, 1, kernel_size=1),
        )

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return normalized (B, 17, 17) WDL17 lattice predictions."""
        h = self.encoder(features)
        h = h + self.context_mlp(_context_stats(features))[..., None, None]
        return self.head(self.upsample(h)).squeeze(1)


def _conv(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(),
    )


def load_paired_samples(
    frozen: FrozenBenchmark,
    stems: list[str],
    luma_cache: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Load real paired WDL17 supervision for non-blank canonical tiles."""
    if luma_cache is None:
        luma_cache = load_luma_cache(frozen)
    samples: list[dict[str, Any]] = []
    for stem in stems:
        row = frozen.tiles[stem]
        if row["is_blank_minimap"] or not row["has_real_wdl"]:
            continue
        tile_dir = frozen.guide_root / row["guide_dir"]
        wdl_path = tile_dir / "h_wdl_257.npy"
        if not wdl_path.is_file():
            raise ValueError(f"missing real WDL for paired tile {stem}: {wdl_path}")
        wdl = np.load(wdl_path).astype(np.float32)
        if wdl.shape != (GRID, GRID):
            raise ValueError(f"expected (257, 257) WDL, got {wdl.shape}: {wdl_path}")
        features, valid_count = assemble_context(stem, frozen.tiles, luma_cache)
        if valid_count < 1:
            raise ValueError(f"no valid context for paired tile {stem}")
        mcvt_path = tile_dir / "h_mcvt.npy"
        mcvt = np.load(mcvt_path).astype(np.float32) if mcvt_path.is_file() else None
        samples.append(
            {
                "stem": stem,
                "x": int(row["x"]),
                "y": int(row["y"]),
                "features": features,
                "wdl17": wdl[::STRIDE, ::STRIDE].copy(),
                "wdl257": wdl,
                "mcvt": mcvt,
                "context_valid_count": valid_count,
            }
        )
    return samples


class Wdl17PriorDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        return {
            "features": torch.from_numpy(s["features"]).float(),
            "target": torch.from_numpy((s["wdl17"] - Z_CENTER) / Z_SCALE).float(),
            "stem": s["stem"],
        }


def prior_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """L1 + gradient + Laplacian loss on the normalized 17x17 WDL lattice."""
    l1 = functional.l1_loss(pred, target)
    gx_p, gx_t = pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1]
    gy_p, gy_t = pred[:, 1:, :] - pred[:, :-1, :], target[:, 1:, :] - target[:, :-1, :]
    grad = functional.l1_loss(gx_p, gx_t) + functional.l1_loss(gy_p, gy_t)

    def lap(a: torch.Tensor) -> torch.Tensor:
        return (
            4.0 * a[..., 1:-1, 1:-1]
            - a[..., :-2, 1:-1]
            - a[..., 2:, 1:-1]
            - a[..., 1:-1, :-2]
            - a[..., 1:-1, 2:]
        )

    lap_loss = functional.l1_loss(lap(pred), lap(target))
    total = l1 + 0.5 * grad + 0.25 * lap_loss
    return total, {"l1": float(l1.item()), "grad": float(grad.item()), "lap": float(lap_loss.item())}


def upsample_wdl17_to_257(pred17: np.ndarray) -> np.ndarray:
    """Corner-aligned bilinear upsample so output[::16, ::16] == pred17 exactly."""
    p = np.asarray(pred17, dtype=np.float32)
    if p.shape != (LATTICE, LATTICE):
        raise ValueError(f"expected (17, 17) lattice, got {p.shape}")
    t = torch.from_numpy(p)[None, None]
    out = functional.interpolate(t, size=(GRID, GRID), mode="bilinear", align_corners=True)
    return out[0, 0].numpy().astype(np.float32)


def clamp_lattice_spikes(
    pred17: np.ndarray,
    *,
    spike_limit: float = LATTICE_SPIKE_LIMIT,
    max_passes: int = LATTICE_MAX_PASSES,
) -> np.ndarray:
    """Relax 17x17 lattice vertices whose 5-point Laplacian exceeds ``spike_limit``."""
    h = np.asarray(pred17, dtype=np.float64).copy()
    target = spike_limit * 0.95
    for _ in range(max_passes):
        lap = (
            4.0 * h[1:-1, 1:-1]
            - h[:-2, 1:-1]
            - h[2:, 1:-1]
            - h[1:-1, :-2]
            - h[1:-1, 2:]
        )
        bad = np.abs(lap) > target
        if not np.any(bad):
            break
        mean = 0.25 * (h[:-2, 1:-1] + h[2:, 1:-1] + h[1:-1, :-2] + h[1:-1, 2:])
        h[1:-1, 1:-1][bad] = mean[bad]
    return h.astype(np.float32)


def _anchor_window() -> np.ndarray:
    """Separable 257x257 window that vanishes at every 17x17 WDL anchor node."""
    t = np.arange(GRID, dtype=np.float32) % STRIDE
    w1d = np.sin(np.pi * t / STRIDE).astype(np.float32)
    return np.outer(w1d, w1d)


_ANCHOR_WINDOW = _anchor_window()


def suppress_wdl17_prediction(pred17: np.ndarray, wdl257: np.ndarray) -> np.ndarray:
    """Deliver a 257x257 spike-suppressed trestle with exact WDL anchors.

    The predicted 17x17 residual relative to real WDL17 is upsampled and windowed to vanish
    at every anchor node before calling ``suppress_spikes(pred, wdl, 6.0, 0.6)``. Pinning
    anchors *inside* ``suppress_spikes`` on an unwindowed lattice residual would create a
    discontinuity at each anchor and manufacture spikes; the window keeps the residual smooth
    and zero at anchors so the T6 clamp+scale converges cleanly.
    """
    w = np.asarray(wdl257, dtype=np.float32)
    if w.shape != (GRID, GRID):
        raise ValueError(f"expected (257, 257) WDL, got {w.shape}")
    p17 = clamp_lattice_spikes(pred17)
    residual17 = p17 - w[::STRIDE, ::STRIDE]
    pred257 = w + upsample_wdl17_to_257(residual17) * _ANCHOR_WINDOW
    return suppress_spikes(
        pred257,
        w,
        spike_limit=SUPPRESS_SPIKE_LIMIT,
        residual_scale=SUPPRESS_RESIDUAL_SCALE,
    )


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = (np.asarray(a, dtype=np.float64) - np.mean(a)).reshape(-1)
    y = (np.asarray(b, dtype=np.float64) - np.mean(b)).reshape(-1)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float((x @ y) / denom) if denom > 1e-12 else 0.0


def roughness_ratio(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean absolute first-difference ratio of ``pred`` to ``ref`` (T6 definition)."""
    p, r = np.asarray(pred, dtype=np.float64), np.asarray(ref, dtype=np.float64)

    def rough(a: np.ndarray) -> float:
        return float(np.mean(np.abs(np.diff(a, axis=0))) + np.mean(np.abs(np.diff(a, axis=1))))

    ref_rough = rough(r)
    if ref_rough < 1e-6:
        return 1.0 if rough(p) < 1e-6 else float("inf")
    return rough(p) / ref_rough


def _derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    """Deterministic permutation with no fixed points (identity pairs inflate control r)."""
    if n < 2:
        return np.arange(n)
    identity = np.arange(n)
    for _ in range(256):
        order = rng.permutation(n)
        if not np.any(order == identity):
            return order
    return (identity + 1) % n


def evaluate_gate(
    preds17: dict[str, np.ndarray],
    samples: list[dict[str, Any]],
    *,
    seed: int = SPLIT_SEED,
) -> GateResult:
    """Evaluate the operator-approved WDL17 Prior gate on held-out paired tiles.

    Metrics are computed on the delivered (spike-suppressed) 257x257 trestle, with the
    WDL17 lattice r/MAE/roughness measured directly on the 17x17 prediction vs real WDL17.
    Shuffled and wrong-tile controls use deterministic permutations of the same predictions.
    """
    if not samples:
        raise ValueError("cannot evaluate gate on empty sample set")
    stems = [s["stem"] for s in samples]
    if any(stem not in preds17 for stem in stems):
        raise ValueError("missing predictions for gate samples")

    corrs, maes, rough17, anchor_maes = [], [], [], []
    model_added_spikes, raw_model_added_spikes, wdl_spike_tiles = 0, 0, 0
    rough257_mcvt: list[float] = []
    for s in samples:
        p17 = np.asarray(preds17[s["stem"]], dtype=np.float32)
        t17 = s["wdl17"]
        w257 = s["wdl257"]
        if p17.shape != (LATTICE, LATTICE):
            raise ValueError(f"expected (17, 17) prediction for {s['stem']}, got {p17.shape}")
        corrs.append(_pearson(p17, t17))
        maes.append(float(np.mean(np.abs(p17 - t17))))
        rough17.append(min(roughness_ratio(p17, t17), 1e6))  # keep gate JSON strictly finite
        raw257 = upsample_wdl17_to_257(p17)
        delivered = suppress_wdl17_prediction(p17, w257)
        wdl_spike = laplacian_max_abs(w257) > SPIKE_LAPLACIAN_LIMIT
        wdl_spike_tiles += int(wdl_spike)
        if not wdl_spike and laplacian_max_abs(raw257) > SPIKE_LAPLACIAN_LIMIT:
            raw_model_added_spikes += 1
        if not wdl_spike and laplacian_max_abs(delivered) > SPIKE_LAPLACIAN_LIMIT:
            model_added_spikes += 1
        anchor_maes.append(float(np.mean(np.abs(delivered[::STRIDE, ::STRIDE] - w257[::STRIDE, ::STRIDE]))))
        if s.get("mcvt") is not None and float(s["mcvt"].std()) >= FLAT_HEIGHT_STD:
            rough257_mcvt.append(roughness_ratio(delivered, s["mcvt"]))

    rng = np.random.default_rng(seed)
    shuffled_order = _derangement(rng, len(stems))
    shift = max(1, len(stems) // 2)
    wrong_order = [(i + shift) % len(stems) for i in range(len(stems))]
    shuffled_r = float(np.mean([_pearson(preds17[stems[j]], samples[i]["wdl17"]) for i, j in enumerate(shuffled_order)]))
    wrong_tile_r = float(np.mean([_pearson(preds17[stems[j]], samples[i]["wdl17"]) for i, j in enumerate(wrong_order)]))

    metrics = {
        "tile_count": len(samples),
        "wdl17_r_mean": float(np.mean(corrs)),
        "wdl17_r_median": float(np.median(corrs)),
        "wdl17_mae_mean": float(np.mean(maes)),
        "wdl17_mae_median": float(np.median(maes)),
        "roughness_ratio_mean": float(np.mean(rough17)),
        "model_added_spike_tiles": model_added_spikes,
        "wdl_anchor_mae": float(np.mean(anchor_maes)),
    }
    controls = {"shuffled_control_r": shuffled_r, "wrong_tile_control_r": wrong_tile_r}
    diagnostics = {
        "wdl_inherent_spike_tiles": wdl_spike_tiles,
        "raw_model_added_spike_tiles": raw_model_added_spikes,
        "roughness_ratio_257_vs_mcvt_mean": float(np.mean(rough257_mcvt)) if rough257_mcvt else None,
        "roughness_ratio_257_vs_mcvt_tiles": len(rough257_mcvt),
        "suppress_spike_limit": SUPPRESS_SPIKE_LIMIT,
        "suppress_residual_scale": SUPPRESS_RESIDUAL_SCALE,
    }
    checks = {
        "wdl17_r_mean": (metrics["wdl17_r_mean"] >= GATE_R_MIN, f">= {GATE_R_MIN}"),
        "wdl17_mae_mean": (metrics["wdl17_mae_mean"] <= GATE_MAE_MAX, f"<= {GATE_MAE_MAX} yd"),
        "model_added_spike_tiles": (
            metrics["model_added_spike_tiles"] <= GATE_MODEL_ADDED_SPIKES_MAX,
            f"<= {GATE_MODEL_ADDED_SPIKES_MAX}",
        ),
        "roughness_ratio_mean": (
            metrics["roughness_ratio_mean"] <= GATE_ROUGHNESS_MAX,
            f"<= {GATE_ROUGHNESS_MAX}",
        ),
        "wdl_anchor_mae": (metrics["wdl_anchor_mae"] <= GATE_ANCHOR_MAE_MAX, "== 0.0 (exact)"),
        "shuffled_control_r": (abs(shuffled_r) <= GATE_CONTROL_ABS_R_MAX, f"|r| <= {GATE_CONTROL_ABS_R_MAX}"),
        "wrong_tile_control_r": (abs(wrong_tile_r) <= GATE_CONTROL_ABS_R_MAX, f"|r| <= {GATE_CONTROL_ABS_R_MAX}"),
    }
    criteria = {
        name: {"value": metrics.get(name, controls.get(name)), "threshold": threshold, "passed": ok}
        for name, (ok, threshold) in checks.items()
    }
    failures = [name for name, c in criteria.items() if not c["passed"]]
    passed = not failures
    return GateResult(
        metrics=metrics,
        criteria=criteria,
        controls=controls,
        diagnostics=diagnostics,
        passed=passed,
        failures=failures,
        fail_closed_action=None if passed else "Museum/rebuild fallback (Tier 2 stopped)",
    )


def verify_dataset(benchmark_dir: Path, guide_root: Path) -> dict[str, Any]:
    """Read-only dataset/manifest verification for ``--check``."""
    frozen = load_frozen_benchmark(benchmark_dir, guide_root)
    luma_cache = load_luma_cache(frozen)
    train = load_paired_samples(frozen, frozen.paired_train, luma_cache)
    val = load_paired_samples(frozen, frozen.paired_val, luma_cache)
    if not train or not val:
        raise ValueError("empty paired WDL train or val split")
    features, valid_count = assemble_context(frozen.paired_val[0], frozen.tiles, luma_cache)
    if features.shape != (3, MOSAIC_SIZE, MOSAIC_SIZE) or valid_count < 1:
        raise ValueError("3x3 context assembly failed")
    return {
        "ok": True,
        "version": BENCHMARK_VERSION,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "benchmark_dir": str(benchmark_dir),
        "guide_root": str(guide_root),
        "counts": frozen.manifest["counts"],
        "paired_train_non_blank": len(train),
        "paired_val_non_blank": len(val),
        "tier2_zero_neighbor": len(frozen.tier2_stems),
        "blank_minimap": len(frozen.blank_stems),
        "val_blocks": len(frozen.val_blocks),
        "context_shape": list(features.shape),
        "context_valid_cells_sample": valid_count,
        "luma_cache_tiles": len(luma_cache),
    }


def train_wdl17_prior(
    benchmark_dir: Path,
    guide_root: Path,
    out_dir: Path | None = None,
    *,
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 3e-4,
    device_spec: str = "auto",
    seed: int = SPLIT_SEED,
    amp: bool = True,
    ema_decay: float = 0.995,
    resume: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Train the WDL17 Prior on the frozen split and evaluate the held-out gate."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    frozen = load_frozen_benchmark(benchmark_dir, guide_root)
    luma_cache = load_luma_cache(frozen)
    train_samples = load_paired_samples(frozen, frozen.paired_train, luma_cache)
    val_samples = load_paired_samples(frozen, frozen.paired_val, luma_cache)
    if limit is not None and limit > 0:
        train_samples = train_samples[:limit]
        val_samples = val_samples[:limit]
    if not train_samples or not val_samples:
        raise ValueError("no paired non-blank WDL samples available")

    device = torch.device(device_spec if device_spec != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model = Wdl17PriorNet().to(device)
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

    train_loader = DataLoader(Wdl17PriorDataset(train_samples), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Wdl17PriorDataset(val_samples), batch_size=batch_size, shuffle=False)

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
                pred = model(batch["features"].to(device))
                loss, _ = prior_loss(pred, batch["target"].to(device))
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
        preds17: dict[str, np.ndarray] = {}
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            for batch in val_loader:
                pred = ema(batch["features"].to(device)).float()
                loss, _ = prior_loss(pred, batch["target"].to(device))
                val_loss += float(loss.item()) * len(batch["stem"])
                z = pred * Z_SCALE + Z_CENTER
                for i, stem in enumerate(batch["stem"]):
                    preds17[stem] = z[i].cpu().numpy()
        val_loss /= len(val_samples)
        gate = evaluate_gate(preds17, val_samples)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss, **asdict(gate)})
        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"  {epoch:3d}/{epochs} train={tr_loss:.4f} val={val_loss:.4f} "
                f"r={gate.metrics['wdl17_r_mean']:.4f} mae={gate.metrics['wdl17_mae_mean']:.2f} "
                f"gate={'PASS' if gate.passed else 'FAIL'}",
                flush=True,
            )
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "ema_state": ema.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "history": history,
                    "config": {
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "lr": lr,
                        "seed": seed,
                        "benchmark_version": BENCHMARK_VERSION,
                    },
                },
                out_dir / "last.pt",
            )

    final_gate = history[-1]
    result = {
        "benchmark_version": BENCHMARK_VERSION,
        "canonical_corpus": CANONICAL_CORPUS_TOKEN,
        "device": str(device),
        "amp": use_amp,
        "ema_decay": ema_decay,
        "resume": resume,
        "seed": seed,
        "limit": limit,
        "smoke": bool(limit and limit < len(frozen.paired_train)),
        "train_tiles": len(train_samples),
        "val_tiles": len(val_samples),
        "parameters": model.parameter_count,
        "gate": final_gate,
        "history": history,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
