"""Focused tests for the Spec 325 Wayfinder T1 DXT1 endpoint-field probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HARVESTER = Path(__file__).resolve().parents[2] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.dxt1_endpoint_probe import (  # noqa: E402
    downsample_64_to_17,
    endpoint_luma,
    load_endpoint_field,
    measure_endpoint_signal,
)


def _write_npz(path: Path, contrast: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        c0=c0.astype(np.uint16),
        c1=c1.astype(np.uint16),
        contrast=contrast.astype(np.float32),
        index_entropy=np.full((64, 64), 0.5, dtype=np.float32),
    )


def test_downsample_64_to_17_align_corners() -> None:
    field = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    out = downsample_64_to_17(field)
    assert out.shape == (17, 17)
    assert out[0, 0] == field[0, 0]
    assert out[16, 16] == field[63, 63]
    assert out[8, 8] == field[32, 32]


def test_endpoint_luma_decodes_rgb565() -> None:
    c0 = np.full((64, 64), 0xF800, dtype=np.uint16)  # pure red
    c1 = np.full((64, 64), 0x001F, dtype=np.uint16)  # pure blue
    l0, l1 = endpoint_luma(c0, c1)
    assert np.allclose(l0, 0.299, atol=1e-3)
    assert np.allclose(l1, 0.114, atol=1e-3)


def test_load_endpoint_field_validates_keys(tmp_path: Path) -> None:
    path = tmp_path / "dummy.npz"
    _write_npz(path, np.zeros((64, 64)), np.zeros((64, 64)), np.zeros((64, 64)))
    field = load_endpoint_field(path)
    assert set(field) == {"c0", "c1", "contrast", "index_entropy"}
    assert field["contrast"].shape == (64, 64)


def test_measure_endpoint_signal_synthetic_corpus(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    guide = tmp_path / "guide"
    guide.mkdir()
    dxt1_dir = benchmark / "dxt1_endpoints"
    dxt1_dir.mkdir()

    rng = np.random.default_rng(7)
    tiles = []
    for i in range(8):
        # Distinct smooth WDL per tile so the wrong-tile control is meaningful.
        base = rng.normal(size=(5, 5)).astype(np.float32)
        wdl17 = np.repeat(np.repeat(base, 4, axis=0), 4, axis=1)[:17, :17]
        wdl17 = (wdl17 - wdl17.min()) / (wdl17.max() - wdl17.min())
        stem = f"{i}_0"
        tile = guide / stem
        tile.mkdir()
        idx = np.rint(np.linspace(0, 16, 257)).astype(int)
        w257 = wdl17[idx[:, None], idx[None, :]]
        np.save(tile / "h_wdl_257.npy", w257.astype(np.float32))
        # Luma is inverted relative to WDL; contrast follows WDL.
        luma256 = np.clip(1.0 - w257[:256, :256] + rng.normal(0, 0.35, (256, 256)), 0, 1)
        Image.fromarray((np.stack([luma256, luma256, luma256], axis=-1) * 255).astype(np.uint8), mode="RGB").save(tile / "i_real.png")
        idx64 = np.rint(np.linspace(0, 16, 64)).astype(int)
        contrast = wdl17[idx64[:, None], idx64[None, :]]
        c0 = np.full((64, 64), 0xF800, dtype=np.uint16)
        c1 = np.full((64, 64), 0x0000, dtype=np.uint16)
        _write_npz(dxt1_dir / f"{stem}.npz", contrast, c0, c1)
        tiles.append(
            {
                "stem": stem,
                "x": i,
                "y": 0,
                "block": [i // 4, 0],
                "split": "val" if i >= 6 else "train",
                "role": "paired_wdl",
                "tier": 1,
                "has_minimap": True,
                "has_real_wdl": True,
                "has_h_mcvt": False,
                "h_mcvt_std": 0.0,
                "luma_std": 0.3,
                "is_blank_minimap": False,
                "cardinal_wdl_neighbors": 1,
                "guide_dir": stem,
                "dxt1_endpoint_file": f"dxt1_endpoints/{stem}.npz",
            }
        )

    (benchmark / "manifest.json").write_text(json.dumps({"version": "no-wdl-v1", "tiles": tiles}), encoding="utf-8")
    result = measure_endpoint_signal(benchmark, guide)
    assert result["counts"]["measured"] == 8
    assert result["features"]["luma"]["mean_r"] < -0.4
    assert result["features"]["contrast"]["mean_r"] > 0.9
    assert abs(result["controls"]["luma_shuffled"]["mean_r"]) < 0.3
    assert abs(result["controls"]["contrast_wrong_tile"]["mean_r"]) < 0.3
    assert result["fusion"]["contrast_gain_abs_r"] > 0.15
    assert result["answer"]["contrast_improves_abs_r"] is True
