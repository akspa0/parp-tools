"""Focused test for the development factor-pack builder (Spec 325)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import v325_build_dev_factor_packs as builder  # noqa: E402


def test_build_pack_writes_stage2_targets(tmp_path: Path) -> None:
    guide = tmp_path / "guide" / "development"
    out = tmp_path / "factors" / "development"
    tile = guide / "16_33"
    tile.mkdir(parents=True)

    rng = np.random.default_rng(325)
    n = rng.normal(size=(257, 257, 3)).astype(np.float32)
    n[..., 2] = np.abs(n[..., 2]) + 1.0
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    np.save(tile / "n_mcnr.npy", n)
    np.save(tile / "h_mcvt.npy", rng.normal(size=(257, 257)).astype(np.float32))
    Image.fromarray(rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8), mode="RGB").save(tile / "i_real.png")
    (tile / "meta.json").write_text(json.dumps({"map": "development", "has_real_adt": True, "has_real_minimap": True}), encoding="utf-8")
    (guide / "99_99").mkdir()
    (guide / "99_99" / "meta.json").write_text(json.dumps({"map": "development", "has_real_adt": False}), encoding="utf-8")

    result = builder.build_pack(guide, out)
    assert result["written"] == 1
    assert result["skipped"]["no_real_adt"] == 1

    produced = out / "16_33"
    shade = np.load(produced / "s_shade.npy")
    assert shade.shape == (256, 256)
    assert float(shade.min()) >= 0.0 and float(shade.max()) <= 1.0
    assert Image.open(produced / "a_albedo.png").size == (256, 256)
    assert (produced / "i_real.png").is_file()
    assert (produced / "meta.json").is_file()
