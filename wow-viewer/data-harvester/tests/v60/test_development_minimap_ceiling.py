"""Focused tests for the Spec 325 read-only ceiling measurement helpers (T007)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import v325_development_minimap_ceiling as ceiling  # noqa: E402


def _synthetic_height() -> np.ndarray:
    y, x = np.mgrid[0:257, 0:257].astype(np.float32)
    return (40.0 * np.sin(x / 18.0) + 25.0 * np.cos(y / 23.0) + 0.05 * x).astype(np.float32)


def test_pearson_perfect_and_constant() -> None:
    a = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    assert ceiling.pearson(a, a) == pytest.approx(1.0, abs=1e-6)
    assert ceiling.pearson(a, -a) == pytest.approx(-1.0, abs=1e-6)
    assert ceiling.pearson(a, np.ones_like(a)) == 0.0


def test_perfect_hillshade_correlates_one() -> None:
    height = _synthetic_height()
    shade = ceiling.render_hillshade(height, 45.0, 45.0)
    assert shade.shape == (256, 256)
    assert ceiling.pearson(shade, shade) == pytest.approx(1.0, abs=1e-6)

    row = {
        "tile_x": 0,
        "tile_y": 0,
        "has_alpha": False,
        "attenuation": 1.0,
        "_luma": shade.copy(),
        "_shadow": shade.copy(),
        "_height": height[:256, :256],
    }
    scored = ceiling.score_tile(row, shade)
    assert scored["luma_vs_shade_raw"] == pytest.approx(1.0, abs=1e-6)
    assert scored["shadow_vs_shade_raw"] == pytest.approx(1.0, abs=1e-6)
    assert scored["luma_vs_shade_hp"] == pytest.approx(1.0, abs=1e-6)
    assert scored["shadow_vs_shade_hp"] == pytest.approx(1.0, abs=1e-6)


def test_shuffled_and_wrong_tile_controls_near_zero() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for _i in range(6):
        shade = rng.normal(size=(256, 256)).astype(np.float32)
        rows.append({"_shadow": rng.normal(size=(256, 256)).astype(np.float32), "_shade": shade})
    controls = ceiling.compute_controls(rows, list(range(len(rows))), seed=325)
    assert abs(controls["shuffled_shadow_vs_shade"]) < 0.35
    assert abs(controls["wrong_tile_shadow_vs_shade"]) < 0.35


def test_gate_pass_and_fail() -> None:
    held_out = {
        metric: {"mean": 0.8 if metric == "shadow_vs_shade_raw" else 0.1}
        for metric in ceiling.METRICS
    }
    passed = ceiling.apply_gate(held_out, 0.7)
    assert passed["passed"] is True
    assert passed["best_metric"] == "shadow_vs_shade_raw"
    assert passed["decision"] == "proceed_to_training"

    held_out["shadow_vs_shade_raw"]["mean"] = 0.42
    failed = ceiling.apply_gate(held_out, 0.7)
    assert failed["passed"] is False
    assert failed["decision"] == "fail_no_training"


def test_select_best_light_prefers_matching_direction() -> None:
    height = _synthetic_height()
    true_shade = ceiling.render_hillshade(height, 225.0, 60.0)
    az, el, score = ceiling.select_best_light([height], [true_shade], [0])
    assert (az, el) == (225, 60)
    assert score == pytest.approx(1.0, abs=1e-5)
