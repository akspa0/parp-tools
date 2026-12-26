"""Focused tests for the Spec 325 Stage 2 ceiling and synthetic control probes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import v325_stage2_ceiling as stage2_ceiling  # noqa: E402
import v325_synthetic_control as synthetic  # noqa: E402


def test_synthetic_heightfields_and_albedos_deterministic() -> None:
    h1 = synthetic.synthetic_heightfields(3)
    h2 = synthetic.synthetic_heightfields(3)
    assert h1.shape == (3, 1, 257, 257)
    assert np.allclose(h1, h2)
    assert float(h1.std()) > 1.0

    a = synthetic.synthetic_albedos(3)
    assert a.shape == (3, 3, 256, 256)
    assert float(a.min()) >= 0.149 and float(a.max()) <= 0.851


def test_sun_vector_matches_torch_reference() -> None:
    from harvester.v50.terrain_lighting_torch import sun_vector_torch

    assert torch.allclose(synthetic.sun_vector(217.0, 39.5), sun_vector_torch(217.0, 39.5), atol=1e-6)


def test_stage2_gate_pass_and_fail() -> None:
    held = {
        metric: {"mean": 0.8 if metric == "stage2_vs_shade_raw" else 0.1}
        for metric in stage2_ceiling.METRICS
    }
    passed = stage2_ceiling.apply_stage2_gate(held, 0.7)
    assert passed["passed"] is True
    assert passed["best_metric"] == "stage2_vs_shade_raw"
    held["stage2_vs_shade_raw"]["mean"] = 0.48
    assert stage2_ceiling.apply_stage2_gate(held, 0.7)["decision"] == "fail_no_training"


@pytest.mark.skipif(not stage2_ceiling.DEFAULT_CHECKPOINT.is_file(), reason="Stage 2 checkpoint absent")
def test_synthetic_control_recovers_known_hillshade() -> None:
    result = synthetic.run_control(count=2, device_spec="cpu")
    assert result["count"] == 2
    assert result["pred_vs_lambert_mean"] > 0.5
    assert result["pred_vs_baked_shade_mean"] > 0.5
