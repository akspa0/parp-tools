"""Tests for Spec 318 lighting provenance loader (Phase A, 2026-12-16)."""

from __future__ import annotations

import json
import math

import pytest

from harvester.v318.lighting import load_lighting_match


def test_load_lighting_match_matched_json() -> None:
    record = {
        "status": "matched",
        "hour": 12.0,
        "confidence": 0.8,
        "azimuth_deg": 45.0,
        "elevation_deg": 37.0,
        "lighting_source": "shading_match",
    }
    match = load_lighting_match(record)
    assert math.isfinite(match.azimuth_deg)
    assert math.isfinite(match.elevation_deg)
    assert match.azimuth_deg == 45.0
    assert match.elevation_deg == 37.0
    assert match.status == "matched"
    assert match.hour == 12.0
    assert match.confidence == 0.8
    assert match.source == "shading_match"


def test_load_lighting_match_sweep_json_from_file(tmp_path) -> None:
    record = {
        "status": "not_evaluated",
        "hour": None,
        "confidence": None,
        "azimuth_deg": 225.0,
        "elevation_deg": 24.25,
        "lighting_source": "azimuth_sweep",
    }
    path = tmp_path / "lighting.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    match = load_lighting_match(path)
    assert match.azimuth_deg == 225.0
    assert match.elevation_deg == 24.25
    assert match.status == "not_evaluated"
    assert match.hour is None
    assert match.source == "azimuth_sweep"


def test_load_lighting_match_rejects_missing_angles() -> None:
    record = {
        "status": "not_evaluated",
        "azimuth_deg": None,
        "elevation_deg": None,
        "lighting_source": "none",
    }
    with pytest.raises(ValueError):
        load_lighting_match(record)
