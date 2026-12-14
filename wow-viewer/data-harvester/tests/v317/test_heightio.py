"""T006 height-field IO tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.heightio import (
    GRID,
    HeightFieldError,
    array_sha256,
    canonical_bytes,
    read_height_index,
    read_height_npz,
    validate_height,
    write_height_index,
    write_height_npz,
)


def test_round_trip_preserves_bytes_and_hash(tmp_path, height_field, confidence_grid, mask_grid):
    path = tmp_path / "height" / "0_0.npz"
    written = write_height_npz(
        path,
        height_field,
        confidence_grid,
        mask_grid,
        {"kind": "anchors", "a": 1.0, "b": 0.0, "anchor_max_error": 0.0},
    )
    read = read_height_npz(path)
    assert read.sha256 == written.sha256
    assert np.array_equal(read.height_257, written.height_257)
    assert read.calibration["kind"] == "anchors"


def test_canonical_bytes_are_little_endian_float32(height_field):
    payload = canonical_bytes(height_field)
    assert len(payload) == GRID * GRID * 4
    assert array_sha256(height_field) == array_sha256(height_field.astype(">f4"))


def test_non_finite_height_is_rejected(height_field):
    broken = height_field.copy()
    broken[3, 3] = np.nan
    with pytest.raises(HeightFieldError, match="non_finite_height"):
        validate_height(broken)


def test_wrong_shape_is_rejected(height_field):
    with pytest.raises(HeightFieldError, match="height_257 must be"):
        validate_height(height_field[:100, :100])


def test_out_of_world_bounds_is_rejected(height_field):
    broken = height_field.copy()
    broken[0, 0] = 1e6
    with pytest.raises(HeightFieldError, match="out_of_world_bounds"):
        validate_height(broken)


def test_confidence_range_is_enforced(height_field, confidence_grid):
    broken = confidence_grid.copy()
    broken[0, 0] = 1.5
    with pytest.raises(HeightFieldError, match="confidence_out_of_range"):
        validate_height(height_field, broken)


def test_height_index_round_trip(tmp_path):
    rows = [
        {"tile_x": 1, "tile_y": 0, "model_key": "m", "calibration_kind": "anchors",
         "a": 1.0, "b": 0.0, "anchor_max_error": 0.0, "masked_fraction": 0.0,
         "confidence_mean": 0.8, "sha256": "b" * 64},
        {"tile_x": 0, "tile_y": 0, "model_key": "m", "calibration_kind": "profile",
         "a": 2.0, "b": 1.0, "anchor_max_error": 0.0, "masked_fraction": 0.1,
         "confidence_mean": 0.7, "sha256": "c" * 64},
    ]
    path = tmp_path / "height-index.parquet"
    write_height_index(path, rows)
    read = read_height_index(path)
    assert [(row["tile_x"], row["tile_y"]) for row in read] == [(0, 0), (1, 0)]
    assert read[0]["calibration_kind"] == "profile"
