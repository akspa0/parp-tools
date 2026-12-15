"""T024 chunk-assignment and donor-patch tests."""

from __future__ import annotations

import base64

import numpy as np
import pytest

from harvester.v317.curation import CurationRecord, CurationVerdict, write_curation
from harvester.v317.detail import detail_rows, write_detail
from harvester.v317.heightio import GRID, write_height_index, write_height_npz
from harvester.v317.regions import (
    SOURCE_DONOR,
    SOURCE_ESTIMATE,
    SOURCE_PRESERVED,
    DonorTile,
    assign_tile,
    build_region_plan,
    chunk_heights,
    discover_patches,
    fit_chunk_z,
    read_assignments,
    read_patches,
    read_region_plan_json,
)


def _block_grid(blocks):
    """A 2x2 checkerboard background with isolated >=4x4 blocks of one class."""
    grid = np.zeros((16, 16), dtype=np.int32)
    for row in range(16):
        for col in range(16):
            grid[row, col] = ((row // 2) + (col // 2)) % 2
    for row0, col0, size, detail_class in blocks:
        for row in range(max(0, row0 - 1), min(16, row0 + size + 1)):
            for col in range(max(0, col0 - 1), min(16, col0 + size + 1)):
                grid[row, col] = (row + col) % 2
        grid[row0 : row0 + size, col0 : col0 + size] = detail_class
    return grid


def _donor(grid, height=None):
    return DonorTile(
        build="3_0_1_8303",
        map_name="Azeroth",
        tile_x=1,
        tile_y=1,
        detail_grid=grid,
        height_257=height,
    )


def _height_field() -> np.ndarray:
    return np.linspace(0.0, 100.0, GRID * GRID, dtype=np.float32).reshape(GRID, GRID)


def test_discover_patches_requires_4x4():
    donor = _donor(_block_grid([(4, 4, 3, 2)]))
    patches = discover_patches([donor])
    assert not any(patch.detail_class == 2 for patch in patches)


def test_discover_patches_accepts_4x4():
    donor = _donor(_block_grid([(4, 4, 4, 2)]))
    patches = discover_patches([donor])
    class_two = [patch for patch in patches if patch.detail_class == 2]
    assert len(class_two) == 1
    assert class_two[0].min_extent_chunks == 4
    assert len(class_two[0].chunks) == 16
    assert len(class_two[0].chunk_mask) == 32


def test_discover_patches_4_connected():
    donor = _donor(_block_grid([(1, 1, 4, 2), (10, 10, 4, 2)]))
    patches = discover_patches([donor])
    class_two = [patch for patch in patches if patch.detail_class == 2]
    assert len(class_two) == 2


def test_assign_tile_full_coverage_without_donors():
    grid = np.ones((16, 16), dtype=np.int32)
    assignments = assign_tile(0, 0, grid, _height_field(), [], {}, preserved=False)
    assert len(assignments) == 256
    assert {assignment.source for assignment in assignments} == {SOURCE_ESTIMATE}
    assert [assignment.chunk for assignment in assignments] == list(range(256))


def test_assign_tile_preserved():
    grid = np.zeros((16, 16), dtype=np.int32)
    assignments = assign_tile(0, 0, grid, _height_field(), [], {}, preserved=True)
    assert len(assignments) == 256
    assert {assignment.source for assignment in assignments} == {SOURCE_PRESERVED}


def test_assign_tile_donor_requires_patch():
    grid = _block_grid([(4, 4, 4, 2)])
    donor = _donor(grid, _height_field())
    patches = discover_patches([donor])
    assignments = assign_tile(0, 0, grid, _height_field(), patches, {donor.ref: donor}, preserved=False)
    donor_rows = [assignment for assignment in assignments if assignment.source == SOURCE_DONOR]
    assert len(donor_rows) == 16
    assert all(assignment.patch_id for assignment in donor_rows)
    assert all(assignment.donor_ref for assignment in donor_rows)
    assert all(assignment.detail_class == 2 for assignment in donor_rows)
    assert len(assignments) - len(donor_rows) == 240


def test_fit_chunk_z_recovers_affine():
    donor = np.arange(17 * 17, dtype=np.float64).reshape(17, 17)
    target = 2.0 * donor + 5.0
    scale, offset = fit_chunk_z(target, donor)
    assert scale == pytest.approx(2.0)
    assert offset == pytest.approx(5.0)


def test_chunk_heights_window():
    field = np.arange(GRID * GRID, dtype=np.float32).reshape(GRID, GRID)
    window = chunk_heights(field, 17)  # row 1, col 1
    assert window.shape == (17, 17)
    assert window[0, 0] == field[16, 16]


def _write_inputs(tmp_path, grid, verdict=CurationVerdict.ACCEPTED):
    height_dir = tmp_path / "height"
    height_dir.mkdir()
    field = _height_field()
    write_height_npz(
        height_dir / "0_0.npz",
        field,
        np.full((GRID, GRID), 0.8, dtype=np.float32),
        np.zeros((256, 256), dtype=np.float32),
        {"kind": "anchors", "a": 1.0, "b": 0.0, "anchor_max_error": 0.0},
    )
    index = tmp_path / "height-index.parquet"
    write_height_index(
        index,
        [
            {
                "tile_x": 0,
                "tile_y": 0,
                "model_key": "depthanything-v2-comfyui@vitl",
                "calibration_kind": "anchors",
                "a": 1.0,
                "b": 0.0,
                "anchor_max_error": 0.0,
                "masked_fraction": 0.0,
                "confidence_mean": 0.8,
                "sha256": "a" * 64,
            }
        ],
    )
    curation = tmp_path / "curation.parquet"
    write_curation(
        curation,
        [CurationRecord(subject="tile:0_0", verdict=verdict, reason="" if verdict is CurationVerdict.ACCEPTED else "bad")],
    )
    detail = tmp_path / "detail.parquet"
    write_detail(detail, detail_rows(0, 0, grid))
    return index, height_dir, curation, detail


def test_build_region_plan_writes_artifacts(tmp_path):
    grid = _block_grid([(4, 4, 4, 2)])
    index, height_dir, curation, detail = _write_inputs(tmp_path, grid)
    donor = _donor(grid, _height_field())

    summary = build_region_plan(
        index,
        height_dir,
        curation,
        tmp_path / "out",
        apply=True,
        detail_path=detail,
        donors=[donor],
        run_id="test",
    )

    assert summary["assignments"] == 256
    assert summary["donor_chunks"] == 16
    assert summary["estimate_chunks"] == 240
    assert summary["patches"] == 1
    assert summary["skipped"] == []

    assignments = read_assignments(tmp_path / "out" / "assignments.parquet")
    assert len(assignments) == 256
    donor_rows = [row for row in assignments if row["source"] == SOURCE_DONOR]
    assert len(donor_rows) == 16
    assert all(row["patch_id"] for row in donor_rows)

    patches = read_patches(tmp_path / "out" / "patches.parquet")
    assert len(patches) == 1
    assert patches[0]["min_extent_chunks"] == 4
    assert len(patches[0]["chunk_mask"]) == 32

    plan = read_region_plan_json(tmp_path / "out" / "region-plan.json")
    assert len(plan["assignments"]) == 256
    assert len(plan["patches"]) == 1
    mask = base64.b64decode(plan["patches"][0]["chunk_mask_base64"])
    assert len(mask) == 32


def test_build_region_plan_skips_rejected_curation(tmp_path):
    grid = _block_grid([(4, 4, 4, 2)])
    index, height_dir, curation, detail = _write_inputs(
        tmp_path, grid, verdict=CurationVerdict.REJECTED
    )
    summary = build_region_plan(
        index,
        height_dir,
        curation,
        tmp_path / "out",
        apply=False,
        detail_path=detail,
    )
    assert summary["assignments"] == 0
    assert summary["skipped"] == [{"tile": "0_0", "reason": "curation:rejected"}]
