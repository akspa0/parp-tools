"""Focused tests for the Spec 314 T012 donor transfer and 4x4 MCNK pack."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from harvester.v60.wdl_mesh_catalog import DESCRIPTOR_LEN, descriptor_from_height
from harvester.v60.wdl_mesh_refiner import (
    D4_TRANSFORMS,
    PATCH_RECORDS,
    PATCH_UNIQUE_VERTICES,
    TRANSFER_CONTRACT,
    analytic_normals,
    anchor_max_error,
    calibration_threshold,
    cosine_taper,
    donor_residual,
    encode_normals,
    match_metrics,
    pack_from_height,
    pack_patch,
    parse_descriptor_key,
    patch_digest,
    perimeter_max_error,
    restore_anchors,
    shared_edge_max_error,
    split_descriptor,
    transfer,
    transform_indices,
    verify_transfer,
    warp_field,
    write_transfer,
)
from harvester.v60.wdl_refiner import refine_heightmap

GRID = 257


def _plane(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 100.0 + 0.05 * x + 0.02 * y


def _relief(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fine detail that vanishes at every WDL knot (multiples of 8)."""
    return (x % 8) * (8 - x % 8) * (y % 8) * (8 - y % 8) / 32.0


def _grid() -> tuple[np.ndarray, np.ndarray]:
    return np.mgrid[0:GRID, 0:GRID]


def _anchors(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return split_descriptor(descriptor_from_height(height))


def test_transform_indices_match_csharp_semantics() -> None:
    size = 5
    source = np.arange(size * size, dtype=np.float64).reshape(size, size)
    m = size - 1
    expected = {
        "identity": lambda y, x: source[y, x],
        "rot90": lambda y, x: source[x, m - y],
        "rot180": lambda y, x: source[m - y, m - x],
        "rot270": lambda y, x: source[m - x, y],
        "flipx": lambda y, x: source[y, m - x],
        "flipy": lambda y, x: source[m - y, x],
        "transpose": lambda y, x: source[x, y],
        "antitranspose": lambda y, x: source[m - x, m - y],
    }
    for transform in D4_TRANSFORMS:
        sy, sx = transform_indices(transform, size)
        warped = source[sy, sx]
        for y in range(size):
            for x in range(size):
                assert warped[y, x] == expected[transform](y, x), (transform, y, x)


def test_transforms_preserve_native_parity() -> None:
    y, x = np.indices((GRID, GRID))
    native = (x % 2) == (y % 2)
    for transform in D4_TRANSFORMS:
        sy, sx = transform_indices(transform)
        assert np.array_equal((sx % 2) == (sy % 2), native), transform


def test_warp_identity_and_integer_offset() -> None:
    y, x = _grid()
    field = _plane(x, y)
    assert np.array_equal(warp_field(field), field)
    shifted = warp_field(field, "identity", (16, 0))
    assert shifted[0, 0] == field[0, 16]
    assert shifted[0, -1] == field[0, -1]  # clamped at the east edge
    assert shifted[10, 100] == field[10, 116]


def test_cosine_taper_profile() -> None:
    taper = cosine_taper(16)
    assert taper.shape == (GRID, GRID)
    assert np.all(taper[0, :] == 0.0)
    assert np.all(taper[-1, :] == 0.0)
    assert np.all(taper[:, 0] == 0.0)
    assert np.all(taper[:, -1] == 0.0)
    assert taper[16, 16] == pytest.approx(1.0)
    assert taper[8, 8] == pytest.approx(0.5)
    assert np.all(taper[16:GRID - 16, 16:GRID - 16] == 1.0)
    assert np.all(np.diff(taper[0:17, 128]) >= 0.0)


def test_donor_residual_vanishes_at_knots() -> None:
    y, x = _grid()
    donor = _plane(x, y) + _relief(x, y)
    outer, inner = _anchors(donor)
    residual = donor_residual(donor, outer, inner)
    # Anchors are float32-rounded, so the residual at knots is float32-epsilon small.
    assert residual[::16, ::16] == pytest.approx(0.0, abs=1e-4)
    assert residual[8::16, 8::16] == pytest.approx(0.0, abs=1e-4)
    assert np.abs(residual).max() > 0.0


def test_transfer_restores_anchors_and_perimeter() -> None:
    y, x = _grid()
    target = _plane(x, y)
    donor = _plane(x, y) + _relief(x, y)
    target_outer, target_inner = _anchors(target)
    donor_outer, donor_inner = _anchors(donor)
    result = transfer(target_outer, target_inner, donor, donor_outer, donor_inner)
    assert result.height.shape == (GRID, GRID)
    assert result.height.dtype == np.dtype("<f4")
    assert result.normals.shape == (GRID, GRID, 3)
    assert result.metrics["anchor_max_error_yd"] == 0.0
    assert result.metrics["perimeter_max_error_yd"] == 0.0
    fan = refine_heightmap(target_outer, target_inner)
    interior = np.s_[32:224, 32:224]
    assert np.abs(result.height[interior] - fan[interior]).max() > 0.0


def test_transfer_with_zero_residual_reproduces_target_fan() -> None:
    y, x = _grid()
    target = _plane(x, y)
    donor = _plane(x, y)
    target_outer, target_inner = _anchors(target)
    donor_outer, donor_inner = _anchors(donor)
    result = transfer(target_outer, target_inner, donor, donor_outer, donor_inner)
    fan = refine_heightmap(target_outer, target_inner)
    assert np.abs(result.height - fan).max() < 1e-4


def test_transfer_is_deterministic() -> None:
    y, x = _grid()
    target = _plane(x, y)
    donor = _plane(x, y) + _relief(x, y)
    target_outer, target_inner = _anchors(target)
    donor_outer, donor_inner = _anchors(donor)
    first = transfer(target_outer, target_inner, donor, donor_outer, donor_inner, transform="rot90")
    second = transfer(target_outer, target_inner, donor, donor_outer, donor_inner, transform="rot90")
    assert first.height.tobytes() == second.height.tobytes()
    assert first.normals.tobytes() == second.normals.tobytes()
    assert first.metrics["height_sha256"] == second.metrics["height_sha256"]


def test_analytic_normals_are_unit_and_up() -> None:
    y, x = _grid()
    normals = analytic_normals(_plane(x, y))
    assert np.allclose(np.linalg.norm(normals, axis=-1), 1.0)
    assert np.all(normals[..., 2] > 0.0)
    assert normals[..., 0].mean() < 0.0  # +x slope gives a negative x normal


def test_encode_normals_quantises_grid_frame() -> None:
    normals = np.zeros((2, 2, 3), dtype=np.float64)
    normals[..., 2] = 1.0
    normals[0, 0, 0] = 0.5
    encoded = encode_normals(normals)
    assert encoded.dtype == np.dtype("<i1")
    assert encoded[0, 0, 0] == 64
    assert encoded[0, 0, 2] == 127
    assert encoded[1, 1, 0] == 0


def test_pack_patch_shape_and_native_values() -> None:
    y, x = _grid()
    height = _plane(x, y) + _relief(x, y)
    normals = analytic_normals(height)
    patch = pack_patch(height, normals, block_x=0, block_y=0)
    assert patch["mcvt"].shape == (16, 145)
    assert patch["mcnr"].shape == (16, 145, 3)
    assert patch["mcvt"].size == PATCH_RECORDS == 2320
    assert patch["unique_vertices"] == PATCH_UNIQUE_VERTICES == 2113
    assert patch["chunk_indices"][0] == 0
    assert patch["chunk_indices"][-1] == 51  # chunk (3, 3) of the first 4x4 block
    from harvester.v60.wdl_mesh_catalog import chunk_vertices

    gx, gy = chunk_vertices(0)
    assert np.array_equal(patch["mcvt"][0], np.asarray(height[gy, gx], dtype="<f4"))
    assert np.array_equal(patch["mcnr"][0], encode_normals(normals[gy, gx]))


def test_pack_patch_block_offsets() -> None:
    y, x = _grid()
    height = _plane(x, y)
    patch = pack_patch(height, analytic_normals(height), block_x=1, block_y=2)
    assert patch["chunk_indices"][0] == 16 * 8 + 4
    assert patch["chunk_indices"][-1] == 16 * 11 + 7
    assert patch["block"] == (1, 2)


def test_pack_from_height_matches_pack_patch() -> None:
    y, x = _grid()
    height = _plane(x, y) + _relief(x, y)
    direct = pack_patch(height, analytic_normals(height), 2, 1)
    derived = pack_from_height(height, 2, 1)
    assert direct["mcvt"].tobytes() == derived["mcvt"].tobytes()
    assert direct["mcnr"].tobytes() == derived["mcnr"].tobytes()
    assert patch_digest(direct) == patch_digest(derived)


def test_split_descriptor_roundtrip() -> None:
    y, x = _grid()
    height = _plane(x, y)
    descriptor = descriptor_from_height(height)
    assert descriptor.shape == (DESCRIPTOR_LEN,)
    outer, inner = split_descriptor(descriptor)
    assert np.array_equal(outer, np.asarray(height[::16, ::16], dtype="<f4").astype(np.float64))
    assert np.array_equal(inner, np.asarray(height[8::16, 8::16], dtype="<f4").astype(np.float64))


def test_parse_descriptor_key() -> None:
    key = "wdl/v1/native/0_5_3_3368/kalidar/30_24/" + "a" * 64
    identity = parse_descriptor_key(key)
    assert identity == {
        "lane": "native",
        "build": "0_5_3_3368",
        "map": "kalidar",
        "x": 30,
        "y": 24,
        "digest": "a" * 64,
    }
    with_descriptor = parse_descriptor_key(key + "/descriptor")
    assert with_descriptor == identity
    with pytest.raises(ValueError):
        parse_descriptor_key("mesh/v1/x")


def test_calibration_threshold_is_ceiling_of_maximum() -> None:
    assert calibration_threshold((16.397, 27.573, 4.430)) == 28.0
    assert calibration_threshold((0.2,)) == 1.0
    with pytest.raises(ValueError):
        calibration_threshold(())


def test_match_metrics_acceptance() -> None:
    query = np.arange(DESCRIPTOR_LEN, dtype=np.float32)
    accepted = match_metrics(query, query + 3.0)
    assert accepted["centered_mae_yd"] == pytest.approx(0.0)
    assert accepted["offset_yd"] == pytest.approx(3.0)
    assert accepted["accepted"]
    rejected = match_metrics(query, query * 3.0)
    assert not rejected["accepted"]


def test_shared_edge_max_error() -> None:
    left = np.zeros((GRID, GRID))
    right = np.zeros((GRID, GRID))
    right[:, 0] = 2.0
    assert shared_edge_max_error(left, right, "x") == 2.0
    right[:, 0] = 0.0
    right[0, :] = 5.0
    assert shared_edge_max_error(left, right, "y") == 5.0
    with pytest.raises(ValueError):
        shared_edge_max_error(left, right, "z")


def test_restore_anchors_and_error_probes() -> None:
    y, x = _grid()
    height = _plane(x, y)
    outer, inner = _anchors(height)
    perturbed = height + 1.0
    restored = restore_anchors(perturbed, outer, inner)
    assert anchor_max_error(restored, outer, inner) == 0.0
    assert anchor_max_error(perturbed, outer, inner) == pytest.approx(1.0, abs=1e-4)
    fan = refine_heightmap(outer, inner)
    assert perimeter_max_error(restored, fan) == pytest.approx(1.0, abs=1e-4)


def test_verify_transfer_reports_exact_gates() -> None:
    y, x = _grid()
    target = _plane(x, y)
    donor = _plane(x, y) + _relief(x, y)
    target_outer, target_inner = _anchors(target)
    donor_outer, donor_inner = _anchors(donor)
    report = verify_transfer(
        target_outer, target_inner, donor, donor_outer, donor_inner, transform="flipy"
    )
    assert report["anchors_exact"]
    assert report["perimeter_matches_fan"]
    assert report["deterministic"]
    assert report["anchor_max_error_yd"] == 0.0
    assert report["perimeter_max_error_yd"] == 0.0
    assert report["shared_edge_max_yd"] is None


def test_verify_transfer_shared_edge() -> None:
    y, x = _grid()
    target = _plane(x, y)
    donor = _plane(x, y) + _relief(x, y)
    target_outer, target_inner = _anchors(target)
    donor_outer, donor_inner = _anchors(donor)
    fan = refine_heightmap(target_outer, target_inner)
    # A neighbour whose west column carries this tile's fan east column must seam exactly.
    neighbor = np.repeat(fan[:, -1][:, None], GRID, axis=1)
    report = verify_transfer(
        target_outer,
        target_inner,
        donor,
        donor_outer,
        donor_inner,
        neighbor_height=neighbor,
        neighbor_axis="x",
    )
    assert report["shared_edge_max_yd"] == 0.0
    assert report["shared_edge_axis"] == "x"


def test_write_transfer_outputs(tmp_path: Path) -> None:
    from harvester.v60.wdl_store import TileKey

    y, x = _grid()
    target_height = _plane(x, y)
    donor_height = _plane(x, y) + _relief(x, y)
    target_outer, target_inner = _anchors(target_height)
    donor_outer, donor_inner = _anchors(donor_height)
    result = transfer(target_outer, target_inner, donor_height, donor_outer, donor_inner)
    patch = pack_patch(result.height, result.normals, 0, 0)
    target = {
        "build": "0_5_3_3368",
        "map": "Kalidar",
        "x": 30,
        "y": 24,
        "descriptor_key": "wdl/v1/native/0_5_3_3368/kalidar/30_24/" + "b" * 64,
        "descriptor_digest": "b" * 64,
        "tile_sha256": "c" * 64,
        "source_row": 0,
        "source_index_sha256": "d" * 64,
        "normal_frame": "alpha-xzy",
        "descriptor": descriptor_from_height(target_height),
    }
    donor = {
        **target,
        "x": 30,
        "y": 25,
        "descriptor": descriptor_from_height(donor_height),
    }
    report = write_transfer(tmp_path, target, donor, result, patch, selection="explicit")
    assert (tmp_path / "height_257.npy").exists()
    assert (tmp_path / "patch_mcvt_16x145.npy").exists()
    assert (tmp_path / "patch_mcnr_16x145x3.npy").exists()
    assert (tmp_path / "transfer.json").exists()
    assert (tmp_path / "patch.json").exists()
    png = tmp_path / "tile_30_24_height_257.png"
    assert png.exists()
    with Image.open(png) as image:
        assert image.size == (GRID, GRID)
        assert image.mode == "I;16"
    sidecar = json.loads((tmp_path / "patch.json").read_text(encoding="utf-8"))
    assert sidecar["mcvt_shape"] == [16, 145]
    assert sidecar["mcnr_shape"] == [16, 145, 3]
    assert sidecar["packed_records"] == 2320
    assert sidecar["unique_vertices"] == 2113
    document = json.loads((tmp_path / "transfer.json").read_text(encoding="utf-8"))
    assert document["schema"] == "wdl-mesh-transfer-v1"
    assert document["contract"] == TRANSFER_CONTRACT
    assert document["donor_selection"] == "explicit"
    assert document["metrics"]["anchor_max_error_yd"] == 0.0
    assert document["match"]["accepted"] in (True, False)
    assert len(document["metrics"]["height_sha256"]) == 64
    assert report["patch"]["patch_sha256"] == sidecar["patch_sha256"]
    assert (
        TileKey("0_5_3_3368", "Kalidar", 30, 24).prefix
        == "wdl/v1/native/0_5_3_3368/kalidar/30_24"
    )
