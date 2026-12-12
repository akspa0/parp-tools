"""Focused tests for the Spec 314 T010 native-vertex normal refiner."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v60.wdl_normal_refiner import (
    DENSE_STEP_YD,
    GRID,
    NATIVE_VERTEX_COUNT,
    decode_raw_normals,
    encode_raw_normals,
    fan_gradients,
    gradients_from_normals,
    minimap_luminance_gradient_normals,
    minimap_proxy_to_grid,
    native_vertex_coordinates,
    native_vertex_index,
    native_vertex_mask,
    refine_native_height,
    solve_native_height,
    to_grid_frame,
    wdl_anchor_points,
)
from harvester.v60.wdl_refiner import refine_heightmap


def _plane(p: float, q: float, base: float = 19.0) -> np.ndarray:
    y, x = np.indices((GRID, GRID))
    return (base + p * x * DENSE_STEP_YD + q * y * DENSE_STEP_YD).astype(np.float64)


def _plane_normals(p: float, q: float) -> np.ndarray:
    norm = np.sqrt(p * p + q * q + 1.0)
    normals = np.empty((GRID, GRID, 3), dtype=np.float64)
    normals[..., 0] = -p / norm
    normals[..., 1] = -q / norm
    normals[..., 2] = 1.0 / norm
    return normals


def _curvature() -> np.ndarray:
    y, x = np.indices((GRID, GRID))
    return (50.0 + 8.0 * np.sin(2.0 * np.pi * x / 128.0) * np.cos(2.0 * np.pi * y / 96.0)).astype(
        np.float64
    )


def _curvature_normals() -> np.ndarray:
    y, x = np.indices((GRID, GRID))
    # The surface is defined on dense indices, so divide the per-index gradient
    # by the dense step to get the world gradient the solver expects.
    p = (
        8.0
        * (2.0 * np.pi / 128.0)
        * np.cos(2.0 * np.pi * x / 128.0)
        * np.cos(2.0 * np.pi * y / 96.0)
        / DENSE_STEP_YD
    )
    q = (
        -8.0
        * (2.0 * np.pi / 96.0)
        * np.sin(2.0 * np.pi * x / 128.0)
        * np.sin(2.0 * np.pi * y / 96.0)
        / DENSE_STEP_YD
    )
    norm = np.sqrt(p * p + q * q + 1.0)
    normals = np.empty((GRID, GRID, 3), dtype=np.float64)
    normals[..., 0] = -p / norm
    normals[..., 1] = -q / norm
    normals[..., 2] = 1.0 / norm
    return normals


def _solve_surface(surface: np.ndarray, normals: np.ndarray):
    surface32 = surface.astype(np.float32)
    outer = surface32[::16, ::16]
    inner = surface32[8::16, 8::16]
    mask = native_vertex_mask()
    return refine_native_height(outer, inner, normals, mask, normal_frame="standard-xyz")


def test_native_graph_counts_and_parity() -> None:
    mask = native_vertex_mask()
    assert mask.shape == (GRID, GRID)
    assert int(mask.sum()) == NATIVE_VERTEX_COUNT == 33_025
    assert mask[0, 0] and mask[1, 1] and not mask[0, 1] and not mask[1, 0]
    index = native_vertex_index()
    assert index[mask].min() == 0
    assert index[mask].max() == NATIVE_VERTEX_COUNT - 1
    assert (index[~mask] == -1).all()
    coords = native_vertex_coordinates()
    assert coords.shape == (NATIVE_VERTEX_COUNT, 2)
    assert tuple(coords[0]) == (0, 0)
    assert tuple(coords[-1]) == (256, 256)


def test_wdl_anchor_points_are_the_545_native_knots() -> None:
    outer = np.arange(17 * 17, dtype=np.float64).reshape(17, 17)
    inner = np.arange(16 * 16, dtype=np.float64).reshape(16, 16)
    points = wdl_anchor_points(outer, inner)
    assert len(points) == 545
    assert points[0] == (0, 0, 0.0)
    assert points[16 * 17 + 16] == (256, 256, float(outer[16, 16]))
    assert points[289] == (8, 8, float(inner[0, 0]))
    mask = native_vertex_mask()
    assert all(mask[gy, gx] for gy, gx, _ in points)


@pytest.mark.parametrize("frame", ["alpha-xzy", "standard-xyz"])
def test_raw_normal_frame_round_trip(frame: str) -> None:
    grid = np.array([[0.1, -0.2, 0.97], [-0.3, 0.4, 0.86]], dtype=np.float64)
    raw = encode_raw_normals(grid, frame)
    if frame == "alpha-xzy":
        np.testing.assert_array_equal(raw, grid[..., [0, 2, 1]])
    else:
        np.testing.assert_array_equal(raw, grid)
    np.testing.assert_array_equal(decode_raw_normals(raw, frame), grid)


def test_unknown_normal_frame_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown normal_frame"):
        decode_raw_normals(np.zeros((2, 2, 3)), "mystery")


def test_renderer_frame_converts_to_grid_frame() -> None:
    grid = np.array([[0.1, -0.2, 0.97], [-0.3, 0.4, 0.86]], dtype=np.float64)
    renderer = np.stack((-grid[..., 1], -grid[..., 0], grid[..., 2]), axis=-1)
    np.testing.assert_array_equal(to_grid_frame(renderer, "renderer"), grid)
    np.testing.assert_array_equal(to_grid_frame(grid, "grid"), grid)
    with pytest.raises(ValueError, match="unknown stored_frame"):
        to_grid_frame(grid, "mystery")


def test_gradients_from_normals_recover_a_plane() -> None:
    p, q = 0.3, -0.2
    normals = _plane_normals(p, q)
    mask = np.ones((GRID, GRID), dtype=bool)
    fan = _plane(p, q).astype(np.float32)
    gp, gq, usable = gradients_from_normals(normals, mask, fan)
    assert usable.all()
    np.testing.assert_allclose(gp, p, atol=1e-12)
    np.testing.assert_allclose(gq, q, atol=1e-12)


def test_invalid_normals_fall_back_to_fan_gradients() -> None:
    p, q = 0.3, -0.2
    normals = _plane_normals(p, q)
    mask = np.zeros((GRID, GRID), dtype=bool)
    fan = _plane(p, q).astype(np.float32)
    gp, gq, usable = gradients_from_normals(normals, mask, fan)
    assert not usable.any()
    fan_p, fan_q = fan_gradients(fan)
    np.testing.assert_allclose(gp, fan_p, atol=1e-12)
    np.testing.assert_allclose(gq, fan_q, atol=1e-12)


def test_vertical_normal_falls_back_below_nz_floor() -> None:
    normals = np.zeros((GRID, GRID, 3), dtype=np.float64)
    normals[..., 0] = 1.0  # nz == 0, a vertical face
    mask = np.ones((GRID, GRID), dtype=bool)
    fan = _plane(0.3, -0.2).astype(np.float32)
    _, _, usable = gradients_from_normals(normals, mask, fan)
    assert not usable.any()


def test_analytic_plane_reconstructs_exactly() -> None:
    p, q = 0.3, -0.2
    surface = _plane(p, q)
    result = _solve_surface(surface, _plane_normals(p, q))
    error = result.height.astype(np.float64) - surface
    assert np.abs(error).max() < 1e-3
    assert result.anchor_max_error_yd < 1e-6
    assert result.perimeter_max_error_yd < 1e-6
    assert result.valid_normal_fraction == pytest.approx(1.0)


def test_analytic_curvature_reconstructs_with_small_error() -> None:
    surface = _curvature()
    result = _solve_surface(surface, _curvature_normals())
    mask = native_vertex_mask()
    error = result.height.astype(np.float64) - surface
    native_mae = float(np.abs(error[mask]).mean())
    assert native_mae < 0.25
    assert result.anchor_max_error_yd < 1e-6
    assert result.perimeter_max_error_yd < 1e-6


def test_anchors_and_perimeter_are_exact() -> None:
    surface = _curvature()
    surface32 = surface.astype(np.float32)
    outer = surface32[::16, ::16]
    inner = surface32[8::16, 8::16]
    fan = refine_heightmap(outer, inner)
    result = solve_native_height(
        _curvature_normals(),
        native_vertex_mask(),
        fan,
        normal_frame="standard-xyz",
        anchors=wdl_anchor_points(outer, inner),
    )
    np.testing.assert_array_equal(result.height[::16, ::16], outer)
    np.testing.assert_array_equal(result.height[8::16, 8::16], inner)
    border = np.zeros((GRID, GRID), dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    # The hard perimeter constraint fixes native vertices; mixed-parity border
    # cells are densified by the native fan, not copied from the Stage 1 fan.
    native_border = border & native_vertex_mask()
    np.testing.assert_array_equal(result.height[native_border], fan[native_border])


def test_shared_native_edge_is_byte_identical() -> None:
    y, x = np.indices((GRID, GRID))
    surface = (19.0 + 0.3 * x * DENSE_STEP_YD - 0.2 * y * DENSE_STEP_YD).astype(np.float32)
    normals = _plane_normals(0.3, -0.2)
    mask = native_vertex_mask()

    left = refine_native_height(
        surface[::16, ::16], surface[8::16, 8::16], normals, mask, normal_frame="standard-xyz"
    )
    # The right tile shares the left tile's east WDL edge; mirror the anchors.
    outer = surface[::16, ::16].copy()
    inner = surface[8::16, 8::16].copy()
    outer[:, 0] = surface[::16, -1]
    inner[:, 0] = surface[8::16, -1]
    right = refine_native_height(outer, inner, normals, mask, normal_frame="standard-xyz")
    assert left.height[:, -1].tobytes() == right.height[:, 0].tobytes()


def test_all_fallback_normals_stay_finite_and_near_fan() -> None:
    surface = _curvature()
    surface32 = surface.astype(np.float32)
    fan = refine_heightmap(surface32[::16, ::16], surface32[8::16, 8::16])
    result = solve_native_height(
        np.zeros((GRID, GRID, 3)),
        np.zeros((GRID, GRID), dtype=bool),
        fan,
        normal_frame="standard-xyz",
    )
    assert np.isfinite(result.height).all()
    assert result.valid_normal_fraction == 0.0
    mask = native_vertex_mask()
    assert float(np.abs(result.height[mask] - fan[mask]).mean()) < 1.0


def test_minimap_proxy_points_downhill_and_is_unit_length() -> None:
    # A luminance ramp that increases to the right: the proxy normal tilts left.
    ramp = np.zeros((256, 256, 3), dtype=np.float64)
    ramp[..., 0] = np.linspace(0.0, 1.0, 256)[None, :]
    normals = minimap_luminance_gradient_normals(ramp)
    assert normals.shape == (256, 256, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-12)
    assert normals[128, 128, 0] < 0.0
    assert normals[128, 128, 2] > 0.0
    grid = minimap_proxy_to_grid(normals)
    assert grid.shape == (GRID, GRID, 3)
    np.testing.assert_array_equal(grid[256, :256], normals[255, :])
    np.testing.assert_array_equal(grid[:256, 256], normals[:, 255])


def test_minimap_proxy_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="rgb must be"):
        minimap_luminance_gradient_normals(np.zeros((256, 256)))
    with pytest.raises(ValueError, match="slant must be positive"):
        minimap_luminance_gradient_normals(np.zeros((256, 256, 3)), slant=0.0)
    with pytest.raises(ValueError, match="minimap normals must be"):
        minimap_proxy_to_grid(np.zeros((257, 257, 3)))
