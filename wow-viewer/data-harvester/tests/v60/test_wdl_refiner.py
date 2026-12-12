"""Regression checks for the WDL-to-heightmap interpolation contract."""

from hashlib import sha256

import numpy as np
import pytest

from harvester.v24.lattice import sample_lattice_from_height, upsample_prior_257
from harvester.v60.wdl_refiner import DEFAULT_METHOD, METHOD_IDS, height_digest, refine_heightmap


@pytest.fixture
def signed_samples():
    generator = np.random.default_rng(314)
    return (
        generator.integers(-32768, 32768, size=(17, 17), dtype=np.int16),
        generator.integers(-32768, 32768, size=(16, 16), dtype=np.int16),
    )


@pytest.mark.parametrize("method", ["bilinear-v1", "fan-v1", "smooth-v1"])
def test_non_symmetric_plane_on_the_dense_grid(method):
    y, x = np.indices((257, 257))
    target = (-19.0 + (3 * x - 2 * y) / 16.0).astype(np.float32)
    outer, inner = sample_lattice_from_height(target)
    np.testing.assert_array_equal(refine_heightmap(outer, inner, method), target)


@pytest.mark.parametrize("method", METHOD_IDS)
def test_knots_and_canonical_height(signed_samples, method):
    outer, inner = signed_samples
    height = refine_heightmap(outer, inner, method)
    assert height.shape == (257, 257)
    assert height.dtype.str == "<f4"
    assert height.flags.c_contiguous
    assert np.isfinite(height).all()
    np.testing.assert_array_equal(height[::16, ::16], outer)
    if method != "bilinear-v1":
        np.testing.assert_array_equal(height[8::16, 8::16], inner)


def test_perturbed_center_and_native_triangle_weights():
    outer = np.zeros((17, 17), dtype=np.int16)
    inner = np.zeros((16, 16), dtype=np.int16)
    inner[3, 5] = 64

    bilinear = refine_heightmap(outer, inner, "bilinear-v1")
    fan = refine_heightmap(outer, inner, "fan-v1")
    smooth = refine_heightmap(outer, inner, "smooth-v1")
    assert bilinear[56, 88] == 0.0
    assert fan[56, 88] == smooth[56, 88] == 64.0
    assert fan[52, 88] == 32.0
    assert smooth[52, 88] == 36.0
    assert fan[52, 84] == 32.0  # on the corner-to-center triangle diagonal
    assert fan[48, 88] == smooth[48, 88] == 0.0


@pytest.mark.parametrize("method", ["bilinear-v1", "fan-v1", "smooth-v1"])
def test_shared_horizontal_and_vertical_edges(signed_samples, method):
    outer, inner = signed_samples
    neighbors = np.flip(outer, axis=(0, 1)).copy()
    neighbors[:, 0] = outer[:, -1]
    a = refine_heightmap(outer, inner, method)
    b = refine_heightmap(neighbors, -inner.astype(np.float32), method)
    assert a[:, -1].tobytes() == b[:, 0].tobytes()

    neighbors[0, :] = outer[-1, :]
    c = refine_heightmap(neighbors, -inner.astype(np.float32), method)
    assert a[-1, :].tobytes() == c[0, :].tobytes()


@pytest.mark.parametrize("method", ["bilinear-v1", "fan-v1", "smooth-v1"])
def test_signed_zero_edges_are_byte_identical(method):
    outer = np.full((17, 17), -0.0, dtype=np.float32)
    inner = np.ones((16, 16), dtype=np.float32)
    a = refine_heightmap(outer, inner, method)
    b = refine_heightmap(outer, -inner, method)
    assert a[:, -1].tobytes() == b[:, 0].tobytes()
    assert a[-1, :].tobytes() == b[0, :].tobytes()
    assert np.signbit(a[::16, ::16]).all()


@pytest.mark.parametrize("method", ["fan-v1", "smooth-v1"])
def test_each_cell_is_bounded_by_its_five_samples(signed_samples, method):
    outer, inner = signed_samples
    result = refine_heightmap(outer, inner, method)
    for row, col in np.ndindex(inner.shape):
        samples = (*outer[row : row + 2, col : col + 2].flat, inner[row, col])
        dense = result[row * 16 : row * 16 + 17, col * 16 : col * 16 + 17]
        assert dense.min() >= min(samples)
        assert dense.max() <= max(samples)


def test_quincunx_matches_existing_prior_and_exposes_an_edge_difference():
    outer = np.zeros((17, 17), dtype=np.float32)
    inner = np.full((16, 16), 30.0, dtype=np.float32)
    height = refine_heightmap(outer, inner, "quincunx-v1")
    np.testing.assert_array_equal(height, upsample_prior_257(outer, inner))
    adjacent = refine_heightmap(outer, -inner, "quincunx-v1")
    assert height[8, -1] == 10.0
    assert adjacent[8, 0] == -10.0


@pytest.mark.parametrize("method", METHOD_IDS)
def test_extreme_finite_flat_surface_remains_finite(method):
    value = np.finfo(np.float32).max
    outer = np.full((17, 17), value, dtype=np.float32)
    inner = np.full((16, 16), value, dtype=np.float32)
    np.testing.assert_array_equal(refine_heightmap(outer, inner, method), value)


def test_only_explicit_bilinear_accepts_outer_only(signed_samples):
    outer, inner = signed_samples
    np.testing.assert_array_equal(
        refine_heightmap(outer, None, "bilinear-v1"),
        refine_heightmap(outer, inner, "bilinear-v1"),
    )
    with pytest.raises(ValueError, match="inner heights are required"):
        refine_heightmap(outer, None)
    with pytest.raises(ValueError, match="unknown WDL refinement method"):
        refine_heightmap(outer, inner, "unversioned")


@pytest.mark.parametrize(
    ("bad_outer", "message"),
    [
        (np.zeros((16, 17)), "shape"),
        (np.full((17, 17), False), "real numeric"),
        (np.full((17, 17), 2j), "real numeric"),
        (np.full((17, 17), "3"), "real numeric"),
        (np.full((17, 17), np.nan), "finite"),
        (np.full((17, 17), np.inf), "finite"),
        (np.full((17, 17), 1e100), "finite"),
    ],
)
def test_invalid_outer_grid_is_refused(signed_samples, bad_outer, message):
    _, inner = signed_samples
    with pytest.raises(ValueError, match=f"outer heights must .*{message}"):
        refine_heightmap(bad_outer, inner)


def test_invalid_inner_grid_is_refused_even_when_provided_to_bilinear(signed_samples):
    outer, _ = signed_samples
    with pytest.raises(ValueError, match="inner heights must have shape"):
        refine_heightmap(outer, np.zeros((17, 17)), "bilinear-v1")
    with pytest.raises(ValueError, match="inner heights must be finite"):
        refine_heightmap(outer, np.full((16, 16), np.nan))


@pytest.mark.parametrize("method", METHOD_IDS)
def test_output_bytes_and_digest_are_repeatable(signed_samples, method):
    outer, inner = signed_samples
    first = refine_heightmap(outer, inner, method)
    replay = refine_heightmap(outer.astype(">i2"), np.asfortranarray(inner), method)
    digest = height_digest(first)
    assert first.tobytes() == replay.tobytes()
    assert digest == height_digest(replay.astype(">f4", order="F"))
    assert digest == sha256(first.tobytes()).hexdigest()


def test_default_method_is_replayable_by_version(signed_samples):
    assert DEFAULT_METHOD in METHOD_IDS
    a = refine_heightmap(*signed_samples)
    b = refine_heightmap(*signed_samples, DEFAULT_METHOD)
    assert height_digest(a) == height_digest(b)
