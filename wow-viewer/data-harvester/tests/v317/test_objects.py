"""T016 object-mask IO and plausibility-gate tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.objects import (
    MASK_GRID,
    ObjectMaskError,
    is_implausible,
    load_object_mask,
    masked_fraction,
    write_object_mask,
)


def test_masked_fraction_counts_cells_above_half():
    mask = np.zeros((MASK_GRID, MASK_GRID), dtype=np.float32)
    mask[:64, :64] = 1.0
    assert masked_fraction(mask) == pytest.approx(64 * 64 / (MASK_GRID * MASK_GRID))


def test_is_implausible_above_half():
    big = np.zeros((MASK_GRID, MASK_GRID), dtype=np.float32)
    big[:200, :] = 1.0
    assert is_implausible(big) is True
    small = np.zeros((MASK_GRID, MASK_GRID), dtype=np.float32)
    small[:64, :64] = 1.0
    assert is_implausible(small) is False


def test_write_and_load_round_trip(tmp_path):
    mask = np.zeros((MASK_GRID, MASK_GRID), dtype=np.float32)
    mask[10:20, 10:20] = 1.0
    written = write_object_mask(
        tmp_path / "object_mask_0_0.npz",
        mask,
        status="present",
        sam_path="sam3-text",
        concept_prompts=("building", "tree"),
        system_prompt_sha256="a" * 64,
    )
    loaded = load_object_mask(tmp_path / "object_mask_0_0.npz")
    assert loaded is not None
    assert np.allclose(loaded.mask_256, mask)
    assert loaded.sam_path == "sam3-text"
    assert loaded.concept_prompts == ("building", "tree")
    assert loaded.system_prompt_sha256 == "a" * 64
    assert loaded.masked_fraction == pytest.approx(written.masked_fraction)


def test_missing_mask_is_none(tmp_path):
    assert load_object_mask(tmp_path / "nope.npz") is None


def test_shape_error_is_rejected():
    with pytest.raises(ObjectMaskError):
        masked_fraction(np.zeros((10, 10)))
