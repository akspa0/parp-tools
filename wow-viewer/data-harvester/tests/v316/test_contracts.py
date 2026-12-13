"""Contract registry tests (T002)."""

from __future__ import annotations

import pytest

from harvester.v316.contracts import (
    CHUNKS_PER_TILE,
    DEFERRED_KINDS,
    DERIVED_OPTIONAL_KINDS,
    REQUIRED_KINDS,
    REVISION_REGISTRY,
    SCHEMA_VERSION,
    SIGNAL_SPECS,
    CatalogRow,
    EraProfile,
    SignalForm,
    get_signal_spec,
    resolve_era_profile,
    supported_kinds,
    validate_build_id,
    validate_signal_classification,
)


def test_registry_has_eight_revisions() -> None:
    # Seven client builds plus the loose original_development self-donor (A5).
    assert len(REVISION_REGISTRY) == 8
    assert SCHEMA_VERSION == "donor-archive-v1"


def test_a12_signal_tiers() -> None:
    """A12 classification is disjoint, exhaustive and reflected on SignalSpec."""
    validate_signal_classification()
    assert len(REQUIRED_KINDS) == 33
    assert len(DERIVED_OPTIONAL_KINDS) == 6
    assert len(DEFERRED_KINDS) == 26
    assert len(SIGNAL_SPECS) == 65
    assert not (REQUIRED_KINDS & DERIVED_OPTIONAL_KINDS)
    assert not (REQUIRED_KINDS & DEFERRED_KINDS)
    assert not (DERIVED_OPTIONAL_KINDS & DEFERRED_KINDS)
    assert get_signal_spec("mcvt").required is True
    assert get_signal_spec("normal_xyz").required is True
    assert get_signal_spec("mcsh").required is False
    assert get_signal_spec("texture_png").required is False


@pytest.mark.parametrize(
    ("build_id", "era"),
    [
        ("0_5_3_3368", EraProfile.ALPHA_053),
        ("2_0_1_12345", EraProfile.LK_MONOLITHIC),
        ("3_0_1_8303", EraProfile.LK_MONOLITHIC),
        ("3_0_1_8334", EraProfile.LK_MONOLITHIC),
        ("3_0_1_8391", EraProfile.LK_MONOLITHIC),
        ("3_3_5_12340", EraProfile.LK_MONOLITHIC),
        ("4_0_1_12345", EraProfile.CATA_SPLIT),
        ("development_3_3_5", EraProfile.LK_MONOLITHIC),
    ],
)
def test_era_resolution(build_id: str, era: EraProfile) -> None:
    assert resolve_era_profile(build_id) is era


def test_unknown_build_id_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_era_profile("9_9_9_9999")


def test_build_id_validation() -> None:
    assert validate_build_id("3_0_1_8303") == "3_0_1_8303"
    with pytest.raises(ValueError):
        validate_build_id("3.0.1.8303")


def test_dense_shapes() -> None:
    mcvt = get_signal_spec("mcvt")
    assert mcvt.form is SignalForm.CHUNKGRID
    assert mcvt.array_shape == (64, 64, CHUNKS_PER_TILE, 145)
    assert mcvt.array_chunk_shape == (1, 1, CHUNKS_PER_TILE, 145)
    assert mcvt.presence_shape == (64, 64, CHUNKS_PER_TILE)

    height = get_signal_spec("height_257")
    assert height.form is SignalForm.GRID
    assert height.array_shape == (64, 64, 257, 257)
    assert height.array_chunk_shape == (1, 1, 257, 257)
    assert height.presence_shape == (64, 64)

    liquid = get_signal_spec("liquid_present")
    assert liquid.payload_shape == (81,)

    # T036: MCVT is relative to the MCNK base height, so the base is its own signal.
    base = get_signal_spec("base_height")
    assert base.form is SignalForm.CHUNKGRID
    assert base.payload_shape == (1,)
    assert base.array_shape == (64, 64, CHUNKS_PER_TILE, 1)


def test_unknown_kind_rejected() -> None:
    with pytest.raises(KeyError):
        get_signal_spec("not_a_kind")


def test_supported_kinds_include_ragged_placements() -> None:
    kinds = supported_kinds()
    assert "mcvt" in kinds and "height_257" in kinds
    assert "mddf" in kinds and "modf" in kinds  # A8 ragged writer landed
    assert "liquid_instances" in kinds  # T048 ragged writer landed
    assert "mcrf" in kinds and "pm4_mprl" in kinds  # T048 ragged writers
    assert "raw_adt" in kinds  # T048 raw custody blob writer
    assert "raw_chunk" not in kinds  # blob, still later phase


def test_catalog_row_round_trip() -> None:
    row = CatalogRow(
        build_id="3_0_1_8303",
        rev_id="01ABC",
        map="Northrend",
        tile_x=12,
        tile_y=28,
        chunk=53,
        kind="mcvt",
        dtype="float32",
        shape=(145,),
        payload_sha256="a" * 64,
        source_path="world/maps/northrend/northrend_12_28.adt",
        source_sha256="b" * 64,
        era_profile="lk-monolithic",
        derivation="harvested",
        ingest_run_id="run",
    )
    data = row.as_dict()
    assert data["shape"] == [145]
    assert data["present"] is True
    assert data["area_id"] == -1
    assert row.key() == ("Northrend", 12, 28, 53, "mcvt")
