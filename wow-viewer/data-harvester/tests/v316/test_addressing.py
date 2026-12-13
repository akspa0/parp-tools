"""Addressing resolver tests (T008)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from harvester.v316.addressing import (
    Address,
    AddressError,
    AddressNotFoundError,
    fetch,
    list_present_kinds,
    parse_address,
    resolve_index,
    resolve_revision,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for, synthetic_mcvt


def test_parse_canonical_forms() -> None:
    address = parse_address("3_0_1_8303/Northrend/12_28/3,5/mcvt")
    assert address.chunk == 53
    assert address.canonical() == "3_0_1_8303/Northrend/12_28/53/mcvt"

    tile_level = parse_address("3_0_1_8303/Northrend/12_28/-/height_257")
    assert tile_level.chunk is None
    assert tile_level.canonical() == "3_0_1_8303/Northrend/12_28/-/height_257"

    cell = parse_address("3_0_1_8303/Northrend/12_28/53/liquid_present#7")
    assert cell.cell == 7
    assert cell.canonical().endswith("liquid_present#7")


def test_parse_rejects_bad_grammar() -> None:
    for text in (
        "3_0_1_8303/Northrend/12_28/mcvt",
        "3_0_1_8303/Northrend/12/mcvt",
        "3_0_1_8303/Northrend/12_28/999/mcvt",
        "3_0_1_8303/Northrend/12_28/53/not_a_kind",
    ):
        with pytest.raises((AddressError, KeyError)):
            parse_address(text)


def test_resolve_index_is_array_arithmetic() -> None:
    assert resolve_index(parse_address("3_0_1_8303/Northrend/12_28/53/mcvt")) == (28, 12, 53)
    assert resolve_index(parse_address("3_0_1_8303/Northrend/12_28/-/height_257")) == (28, 12)
    assert resolve_index(
        parse_address("3_0_1_8303/Northrend/12_28/53/liquid_present#7")
    ) == (28, 12, 53, 7)


def test_chunk_required_for_chunk_kind() -> None:
    with pytest.raises(AddressError):
        resolve_index(parse_address("3_0_1_8303/Northrend/12_28/-/mcvt"))


def _write_one(archive_root: Path, allowed_roots: tuple[Path, ...]):
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    store.write_frame(rev, Frame(header, payload))
    store.finalize(rev)
    return rev, payload


def test_fetch_returns_payload_and_metadata(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, payload = _write_one(archive_root, allowed_roots)
    address = parse_address("3_0_1_8303/Northrend/12_28/53/mcvt")
    result = fetch(archive_root, address)
    assert result["address"] == address.canonical()
    assert result["metadata"]["rev_id"] == rev.rev_id
    assert result["metadata"]["era_profile"] == "lk-monolithic"
    assert np.asarray(result["payload"], dtype=np.float32).tobytes() == payload


def test_fetch_missing_address_raises(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    _write_one(archive_root, allowed_roots)
    with pytest.raises(AddressNotFoundError):
        fetch(archive_root, parse_address("3_0_1_8303/Northrend/12_28/54/mcvt"))


def test_resolve_revision_defaults_to_newest_complete(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, _ = _write_one(archive_root, allowed_roots)
    assert resolve_revision(archive_root, "3_0_1_8303") == rev.rev_id


def test_list_present_kinds(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    _write_one(archive_root, allowed_roots)
    kinds = list_present_kinds(archive_root, "3_0_1_8303", "Northrend", 12, 28, 53)
    assert kinds == ["mcvt"]


def test_address_validation() -> None:
    with pytest.raises(AddressError):
        Address("3_0_1_8303", "Northrend", 64, 0, None, "height_257")
