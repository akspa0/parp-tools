"""Epic 323 T011: the C#/Python zarr v3 layout + address grammar contract test.

The contract document is the authority:
``wow-viewer/specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md``.
This test asserts the Python implementation matches the document and that the C#
mirror (``DonorArchiveAddress`` / ``DonorZarrArray``) references the same contract
and agrees on the grammar constants.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harvester.v316.addressing import Address, AddressError, parse_address
from harvester.v316.contracts import (
    _BUILD_ID_RE,
    DEFERRED_KINDS,
    DERIVED_OPTIONAL_KINDS,
    REQUIRED_KINDS,
    SIGNAL_SPECS,
    get_signal_spec,
    validate_signal_classification,
)
from harvester.v316.plainfile import PlainZarrArray

_WOW_VIEWER = Path(__file__).resolve().parents[3]
_CONTRACT = (
    _WOW_VIEWER
    / "specs"
    / "323-epic-harvest-path-consolidation"
    / "contracts"
    / "zarr-address.md"
)
_CSHARP_MAPS = _WOW_VIEWER / "src" / "core" / "WowViewer.Core.IO" / "Maps"
_ADDRESS_CS = _CSHARP_MAPS / "DonorArchiveAddress.cs"
_READER_CS = _CSHARP_MAPS / "DonorArchiveReader.cs"
_CONTRACT_REF = "specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md"


def test_contract_document_names_layout_and_grammar() -> None:
    text = _CONTRACT.read_text(encoding="utf-8")
    for token in (
        "zarr_format",
        "node_type",
        "chunk_grid",
        "chunk_key_encoding",
        "codecs",
        "fill_value",
        "<build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>[#<cell>]",
        "[64, 64, 256, 256, 4]",
        "33 required",
        "6 derived-optional",
        "26 deferred",
    ):
        assert token in text, f"contract document is missing {token!r}"


def test_python_contracts_match_the_document() -> None:
    validate_signal_classification()
    assert len(REQUIRED_KINDS) == 33
    assert len(DERIVED_OPTIONAL_KINDS) == 6
    assert len(DEFERRED_KINDS) == 26
    assert len(SIGNAL_SPECS) == 65

    alpha = get_signal_spec("alpha_256")
    assert alpha.array_shape == (64, 64, 256, 256, 4)
    assert alpha.array_chunk_shape == (1, 1, 256, 256, 4)
    assert alpha.dtype == "float32"

    mcvt = get_signal_spec("mcvt")
    assert mcvt.array_shape == (64, 64, 256, 145)
    assert mcvt.array_chunk_shape == (1, 1, 256, 145)


def test_address_grammar_round_trip() -> None:
    canonical = "3_0_1_8303/Northrend/12_28/53/mcvt"
    address = parse_address(canonical)
    assert address.canonical() == canonical
    assert address.tile_x == 12 and address.tile_y == 28
    assert address.chunk == 53
    assert address.cell is None

    row_col = parse_address("3_0_1_8303/Northrend/12_28/3,5/mcvt")
    assert row_col.chunk == 53
    assert row_col.canonical() == canonical

    tile_level = parse_address("3_0_1_8303/Northrend/12_28/-/height_257")
    assert tile_level.chunk is None
    assert tile_level.canonical() == "3_0_1_8303/Northrend/12_28/-/height_257"

    cell = parse_address("3_0_1_8303/Northrend/12_28/53/liquid_present#7")
    assert cell.cell == 7
    assert cell.canonical() == "3_0_1_8303/Northrend/12_28/53/liquid_present#7"

    for bad in (
        "",
        "3_0_1_8303/Northrend/12_28/mcvt",
        "3_0_1_8303/Northrend/64_28/53/mcvt",
        "3_0_1_8303/Northrend/12_28/256/mcvt",
        "3_0_1_8303/Northrend/12_28/16,0/mcvt",
        "3.0.1.8303/Northrend/12_28/53/mcvt",
        "3_0_1_8303/Northrend/12_28/53/mcvt#81",
    ):
        with pytest.raises(ValueError):
            parse_address(bad)


def test_address_constructor_matches_grammar() -> None:
    address = Address(
        build_id="3_0_1_8303",
        map="Northrend",
        tile_x=12,
        tile_y=28,
        chunk=53,
        kind="mcvt",
    )
    assert address.canonical() == "3_0_1_8303/Northrend/12_28/53/mcvt"
    with pytest.raises(AddressError):
        Address(
            build_id="3_0_1_8303",
            map="Northrend",
            tile_x=64,
            tile_y=0,
            chunk=None,
            kind="height_257",
        )


def test_csharp_sources_reference_the_contract_and_agree_on_grammar() -> None:
    address_cs = _ADDRESS_CS.read_text(encoding="utf-8")
    reader_cs = _READER_CS.read_text(encoding="utf-8")
    assert _CONTRACT_REF in address_cs
    assert _CONTRACT_REF in reader_cs

    # The build-id regex is the same literal in both languages.
    assert _BUILD_ID_RE.pattern in address_cs
    assert _BUILD_ID_RE.pattern == r"^[0-9a-z]+(?:_[0-9a-z]+){2,3}$"

    # The C# address parser enforces the same bounds as the Python grammar.
    assert "chunkIndex is >= 0 and <= 255" in address_cs
    assert "cellValue is < 0 or > 80" in address_cs
    assert "tileX is < 0 or > 63 || tileY is < 0 or > 63" in address_cs
    assert "row is < 0 or > 15 || col is < 0 or > 15" in address_cs

    # The C# zarr reader enforces the same v3 layout as the Python reader.
    assert 'root.GetProperty("zarr_format").GetInt32() != 3' in reader_cs
    assert 'root.GetProperty("node_type").GetString() != "array"' in reader_cs
    assert 'grid.GetProperty("name").GetString() != "regular"' in reader_cs
    assert 'string key = "c" + _separator + string.Join(_separator, coords);' in reader_cs
    assert 'name is not ("gzip" or "zstd")' in reader_cs


def test_python_reader_matches_the_contract_layout(tmp_path: Path) -> None:
    array_dir = tmp_path / "alpha_256"
    array_dir.mkdir()
    metadata = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [64, 64, 256, 256, 4],
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [1, 1, 256, 256, 4]},
        },
        "data_type": "float32",
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 3}},
        ],
        "fill_value": 0,
    }
    (array_dir / "zarr.json").write_text(json.dumps(metadata), encoding="utf-8")

    reader = PlainZarrArray(array_dir)
    assert reader.shape == (64, 64, 256, 256, 4)
    assert reader.chunk_shape == (1, 1, 256, 256, 4)
    assert reader.dtype == "float32"
    assert reader.compression == "zstd"
    assert reader.fill_value == 0
    assert reader.chunk_key((28, 12, 0, 0, 0)) == "c/28/12/0/0/0"
    assert reader.chunk_path((28, 12, 0, 0, 0)) == (
        array_dir / "c" / "28" / "12" / "0" / "0" / "0"
    )
