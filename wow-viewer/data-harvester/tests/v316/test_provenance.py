"""PM4 provenance tests (T036)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harvester.v316.provenance import (
    load_pm4_provenance,
    record_pm4_provenance,
    record_pm4_provenance_from_transfer,
)


def test_record_and_load(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    record_pm4_provenance(
        archive,
        "0_5_3_3368",
        "Azeroth",
        22,
        49,
        source_path="world/maps/azeroth/azeroth_22_49.pm4",
        source_sha256="a" * 64,
        mprr_rows=12,
        mprl_rows=4,
    )
    record_pm4_provenance(
        archive,
        "0_5_3_3368",
        "Azeroth",
        22,
        49,
        source_path="world/maps/azeroth/azeroth_22_49.pm4",
        source_sha256="b" * 64,
        decode_status="partial",
        notes="re-recorded",
    )
    rows = load_pm4_provenance(archive, "0_5_3_3368")
    assert len(rows) == 1
    assert rows[0]["source_sha256"] == "b" * 64
    assert rows[0]["decode_status"] == "partial"
    assert rows[0]["notes"] == "re-recorded"


def test_missing_table_returns_empty(tmp_path: Path) -> None:
    assert load_pm4_provenance(tmp_path / "archive", "0_5_3_3368") == []


def test_record_from_transfer_summary(tmp_path: Path) -> None:
    summary = tmp_path / "development_22_49.adt.summary.json"
    summary.write_text(
        json.dumps(
            {
                "rev_id": "01ABC",
                "map": "development",
                "tile": "22_49",
                "terrain_source": "pm4",
                "pm4": {
                    "source_path": "development_22_49.pm4",
                    "source_sha256": "c" * 64,
                    "decode_status": "decoded",
                    "mprr_rows": 512,
                    "mprl_rows": 37,
                    "terrain_adt": "development_22_49.adt",
                },
            }
        ),
        encoding="utf-8",
    )

    row = record_pm4_provenance_from_transfer(
        tmp_path / "archive", "development_3_3_5", summary
    )
    assert row["map"] == "development"
    assert row["tile_x"] == 22 and row["tile_y"] == 49
    assert row["source_sha256"] == "c" * 64
    assert row["mprr_rows"] == 512
    assert row["mprl_rows"] == 37
    assert row["notes"] == "development_22_49.adt"

    rows = load_pm4_provenance(tmp_path / "archive", "development_3_3_5")
    assert len(rows) == 1
    assert rows[0]["source_path"] == "development_22_49.pm4"


def test_record_from_transfer_rejects_non_pm4_summary(tmp_path: Path) -> None:
    summary = tmp_path / "archive_tile.summary.json"
    summary.write_text(
        json.dumps({"map": "development", "tile": "22_49", "terrain_source": "archive"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no pm4 block"):
        record_pm4_provenance_from_transfer(
            tmp_path / "archive", "development_3_3_5", summary
        )
