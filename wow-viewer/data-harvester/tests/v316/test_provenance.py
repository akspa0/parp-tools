"""PM4 provenance tests (T036)."""

from __future__ import annotations

from pathlib import Path

from harvester.v316.provenance import load_pm4_provenance, record_pm4_provenance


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
