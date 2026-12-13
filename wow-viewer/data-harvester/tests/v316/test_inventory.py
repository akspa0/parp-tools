"""Exporter inventory tests (T011)."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from harvester.v316.inventory import build_inventory
from tests.v316.fixtures import build_lk_adt


def _make_loose_root(tmp_path: Path) -> Path:
    root = tmp_path / "client"
    maps = root / "World" / "Maps" / "TestMap"
    minimaps = root / "World" / "Minimaps" / "TestMap"
    maps.mkdir(parents=True)
    minimaps.mkdir(parents=True)
    (maps / "TestMap.wdt").write_bytes(b"WDT!")
    (maps / "TestMap.wdl").write_bytes(b"WDL!")
    (maps / "TestMap_12_28.adt").write_bytes(build_lk_adt(12, 28))
    (maps / "TestMap_12_28_tex0.adt").write_bytes(b"TEX0")
    (maps / "TestMap_13_28_tex0.adt").write_bytes(b"TEX0-orphan")
    (minimaps / "TestMap_12_28.blp").write_bytes(b"BLP1")
    return root


def test_inventory_records_present_and_absent(tmp_path: Path) -> None:
    root = _make_loose_root(tmp_path)
    ledger = build_inventory(root, "3_0_1_8303")

    present = {(r.kind, r.tile_x, r.tile_y) for r in ledger.rows if r.status == "present"}
    assert ("wdt", -1, -1) in present
    assert ("wdl", -1, -1) in present
    assert ("adt_root", 12, 28) in present
    assert ("adt_tex0", 12, 28) in present
    assert ("minimap", 12, 28) in present

    absent = {(r.kind, r.tile_x, r.tile_y, r.absent_reason) for r in ledger.rows if r.status == "absent"}
    assert ("adt_root", 13, 28, "root_missing") in absent

    summary = ledger.summary()
    assert summary["maps"] == 1
    assert summary["present"] == 6
    assert summary["absent"] == 1
    assert summary["era_profile"] == "lk-monolithic"


def test_inventory_absent_map_level_files(tmp_path: Path) -> None:
    root = tmp_path / "client"
    maps = root / "World" / "Maps" / "Bare"
    maps.mkdir(parents=True)
    (maps / "Bare_1_2.adt").write_bytes(b"ADT")
    ledger = build_inventory(root, "3_0_1_8303")
    reasons = {r.absent_reason for r in ledger.rows if r.status == "absent"}
    assert {"wdt_missing", "wdl_missing", "minimap_missing"} <= reasons


def test_inventory_filters(tmp_path: Path) -> None:
    root = _make_loose_root(tmp_path)
    ledger = build_inventory(root, "3_0_1_8303", tiles={(12, 28)})
    assert all(r.tile_x in (-1, 12) for r in ledger.rows)
    assert not any(r.tile_x == 13 for r in ledger.rows)

    filtered = build_inventory(root, "3_0_1_8303", maps={"Other"})
    assert filtered.rows == []


def test_inventory_parquet_round_trip(tmp_path: Path) -> None:
    root = _make_loose_root(tmp_path)
    ledger = build_inventory(root, "3_0_1_8303")
    path = ledger.write_parquet(tmp_path / "inventory.parquet")
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == len(ledger.rows)
    assert {r["kind"] for r in rows} >= {"wdt", "wdl", "adt_root", "minimap"}


def test_inventory_missing_maps_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_inventory(tmp_path / "empty", "3_0_1_8303")
