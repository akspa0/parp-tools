"""T012 pairing-ledger tests."""

from __future__ import annotations

import json

import pytest

from harvester.v317.pairing import (
    ADT_ONLY,
    MINIMAP_ONLY,
    PAIRED,
    PairingError,
    build_pairing,
    load_inventory,
    read_pairing,
)


def _write_inventory(path, tiles):
    payload = {"tileCount": len(tiles), "tiles": tiles}
    path.write_text(json.dumps(payload), encoding="utf-8")


def _tile(tile_x, tile_y, span, with_wdl=True):
    return {
        "tileX": tile_x,
        "tileY": tile_y,
        "adtPath": f"development_{tile_x}_{tile_y}.adt",
        "adtSha256": "a" * 64,
        "terrainSpanYd": span,
        "wdlOuter17": [1.0] * 289 if with_wdl else None,
        "wdlInner16": [2.0] * 256 if with_wdl else None,
    }


def test_pairs_minimaps_and_measures_real_terrain(tmp_path, minimap_png):
    minimap_dir = tmp_path / "minimaps"
    minimap_dir.mkdir()
    (minimap_dir / "development_0_0.png").write_bytes(minimap_png.read_bytes())
    inventory = tmp_path / "tile-inventory.json"
    _write_inventory(inventory, [_tile(0, 0, 12.5), _tile(1, 0, 0.2)])

    summary = build_pairing(minimap_dir, inventory, tmp_path / "out", apply=True)

    assert summary["minimaps"] == 1
    assert summary["adts"] == 2
    assert summary["paired"] == 1
    assert summary["adt_only"] == 1
    assert summary["real_terrain"] == 1
    assert summary["unmatched_reasons"] == {"no_minimap": 1}

    rows = read_pairing(tmp_path / "out" / "pairing.parquet")
    assert [row["status"] for row in rows] == [PAIRED, ADT_ONLY]
    assert rows[0]["has_real_terrain"] is True
    assert rows[1]["has_real_terrain"] is False
    assert rows[0]["wdl_outer_17"] is not None and len(rows[0]["wdl_outer_17"]) == 289


def test_minimap_without_adt_is_minimap_only(tmp_path, minimap_png):
    minimap_dir = tmp_path / "minimaps"
    minimap_dir.mkdir()
    (minimap_dir / "development_3_4.png").write_bytes(minimap_png.read_bytes())
    inventory = tmp_path / "tile-inventory.json"
    _write_inventory(inventory, [])

    summary = build_pairing(minimap_dir, inventory, tmp_path / "out", apply=True)

    assert summary["minimap_only"] == 1
    assert summary["unmatched_reasons"] == {"no_adt": 1}
    rows = read_pairing(tmp_path / "out" / "pairing.parquet")
    assert rows[0]["status"] == MINIMAP_ONLY
    assert rows[0]["adt_path"] is None


def test_dry_run_writes_nothing(tmp_path, minimap_png):
    minimap_dir = tmp_path / "minimaps"
    minimap_dir.mkdir()
    (minimap_dir / "development_0_0.png").write_bytes(minimap_png.read_bytes())
    inventory = tmp_path / "tile-inventory.json"
    _write_inventory(inventory, [_tile(0, 0, 5.0)])

    summary = build_pairing(minimap_dir, inventory, tmp_path / "out", apply=False)

    assert summary["dry_run"] is True
    assert not (tmp_path / "out").exists()


def test_duplicate_inventory_tile_is_rejected(tmp_path):
    inventory = tmp_path / "tile-inventory.json"
    _write_inventory(inventory, [_tile(0, 0, 1.0), _tile(0, 0, 2.0)])
    with pytest.raises(PairingError, match="duplicate inventory tile"):
        load_inventory(inventory)


def test_missing_inventory_tiles_key_is_rejected(tmp_path):
    inventory = tmp_path / "tile-inventory.json"
    inventory.write_text(json.dumps({"tileCount": 0}), encoding="utf-8")
    with pytest.raises(PairingError, match="no 'tiles' list"):
        load_inventory(inventory)
