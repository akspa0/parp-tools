"""Metadata lane tests (T047): name tables, cross-era crosswalk, area resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from harvester.v316.dbc import DBC_SCHEMA
from harvester.v316.metadata import (
    build_area_crosswalk,
    build_name_tables,
    load_name_tables,
    resolve_tile_areas,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for


def _write_dbc(
    archive: Path,
    build_id: str,
    table: str,
    rows: list[tuple[int, str, int, int]],
) -> None:
    """Write a synthetic DBC parquet: (id, name, parent_id, map_id)."""
    target = archive / "dbc" / build_id
    target.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "table": table,
            "id": row_id,
            "name": name,
            "parent_id": parent_id,
            "map_id": map_id,
            "extra": "",
            "source_dbc_sha256": "a" * 64,
            "resolver": "WDBC",
        }
        for row_id, name, parent_id, map_id in rows
    ]
    pq.write_table(pa.Table.from_pylist(payload, schema=DBC_SCHEMA), target / f"{table}.parquet")


def test_build_name_tables_from_dbc(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    _write_dbc(
        archive,
        "3_0_1_8303",
        "AreaTable",
        [(1, "Icecrown", 0, 1), (2, "Northrend", 1, 1)],
    )
    _write_dbc(archive, "3_0_1_8303", "Map", [(1, "Northrend", 0, -1)])

    summary = build_name_tables(archive, "3_0_1_8303")
    assert summary["written"] == ["area_names", "map_names"]
    assert summary["missing"] == []
    assert summary["area_rows"] == 2

    areas = pq.read_table(
        archive / "metadata" / "3_0_1_8303" / "area_names.parquet"
    ).to_pylist()
    assert areas[0]["area_id"] == 1
    assert areas[0]["map_id"] == 1
    assert areas[1]["parent_id"] == 1

    maps = pq.read_table(
        archive / "metadata" / "3_0_1_8303" / "map_names.parquet"
    ).to_pylist()
    assert maps[0]["name"] == "Northrend"


def test_build_name_tables_reports_missing(tmp_path: Path) -> None:
    summary = build_name_tables(tmp_path / "archive", "3_0_1_8303")
    assert summary["written"] == []
    assert summary["missing"] == ["AreaTable", "Map"]


def test_area_crosswalk_labels_matches(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    _write_dbc(
        archive,
        "0_5_3_3368",
        "AreaTable",
        [
            (1, "Icecrown", 0, 1),
            (2, "Northrend", 1, 1),
            (3, "Northrend", 1, 1),
            (4, "Ice Crown", 0, 1),
            (5, "Nowhere", 0, 1),
        ],
    )
    # Parent 99 is named "Other" so the parent-name tie-break has a real target.
    _write_dbc(
        archive,
        "3_0_1_8303",
        "AreaTable",
        [
            (10, "Icecrown", 0, 1),
            (11, "Icecrown", 99, 1),
            (12, "Northrend", 10, 1),
            (13, "Northrend", 10, 1),
            (14, "Northrend", 99, 1),
            (15, "IceCrown", 0, 1),
            (99, "Other", 0, 1),
        ],
    )

    summary = build_area_crosswalk(archive, "0_5_3_3368", "3_0_1_8303")
    assert summary["rows"] == 5
    assert summary["unmatched"] == 1
    assert summary["ambiguous"] >= 1
    assert summary["derivation"] == "derived:area-crosswalk"

    rows = pq.read_table(
        archive / "derived" / "area_crosswalk" / "0_5_3_3368__3_0_1_8303.parquet"
    ).to_pylist()
    by_src = {row["src_area_id"]: row for row in rows}

    # Exact name, two candidates, no parent preference -> first candidate.
    assert by_src[1]["dst_area_id"] == 10
    assert by_src[1]["match_kind"] == "exact_name"
    assert by_src[1]["candidate_count"] == 2

    # Exact name with a parent-name tie-break -> the matching parent wins.
    assert by_src[3]["dst_area_id"] == 12
    assert by_src[3]["match_kind"] == "exact_name_parent"
    assert by_src[3]["confidence"] == pytest.approx(1.0)

    # Case/punctuation-insensitive fallback.
    assert by_src[4]["match_kind"].startswith("normalized_name")
    assert by_src[4]["dst_area_id"] in (10, 11, 15)

    # Never guessed.
    assert by_src[5]["dst_area_id"] == -1
    assert by_src[5]["match_kind"] == "unmatched"
    assert by_src[5]["confidence"] == pytest.approx(0.0)


def test_area_crosswalk_requires_dbc(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="AreaTable"):
        build_area_crosswalk(tmp_path / "archive", "0_5_3_3368", "3_0_1_8303")


def test_resolve_tile_areas(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    _write_dbc(
        archive_root,
        "3_0_1_8303",
        "AreaTable",
        [(1, "Icecrown", 0, 1), (2, "Northrend", 1, 1)],
    )
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    grid = np.full((16, 16), 1, dtype=np.int32)
    grid[0, 0] = 2
    header, payload = frame_for(
        "area_id_16", grid.tobytes(), dtype="int32", shape=(16, 16)
    )
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()

    report = resolve_tile_areas(archive_root, rev.rev_id, "Northrend", 12, 28)
    assert report["source"] == "area_id_16"
    assert report["distinct_areas"] == 2
    assert report["unresolved_chunks"] == 0
    assert report["chunks"][0]["area_name"] == "Northrend"
    assert report["chunks"][1]["area_name"] == "Icecrown"
    assert report["chunks"][1]["map_id"] == 1


def test_load_name_tables_falls_back_to_dbc(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    _write_dbc(archive, "3_0_1_8303", "AreaTable", [(1, "Icecrown", 0, 1)])
    tables = load_name_tables(archive, "3_0_1_8303")
    assert tables["areas"][0]["name"] == "Icecrown"
    assert tables["maps"] == []
