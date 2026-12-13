"""Signal-completeness tests (T048/T049): new kinds, raw custody, derived lanes."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from harvester.v316.contracts import SignalForm, get_signal_spec
from harvester.v316.object_masks import build_object_masks, load_object_mask
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from harvester.v316.tilesets import (
    TILESET_MAP_SCHEMA,
    build_tileset_ids,
    load_tileset_ids,
)
from harvester.v316.verify import verify_archive
from tests.v316.fixtures import frame_for

MAP_ORIGIN = 17066.666
TILE = 533.3333333333334


def _ragged(rows: list[bytes], row_bytes: int) -> bytes:
    return struct.pack("<II", len(rows), row_bytes) + b"".join(rows)


def _variable_rows(rows: list[bytes]) -> bytes:
    body = b"".join(struct.pack("<I", len(row)) + row for row in rows)
    return struct.pack("<II", len(rows), 0) + body


def _mcrf_rows() -> bytes:
    rows = []
    for index in range(256):
        if index == 0:
            rows.append(struct.pack("<II", 2, 1) + struct.pack("<iii", 10, 11, 20))
        else:
            rows.append(struct.pack("<II", 0, 0))
    return _variable_rows(rows)


def _liquid_instance_rows() -> bytes:
    header = struct.pack("<BBBBBBHfI", 0, 0, 0, 0, 8, 8, 2, 12.5, 4)
    return _variable_rows([header + struct.pack("<ffff", 12.5, 12.5, 12.5, 12.5)])


def _pm4_mprl_rows() -> bytes:
    row = struct.pack("<HhHHfffhH", 1, -1, 2, 0x8000, 1.0, 2.0, 3.0, -1, 0x3FFF)
    return _ragged([row, row], 24)


def _pm4_mprr_rows() -> bytes:
    return _ragged([struct.pack("<HH", 0xFFFF, 0), struct.pack("<HH", 1, 2)], 4)


def _mddf_row(x: float, y: float, z: float = 0.0) -> bytes:
    return struct.pack(
        "<iifff fff HH",
        0,
        1,
        MAP_ORIGIN - x,
        z,
        MAP_ORIGIN - y,
        0.0,
        0.0,
        0.0,
        1024,
        0,
    )


def _modf_row(x: float, y: float, z: float = 0.0) -> bytes:
    return struct.pack(
        "<iifff fff ffffff HHHH",
        0,
        2,
        MAP_ORIGIN - x,
        z,
        MAP_ORIGIN - y,
        0.0,
        0.0,
        0.0,
        MAP_ORIGIN - (y + 10),
        z - 5,
        MAP_ORIGIN - (x + 10),
        MAP_ORIGIN - (y - 10),
        z + 5,
        MAP_ORIGIN - (x - 10),
        0,
        0,
        0,
        1024,
    )


def _store(archive_root: Path, allowed_roots: tuple[Path, ...]) -> DonorArchiveStore:
    return DonorArchiveStore(archive_root, allowed_roots=allowed_roots)


def test_new_signal_kinds_registered() -> None:
    mfbo = get_signal_spec("mfbo_flight_bounds")
    assert mfbo.form is SignalForm.GRID
    assert mfbo.payload_shape == (2, 3, 3)
    for kind in ("mcrf", "liquid_instances", "pm4_mprr", "pm4_mprl"):
        spec = get_signal_spec(kind)
        assert spec.form is SignalForm.RAGGED
        assert spec.supported is True
    for kind in ("raw_adt", "raw_wdl", "raw_wdt"):
        spec = get_signal_spec(kind)
        assert spec.form is SignalForm.BLOB
        assert spec.supported is True


def test_new_kinds_round_trip_and_verify(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")

    mfbo = np.arange(18, dtype=np.int32).reshape(2, 3, 3)
    header, payload = frame_for(
        "mfbo_flight_bounds", mfbo.tobytes(), dtype="int32", shape=(2, 3, 3)
    )
    assert store.write_frame(rev, Frame(header, payload)).status == "written"

    for kind, payload, shape in (
        ("mcrf", _mcrf_rows(), (256, 0)),
        ("liquid_instances", _liquid_instance_rows(), (1, 0)),
        ("pm4_mprl", _pm4_mprl_rows(), (2, 24)),
        ("pm4_mprr", _pm4_mprr_rows(), (3, 4)),
    ):
        header, payload = frame_for(kind, payload, dtype="bytes", shape=shape)
        assert store.write_frame(rev, Frame(header, payload)).status == "written"

    raw = b"ADT!" * 16
    header, payload = frame_for(
        "raw_adt", raw, dtype="bytes", shape=(len(raw),), raw=True
    )
    assert store.write_frame(rev, Frame(header, payload)).status == "written"

    store.finalize(rev)
    store.close()

    result = verify_archive(archive_root, rev.rev_id)
    assert result["ok"] is True
    assert result["failures"] == []

    blob = (
        archive_root / "revisions" / rev.rev_id / "raw" / "Northrend" / "raw_adt"
        / "28_12.bin"
    )
    assert blob.read_bytes() == raw
    for kind in ("mcrf", "liquid_instances", "pm4_mprl", "pm4_mprr"):
        path = (
            archive_root / "revisions" / rev.rev_id / "signals" / "Northrend"
            / kind / "tiles" / "28_12.bin"
        )
        assert path.exists(), kind


def test_object_masks_from_placements(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    tile_x, tile_y = 12, 28
    # Place one doodad and one WMO 100 yd in from the tile origin.
    x = (32 - tile_y) * TILE - 100.0
    y = (32 - tile_x) * TILE - 100.0
    mddf = _ragged([_mddf_row(x, y)], 36)
    modf = _ragged([_modf_row(x + 50, y + 50)], 64)
    for kind, payload, row_bytes in (("mddf", mddf, 36), ("modf", modf, 64)):
        header, payload = frame_for(kind, payload, dtype="bytes", shape=(1, row_bytes))
        assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()

    summary = build_object_masks(archive_root, rev.rev_id, dry_run=False)
    assert summary["tiles"] == 1
    assert summary["mddf_rows"] == 1
    assert summary["modf_rows"] == 1
    assert summary["object_cells"] > 0

    masks = load_object_mask(archive_root, rev.rev_id, "Northrend", tile_x, tile_y)
    assert masks["mddf_mask"].shape == (257, 257)
    assert masks["mddf_mask"].sum() > 0
    assert masks["modf_mask"].sum() > 0
    assert masks["object_mask"].sum() >= masks["mddf_mask"].sum()
    # The doodad lands near grid cell (48, 48) for a 100 yd inset.
    assert masks["mddf_mask"][48, 48] == pytest.approx(1.0)


def test_tileset_ids_fail_closed_without_map(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    header, payload = frame_for(
        "mtex_texture_paths",
        _variable_rows([b"tilesets/foo.blp"]),
        dtype="bytes",
        shape=(1, 0),
    )
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()

    summary = build_tileset_ids(archive_root, rev.rev_id, dry_run=False)
    assert summary["status"] == "absent"
    assert summary["reason"] == "tileset_map_missing"
    assert summary["written"] == 0


def test_tileset_ids_resolve_with_map(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = _store(archive_root, allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    header, payload = frame_for(
        "mtex_texture_paths",
        _variable_rows([b"tilesets/foo.blp"]),
        dtype="bytes",
        shape=(1, 0),
    )
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    ids = np.zeros((16, 16, 4), dtype=np.int32)
    header, payload = frame_for(
        "mcly_texture_ids", ids.tobytes(), dtype="int32", shape=(16, 16, 4)
    )
    assert store.write_frame(rev, Frame(header, payload)).status == "written"
    store.finalize(rev)
    store.close()

    target = archive_root / "metadata" / "3_0_1_8303"
    target.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(
            [{"texture_path": "Tilesets/Foo.blp", "tileset_id": 7}],
            schema=TILESET_MAP_SCHEMA,
        ),
        target / "tileset_map.parquet",
    )

    summary = build_tileset_ids(archive_root, rev.rev_id, dry_run=False)
    assert summary["status"] == "ok"
    assert summary["resolved_layers"] == 16 * 16 * 4
    assert summary["unresolved_layers"] == 0
    grid = load_tileset_ids(archive_root, rev.rev_id, "Northrend", 12, 28)
    assert grid.shape == (16, 16, 4)
    assert int(grid[0, 0, 0]) == 7
