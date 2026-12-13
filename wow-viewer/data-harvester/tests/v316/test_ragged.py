"""A8 ragged storage tests (mddf/modf/mtex_texture_paths)."""

from __future__ import annotations

import struct
from pathlib import Path

from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from harvester.v316.verify import verify_archive
from tests.v316.fixtures import frame_for


def _ragged_payload(row_count: int, row_bytes: int, rows: bytes) -> bytes:
    return struct.pack("<II", row_count, row_bytes) + rows


def _write_ragged(store, rev, kind: str, row_count: int, row_bytes: int, rows: bytes) -> None:
    payload = _ragged_payload(row_count, row_bytes, rows)
    header, payload = frame_for(
        kind,
        payload,
        dtype="bytes",
        shape=(row_count, row_bytes),
    )
    store.write_frame(rev, Frame(header, payload))


def test_ragged_frames_round_trip(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")

    mddf_rows = bytes(range(36)) + bytes(range(36, 72))
    _write_ragged(store, rev, "mddf", 2, 36, mddf_rows)
    modf_rows = bytes(range(64))
    _write_ragged(store, rev, "modf", 1, 64, modf_rows)
    mtex_rows = (
        struct.pack("<I", 13) + b"tileset/a.blp"
        + struct.pack("<I", 13) + b"tileset/b.blp"
    )
    _write_ragged(store, rev, "mtex_texture_paths", 2, 0, mtex_rows)
    store.finalize(rev)

    base = archive_root / "revisions" / rev.rev_id / "signals" / "Northrend"
    mddf_path = base / "mddf" / "tiles" / "28_12.bin"
    assert mddf_path.exists()
    data = mddf_path.read_bytes()
    row_count, row_bytes = struct.unpack_from("<II", data, 0)
    assert (row_count, row_bytes) == (2, 36)
    assert data[8:] == mddf_rows

    mtex_path = base / "mtex_texture_paths" / "tiles" / "28_12.bin"
    assert mtex_path.exists()
    assert mtex_path.read_bytes()[8:] == mtex_rows

    result = verify_archive(archive_root, rev.rev_id)
    assert result["ok"] is True
    assert result["source_reads"] == 0
