"""T010 acceptance gate: synthetic round-trip + corrupted-fixture rejection.

This is the Phase 2 exit gate. It proves, with real output:

* a synthetic LK tile's 256 MCVT payloads plus one tile-level height field are
  written through TensorStore, finalized, and read back byte-identically by the
  plain-file reader and by direct addressing;
* the A2 gate rejects a deliberately corrupted fixture (denormal base height and
  a wrong-offset position) and names the failing check;
* a rejected frame is recorded absent, never written.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tensorstore as ts

from harvester.v316.addressing import fetch, parse_address
from harvester.v316.plainfile import PlainZarrArray
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from harvester.v316.verify import verify_archive, verify_frame
from tests.v316.fixtures import (
    build_alpha_adt,
    build_cata_split,
    build_lk_adt,
    frame_for,
    lk_mcvt_payloads,
    synthetic_height_257,
)


def test_era_fixtures_have_expected_shape() -> None:
    assert len(build_alpha_adt(12, 28)) == 256 * 145 * 4
    assert len(build_lk_adt(12, 28)) > 256 * 145 * 4
    split = build_cata_split(12, 28)
    assert set(split) == {"root", "obj0", "tex0"}


def test_t010_gate(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    seed = 3
    payloads = lk_mcvt_payloads(seed)
    assert len(payloads) == 256

    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision(
        "3_0_1_8303", patch_identity="3.0.1.8303", source_fingerprint="fp"
    )
    for chunk, payload in enumerate(payloads):
        row, col = divmod(chunk, 16)
        header, payload = frame_for("mcvt", payload, chunk_row=row, chunk_col=col)
        assert store.write_frame(rev, Frame(header, payload)).status == "written"

    height = synthetic_height_257(seed).tobytes()
    header, height = frame_for("height_257", height, shape=(257, 257))
    assert store.write_frame(rev, Frame(header, height)).status == "written"

    summary = store.finalize(rev)
    assert summary["state"] == "complete"
    assert summary["objects_written"] == 257
    assert summary["chunk_count"] == 256

    # 1. Direct address returns the exact source bytes.
    address = parse_address("3_0_1_8303/Northrend/12_28/53/mcvt")
    result = fetch(archive_root, address)
    assert np.asarray(result["payload"], dtype=np.float32).tobytes() == payloads[53]

    # 2. TensorStore and the plain-file reader return identical bytes.
    array_path = archive_root / "revisions" / rev.rev_id / "signals" / "Northrend" / "mcvt"
    ts_array = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": array_path.as_posix() + "/"},
        },
        open=True,
    ).result()
    ts_bytes = np.ascontiguousarray(ts_array[28, 12, 53].read().result()).tobytes()
    plain_bytes = np.ascontiguousarray(
        PlainZarrArray(array_path).read_prefix((28, 12, 53))
    ).tobytes()
    assert ts_bytes == plain_bytes == payloads[53]

    # 3. Archive self-verification recomputes every digest.
    report = verify_archive(archive_root, rev.rev_id)
    assert report["ok"], report["failures"]
    assert report["checked"] == 257
    assert report["source_reads"] == 0

    # 4. Corrupted fixture: denormal base height is rejected with a named check.
    corrupted = bytearray(payloads[53])
    struct.pack_into("<f", corrupted, 0, 1e-40)
    header, payload = frame_for("mcvt", bytes(corrupted), chunk_row=3, chunk_col=5)
    rejected = verify_frame(header, payload)
    assert not rejected.verified
    assert rejected.failing_check == "plausibility.denormal"

    # 5. Wrong-offset position is rejected with a named check.
    header, payload = frame_for(
        "mcvt", payloads[53], chunk_row=3, chunk_col=5, pos_x=0.0, pos_y=0.0
    )
    rejected = verify_frame(header, payload)
    assert rejected.failing_check == "plausibility.position"


def test_rejected_frame_is_recorded_absent(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    corrupted = bytearray(lk_mcvt_payloads(3)[53])
    struct.pack_into("<f", corrupted, 0, 1e-40)
    header, payload = frame_for("mcvt", bytes(corrupted), chunk_row=3, chunk_col=5)
    result = store.write_frame(rev, Frame(header, payload))
    assert result.status == "absent"
    assert "plausibility.denormal" in result.reason
    store.finalize(rev)
    rows = pq.read_table(archive_root / "catalog.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["present"] is False
    assert rev.counters.objects_written == 0
