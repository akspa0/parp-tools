"""Archive-only reconstruction tests (T026–T027)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from harvester.v316.replay import (
    compare_payloads,
    reconstruct_map,
    reconstruct_tile,
    source_reads,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import (
    frame_for,
    synthetic_height_257,
    synthetic_mcvt,
    synthetic_wdl_outer,
)


def _build_archive(archive_root: Path, allowed_roots: tuple[Path, ...]):
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    expected: list[tuple[str, int, bytes]] = []
    for chunk in range(256):
        row, col = divmod(chunk, 16)
        payload = synthetic_mcvt(0, row, col, 0.0).tobytes()
        header, payload = frame_for("mcvt", payload, chunk_row=row, chunk_col=col)
        store.write_frame(rev, Frame(header, payload))
        expected.append(("mcvt", chunk, payload))
    height = synthetic_height_257(0).tobytes()
    header, height = frame_for("height_257", height, shape=(257, 257))
    store.write_frame(rev, Frame(header, height))
    expected.append(("height_257", -1, height))
    outer = synthetic_wdl_outer(0).tobytes()
    header, outer = frame_for("wdl_outer_17", outer, shape=(17, 17))
    store.write_frame(rev, Frame(header, outer))
    expected.append(("wdl_outer_17", -1, outer))
    store.finalize(rev)
    return rev, expected


def test_reconstruct_tile_byte_parity(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, expected = _build_archive(archive_root, allowed_roots)
    tile = reconstruct_tile(archive_root, rev.rev_id, "Northrend", 12, 28)
    assert tile["build_id"] == "3_0_1_8303"
    assert tile["source_reads"] == 0
    assert len(tile["signals"]) == 258
    failures = compare_payloads(tile, expected)
    assert failures == []
    assert source_reads() == 0


def test_reconstruct_map_writes_manifest(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, _ = _build_archive(archive_root, allowed_roots)
    out_dir = archive_root / "replay" / "Northrend"
    summary = reconstruct_map(archive_root, rev.rev_id, "Northrend", out_dir)
    assert summary["tiles"] == 1
    assert summary["signals"] == 258
    assert summary["source_reads"] == 0
    assert (out_dir / "Northrend_12_28.json").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tiles"] == 1


def test_reconstruct_map_dry_run(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, _ = _build_archive(archive_root, allowed_roots)
    out_dir = archive_root / "replay" / "dry"
    summary = reconstruct_map(archive_root, rev.rev_id, "Northrend", out_dir, dry_run=True)
    assert summary["dry_run"] is True
    assert not out_dir.exists()


def test_reconstruct_missing_tile_raises(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, _ = _build_archive(archive_root, allowed_roots)
    with pytest.raises(LookupError):
        reconstruct_tile(archive_root, rev.rev_id, "Northrend", 1, 1)


def test_reconstruct_kind_filter(
    archive_root: Path, allowed_roots: tuple[Path, ...]
) -> None:
    rev, _ = _build_archive(archive_root, allowed_roots)
    tile = reconstruct_tile(
        archive_root, rev.rev_id, "Northrend", 12, 28, kinds={"height_257"}
    )
    assert [signal["kind"] for signal in tile["signals"]] == ["height_257"]
    assert np.frombuffer(
        bytes.fromhex(tile["signals"][0]["payload_hex"]), dtype=np.float32
    ).shape == (257 * 257,)
