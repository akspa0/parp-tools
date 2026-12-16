"""Tests for the clean corpus builder (T011)."""

from __future__ import annotations

import json
from pathlib import Path

import compression.zstd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from harvester.v318.corpus import (
    CORE_SIGNALS,
    attach_depth,
    build_corpus,
    read_tile_signals,
    validate_sample,
)


def _write_zarr_array(path: Path, shape: tuple[int, ...], payload: np.ndarray) -> None:
    path.mkdir(parents=True, exist_ok=True)
    chunk_shape = (1, 1, *shape)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [64, 64, *shape],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunk_shape)}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 3, "checksum": False}},
        ],
        "data_type": "float32" if np.issubdtype(payload.dtype, np.floating) else "uint8",
        "fill_value": 0,
        "attributes": {},
    }
    (path / "zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    chunk = path / "c"
    for _ in range(2 + len(shape)):
        chunk = chunk / "0"
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(compression.zstd.compress(np.ascontiguousarray(payload).tobytes()))


def _make_archive(root: Path, *, with_mccv: bool = False, present_minimap: bool = True) -> Path:
    rev = root / "revisions" / "TESTREV"
    signals = rev / "signals" / "TestMap"
    for name, shape in CORE_SIGNALS.items():
        dtype = np.uint8 if name == "minimap_rgb" else np.float32
        payload = np.zeros(shape, dtype=dtype)
        if name == "normal_xyz":
            payload[..., 2] = 1.0
        if name == "minimap_rgb":
            payload[..., :] = 128
        _write_zarr_array(signals / name, shape, payload)
    if with_mccv:
        mccv = np.full((257, 257, 3), 128, dtype=np.uint8)
        _write_zarr_array(signals / "mccv_rgb", (257, 257, 3), mccv)
    _write_zarr_array(
        signals / "present_minimap_rgb", (64, 64),
        np.full((64, 64), 1 if present_minimap else 0, dtype=np.uint8),
    )
    _write_zarr_array(
        signals / "present_height_257", (64, 64),
        np.full((64, 64), 1, dtype=np.uint8),
    )
    pq.write_table(
        pa.table({
            "rev_id": ["TESTREV"], "build_id": ["test_build"], "revision": [1],
            "patch_identity": [""], "client_root_fingerprint": [""], "harvest_run_id": ["run"],
            "state": ["complete"], "started_utc": [""], "finished_utc": [""],
            "wall_clock_s": [0.0], "map_count": [1], "tile_count": [1], "chunk_count": [256],
            "signal_kinds": [list(CORE_SIGNALS)], "unavailable_signals": [[]],
            "schema_version": ["donor-archive-v1"],
        }),
        root / "revisions.parquet",
    )
    (rev / "manifest").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "map": ["TestMap"], "tile_x": [0], "tile_y": [0],
            "chunk_count": [256], "status": ["complete"], "reason": [""],
        }),
        rev / "manifest" / "tiles.parquet",
    )
    return root


def test_validate_sample_accepts_clean_signals() -> None:
    signals = {
        name: np.zeros(shape, dtype=np.uint8 if name == "minimap_rgb" else np.float32)
        for name, shape in CORE_SIGNALS.items()
    }
    signals["normal_xyz"][..., 2] = 1.0
    assert validate_sample(signals) is None


def test_validate_sample_rejects_non_finite() -> None:
    signals = {
        name: np.zeros(shape, dtype=np.uint8 if name == "minimap_rgb" else np.float32)
        for name, shape in CORE_SIGNALS.items()
    }
    signals["normal_xyz"][..., 2] = 1.0
    signals["height_257"][0, 0] = np.nan
    assert validate_sample(signals) == "non_finite:height_257"


def test_attach_depth_absent_when_no_dir(tmp_path: Path) -> None:
    arr, status, digest = attach_depth(None, "test_build/TestMap/0_0", "TestMap", 0, 0)
    assert arr is None and status == "absent" and digest is None


def test_attach_depth_attaches_by_hash(tmp_path: Path) -> None:
    depth = np.arange(257 * 257, dtype="<f4").reshape(257, 257)
    np.save(tmp_path / "TestMap_0_0.npy", depth)
    arr, status, digest = attach_depth(tmp_path, "test_build/TestMap/0_0", "TestMap", 0, 0)
    assert status == "attached" and digest is not None
    assert np.array_equal(arr, depth)


def test_read_tile_signals_and_build_corpus(tmp_path: Path) -> None:
    archive = _make_archive(tmp_path / "archive")
    signals = read_tile_signals(archive / "revisions" / "TESTREV", "TestMap", 0, 0)
    assert validate_sample(signals) is None
    out = tmp_path / "corpus"
    summary = build_corpus(archive, out, apply=True)
    assert summary.tiles_seen == 1 and summary.tiles_written == 1
    assert summary.depth_absent == 1 and summary.depth_attached == 0
    assert (out / "manifest.parquet").exists()
    assert (out / "summary.json").exists()


def test_corpus_stores_clean_light_variant_and_lighting(tmp_path: Path) -> None:
    archive = _make_archive(tmp_path / "archive", with_mccv=True)
    lighting_dir = tmp_path / "lighting"
    lighting_dir.mkdir()
    (lighting_dir / "lighting_0_0.json").write_text(
        json.dumps({
            "status": "not_evaluated",
            "hour": None,
            "confidence": None,
            "azimuth_deg": 225.0,
            "elevation_deg": 24.25,
            "lighting_source": "azimuth_sweep",
        }),
        encoding="utf-8",
    )
    out = tmp_path / "corpus"
    summary = build_corpus(archive, out, lighting_dir=lighting_dir, apply=True)
    assert summary.tiles_written == 1
    table = pq.read_table(out / "manifest.parquet")
    assert "clean_light_status" in table.column_names
    assert "lighting_azimuth_deg" in table.column_names
    assert "lighting_elevation_deg" in table.column_names
    assert "lighting_source" in table.column_names
    row = table.to_pylist()[0]
    assert row["clean_light_status"] == "attached"
    assert row["lighting_azimuth_deg"] == 225.0
    assert row["lighting_elevation_deg"] == 24.25
    assert row["lighting_source"] == "azimuth_sweep"
    payload = np.load(out / row["payload"])
    assert "clean_light_variant" in payload.files
    assert payload["clean_light_variant"].shape == (256, 256)
    assert np.isfinite(payload["clean_light_variant"]).all()


def test_corpus_records_absent_clean_light_and_lighting(tmp_path: Path) -> None:
    archive = _make_archive(tmp_path / "archive", with_mccv=False)
    out = tmp_path / "corpus"
    build_corpus(archive, out, apply=True)
    row = pq.read_table(out / "manifest.parquet").to_pylist()[0]
    assert row["clean_light_status"] == "absent"
    assert row["lighting_source"] == "absent"
    assert row["lighting_azimuth_deg"] is None
    assert row["lighting_elevation_deg"] is None


def test_corpus_rejects_absent_minimap(tmp_path: Path) -> None:
    archive = _make_archive(tmp_path / "archive", present_minimap=False)
    out = tmp_path / "corpus"
    summary = build_corpus(archive, out, apply=True)
    assert summary.tiles_written == 0
    assert summary.reasons.get("absent_signal:minimap_rgb") == 1
    row = pq.read_table(out / "manifest.parquet").to_pylist()[0]
    assert row["rejection_reason"] == "absent_signal:minimap_rgb"
    assert row["payload"] is None
