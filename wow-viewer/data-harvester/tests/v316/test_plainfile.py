"""Plain-file Zarr v3 reader tests (T009)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts

from harvester.v316.plainfile import PlainZarrArray, UnsupportedZarrFeatureError


def _open_ts(path: Path, shape, chunk_shape, dtype="float32", compression=False):
    codecs = [{"name": "bytes", "configuration": {"endian": "little"}}]
    if compression:
        codecs.append(
            {"name": compression, "configuration": {"level": 4 if compression == "gzip" else 3}}
        )
    spec = {
        "driver": "zarr3",
        "kvstore": {"driver": "file", "path": path.as_posix() + "/"},
        "metadata": {
            "shape": list(shape),
            "chunk_grid": {
                "name": "regular",
                "configuration": {"chunk_shape": list(chunk_shape)},
            },
            "data_type": dtype,
            "codecs": codecs,
        },
    }
    return ts.open(spec, create=True, open=True).result()


def test_plainfile_matches_tensorstore(tmp_path: Path) -> None:
    path = tmp_path / "arr"
    array = _open_ts(path, (4, 4, 4, 4), (1, 1, 4, 4))
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    array[1, 2].write(values).result()

    reader = PlainZarrArray(path)
    assert reader.shape == (4, 4, 4, 4)
    assert reader.chunk_shape == (1, 1, 4, 4)
    assert np.array_equal(reader.read_prefix((1, 2)), values)
    assert np.array_equal(reader.read_region((0, 0, 0, 0), (4, 4, 4, 4))[1, 2], values)


def test_missing_chunk_returns_fill(tmp_path: Path) -> None:
    path = tmp_path / "arr"
    _open_ts(path, (4, 4, 4, 4), (1, 1, 4, 4))
    reader = PlainZarrArray(path)
    assert np.array_equal(reader.read_prefix((3, 3)), np.zeros((4, 4), dtype=np.float32))


def test_uint8_presence_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "presence"
    array = _open_ts(path, (4, 4, 4), (1, 1, 4), dtype="uint8")
    array[2, 1, 3].write(np.asarray(1, dtype=np.uint8)).result()
    reader = PlainZarrArray(path)
    assert int(reader.read((2, 1, 3))) == 1
    assert int(reader.read((0, 0, 0))) == 0


def test_gzip_level4_chunk_round_trip(tmp_path: Path) -> None:
    """The legacy gzip level-4 form is still readable."""
    path = tmp_path / "arr"
    array = _open_ts(path, (4, 4, 4, 4), (1, 1, 4, 4), compression="gzip")
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    array[1, 2].write(values).result()

    reader = PlainZarrArray(path)
    assert reader.compression == "gzip"
    assert np.array_equal(reader.read_prefix((1, 2)), values)
    assert np.array_equal(reader.read_region((0, 0, 0, 0), (4, 4, 4, 4))[1, 2], values)


def test_zstd_level3_chunk_round_trip(tmp_path: Path) -> None:
    """The default zstd level-3 form is decoded with compression.zstd."""
    path = tmp_path / "arr"
    array = _open_ts(path, (4, 4, 4, 4), (1, 1, 4, 4), compression="zstd")
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    array[1, 2].write(values).result()

    reader = PlainZarrArray(path)
    assert reader.compression == "zstd"
    assert np.array_equal(reader.read_prefix((1, 2)), values)
    assert np.array_equal(reader.read_region((0, 0, 0, 0), (4, 4, 4, 4))[1, 2], values)


def test_unsupported_codec_rejected(tmp_path: Path) -> None:
    path = tmp_path / "arr"
    path.mkdir()
    (path / "zarr.json").write_text(
        '{"zarr_format":3,"node_type":"array","shape":[4],"data_type":"float32",'
        '"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[4]}},'
        '"codecs":[{"name":"bytes","configuration":{"endian":"little"}},'
        '{"name":"blosc","configuration":{}}]}',
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedZarrFeatureError):
        PlainZarrArray(path)
