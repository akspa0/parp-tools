"""Plain-file Zarr v3 reader (Spec 316 T009).

Reads the arrays TensorStore writes without importing TensorStore, so the C#
mirror and ``verify --no-source-reads`` have a dependency-free oracle. The
supported codec set is a little-endian ``bytes`` codec followed by an optional
``zstd`` (default) or ``gzip`` compression codec; no compression is also
accepted. Sharded or transformed chunks raise
:class:`UnsupportedZarrFeatureError` rather than returning wrong bytes.

Contract: ``wow-viewer/specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md``
(the zarr v3 layout; the C# mirror is ``DonorZarrArray`` in ``DonorArchiveReader.cs``).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import compression.zstd
import numpy as np

_DTYPE_ALIASES = {
    "bool": np.dtype("bool"),
    "uint8": np.dtype("uint8"),
    "uint16": np.dtype("uint16"),
    "int32": np.dtype("int32"),
    "int64": np.dtype("int64"),
    "float32": np.dtype("float32"),
    "float64": np.dtype("float64"),
}


class UnsupportedZarrFeatureError(RuntimeError):
    """The array uses a Zarr v3 feature this reader does not implement."""


class ZarrMetadataError(RuntimeError):
    """The ``zarr.json`` metadata is missing or malformed."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ZarrMetadataError(f"missing {path}") from exc
    except json.JSONDecodeError as exc:
        raise ZarrMetadataError(f"invalid JSON in {path}: {exc}") from exc


class PlainZarrArray:
    """A read-only view of one Zarr v3 array on the local filesystem."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        metadata = _read_json(self.path / "zarr.json")
        if metadata.get("zarr_format") != 3:
            raise ZarrMetadataError(f"{self.path}: zarr_format != 3")
        if metadata.get("node_type") != "array":
            raise ZarrMetadataError(f"{self.path}: node_type != array")
        self.metadata = metadata
        self.shape: tuple[int, ...] = tuple(int(v) for v in metadata["shape"])
        grid = metadata.get("chunk_grid", {})
        if grid.get("name") != "regular":
            raise UnsupportedZarrFeatureError(f"{self.path}: chunk_grid {grid.get('name')!r}")
        self.chunk_shape: tuple[int, ...] = tuple(
            int(v) for v in grid["configuration"]["chunk_shape"]
        )
        if len(self.chunk_shape) != len(self.shape):
            raise ZarrMetadataError(f"{self.path}: chunk rank != shape rank")
        data_type = str(metadata.get("data_type", ""))
        if data_type not in _DTYPE_ALIASES:
            raise UnsupportedZarrFeatureError(f"{self.path}: data_type {data_type!r}")
        self.dtype = _DTYPE_ALIASES[data_type]
        encoding = metadata.get("chunk_key_encoding", {"name": "default"})
        if encoding.get("name") != "default":
            raise UnsupportedZarrFeatureError(f"{self.path}: chunk_key_encoding {encoding.get('name')!r}")
        self.separator = str(encoding.get("configuration", {}).get("separator", "/"))
        codecs = metadata.get("codecs", [])
        if not codecs or codecs[0].get("name") != "bytes":
            raise UnsupportedZarrFeatureError(
                f"{self.path}: the first codec must be 'bytes', got {codecs!r}"
            )
        endian = codecs[0].get("configuration", {}).get("endian", "little")
        if endian != "little":
            raise UnsupportedZarrFeatureError(f"{self.path}: endian {endian!r}")
        self.compression: str | None = None
        for codec in codecs[1:]:
            name = codec.get("name")
            if name not in ("gzip", "zstd"):
                raise UnsupportedZarrFeatureError(
                    f"{self.path}: unsupported compression codec {name!r}"
                )
            self.compression = name
        self.fill_value = metadata.get("fill_value", 0)
        self.attrs: dict[str, Any] = dict(metadata.get("attributes") or {})

    # -- addressing ---------------------------------------------------------

    def chunk_coords(self, index: tuple[int, ...]) -> tuple[int, ...]:
        if len(index) != len(self.shape):
            raise IndexError(f"index rank {len(index)} != array rank {len(self.shape)}")
        coords = []
        for value, size, chunk in zip(index, self.shape, self.chunk_shape, strict=True):
            if not 0 <= value < size:
                raise IndexError(f"index {index} outside shape {self.shape}")
            coords.append(value // chunk)
        return tuple(coords)

    def chunk_key(self, coords: tuple[int, ...]) -> str:
        return self.separator.join(("c", *(str(c) for c in coords)))

    def chunk_path(self, coords: tuple[int, ...]) -> Path:
        return self.path / self.chunk_key(coords)

    # -- reads --------------------------------------------------------------

    def _read_chunk(self, coords: tuple[int, ...]) -> np.ndarray:
        path = self.chunk_path(coords)
        if not path.exists():
            return np.full(self.chunk_shape, self.fill_value, dtype=self.dtype)
        data = path.read_bytes()
        if self.compression == "gzip":
            data = gzip.decompress(data)
        elif self.compression == "zstd":
            data = compression.zstd.decompress(data)
        expected = int(np.prod(self.chunk_shape, dtype=np.int64)) * self.dtype.itemsize
        if len(data) != expected:
            raise ZarrMetadataError(
                f"{path}: chunk {len(data)} bytes != {expected} for {self.chunk_shape}/{self.dtype}"
            )
        return np.frombuffer(data, dtype=self.dtype).reshape(self.chunk_shape)

    def read(self, index: tuple[int, ...]) -> np.ndarray:
        """Read one element (a scalar array for a full index)."""
        coords = self.chunk_coords(index)
        chunk = self._read_chunk(coords)
        local = tuple(
            value % chunk_size
            for value, chunk_size in zip(index, self.chunk_shape, strict=True)
        )
        return np.array(chunk[local], copy=True)

    def read_prefix(self, prefix: tuple[int, ...]) -> np.ndarray:
        """Read the block at a leading index prefix.

        ``read_prefix((tile_y, tile_x))`` returns a whole tile-level payload;
        ``read_prefix((tile_y, tile_x, chunk))`` returns a whole chunk payload.
        """
        if len(prefix) > len(self.shape):
            raise IndexError(f"prefix rank {len(prefix)} > array rank {len(self.shape)}")
        coords: list[int] = []
        local: list[int] = []
        for axis, value in enumerate(prefix):
            size = self.shape[axis]
            if not 0 <= value < size:
                raise IndexError(f"prefix {prefix} outside shape {self.shape}")
            coords.append(value // self.chunk_shape[axis])
            local.append(value % self.chunk_shape[axis])
        coords.extend(0 for _ in range(len(self.shape) - len(prefix)))
        chunk = self._read_chunk(tuple(coords))
        index = tuple(local) + tuple(
            slice(0, None) for _ in range(len(self.shape) - len(prefix))
        )
        return np.array(chunk[index], copy=True)

    def read_region(
        self, start: tuple[int, ...], stop: tuple[int, ...]
    ) -> np.ndarray:
        """Read a rectangular region ``[start, stop)``."""
        if len(start) != len(self.shape) or len(stop) != len(self.shape):
            raise IndexError("start/stop rank must match array rank")
        for lo, hi, size in zip(start, stop, self.shape, strict=True):
            if not (0 <= lo <= hi <= size):
                raise IndexError(f"region [{start}, {stop}) outside shape {self.shape}")
        out_shape = tuple(hi - lo for lo, hi in zip(start, stop, strict=True))
        out = np.full(out_shape, self.fill_value, dtype=self.dtype)
        if any(size == 0 for size in out_shape):
            return out
        first = tuple(lo // chunk for lo, chunk in zip(start, self.chunk_shape, strict=True))
        last = tuple(
            (hi - 1) // chunk for hi, chunk in zip(stop, self.chunk_shape, strict=True)
        )
        ranges = [range(lo, hi + 1) for lo, hi in zip(first, last, strict=True)]
        for coords in _product(ranges):
            chunk = self._read_chunk(coords)
            chunk_start = tuple(c * s for c, s in zip(coords, self.chunk_shape, strict=True))
            chunk_stop = tuple(
                min(cs + s, size)
                for cs, s, size in zip(chunk_start, self.chunk_shape, self.shape, strict=True)
            )
            inter_start = tuple(
                max(lo, cs) for lo, cs in zip(start, chunk_start, strict=True)
            )
            inter_stop = tuple(min(hi, ce) for hi, ce in zip(stop, chunk_stop, strict=True))
            if any(lo >= hi for lo, hi in zip(inter_start, inter_stop, strict=True)):
                continue
            src = tuple(
                slice(lo - cs, hi - cs)
                for lo, hi, cs in zip(inter_start, inter_stop, chunk_start, strict=True)
            )
            dst = tuple(
                slice(lo - s, hi - s)
                for lo, hi, s in zip(inter_start, inter_stop, start, strict=True)
            )
            out[dst] = chunk[src]
        return out

    def read_all(self) -> np.ndarray:
        return self.read_region(tuple(0 for _ in self.shape), self.shape)


def _product(ranges: list[range]):
    if not ranges:
        yield ()
        return
    head, *tail = ranges
    for value in head:
        for rest in _product(tail):
            yield (value, *rest)


def read_array_metadata(path: Path | str) -> dict[str, Any]:
    """Read and validate one array's ``zarr.json`` without opening chunks."""
    return PlainZarrArray(path).metadata
