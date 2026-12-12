"""Exact-key storage for raw WDL corner and center lattices."""

from __future__ import annotations

import hashlib
import io
import json
import operator
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorstore as ts

_SHAPES = {"outer": (17, 17), "inner": (16, 16)}
_LANES = frozenset(("native", "terrain-derived", "analytic"))
_UNSAFE_COMPONENT = re.compile(r'[/\\<>:"|?*\x00-\x1f]')
_SHA256 = re.compile(r"[a-fA-F0-9]{64}")
_BATCH_SIZE = 64


@dataclass(frozen=True)
class TileKey:
    build: str
    map: str
    x: int
    y: int
    lane: str = "native"

    def __post_init__(self) -> None:
        for field in ("build", "map"):
            value = getattr(self, field)
            if (
                not isinstance(value, str)
                or not value
                or value != value.strip()
                or value.endswith(".")
                or _UNSAFE_COMPONENT.search(value)
            ):
                raise ValueError(f"{field} must be a safe path component")
        if not isinstance(self.lane, str) or self.lane not in _LANES:
            raise ValueError(f"unknown WDL lane {self.lane!r}")
        for field in ("x", "y"):
            value = getattr(self, field)
            if isinstance(value, (bool, np.bool_)) or not hasattr(value, "__index__"):
                raise ValueError(f"tile {field} must be an integer in 0..63")
            coordinate = operator.index(value)
            if not 0 <= coordinate < 64:
                raise ValueError(f"tile {field} must be an integer in 0..63")
            object.__setattr__(self, field, coordinate)
        object.__setattr__(self, "map", self.map.casefold())

    @property
    def prefix(self) -> str:
        return f"wdl/v1/{self.lane}/{self.build}/{self.map}/{self.x}_{self.y}"


@dataclass(frozen=True)
class WdlTile:
    outer: np.ndarray
    inner: np.ndarray
    digest: str
    source: str
    source_sha256: str | None


def _canonical_array(values: np.ndarray, shape: tuple[int, ...], lane: str) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != shape:
        raise ValueError(f"expected WDL shape {shape}, got {values.shape}")
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError("WDL heights must be finite real numbers")
    if lane == "native":
        limits = np.iinfo(np.int16)
        if (
            (values < limits.min).any()
            or (values > limits.max).any()
            or (values != np.trunc(values)).any()
        ):
            raise ValueError("native MARE heights must be exact signed 16-bit integers")
        return np.ascontiguousarray(values, dtype="<i2")
    with np.errstate(over="ignore"):
        output = np.ascontiguousarray(values, dtype="<f4")
    if not np.isfinite(output).all():
        raise ValueError("control WDL heights must fit finite float32")
    return output


def _digest(outer: np.ndarray, inner: np.ndarray) -> str:
    return hashlib.sha256(outer.tobytes() + inner.tobytes()).hexdigest()


def _record_key(key: TileKey) -> str:
    return f"{key.prefix}/record.json"


class WdlStore:
    """A local OCDBT database containing Zarr v3 arrays and publication records."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self._spec = {
            "driver": "ocdbt",
            "base": {"driver": "file", "path": self.root.as_posix() + "/"},
        }
        self._context = ts.Context()
        self._db = ts.KvStore.open(self._spec, context=self._context).result()

    def put(
        self,
        key: TileKey,
        outer: np.ndarray,
        inner: np.ndarray,
        *,
        source: str,
        source_sha256: str | None = None,
    ) -> bool:
        """Publish a tile once and retain the original provenance on replay."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("WDL source locator is required")
        if source_sha256 is not None and (
            not isinstance(source_sha256, str) or not _SHA256.fullmatch(source_sha256)
        ):
            raise ValueError("WDL source_sha256 must be a SHA-256 hex digest")
        outer = _canonical_array(outer, _SHAPES["outer"], key.lane)
        inner = _canonical_array(inner, _SHAPES["inner"], key.lane)
        source_hash = None if source_sha256 is None else source_sha256.lower()
        tile = WdlTile(outer, inner, _digest(outer, inner), source, source_hash)
        return bool(self._publish([(key, tile)]))

    def get(self, key: TileKey) -> WdlTile:
        """Read a published tile by exact identity without listing keys."""
        result = self._db.read(_record_key(key)).result()
        if result.state == "missing":
            raise KeyError(key.prefix)
        record = json.loads(result.value)
        digest = record.get("digest")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"invalid WDL record digest for {key.prefix}")

        handles = [self._array(key, digest, name) for name in _SHAPES]
        reads = [handle.result().read() for handle in handles]
        outer, inner = (read.result() for read in reads)
        dtype = np.dtype("<i2" if key.lane == "native" else "<f4")
        for name, values in zip(_SHAPES, (outer, inner), strict=True):
            if values.shape != _SHAPES[name] or values.dtype != dtype:
                raise ValueError(f"invalid {name} WDL array schema for {key.prefix}")
        if _digest(outer, inner) != digest:
            raise ValueError(f"WDL payload digest mismatch for {key.prefix}")
        return WdlTile(outer, inner, digest, record["source"], record["source_sha256"])

    def _array(
        self,
        key: TileKey,
        digest: str,
        name: str,
        *,
        transaction: ts.Transaction | None = None,
        values: np.ndarray | None = None,
    ) -> ts.Future:
        spec = {
            "driver": "zarr3",
            "kvstore": {**self._spec, "path": f"{key.prefix}/{digest}/{name}/"},
            "fill_missing_data_reads": False,
        }
        if values is not None:
            spec["store_data_equal_to_fill_value"] = True
            spec["metadata"] = {
                "shape": list(values.shape),
                "data_type": values.dtype.name,
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": list(values.shape)},
                },
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            }
        return ts.open(
            spec,
            context=self._context,
            transaction=transaction,
            open=True,
            create=values is not None,
            read=True,
            write=values is not None,
        )

    def _publish(self, tiles: list[tuple[TileKey, WdlTile]]) -> int:
        # A successful retry can only remove work as more records become published.
        while True:
            reads = [self._db.read(_record_key(key)) for key, _ in tiles]
            unpublished: list[tuple[TileKey, WdlTile, bytes]] = []
            for (key, tile), read in zip(tiles, reads, strict=True):
                existing = read.result()
                if existing.state == "missing":
                    unpublished.append((key, tile, existing.stamp.generation))
                elif json.loads(existing.value)["digest"] != tile.digest:
                    raise ValueError(f"conflicting WDL payload for {key.prefix}")
            if not unpublished:
                return 0
            try:
                self._commit(unpublished)
                return len(unpublished)
            except ValueError as exc:
                # A same-payload writer can win the Zarr metadata before the record CAS.
                if not str(exc).startswith(("ABORTED:", "ALREADY_EXISTS:")) or not any(
                    self._db.read(_record_key(key)).result().state == "value"
                    for key, _, _ in unpublished
                ):
                    raise

    def _commit(self, tiles: list[tuple[TileKey, WdlTile, bytes]]) -> None:
        # OCDBT publishes arrays and records in one database generation.
        with ts.Transaction(atomic=True) as transaction:
            opens = [
                (
                    values,
                    self._array(key, tile.digest, name, transaction=transaction, values=values),
                )
                for key, tile, _ in tiles
                for name, values in zip(_SHAPES, (tile.outer, tile.inner), strict=True)
            ]
            writes = [handle.result().write(values) for values, handle in opens]
            for write in writes:
                write.result()
            db = self._db.with_transaction(transaction)
            for key, tile, missing_generation in tiles:
                record = json.dumps(
                    {
                        "digest": tile.digest,
                        "source": tile.source,
                        "source_sha256": tile.source_sha256,
                    },
                    sort_keys=True,
                )
                db.write(_record_key(key), record, if_equal=missing_generation).result()


def ingest_mare(store: WdlStore, npz: Path, build: str, map: str) -> dict[str, int | str]:
    """Register native WDL from the existing WowViewer WdlRead NPZ interchange."""
    npz = Path(npz).resolve()
    archive = npz.read_bytes()
    source_sha256 = hashlib.sha256(archive).hexdigest()
    bundle = np.load(io.BytesIO(archive), allow_pickle=False)
    if not isinstance(bundle, np.lib.npyio.NpzFile):
        raise ValueError("expected a MARE NPZ archive")
    with bundle:
        missing = {"tile_xy", *_SHAPES}.difference(bundle.files)
        if missing:
            raise ValueError(f"MARE archive is missing {', '.join(sorted(missing))}")
        coords = bundle["tile_xy"]
        if coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in "iu":
            raise ValueError("MARE tile_xy must be an integer N×2 array in x,y order")
        total = coords.shape[0]
        if not 0 < total <= 64 * 64:
            raise ValueError("MARE archive must contain between 1 and 4096 tiles")
        keys = [TileKey(build, map, x, y) for x, y in coords]
        if len(set(keys)) != total:
            raise ValueError("MARE tile_xy contains duplicate tile coordinates")
        outer = _canonical_array(bundle["outer"], (total, *_SHAPES["outer"]), "native")
        inner = _canonical_array(bundle["inner"], (total, *_SHAPES["inner"]), "native")

    tiles = [
        (key, WdlTile(corners, centers, _digest(corners, centers), npz.as_posix(), source_sha256))
        for key, corners, centers in zip(keys, outer, inner, strict=True)
    ]
    written = sum(
        store._publish(tiles[start : start + _BATCH_SIZE]) for start in range(0, total, _BATCH_SIZE)
    )
    return {
        "written": written,
        "unchanged": total - written,
        "total": total,
        "source_sha256": source_sha256,
    }
