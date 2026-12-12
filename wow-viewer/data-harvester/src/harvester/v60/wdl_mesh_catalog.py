"""WDL descriptor and exact chunk-mesh catalog in TensorStore Zarr v3 over OCDBT.

Spec 314 T011.  The catalog stores three kinds of object in one OCDBT database:

* ``wdl/v1/<lane>/<build>/<map>/<x>_<y>/<digest>/descriptor`` -- a 545-value f32
  WDL descriptor (concatenated outer 17x17 and inner 16x16 anchors).
* ``mesh/v1/<build>/<map>/<x>_<y>/{mcvt,mcnr,base_height}`` -- three per-tile
  Zarr v3 arrays with a leading chunk axis: ``mcvt`` f32[256,145] absolute
  yards, ``mcnr`` i8[256,145,3] in ADT grid frame with channel 2 up, and
  ``base_height`` f32[256].
* ``mesh/v1/<build>/<map>/<x>_<y>/index`` -- a JSON KV record (the same
  publication pattern as ``wdl_store.record.json``) holding the 256 chunk
  content hashes, source identity and the explicit ``normal_frame``.

The per-tile layout is deliberate.  The first implementation stored 768 separate
Zarr arrays per tile (one per chunk per array) and wrote 12.2 GB for five tiles:
OCDBT charges per-array metadata and copy-on-write node rewrites, so 772 arrays
per tile cost ~2.4 GB/tile for ~1.4 MB of payload.  A chunk axis removes 768 of
those arrays per tile; the measured overhead is recorded in
``specs/314-wdl-heightmap-refiner/evidence/mesh-catalog-2026-12-11.md``.

Full donor rows (``height_257``, ``normal_xyz``, ``normal_mask``) are also
stored under ``mesh/v1/<build>/<map>/<x>_<y>/full/<name>`` so that ``read`` can
return arrays byte-identical to the source Zarr row, including the 33,024
mixed-parity cells that are not native MCNK vertices.

Every stored object carries ``normal_frame``: ``alpha-xzy`` for 0.5.3 v50.1
(raw MCNR bytes are X,Z,Y with up=b1) or ``standard-xyz`` for Wrath v16 (raw
bytes are X,Y,Z with up=b2).  Stored ``mcnr`` is always normalised to the grid
frame with channel 2 up; the attribute records how to map it back to raw bytes.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorstore as ts

from harvester.v60.wdl_store import TileKey, WdlStore

GRID = 257
CHUNK_COUNT = 256
RECORDS_PER_CHUNK = 145
DESCRIPTOR_LEN = 545
NORMAL_FRAMES = frozenset(("alpha-xzy", "standard-xyz"))
NORMAL_FRAME_BY_BUILD = {
    "0_5_3_3368": "alpha-xzy",
    "3_3_5_12340": "standard-xyz",
}
CATALOG_SCHEMA = "wdl-mesh-catalog-v1"
INDEX_SCHEMA = "wdl-mesh-catalog-index-v1"
DEFAULT_CATALOG_ROOT = Path(__file__).resolve().parents[4] / "output/zarr/wdl-mesh-catalog.ocdbt"
_UNSAFE_COMPONENT = re.compile(r'[/\\<>:"|?*\x00-\x1f]')
_SHA256 = re.compile(r"[a-fA-F0-9]{64}")
_FULL_ARRAYS = ("height_257", "normal_xyz", "normal_mask")
_MESH_ARRAYS = ("mcvt", "mcnr", "base_height")
_WRITE_BATCH = 16


# ---------------------------------------------------------------------------
# Pure geometry / hashing helpers
# ---------------------------------------------------------------------------


def _component(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or value.endswith(".")
        or _UNSAFE_COMPONENT.search(value)
    ):
        raise ValueError(f"{name} must be a safe path component")
    return value


def _tile_parts(build: str, map_name: str, x: int, y: int) -> tuple[str, str, int, int]:
    _component(build, "build")
    map_name = _component(map_name, "map").casefold()
    for name, value in (("x", x), ("y", y)):
        if isinstance(value, (bool, np.bool_)) or not hasattr(value, "__index__"):
            raise ValueError(f"tile {name} must be an integer in 0..63")
        coordinate = int(value)
        if not 0 <= coordinate < 64:
            raise ValueError(f"tile {name} must be an integer in 0..63")
        if name == "x":
            x = coordinate
        else:
            y = coordinate
    return build, map_name, x, y


def mesh_prefix(build: str, map_name: str, x: int, y: int) -> str:
    build, map_name, x, y = _tile_parts(build, map_name, x, y)
    return f"mesh/v1/{build}/{map_name}/{x}_{y}"


def mesh_array_key(build: str, map_name: str, x: int, y: int, name: str) -> str:
    """Per-tile array key; the chunk axis is the leading dimension."""
    if name not in _MESH_ARRAYS:
        raise ValueError(f"unknown mesh array {name!r}")
    return f"{mesh_prefix(build, map_name, x, y)}/{name}"


def index_key(build: str, map_name: str, x: int, y: int) -> str:
    return f"{mesh_prefix(build, map_name, x, y)}/index"


def full_key(build: str, map_name: str, x: int, y: int, name: str) -> str:
    if name not in _FULL_ARRAYS:
        raise ValueError(f"unknown full array {name!r}")
    return f"{mesh_prefix(build, map_name, x, y)}/full/{name}"


def descriptor_prefix(
    lane: str, build: str, map_name: str, x: int, y: int, digest: str
) -> str:
    _component(lane, "lane")
    if not _SHA256.fullmatch(digest):
        raise ValueError("descriptor digest must be a SHA-256 hex digest")
    build, map_name, x, y = _tile_parts(build, map_name, x, y)
    return f"wdl/v1/{lane}/{build}/{map_name}/{x}_{y}/{digest.lower()}"


def packed_local(index: int) -> tuple[int, int]:
    """Inverse of the 9/8 alternating packed MCVT row walk (relationship map §1.2)."""
    if not 0 <= index < RECORDS_PER_CHUNK:
        raise ValueError(f"packed index must be in 0..{RECORDS_PER_CHUNK - 1}")
    remaining = int(index)
    for ly in range(17):
        width = 9 if ly % 2 == 0 else 8
        if remaining < width:
            return 2 * remaining + (ly % 2), ly
        remaining -= width
    raise AssertionError("unreachable packed index")


def chunk_vertices(chunk_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense (gx, gy) coordinates of the 145 packed records of one MCNK chunk."""
    if not 0 <= chunk_index < CHUNK_COUNT:
        raise ValueError(f"chunk_index must be in 0..{CHUNK_COUNT - 1}")
    cx, cy = chunk_index % 16, chunk_index // 16
    local = np.asarray([packed_local(v) for v in range(RECORDS_PER_CHUNK)], dtype=np.int64)
    return 16 * cx + local[:, 0], 16 * cy + local[:, 1]


def descriptor_from_arrays(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    outer = np.asarray(outer)
    inner = np.asarray(inner)
    if outer.shape != (17, 17) or inner.shape != (16, 16):
        raise ValueError(f"expected WDL shapes (17,17)/(16,16), got {outer.shape}/{inner.shape}")
    return np.ascontiguousarray(
        np.concatenate((outer.reshape(-1), inner.reshape(-1))), dtype="<f4"
    )


def descriptor_from_height(height: np.ndarray) -> np.ndarray:
    """Verified inverse: outer = H[::16,::16], inner = H[8::16,8::16]."""
    field = np.asarray(height)
    if field.shape != (GRID, GRID):
        raise ValueError(f"expected height shape {(GRID, GRID)}, got {field.shape}")
    return descriptor_from_arrays(field[::16, ::16], field[8::16, 8::16])


def descriptor_digest(descriptor: np.ndarray) -> str:
    values = np.asarray(descriptor, dtype="<f4")
    if values.shape != (DESCRIPTOR_LEN,):
        raise ValueError(f"expected {DESCRIPTOR_LEN} descriptor values, got {values.shape}")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _sha256(parts: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def chunk_content_hash(mcvt: np.ndarray, mcnr: np.ndarray, base_height: float) -> str:
    return _sha256(
        (
            b"wdl-mesh-chunk-v1\0",
            np.ascontiguousarray(mcvt, dtype="<f4").tobytes(),
            np.ascontiguousarray(mcnr, dtype="<i1").tobytes(),
            np.asarray(base_height, dtype="<f4").tobytes(),
        )
    )


def tile_content_hash(
    descriptor: np.ndarray,
    height: np.ndarray,
    normal: np.ndarray,
    mask: np.ndarray,
    source_index_sha256: str,
    normal_frame: str,
) -> str:
    return _sha256(
        (
            CATALOG_SCHEMA.encode("utf-8"),
            b"\0",
            np.ascontiguousarray(descriptor, dtype="<f4").tobytes(),
            np.ascontiguousarray(height, dtype="<f4").tobytes(),
            np.ascontiguousarray(normal, dtype="<f4").tobytes(),
            np.ascontiguousarray(mask, dtype=bool).tobytes(),
            source_index_sha256.encode("utf-8"),
            normal_frame.encode("utf-8"),
        )
    )


def extract_chunk(
    height: np.ndarray, normal: np.ndarray, mask: np.ndarray, chunk_index: int
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """Pack one chunk from a donor row into absolute MCVT and grid-frame MCNR."""
    gx, gy = chunk_vertices(chunk_index)
    field = np.asarray(height)
    normals = np.asarray(normal)
    valid = np.asarray(mask, dtype=bool)
    if field.shape != (GRID, GRID) or normals.shape != (GRID, GRID, 3) or valid.shape != (GRID, GRID):
        raise ValueError("donor row arrays must be 257x257 / 257x257x3 / 257x257")
    mcvt = np.ascontiguousarray(field[gy, gx], dtype="<f4")
    if not np.isfinite(mcvt).all():
        raise ValueError(f"chunk {chunk_index}: non-finite donor heights at native vertices")
    source = normals[gy, gx]
    usable = valid[gy, gx] & np.isfinite(source).all(axis=1)
    scaled = np.rint(np.where(usable[:, None], source * 127.0, 0.0))
    mcnr = np.ascontiguousarray(np.clip(scaled, -127, 127), dtype="<i1")
    # Donor height_257 is already absolute world Z; no MCNK datum offset exists.
    return mcvt, mcnr, np.float32(0.0)


def centered_mae(query: np.ndarray, candidate: np.ndarray) -> tuple[float, float, float]:
    """Return (centered MAE, absolute MAE, candidate-minus-query offset) in yards."""
    q = np.asarray(query, dtype=np.float64)
    c = np.asarray(candidate, dtype=np.float64)
    if q.shape != (DESCRIPTOR_LEN,) or c.shape != (DESCRIPTOR_LEN,):
        raise ValueError("rank expects 545-value descriptors")
    if not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError("rank descriptors must be finite")
    offset = float(c.mean() - q.mean())
    return float(np.abs((c - c.mean()) - (q - q.mean())).mean()), float(np.abs(c - q).mean()), offset


# ---------------------------------------------------------------------------
# TensorStore catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IngestResult:
    written: int
    unchanged: int
    total: int
    tile_sha256: str
    descriptor_key: str
    elapsed_ms: float


class MeshCatalog:
    """A local OCDBT database of Zarr v3 descriptor, mesh and full-row arrays."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self._kvspec = {
            "driver": "ocdbt",
            "base": {"driver": "file", "path": self.root.as_posix() + "/"},
        }
        self._db = ts.KvStore.open(self._kvspec).result()

    def _array_spec(
        self,
        key: str,
        values: np.ndarray,
        attributes: dict,
        *,
        transaction: ts.Transaction | None = None,
    ) -> ts.Future:
        values = np.ascontiguousarray(values)
        spec = {
            "driver": "zarr3",
            "kvstore": {**self._kvspec, "path": key + "/"},
            "fill_missing_data_reads": False,
            "store_data_equal_to_fill_value": True,
            "metadata": {
                "shape": list(values.shape),
                "data_type": values.dtype.name,
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": list(values.shape)},
                },
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "attributes": attributes,
            },
        }
        return ts.open(
            spec,
            transaction=transaction,
            open=True,
            create=True,
            read=True,
            write=True,
        )

    def read_array(self, key: str) -> np.ndarray:
        spec = {
            "driver": "zarr3",
            "kvstore": {**self._kvspec, "path": key + "/"},
            "fill_missing_data_reads": False,
        }
        return np.asarray(ts.open(spec, open=True, read=True).result().read().result())

    def read_attributes(self, key: str) -> dict:
        result = self._db.read(key + "/zarr.json").result()
        if result.state == "missing":
            raise KeyError(key)
        return json.loads(result.value).get("attributes", {})

    def read_record(self, key: str) -> dict | None:
        result = self._db.read(key).result()
        if result.state == "missing":
            return None
        return json.loads(result.value)

    def list_keys(self, prefix: str | None = None) -> list[str]:
        keys = [key.decode("utf-8") for key in self._db.list().result()]
        if prefix is not None:
            keys = [key for key in keys if key.startswith(prefix)]
        return sorted(keys)

    def descriptors(self) -> Iterator[tuple[str, np.ndarray, dict]]:
        """Yield (key, values, attributes) for every published descriptor."""
        for key in self.list_keys("wdl/v1/"):
            if not key.endswith("/descriptor/zarr.json"):
                continue
            array_key = key[: -len("/zarr.json")]
            yield array_key, self.read_array(array_key), self.read_attributes(array_key)

    def indices(self) -> Iterator[tuple[str, dict]]:
        for key in self.list_keys("mesh/v1/"):
            if key.endswith("/index"):
                yield key, self.read_record(key)  # type: ignore[misc]

    def ingest_tile(
        self,
        *,
        build: str,
        map_name: str,
        x: int,
        y: int,
        descriptor: np.ndarray,
        descriptor_key: str,
        descriptor_attributes: dict,
        height: np.ndarray,
        normal: np.ndarray,
        mask: np.ndarray,
        source_row: int,
        source_store: str,
        source_index_sha256: str,
        normal_frame: str,
    ) -> IngestResult:
        """Publish one tile atomically; replay of identical sources writes nothing."""
        if normal_frame not in NORMAL_FRAMES:
            raise ValueError(f"unknown normal_frame {normal_frame!r}")
        descriptor = np.ascontiguousarray(descriptor, dtype="<f4")
        if descriptor.shape != (DESCRIPTOR_LEN,):
            raise ValueError(f"expected {DESCRIPTOR_LEN} descriptor values, got {descriptor.shape}")
        prefix = mesh_prefix(build, map_name, x, y)
        record_key = index_key(build, map_name, x, y)
        tile_hash = tile_content_hash(
            descriptor, height, normal, mask, source_index_sha256, normal_frame
        )
        start = perf_counter()
        existing = self._db.read(record_key).result()
        if existing.state == "value":
            record = json.loads(existing.value)
            if record.get("tile_sha256") == tile_hash:
                return IngestResult(0, 1, 1, tile_hash, descriptor_key, (perf_counter() - start) * 1000)
            raise ValueError(f"conflicting mesh payload for {record_key}")

        common = {
            "build": build,
            "map": map_name,
            "x": x,
            "y": y,
            "source_row": source_row,
            "normal_frame": normal_frame,
            "source_index_sha256": source_index_sha256,
        }
        payloads: list[tuple[str, np.ndarray, dict]] = [
            (descriptor_key, descriptor, descriptor_attributes)
        ]
        # One array per tile with the chunk axis leading: 3 arrays instead of 768.
        mcvt = np.empty((CHUNK_COUNT, RECORDS_PER_CHUNK), dtype="<f4")
        mcnr = np.empty((CHUNK_COUNT, RECORDS_PER_CHUNK, 3), dtype="<i1")
        base = np.empty((CHUNK_COUNT,), dtype="<f4")
        chunk_hashes: list[str] = []
        for chunk in range(CHUNK_COUNT):
            chunk_mcvt, chunk_mcnr, chunk_base = extract_chunk(height, normal, mask, chunk)
            mcvt[chunk] = chunk_mcvt
            mcnr[chunk] = chunk_mcnr
            base[chunk] = chunk_base
            chunk_hashes.append(chunk_content_hash(chunk_mcvt, chunk_mcnr, chunk_base))
        mesh_attrs = {
            **common,
            "chunk_count": CHUNK_COUNT,
            "records_per_chunk": RECORDS_PER_CHUNK,
            "layout": "per-tile-chunk-axis",
        }
        payloads.append(
            (
                mesh_array_key(build, map_name, x, y, "mcvt"),
                mcvt,
                {**mesh_attrs, "units": "absolute world yards"},
            )
        )
        payloads.append(
            (
                mesh_array_key(build, map_name, x, y, "mcnr"),
                mcnr,
                {**mesh_attrs, "frame": "grid ch2 up", "raw_source_frame": normal_frame},
            )
        )
        payloads.append((mesh_array_key(build, map_name, x, y, "base_height"), base, mesh_attrs))
        for name, values in (
            ("height_257", np.ascontiguousarray(height, dtype="<f4")),
            ("normal_xyz", np.ascontiguousarray(normal, dtype="<f4")),
            ("normal_mask", np.ascontiguousarray(mask, dtype=bool)),
        ):
            payloads.append(
                (
                    full_key(build, map_name, x, y, name),
                    values,
                    {
                        **common,
                        "content_hash": _sha256((CATALOG_SCHEMA.encode(), values.tobytes())),
                    },
                )
            )

        record = {
            "schema": INDEX_SCHEMA,
            **common,
            "source_store": source_store,
            "descriptor_key": descriptor_key,
            "descriptor_digest": descriptor_digest(descriptor),
            "tile_sha256": tile_hash,
            "layout": "per-tile-chunk-axis",
            "chunk_count": CHUNK_COUNT,
            "records_per_chunk": RECORDS_PER_CHUNK,
            "array_shapes": {
                "mcvt": [CHUNK_COUNT, RECORDS_PER_CHUNK],
                "mcnr": [CHUNK_COUNT, RECORDS_PER_CHUNK, 3],
                "base_height": [CHUNK_COUNT],
            },
            "chunk_hashes": chunk_hashes,
            "full_arrays": list(_FULL_ARRAYS),
        }
        encoded = json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")
        # Seven arrays per tile no longer deadlock OCDBT, but keep the batched
        # writer so the index record stays the CAS-guarded publication barrier.
        for offset in range(0, len(payloads), _WRITE_BATCH):
            batch = payloads[offset : offset + _WRITE_BATCH]
            opens = [self._array_spec(key, values, attrs) for key, values, attrs in batch]
            writes = [
                handle.result().write(values)
                for handle, (_, values, _) in zip(opens, batch, strict=True)
            ]
            for write in writes:
                write.result()
        try:
            self._db.write(record_key, encoded, if_equal=existing.stamp.generation).result()
        except ValueError as exc:
            # A concurrent identical writer may have published first.
            published = self.read_record(record_key)
            if published is None or published.get("tile_sha256") != tile_hash:
                raise
        return IngestResult(1, 0, 1, tile_hash, descriptor_key, (perf_counter() - start) * 1000)


# ---------------------------------------------------------------------------
# Donor resolution and ingest driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DonorRow:
    build: str
    map_name: str
    x: int
    y: int
    row: int
    store: Path
    index_sha256: str
    normal_frame: str


def _row_build(record: dict, build_column: str | None, store_build: str | None) -> str | None:
    value = record.get(build_column) if build_column else None
    if value in (None, "alpha", "standard"):
        return store_build
    return str(value)


def donor_rows(
    manifest_path: Path, *, limit: int | None = None, builds: set[str] | None = None
) -> tuple[list[DonorRow], list[dict]]:
    """Resolve donor rows through index.parquet, recording unavailable stores."""
    import pyarrow.parquet as pq
    import zarr

    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "wdl-height-benchmark-v1" or not manifest.get("donors"):
        raise ValueError("expected a wdl-height-benchmark-v1 manifest with donor entries")
    rows: list[DonorRow] = []
    gaps: list[dict] = []
    for donor in manifest["donors"]:
        path = (manifest_path.parent / donor["store"]).resolve()
        build = str(donor["build"])
        map_name = str(donor["map"])
        normal_frame = NORMAL_FRAME_BY_BUILD.get(build, "standard-xyz")
        if builds is not None and build not in builds:
            continue
        if not path.exists():
            gaps.append({"build": build, "map": map_name, "store": str(path), "reason": "store missing"})
            continue
        try:
            group = zarr.open_group(str(path), mode="r")
            index_path = path / "index.parquet"
            index_digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
            expected = donor.get("index_sha256")
            if expected and index_digest != expected:
                raise ValueError(f"donor index fingerprint changed: {path}")
            parquet = pq.ParquetFile(index_path)
            build_column = next(
                (name for name in ("build_id", "build") if name in parquet.schema_arrow.names), None
            )
            columns = ["map", "tile_x", "tile_y"]
            if build_column:
                columns.append(build_column)
            records = parquet.read(columns=columns).to_pylist()
            store_build = group.attrs.get("build_id")
            selected: list[tuple[int, int, int]] = []
            for row, record in enumerate(records):
                if str(record["map"]).casefold() != map_name.casefold():
                    continue
                if _row_build(record, build_column, store_build) != build:
                    continue
                selected.append((int(record["tile_x"]), int(record["tile_y"]), row))
            selected.sort()
            if limit is not None:
                selected = selected[:limit]
            for x, y, row in selected:
                rows.append(
                    DonorRow(build, map_name, x, y, row, path, index_digest, normal_frame)
                )
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            gaps.append(
                {"build": build, "map": map_name, "store": str(path), "reason": f"{type(exc).__name__}: {exc}"}
            )
    return rows, gaps


def _descriptor_for_row(
    wdl: WdlStore, row: DonorRow, height: np.ndarray
) -> tuple[np.ndarray, str, str | None]:
    try:
        tile = wdl.get(TileKey(row.build, row.map_name, row.x, row.y))
    except KeyError:
        return descriptor_from_height(height), "donor-anchors", None
    return descriptor_from_arrays(tile.outer, tile.inner), "wdl-store", tile.digest


def ingest(
    manifest_path: Path,
    catalog: MeshCatalog,
    wdl: WdlStore,
    *,
    limit: int | None = None,
    builds: set[str] | None = None,
) -> dict:
    """Ingest declared donor rows into the catalog; unavailable stores are gaps, not failures."""
    import zarr

    start = perf_counter()
    rows, gaps = donor_rows(manifest_path, limit=limit, builds=builds)
    written = unchanged = 0
    ingested: list[dict] = []
    groups: dict[Path, object] = {}
    try:
        for row in rows:
            group = groups.get(row.store)
            if group is None:
                group = zarr.open_group(str(row.store), mode="r")
                groups[row.store] = group
            height = np.asarray(group["height_257"][row.row], dtype="<f4")
            normal = np.asarray(group["normal_xyz"][row.row], dtype="<f4")
            mask = np.asarray(group["normal_mask"][row.row], dtype=bool)
            descriptor, source, wdl_digest = _descriptor_for_row(wdl, row, height)
            digest = descriptor_digest(descriptor)
            lane = "native"
            key = f"{descriptor_prefix(lane, row.build, row.map_name, row.x, row.y, digest)}/descriptor"
            attrs = {
                "schema": CATALOG_SCHEMA,
                "build": row.build,
                "map": row.map_name,
                "x": row.x,
                "y": row.y,
                "lane": lane,
                "source_sha256": wdl_digest or row.index_sha256,
                "normal_frame": row.normal_frame,
                "index_sha256": row.index_sha256,
                "descriptor_source": source,
                "wdl_digest": wdl_digest,
            }
            result = catalog.ingest_tile(
                build=row.build,
                map_name=row.map_name,
                x=row.x,
                y=row.y,
                descriptor=descriptor,
                descriptor_key=key,
                descriptor_attributes=attrs,
                height=height,
                normal=normal,
                mask=mask,
                source_row=row.row,
                source_store=row.store.as_posix(),
                source_index_sha256=row.index_sha256,
                normal_frame=row.normal_frame,
            )
            written += result.written
            unchanged += result.unchanged
            ingested.append(
                {
                    "tile": f"{row.build}/{row.map_name}/{row.x}_{row.y}",
                    "source_row": row.row,
                    "descriptor_source": source,
                    "normal_frame": row.normal_frame,
                    "written": result.written,
                    "tile_sha256": result.tile_sha256,
                    "elapsed_ms": round(result.elapsed_ms, 3),
                }
            )
    finally:
        groups.clear()
    return {
        "schema": "wdl-mesh-catalog-ingest-v1",
        "catalog": str(catalog.root),
        "declared_rows": len(rows),
        "written": written,
        "unchanged": unchanged,
        "unavailable_donors": gaps,
        "tiles": ingested,
        "elapsed_ms": round((perf_counter() - start) * 1000, 3),
    }


# ---------------------------------------------------------------------------
# Rank / read / verify
# ---------------------------------------------------------------------------


def descriptor_key_for_tile(
    catalog: MeshCatalog, build: str, map_name: str, x: int, y: int
) -> str:
    """Find the published descriptor key for a tile identity."""
    _, map_name, x, y = _tile_parts(build, map_name, x, y)
    matches = [
        key
        for key, _, attrs in catalog.descriptors()
        if str(attrs.get("build")) == build
        and str(attrs.get("map")).casefold() == map_name
        and int(attrs.get("x", -1)) == x
        and int(attrs.get("y", -1)) == y
    ]
    if len(matches) != 1:
        raise KeyError(f"expected one descriptor for {build}/{map_name}/{x}_{y}, found {len(matches)}")
    return matches[0]


def rank(
    catalog: MeshCatalog,
    query: np.ndarray,
    *,
    query_key: str | None = None,
    top: int = 10,
    tie_epsilon: float = 0.01,
    exclude_self: bool = True,
) -> dict:
    """Rank catalog descriptors by vertically-centered MAE; expose near-ties."""
    values = np.asarray(query, dtype="<f4")
    if values.shape != (DESCRIPTOR_LEN,):
        raise ValueError(f"query must have {DESCRIPTOR_LEN} values, got {values.shape}")
    start = perf_counter()
    results: list[dict] = []
    identity: dict | None = None
    for key, candidate, attrs in catalog.descriptors():
        if query_key is not None and key == query_key:
            identity = {"key": key, "normal_frame": attrs.get("normal_frame")}
            if exclude_self:
                continue
        centered, absolute, offset = centered_mae(values, candidate)
        results.append(
            {
                "key": key,
                "centered_mae_yd": centered,
                "absolute_mae_yd": absolute,
                "offset_yd": offset,
                "normal_frame": attrs.get("normal_frame"),
            }
        )
    results.sort(key=lambda item: (item["centered_mae_yd"], item["key"]))
    best = results[0]["centered_mae_yd"] if results else None
    ambiguous = [item for item in results if best is not None and item["centered_mae_yd"] <= best + tie_epsilon]
    return {
        "schema": "wdl-mesh-catalog-rank-v1",
        "query_digest": descriptor_digest(values),
        "query_key": query_key,
        "query_identity": identity,
        "excluded_self": exclude_self and identity is not None,
        "candidate_count": len(results),
        "tie_epsilon_yd": tie_epsilon,
        "best_centered_mae_yd": best,
        "ambiguous_count": len(ambiguous),
        "ambiguous": ambiguous[:top],
        "top": results[:top],
        "elapsed_ms": round((perf_counter() - start) * 1000, 3),
    }


def read_tile(
    catalog: MeshCatalog,
    build: str,
    map_name: str,
    x: int,
    y: int,
    *,
    chunk_index: int = 0,
    manifest_path: Path | None = None,
) -> dict:
    """Read full arrays and one chunk row; compare byte-for-byte with the source row."""
    import pyarrow.parquet as pq
    import zarr

    prefix = mesh_prefix(build, map_name, x, y)
    record = catalog.read_record(index_key(build, map_name, x, y))
    if record is None:
        raise KeyError(prefix)
    if not 0 <= chunk_index < CHUNK_COUNT:
        raise ValueError(f"chunk_index must be in 0..{CHUNK_COUNT - 1}")
    start = perf_counter()
    arrays = {name: catalog.read_array(full_key(build, map_name, x, y, name)) for name in _FULL_ARRAYS}
    mcvt_tile = catalog.read_array(mesh_array_key(build, map_name, x, y, "mcvt"))
    mcnr_tile = catalog.read_array(mesh_array_key(build, map_name, x, y, "mcnr"))
    base_tile = catalog.read_array(mesh_array_key(build, map_name, x, y, "base_height"))
    mcvt = mcvt_tile[chunk_index]
    mcnr = mcnr_tile[chunk_index]
    base = base_tile[chunk_index]
    attrs = catalog.read_attributes(mesh_array_key(build, map_name, x, y, "mcvt"))
    report: dict = {
        "schema": "wdl-mesh-catalog-read-v1",
        "tile": prefix,
        "source_row": record["source_row"],
        "normal_frame": record["normal_frame"],
        "source_index_sha256": record["source_index_sha256"],
        "shapes": {name: list(value.shape) for name, value in arrays.items()},
        "tile_array_shapes": {
            "mcvt": list(mcvt_tile.shape),
            "mcnr": list(mcnr_tile.shape),
            "base_height": list(base_tile.shape),
        },
        "chunk_index": chunk_index,
        "mcvt_shape": list(mcvt.shape),
        "mcnr_shape": list(mcnr.shape),
        "base_height": float(base),
        "chunk_content_hash": record["chunk_hashes"][chunk_index],
        "source_comparison": None,
    }
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        donor = next(
            (
                item
                for item in manifest.get("donors", [])
                if str(item["build"]) == build and str(item["map"]).casefold() == map_name.casefold()
            ),
            None,
        )
        if donor is None:
            raise ValueError(f"manifest has no donor for {build}/{map_name}")
        path = (Path(manifest_path).resolve().parent / donor["store"]).resolve()
        group = zarr.open_group(str(path), mode="r")
        parquet = pq.ParquetFile(path / "index.parquet")
        build_column = next(
            (name for name in ("build_id", "build") if name in parquet.schema_arrow.names), None
        )
        columns = ["map", "tile_x", "tile_y"]
        if build_column:
            columns.append(build_column)
        records = parquet.read(columns=columns).to_pylist()
        store_build = group.attrs.get("build_id")
        matches = [
            i
            for i, item in enumerate(records)
            if str(item["map"]).casefold() == map_name.casefold()
            and int(item["tile_x"]) == x
            and int(item["tile_y"]) == y
            and _row_build(item, build_column, store_build) == build
        ]
        if len(matches) != 1:
            raise ValueError(f"{prefix}: expected one source row, found {len(matches)}")
        row = matches[0]
        comparison = {}
        for name in _FULL_ARRAYS:
            source = np.asarray(group[name][row])
            stored = arrays[name]
            comparison[name] = {
                "source_row": row,
                "byte_identical": bool(
                    source.shape == stored.shape
                    and source.dtype == stored.dtype
                    and source.tobytes() == stored.tobytes()
                ),
                "source_sha256": _sha256((source.tobytes(),)),
                "stored_sha256": _sha256((stored.tobytes(),)),
            }
        gx, gy = chunk_vertices(chunk_index)
        expected_mcvt = np.asarray(group["height_257"][row], dtype="<f4")[gy, gx]
        expected_normal = np.asarray(group["normal_xyz"][row], dtype="<f4")[gy, gx]
        expected_mask = np.asarray(group["normal_mask"][row], dtype=bool)[gy, gx]
        expected_mcnr = np.ascontiguousarray(
            np.clip(
                np.rint(
                    np.where(expected_mask[:, None], expected_normal * 127.0, 0.0)
                ),
                -127,
                127,
            ),
            dtype="<i1",
        )
        comparison["chunk_mcvt_byte_identical"] = bool(mcvt.tobytes() == expected_mcvt.tobytes())
        comparison["chunk_mcnr_byte_identical"] = bool(mcnr.tobytes() == expected_mcnr.tobytes())
        report["source_comparison"] = comparison
    report["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
    return report


def verify(catalog: MeshCatalog, *, samples: int = 3) -> dict:
    """Report catalog counts, key samples, normal frames and replay determinism."""
    start = perf_counter()
    keys = catalog.list_keys("mesh/v1/")
    descriptor_keys = [
        key[: -len("/zarr.json")]
        for key in catalog.list_keys("wdl/v1/")
        if key.endswith("/descriptor/zarr.json")
    ]
    indices = [key for key in keys if key.endswith("/index")]
    mcvt_keys = [key for key in keys if key.endswith("/mcvt/zarr.json")]
    mcnr_keys = [key for key in keys if key.endswith("/mcnr/zarr.json")]
    base_keys = [key for key in keys if key.endswith("/base_height/zarr.json")]
    full_keys = [key for key in keys if "/full/" in key and key.endswith("/zarr.json")]
    frames: dict[str, int] = {}
    for key in mcvt_keys[:samples]:
        frame = str(catalog.read_attributes(key[: -len("/zarr.json")]).get("normal_frame"))
        frames[frame] = frames.get(frame, 0) + 1
    replay = {"descriptor": None, "chunk": None, "rank": None}
    if descriptor_keys:
        first = descriptor_keys[0]
        replay["descriptor"] = bool(
            catalog.read_array(first).tobytes() == catalog.read_array(first).tobytes()
        )
    if mcvt_keys:
        first = mcvt_keys[0][: -len("/zarr.json")]
        replay["chunk"] = bool(
            catalog.read_array(first).tobytes() == catalog.read_array(first).tobytes()
        )
    if descriptor_keys:
        query = catalog.read_array(descriptor_keys[0])
        first = rank(catalog, query, query_key=descriptor_keys[0], top=3)
        second = rank(catalog, query, query_key=descriptor_keys[0], top=3)
        replay["rank"] = [item["key"] for item in first["top"]] == [
            item["key"] for item in second["top"]
        ]
    return {
        "schema": "wdl-mesh-catalog-verify-v1",
        "catalog": str(catalog.root),
        "counts": {
            "descriptors": len(descriptor_keys),
            "indices": len(indices),
            "mcvt_tiles": len(mcvt_keys),
            "mcnr_tiles": len(mcnr_keys),
            "base_height_tiles": len(base_keys),
            "chunks": len(mcvt_keys) * CHUNK_COUNT,
            "full_arrays": len(full_keys),
        },
        "key_samples": {
            "descriptors": descriptor_keys[:samples],
            "indices": indices[:samples],
            "mesh_arrays": [key[: -len("/zarr.json")] for key in mcvt_keys[:samples]],
        },
        "normal_frame_samples": frames,
        "replay_determinism": replay,
        "elapsed_ms": round((perf_counter() - start) * 1000, 3),
    }
