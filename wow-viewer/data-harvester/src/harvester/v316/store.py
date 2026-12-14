"""TensorStore Zarr v3 archive writer (Spec 316 T006/T013).

Zarr v3 chunks are written with the ``zstd`` codec at level 3 by default
(operator directive 2026-12-13: a fast modern codec, not gzip and not
uncompressed). ``compression="gzip"`` writes the legacy level-4 form and
``compression=None`` writes only the ``bytes`` codec; both remain accepted for
backward compatibility. The Python plain-file reader and the C#
``DonorZarrArray`` read all three forms.

Layout (research R1/R2/R3)::

    <archive>/
    ├── zarr.json                     # root attrs: schema_version, archive_id
    ├── catalog.parquet               # one row per stored signal object
    ├── revisions.parquet             # one row per revision
    └── revisions/<rev_id>/
        ├── zarr.json                 # attrs: build_id, revision, state, ...
        ├── signals/<map>/<kind>      # dense [64,64,...] arrays, chunk [1,1,...]
        ├── signals/<map>/present_<kind>
        ├── raw/                      # raw custody blobs (later phase)
        ├── index/                    # per-map metadata rows (later phase)
        └── manifest/                 # runs / latest / COMPLETE

A revision is written in ``state=staging``. ``finalize`` writes ``COMPLETE.json``
and flips the state; ingest never publishes a revision as complete.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import tensorstore as ts

from .contracts import (
    ARCHIVE_DIRNAME,
    SCHEMA_VERSION,
    CatalogRow,
    EraProfile,
    RevisionCounters,
    RevisionState,
    SignalForm,
    SignalSpec,
    get_signal_spec,
    resolve_era_profile,
    validate_build_id,
    validate_component,
)
from .stream import Frame
from .verify import VerificationResult, summarize_verification, verify_frame

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

#: Zarr v3 chunk compression. Operator directive 2026-12-13: zstd level 3 is
#: the default — a fast modern codec, neither gzip nor uncompressed. The
#: legacy gzip level-4 and no-codec forms remain accepted for backward
#: compatibility; both readers decode all three.
COMPRESSION_CODEC = "zstd"
COMPRESSION_LEVEL = 3
LEGACY_GZIP_CODEC = "gzip"
LEGACY_GZIP_LEVEL = 4
SUPPORTED_COMPRESSION = (None, COMPRESSION_CODEC, LEGACY_GZIP_CODEC)


class ArchiveContainmentError(ValueError):
    """The archive root is outside the allowed roots (exit code 2)."""


class RevisionStateError(RuntimeError):
    """The revision is not writable (complete/failed) or does not exist."""


def _ulid() -> str:
    """A 26-character Crockford-base32 ULID (48-bit time + 80-bit randomness)."""
    timestamp = int(time.time() * 1000) & ((1 << 48) - 1)
    randomness = secrets.randbits(80)
    value = (timestamp << 80) | randomness
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


CATALOG_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("rev_id", pa.string()),
        ("map", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("chunk", pa.int32()),
        ("kind", pa.string()),
        ("dtype", pa.string()),
        ("shape", pa.list_(pa.int32())),
        ("payload_sha256", pa.string()),
        ("source_path", pa.string()),
        ("source_sha256", pa.string()),
        ("era_profile", pa.string()),
        ("derivation", pa.string()),
        ("ingest_run_id", pa.string()),
        ("present", pa.bool_()),
        ("area_id", pa.int32()),
        ("mcnk_flags", pa.int32()),
        ("liquid_type", pa.int32()),
        ("absent_reason", pa.string()),
    ]
)

REVISION_SCHEMA = pa.schema(
    [
        ("rev_id", pa.string()),
        ("build_id", pa.string()),
        ("revision", pa.int32()),
        ("patch_identity", pa.string()),
        ("client_root_fingerprint", pa.string()),
        ("harvest_run_id", pa.string()),
        ("state", pa.string()),
        ("started_utc", pa.string()),
        ("finished_utc", pa.string()),
        ("wall_clock_s", pa.float64()),
        ("map_count", pa.int32()),
        ("tile_count", pa.int32()),
        ("chunk_count", pa.int32()),
        ("signal_kinds", pa.list_(pa.string())),
        (
            "unavailable_signals",
            pa.list_(pa.struct([("kind", pa.string()), ("reason", pa.string())])),
        ),
        ("schema_version", pa.string()),
    ]
)


@dataclass
class WriteResult:
    status: str  # written | skipped | absent | failed
    reason: str = ""
    verification: VerificationResult | None = None
    dry_run: bool = False


@dataclass
class RevisionHandle:
    rev_id: str
    build_id: str
    revision: int
    path: Path
    state: RevisionState
    patch_identity: str
    source_fingerprint: str
    run_id: str
    started_utc: str
    counters: RevisionCounters = field(default_factory=RevisionCounters)
    rows: list[CatalogRow] = field(default_factory=list)
    existing: dict[tuple[str, int, int, int, str], str] = field(default_factory=dict)
    arrays: dict[tuple[str, str], Any] = field(default_factory=dict)
    presence: dict[tuple[str, str], Any] = field(default_factory=dict)
    dry_run: bool = False
    _started_monotonic: float = field(default_factory=time.monotonic)

    @property
    def signals_dir(self) -> Path:
        return self.path / "signals"


def _default_output_root() -> Path:
    # src/harvester/v316/store.py -> wow-viewer/
    return Path(__file__).resolve().parents[4] / "output"


class DonorArchiveStore:
    """Writes one revision of the donor archive."""

    def __init__(
        self,
        root: Path | str,
        *,
        allowed_roots: tuple[Path | str, ...] | None = None,
        dry_run: bool = False,
        compression: str | None = COMPRESSION_CODEC,
    ) -> None:
        if compression not in SUPPORTED_COMPRESSION:
            raise ValueError(
                f"unsupported compression {compression!r}; expected None, 'gzip' or 'zstd'"
            )
        self.compression = compression
        self.root = Path(root).resolve()
        self.dry_run = dry_run
        allowed = [Path(p).resolve() for p in (allowed_roots or ())]
        allowed.append(_default_output_root())
        if not any(self.root == base or self.root.is_relative_to(base) for base in allowed):
            raise ArchiveContainmentError(
                f"archive root {self.root} is outside the allowed roots "
                f"{[str(p) for p in allowed]}"
            )
        self._context = ts.Context()
        self._closed = False
        # TensorStore writes are issued asynchronously and drained in bounded
        # batches. A sequential .write().result() per frame costs ~10 ms each
        # and dominated ingest (33 s for 3,106 frames); frame decode is 0.04 s.
        self._pending_writes: list[Any] = []
        self._write_batch = 256

    # -- revision lifecycle -------------------------------------------------

    def open_revision(
        self,
        build_id: str,
        *,
        rev_id: str | None = None,
        patch_identity: str = "",
        source_fingerprint: str = "",
        run_id: str | None = None,
    ) -> RevisionHandle:
        validate_build_id(build_id)
        run_id = run_id or _ulid()
        if rev_id is not None:
            validate_component(rev_id, "rev_id")
            path = self.root / "revisions" / rev_id
            if not path.exists():
                raise RevisionStateError(f"revision {rev_id} does not exist at {path}")
            attrs = self._read_revision_attrs(path)
            if attrs.get("build_id") != build_id:
                raise RevisionStateError(
                    f"revision {rev_id} belongs to {attrs.get('build_id')!r}, not {build_id!r}"
                )
            state = RevisionState(attrs.get("state", "staging"))
            if state is not RevisionState.STAGING:
                raise RevisionStateError(
                    f"revision {rev_id} is {state.value}; only staging revisions are writable"
                )
            handle = RevisionHandle(
                rev_id=rev_id,
                build_id=build_id,
                revision=int(attrs.get("revision", 1)),
                path=path,
                state=state,
                patch_identity=str(attrs.get("patch_identity", patch_identity)),
                source_fingerprint=str(
                    attrs.get("client_root_fingerprint", source_fingerprint)
                ),
                run_id=run_id,
                started_utc=str(attrs.get("started_utc", _utc_now())),
                dry_run=self.dry_run,
            )
            rows, existing, counters = self._load_revision_state(rev_id)
            handle.rows = rows
            handle.existing = existing
            handle.counters = counters
            return handle

        revision = self._next_revision_number(build_id)
        rev_id = _ulid()
        path = self.root / "revisions" / rev_id
        handle = RevisionHandle(
            rev_id=rev_id,
            build_id=build_id,
            revision=revision,
            path=path,
            state=RevisionState.STAGING,
            patch_identity=patch_identity,
            source_fingerprint=source_fingerprint,
            run_id=run_id,
            started_utc=_utc_now(),
            dry_run=self.dry_run,
        )
        if not self.dry_run:
            self._ensure_root()
            (path / "signals").mkdir(parents=True, exist_ok=True)
            (path / "raw").mkdir(parents=True, exist_ok=True)
            (path / "index").mkdir(parents=True, exist_ok=True)
            (path / "manifest").mkdir(parents=True, exist_ok=True)
            _atomic_write_json(
                path / "zarr.json",
                {
                    "zarr_format": 3,
                    "node_type": "group",
                    "attributes": {
                        "schema_version": SCHEMA_VERSION,
                        "build_id": build_id,
                        "revision": revision,
                        "patch_identity": patch_identity,
                        "client_root_fingerprint": source_fingerprint,
                        "harvest_run_id": run_id,
                        "state": RevisionState.STAGING.value,
                        "started_utc": handle.started_utc,
                    },
                },
            )
        return handle

    def _ensure_root(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        root_meta = self.root / "zarr.json"
        if not root_meta.exists():
            _atomic_write_json(
                root_meta,
                {
                    "zarr_format": 3,
                    "node_type": "group",
                    "attributes": {
                        "schema_version": SCHEMA_VERSION,
                        "archive_id": _ulid(),
                    },
                },
            )

    def _read_revision_attrs(self, path: Path) -> dict[str, Any]:
        meta_path = path / "zarr.json"
        if not meta_path.exists():
            raise RevisionStateError(f"revision metadata missing at {meta_path}")
        with meta_path.open("r", encoding="utf-8") as handle:
            return dict(json.load(handle).get("attributes") or {})

    def _next_revision_number(self, build_id: str) -> int:
        table_path = self.root / "revisions.parquet"
        if not table_path.exists():
            return 1
        rows = pq.read_table(table_path, columns=["build_id", "revision"]).to_pylist()
        numbers = [int(r["revision"]) for r in rows if r["build_id"] == build_id]
        return max(numbers, default=0) + 1

    def _load_revision_state(
        self, rev_id: str
    ) -> tuple[
        list[CatalogRow],
        dict[tuple[str, int, int, int, str], str],
        RevisionCounters,
    ]:
        """Reconstruct rows, skip keys and counters for a resumed staging revision."""
        table_path = self.root / "catalog.parquet"
        if not table_path.exists():
            return [], {}, RevisionCounters()
        raw_rows = [
            r for r in pq.read_table(table_path).to_pylist() if r["rev_id"] == rev_id
        ]
        rows: list[CatalogRow] = []
        existing: dict[tuple[str, int, int, int, str], str] = {}
        counters = RevisionCounters()
        for r in raw_rows:
            row = CatalogRow(
                build_id=r["build_id"],
                rev_id=r["rev_id"],
                map=r["map"],
                tile_x=int(r["tile_x"]),
                tile_y=int(r["tile_y"]),
                chunk=int(r["chunk"]),
                kind=r["kind"],
                dtype=r["dtype"],
                shape=tuple(int(v) for v in r["shape"]),
                payload_sha256=r["payload_sha256"],
                source_path=r["source_path"],
                source_sha256=r["source_sha256"],
                era_profile=r["era_profile"],
                derivation=r["derivation"],
                ingest_run_id=r["ingest_run_id"],
                present=bool(r["present"]),
                area_id=int(r.get("area_id", -1)),
                mcnk_flags=int(r.get("mcnk_flags", -1)),
                liquid_type=int(r.get("liquid_type", -1)),
                absent_reason=str(r.get("absent_reason") or ""),
            )
            rows.append(row)
            if row.present:
                existing[row.key()] = row.payload_sha256
                counters.objects_written += 1
                counters.maps.add(row.map)
                counters.tiles.add((row.map, row.tile_x, row.tile_y))
                if row.chunk >= 0:
                    counters.chunks.add((row.map, row.tile_x, row.tile_y, row.chunk))
                counters.kinds.add(row.kind)
            else:
                counters.absent_recorded += 1
                counters.unavailable.setdefault(row.kind, row.absent_reason)
        return rows, existing, counters

    # -- array handles ------------------------------------------------------

    def _open_array(self, rev: RevisionHandle, map_name: str, spec: SignalSpec) -> Any:
        key = (map_name, spec.kind, "data")
        if key in rev.arrays:
            return rev.arrays[key]
        path = rev.signals_dir / map_name / spec.kind
        array = self._open_zarr_array(
            path,
            shape=spec.array_shape,
            chunk_shape=spec.array_chunk_shape,
            dtype=spec.dtype,
            attributes={"kind": spec.kind, "schema_version": SCHEMA_VERSION},
        )
        rev.arrays[key] = array
        return array

    def _open_presence(self, rev: RevisionHandle, map_name: str, spec: SignalSpec) -> Any:
        key = (map_name, spec.kind, "present")
        if key in rev.presence:
            return rev.presence[key]
        path = rev.signals_dir / map_name / f"present_{spec.kind}"
        array = self._open_zarr_array(
            path,
            shape=spec.presence_shape,
            chunk_shape=spec.presence_chunk_shape,
            dtype="uint8",
            attributes={"kind": f"present_{spec.kind}", "schema_version": SCHEMA_VERSION},
        )
        rev.presence[key] = array
        return array

    def _open_zarr_array(
        self,
        path: Path,
        *,
        shape: tuple[int, ...],
        chunk_shape: tuple[int, ...],
        dtype: str,
        attributes: dict[str, Any],
    ) -> Any:
        if self.compression == COMPRESSION_CODEC:
            compression_codec = {
                "name": COMPRESSION_CODEC,
                "configuration": {"level": COMPRESSION_LEVEL},
            }
        elif self.compression == LEGACY_GZIP_CODEC:
            compression_codec = {
                "name": LEGACY_GZIP_CODEC,
                "configuration": {"level": LEGACY_GZIP_LEVEL},
            }
        else:
            compression_codec = None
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
                "codecs": [
                    {"name": "bytes", "configuration": {"endian": "little"}},
                    *([compression_codec] if compression_codec else []),
                ],
                "attributes": attributes,
            },
        }
        return ts.open(spec, create=True, open=True, context=self._context).result()

    # -- ingest -------------------------------------------------------------

    def write_frame(self, rev: RevisionHandle, frame: Frame) -> WriteResult:
        if rev.state is not RevisionState.STAGING:
            raise RevisionStateError(f"revision {rev.rev_id} is {rev.state.value}")
        rev.counters.frames_read += 1
        header = frame.header
        if frame.build_id != rev.build_id:
            raise RevisionStateError(
                f"frame build_id {frame.build_id!r} != revision build_id {rev.build_id!r}"
            )
        if frame.is_absent:
            reason = str(header["absent_reason"])
            self._record_absent(rev, header, reason)
            return WriteResult(status="absent", reason=reason)

        spec = get_signal_spec(frame.kind)
        if not spec.supported:
            # Registered but not yet written (e.g. raw_* custody blobs). Record it
            # absent with a named reason instead of failing the whole ingest.
            self._record_absent(rev, header, "unsupported_kind")
            return WriteResult(status="absent", reason="unsupported_kind")

        verification = verify_frame(header, frame.payload)
        if not verification.verified:
            self._record_absent(rev, header, verification.reason)
            return WriteResult(
                status="absent", reason=verification.reason, verification=verification
            )
        key = (frame.map, frame.tile_x, frame.tile_y, frame.chunk, frame.kind)
        digest = frame.payload_sha256
        if rev.existing.get(key) == digest:
            rev.counters.objects_skipped_unchanged += 1
            return WriteResult(status="skipped", reason="unchanged", verification=verification)

        if rev.dry_run:
            self._count_written(rev, frame)
            return WriteResult(
                status="written",
                reason="dry-run",
                verification=verification,
                dry_run=True,
            )

        try:
            if spec.form is SignalForm.RAGGED:
                self._write_ragged_payload(rev, frame, spec)
            elif spec.form is SignalForm.BLOB:
                self._write_blob_payload(rev, frame, spec)
            else:
                self._write_payload(rev, frame, spec)
        except Exception as exc:  # noqa: BLE001 - recorded, never silent
            rev.counters.objects_failed += 1
            self._record_absent(rev, header, f"write_failed: {exc}")
            return WriteResult(status="failed", reason=str(exc), verification=verification)

        row = self._catalog_row(rev, header, present=True)
        rev.rows.append(row)
        rev.existing[key] = digest
        self._count_written(rev, frame)
        return WriteResult(status="written", verification=verification)

    def _count_written(self, rev: RevisionHandle, frame: Frame) -> None:
        rev.counters.objects_written += 1
        rev.counters.maps.add(frame.map)
        rev.counters.tiles.add((frame.map, frame.tile_x, frame.tile_y))
        if frame.chunk >= 0:
            rev.counters.chunks.add((frame.map, frame.tile_x, frame.tile_y, frame.chunk))
        rev.counters.kinds.add(frame.kind)

    def _write_payload(self, rev: RevisionHandle, frame: Frame, spec: SignalSpec) -> None:
        array = self._open_array(rev, frame.map, spec)
        presence = self._open_presence(rev, frame.map, spec)
        values = np.frombuffer(frame.payload, dtype=np.dtype(spec.dtype)).reshape(
            spec.payload_shape
        )
        one = np.asarray(1, dtype=np.uint8)
        if spec.form is SignalForm.CHUNKGRID:
            self._pending_writes.append(array[frame.tile_y, frame.tile_x, frame.chunk].write(values))
            self._pending_writes.append(presence[frame.tile_y, frame.tile_x, frame.chunk].write(one))
        else:
            self._pending_writes.append(array[frame.tile_y, frame.tile_x].write(values))
            self._pending_writes.append(presence[frame.tile_y, frame.tile_x].write(one))
        if len(self._pending_writes) >= self._write_batch:
            self.flush_writes()

    def flush_writes(self) -> None:
        """Drain pending TensorStore writes; raise on the first failure."""
        for future in self._pending_writes:
            future.result()
        self._pending_writes.clear()

    def _write_ragged_payload(
        self, rev: RevisionHandle, frame: Frame, spec: SignalSpec
    ) -> None:
        """A8: ragged rows are a per-tile plain file, addressed by tile coordinates.

        The payload is ``uint32 row_count, uint32 row_bytes`` followed by the rows
        (fixed-size when ``row_bytes > 0``, length-prefixed otherwise). A per-tile
        file keeps addressing O(1) and resume safe without a global offset array.
        """
        path = (
            rev.signals_dir
            / frame.map
            / spec.kind
            / "tiles"
            / f"{frame.tile_y}_{frame.tile_x}.bin"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(frame.payload)
        os.replace(tmp, path)
        presence = self._open_presence(rev, frame.map, spec)
        presence[frame.tile_y, frame.tile_x].write(np.asarray(1, dtype=np.uint8)).result()

    def _write_blob_payload(
        self, rev: RevisionHandle, frame: Frame, spec: SignalSpec
    ) -> None:
        """Raw custody: one plain file per tile under ``raw/<map>/<kind>/``.

        Blobs are not dense arrays, so they get no presence array; the catalog
        row is the presence record and ``verify_archive`` re-reads the file.
        """
        path = (
            rev.path
            / "raw"
            / frame.map
            / spec.kind
            / f"{frame.tile_y}_{frame.tile_x}.bin"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(frame.payload)
        os.replace(tmp, path)

    def _catalog_row(
        self,
        rev: RevisionHandle,
        header: dict[str, Any],
        *,
        present: bool,
        reason: str = "",
    ) -> CatalogRow:
        chunk_row, chunk_col = int(header["chunk_row"]), int(header["chunk_col"])
        chunk = -1 if chunk_row < 0 else chunk_row * 16 + chunk_col
        return CatalogRow(
            build_id=rev.build_id,
            rev_id=rev.rev_id,
            map=str(header["map"]),
            tile_x=int(header["tile_x"]),
            tile_y=int(header["tile_y"]),
            chunk=chunk,
            kind=str(header["kind"]),
            dtype=str(header["dtype"]),
            shape=tuple(int(v) for v in header["shape"]),
            payload_sha256=str(header["payload_sha256"]) if present else "",
            source_path=str(header["source_path"]),
            source_sha256=str(header["source_sha256"]),
            era_profile=str(header["era_profile"]),
            derivation=str(header["derivation"]),
            ingest_run_id=rev.run_id,
            present=present,
            area_id=int(header.get("area_id", -1)),
            mcnk_flags=int(header.get("mcnk_flags", -1)),
            liquid_type=int(header.get("liquid_type", -1)),
            absent_reason=reason,
        )

    def _record_absent(self, rev: RevisionHandle, header: dict[str, Any], reason: str) -> None:
        rev.counters.absent_recorded += 1
        rev.counters.unavailable.setdefault(str(header["kind"]), reason)
        if rev.dry_run:
            return
        rev.rows.append(self._catalog_row(rev, header, present=False, reason=reason))

    # -- publication --------------------------------------------------------

    def flush(self, rev: RevisionHandle) -> None:
        """Write the catalog and revision registry rows for this revision."""
        if rev.dry_run:
            return
        self._write_catalog(rev)
        self._write_revisions(rev)

    def _write_catalog(self, rev: RevisionHandle) -> None:
        path = self.root / "catalog.parquet"
        existing = pq.read_table(path) if path.exists() else None
        new_rows = [row.as_dict() for row in rev.rows]
        new_table = pa.Table.from_pylist(new_rows, schema=CATALOG_SCHEMA)
        if existing is not None:
            keep = existing.filter(pc.not_equal(existing["rev_id"], rev.rev_id))
            table = pa.concat_tables([keep, new_table], promote_options="default")
        else:
            table = new_table
        _atomic_write_parquet(path, table)

    def _write_revisions(self, rev: RevisionHandle) -> None:
        path = self.root / "revisions.parquet"
        existing = pq.read_table(path) if path.exists() else None
        counters = rev.counters
        row = {
            "rev_id": rev.rev_id,
            "build_id": rev.build_id,
            "revision": rev.revision,
            "patch_identity": rev.patch_identity,
            "client_root_fingerprint": rev.source_fingerprint,
            "harvest_run_id": rev.run_id,
            "state": rev.state.value,
            "started_utc": rev.started_utc,
            "finished_utc": "",
            "wall_clock_s": 0.0,
            "map_count": len(counters.maps),
            "tile_count": len(counters.tiles),
            "chunk_count": len(counters.chunks),
            "signal_kinds": sorted(counters.kinds),
            "unavailable_signals": [
                {"kind": kind, "reason": reason}
                for kind, reason in sorted(counters.unavailable.items())
            ],
            "schema_version": SCHEMA_VERSION,
        }
        new_table = pa.Table.from_pylist([row], schema=REVISION_SCHEMA)
        if existing is not None:
            keep = existing.filter(pc.not_equal(existing["rev_id"], rev.rev_id))
            table = pa.concat_tables([keep, new_table], promote_options="default")
        else:
            table = new_table
        _atomic_write_parquet(path, table)

    def finalize(self, rev: RevisionHandle) -> dict[str, Any]:
        """Publish the revision: COMPLETE.json, state=complete, catalog rows."""
        if rev.state is not RevisionState.STAGING:
            raise RevisionStateError(f"revision {rev.rev_id} is {rev.state.value}")
        wall_clock = time.monotonic() - rev._started_monotonic
        finished = _utc_now()
        counters = rev.counters
        summary = {
            "rev_id": rev.rev_id,
            "build_id": rev.build_id,
            "revision": rev.revision,
            "state": RevisionState.COMPLETE.value,
            "finished_utc": finished,
            "wall_clock_s": round(wall_clock, 3),
            "schema_version": SCHEMA_VERSION,
            **counters.as_dict(),
        }
        if rev.dry_run:
            summary["dry_run"] = True
            return summary

        self.flush(rev)
        complete_path = rev.path / "COMPLETE.json"
        _atomic_write_json(complete_path, summary)
        attrs = self._read_revision_attrs(rev.path)
        attrs.update(
            {
                "state": RevisionState.COMPLETE.value,
                "finished_utc": finished,
                "wall_clock_s": round(wall_clock, 3),
                "map_count": len(counters.maps),
                "tile_count": len(counters.tiles),
                "chunk_count": len(counters.chunks),
                "signal_kinds": sorted(counters.kinds),
            }
        )
        _atomic_write_json(
            rev.path / "zarr.json",
            {"zarr_format": 3, "node_type": "group", "attributes": attrs},
        )
        rev.state = RevisionState.COMPLETE
        self._write_revisions(rev)
        self._write_run_manifest(rev, summary)
        self._write_manifest_ledgers(rev, summary)
        _atomic_write_json(
            rev.path / "manifest" / "latest.json",
            {
                "rev_id": rev.rev_id,
                "finished_utc": finished,
                "counts": counters.as_dict(),
            },
        )
        return summary

    def _write_manifest_ledgers(
        self, rev: RevisionHandle, summary: dict[str, Any]
    ) -> None:
        """Write sources/tiles/chunks ledgers and the A2 verification report (T013/T014)."""
        manifest = rev.path / "manifest"
        finished = str(summary["finished_utc"])

        sources: dict[str, dict[str, Any]] = {}
        for row in rev.rows:
            entry = sources.setdefault(
                row.source_path,
                {
                    "source_path": row.source_path,
                    "size": 0,
                    "sha256": row.source_sha256,
                    "first_run": rev.started_utc,
                    "last_run": finished,
                    "status": "ingested",
                    "reason": "",
                },
            )
            if not row.present:
                entry["status"] = "absent"
                entry["reason"] = entry["reason"] or row.absent_reason
        _atomic_write_parquet(
            manifest / "sources.parquet",
            pa.Table.from_pylist(
                list(sources.values()),
                schema=pa.schema(
                    [
                        ("source_path", pa.string()),
                        ("size", pa.int64()),
                        ("sha256", pa.string()),
                        ("first_run", pa.string()),
                        ("last_run", pa.string()),
                        ("status", pa.string()),
                        ("reason", pa.string()),
                    ]
                ),
            ),
        )

        tiles: dict[tuple[str, int, int], dict[str, Any]] = {}
        for row in rev.rows:
            key = (row.map, row.tile_x, row.tile_y)
            entry = tiles.setdefault(
                key,
                {
                    "map": row.map,
                    "tile_x": row.tile_x,
                    "tile_y": row.tile_y,
                    "chunk_count": 0,
                    "status": "absent",
                    "reason": "",
                    "_chunks": set(),
                },
            )
            if row.present:
                entry["status"] = "partial"
                if row.chunk >= 0:
                    entry["_chunks"].add(row.chunk)
            else:
                entry["reason"] = entry["reason"] or row.absent_reason
        tile_rows = []
        for entry in tiles.values():
            chunk_count = len(entry.pop("_chunks"))
            entry["chunk_count"] = chunk_count
            if chunk_count == 256:
                entry["status"] = "complete"
            elif chunk_count > 0:
                entry["status"] = "partial"
            tile_rows.append(entry)
        _atomic_write_parquet(
            manifest / "tiles.parquet",
            pa.Table.from_pylist(
                tile_rows,
                schema=pa.schema(
                    [
                        ("map", pa.string()),
                        ("tile_x", pa.int32()),
                        ("tile_y", pa.int32()),
                        ("chunk_count", pa.int32()),
                        ("status", pa.string()),
                        ("reason", pa.string()),
                    ]
                ),
            ),
        )

        chunks: dict[tuple[str, int, int, int], dict[str, Any]] = {}
        for row in rev.rows:
            if row.chunk < 0:
                continue
            key = (row.map, row.tile_x, row.tile_y, row.chunk)
            entry = chunks.setdefault(
                key,
                {
                    "map": row.map,
                    "tile_x": row.tile_x,
                    "tile_y": row.tile_y,
                    "chunk": row.chunk,
                    "status": "absent",
                    "payload_sha256": [],
                    "reason": "",
                },
            )
            if row.present:
                entry["status"] = "complete"
                entry["payload_sha256"].append(row.payload_sha256)
            else:
                entry["reason"] = entry["reason"] or row.absent_reason
        _atomic_write_parquet(
            manifest / "chunks.parquet",
            pa.Table.from_pylist(
                list(chunks.values()),
                schema=pa.schema(
                    [
                        ("map", pa.string()),
                        ("tile_x", pa.int32()),
                        ("tile_y", pa.int32()),
                        ("chunk", pa.int32()),
                        ("status", pa.string()),
                        ("payload_sha256", pa.list_(pa.string())),
                        ("reason", pa.string()),
                    ]
                ),
            ),
        )

        report = summarize_verification(rev.rows)
        _atomic_write_json(manifest / "verification-report.json", report)
        report_rows = [
            {
                "kind": kind,
                "verified": entry["verified"],
                "rejected": entry["rejected"],
                "absent": entry["absent"],
                "reasons": [
                    {"reason": reason, "count": count}
                    for reason, count in sorted(entry["reasons"].items())
                ],
            }
            for kind, entry in sorted(report["kinds"].items())
        ]
        _atomic_write_parquet(
            manifest / "verification-report.parquet",
            pa.Table.from_pylist(
                report_rows,
                schema=pa.schema(
                    [
                        ("kind", pa.string()),
                        ("verified", pa.int64()),
                        ("rejected", pa.int64()),
                        ("absent", pa.int64()),
                        (
                            "reasons",
                            pa.list_(
                                pa.struct(
                                    [("reason", pa.string()), ("count", pa.int64())]
                                )
                            ),
                        ),
                    ]
                ),
            ),
        )

    def _write_run_manifest(self, rev: RevisionHandle, summary: dict[str, Any]) -> None:
        path = rev.path / "manifest" / "runs.parquet"
        schema = pa.schema(
            [
                ("run_id", pa.string()),
                ("rev_id", pa.string()),
                ("build_id", pa.string()),
                ("started_utc", pa.string()),
                ("finished_utc", pa.string()),
                ("wall_clock_s", pa.float64()),
                ("sources_read", pa.int64()),
                ("tiles_written", pa.int64()),
                ("chunks_written", pa.int64()),
                ("objects_written", pa.int64()),
                ("objects_skipped_unchanged", pa.int64()),
                ("objects_failed", pa.int64()),
                ("workers", pa.int32()),
                ("argv", pa.string()),
            ]
        )
        row = {
            "run_id": rev.run_id,
            "rev_id": rev.rev_id,
            "build_id": rev.build_id,
            "started_utc": rev.started_utc,
            "finished_utc": summary["finished_utc"],
            "wall_clock_s": summary["wall_clock_s"],
            "sources_read": 0,
            "tiles_written": summary["tile_count"],
            "chunks_written": summary["chunk_count"],
            "objects_written": summary["objects_written"],
            "objects_skipped_unchanged": summary["objects_skipped_unchanged"],
            "objects_failed": summary["objects_failed"],
            "workers": 1,
            "argv": "",
        }
        table = pa.Table.from_pylist([row], schema=schema)
        if path.exists():
            table = pa.concat_tables(
                [pq.read_table(path), table], promote_options="default"
            )
        _atomic_write_parquet(path, table)

    def close(self) -> None:
        self.flush_writes()
        self._closed = True


def archive_root_for(output_root: Path | str) -> Path:
    """The default archive root under a project output root."""
    return Path(output_root) / "zarr" / ARCHIVE_DIRNAME


def era_profile_for(build_id: str) -> EraProfile:
    return resolve_era_profile(build_id)
