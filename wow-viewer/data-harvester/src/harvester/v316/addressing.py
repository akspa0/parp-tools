"""Direct addressing resolver (Spec 316 T008, contracts/addressing.md).

The address is the array index (research R2): resolving it performs no index
lookup on the payload path. The catalog is consulted only for metadata and for
the explicit "is this address present" answer.

Canonical form::

    <build_id>/<map>/<tile_x>_<tile_y>/<chunk>/<kind>[#<cell>]

``chunk`` is the MCNK index ``0..255`` (``row*16 + col``) or ``-`` for
tile-level kinds. ``cell`` is appended for cell-level kinds.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .contracts import (
    CHUNKS_PER_TILE,
    SCHEMA_VERSION,
    SignalForm,
    get_signal_spec,
    validate_build_id,
    validate_component,
)
from .plainfile import PlainZarrArray


class AddressError(ValueError):
    """Malformed address (exit code 2)."""


class AddressNotFoundError(LookupError):
    """Address absent from the pinned revision (exit code 1)."""


@dataclass(frozen=True)
class Address:
    build_id: str
    map: str
    tile_x: int
    tile_y: int
    chunk: int | None
    kind: str
    cell: int | None = None

    def __post_init__(self) -> None:
        validate_build_id(self.build_id)
        validate_component(self.map, "map")
        for name in ("tile_x", "tile_y"):
            value = getattr(self, name)
            if not isinstance(value, int) or not 0 <= value < 64:
                raise AddressError(f"{name} must be an int in 0..63, got {value!r}")
        if self.chunk is not None and not 0 <= self.chunk < CHUNKS_PER_TILE:
            raise AddressError(f"chunk must be 0..255 or None, got {self.chunk!r}")
        get_signal_spec(self.kind)
        if self.cell is not None and not 0 <= self.cell < 81:
            raise AddressError(f"cell must be 0..80, got {self.cell!r}")

    @property
    def tile(self) -> str:
        return f"{self.tile_x}_{self.tile_y}"

    def canonical(self) -> str:
        chunk = "-" if self.chunk is None else str(self.chunk)
        suffix = "" if self.cell is None else f"#{self.cell}"
        return f"{self.build_id}/{self.map}/{self.tile}/{chunk}/{self.kind}{suffix}"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.canonical()


def parse_address(text: str) -> Address:
    """Parse the canonical address grammar."""
    if not isinstance(text, str) or not text.strip():
        raise AddressError("address must be a non-empty string")
    body, _, cell_text = text.partition("#")
    parts = body.split("/")
    if len(parts) != 5:
        raise AddressError(
            f"address must have 5 '/'-separated parts "
            f"(<build>/<map>/<tile>/<chunk>/<kind>), got {text!r}"
        )
    build_id, map_name, tile_text, chunk_text, kind = parts
    tile_parts = tile_text.split("_")
    if len(tile_parts) != 2 or not all(p.isdigit() for p in tile_parts):
        raise AddressError(f"tile must be <x>_<y>, got {tile_text!r}")
    tile_x, tile_y = int(tile_parts[0]), int(tile_parts[1])
    if chunk_text == "-":
        chunk = None
    elif "," in chunk_text:
        row_text, col_text = chunk_text.split(",", 1)
        if not (row_text.isdigit() and col_text.isdigit()):
            raise AddressError(f"chunk row,col must be integers, got {chunk_text!r}")
        row, col = int(row_text), int(col_text)
        if not (0 <= row < 16 and 0 <= col < 16):
            raise AddressError(f"chunk row,col must be 0..15, got {chunk_text!r}")
        chunk = row * 16 + col
    elif chunk_text.isdigit():
        chunk = int(chunk_text)
    else:
        raise AddressError(f"chunk must be '-', an index or row,col, got {chunk_text!r}")
    cell = None
    if cell_text:
        if not cell_text.isdigit():
            raise AddressError(f"cell must be an integer, got {cell_text!r}")
        cell = int(cell_text)
    return Address(
        build_id=build_id,
        map=map_name,
        tile_x=tile_x,
        tile_y=tile_y,
        chunk=chunk,
        kind=kind,
        cell=cell,
    )


def resolve_index(address: Address, spec=None) -> tuple[int, ...]:
    """Resolve an address to its dense array index (O(1), no lookup)."""
    spec = spec or get_signal_spec(address.kind)
    if spec.form is SignalForm.GRID:
        if address.chunk is not None:
            raise AddressError(f"tile-level kind {address.kind} must use chunk '-'")
        if address.cell is not None:
            raise AddressError(f"tile-level kind {address.kind} has no cell dimension")
        return (address.tile_y, address.tile_x)
    if spec.form is SignalForm.CHUNKGRID:
        if address.chunk is None:
            raise AddressError(f"chunk-level kind {address.kind} needs a chunk index")
        if address.cell is not None:
            return (address.tile_y, address.tile_x, address.chunk, address.cell)
        return (address.tile_y, address.tile_x, address.chunk)
    raise AddressError(f"kind {address.kind} is {spec.form.value}, not a dense signal")


def _read_revision_attrs(path: Path) -> dict[str, Any]:
    meta = path / "zarr.json"
    if not meta.exists():
        raise AddressNotFoundError(f"revision metadata missing at {meta}")
    with meta.open("r", encoding="utf-8") as handle:
        return dict(json.load(handle).get("attributes") or {})


def resolve_revision(
    archive_root: Path | str, build_id: str, rev_id: str | None = None
) -> str:
    """Resolve a revision id, defaulting to the newest complete revision."""
    root = Path(archive_root)
    if rev_id is not None:
        path = root / "revisions" / rev_id
        if not path.exists():
            raise AddressNotFoundError(f"revision {rev_id} does not exist")
        attrs = _read_revision_attrs(path)
        if attrs.get("state") != "complete":
            raise AddressNotFoundError(
                f"revision {rev_id} is {attrs.get('state')!r}, not complete"
            )
        if attrs.get("build_id") != build_id:
            raise AddressNotFoundError(
                f"revision {rev_id} belongs to {attrs.get('build_id')!r}, not {build_id!r}"
            )
        return rev_id
    table_path = root / "revisions.parquet"
    if not table_path.exists():
        raise AddressNotFoundError(f"no revisions.parquet under {root}")
    rows = pq.read_table(table_path).to_pylist()
    candidates = [
        r for r in rows if r["build_id"] == build_id and r["state"] == "complete"
    ]
    if not candidates:
        raise AddressNotFoundError(f"no complete revision for build {build_id!r}")
    candidates.sort(key=lambda r: (int(r["revision"]), r["started_utc"]))
    return str(candidates[-1]["rev_id"])


def _catalog_rows(
    archive_root: Path, rev_id: str, address: Address
) -> list[dict[str, Any]]:
    table_path = archive_root / "catalog.parquet"
    if not table_path.exists():
        raise AddressNotFoundError(f"no catalog.parquet under {archive_root}")
    chunk = -1 if address.chunk is None else address.chunk
    rows = pq.read_table(table_path).to_pylist()
    return [
        r
        for r in rows
        if r["rev_id"] == rev_id
        and r["map"] == address.map
        and int(r["tile_x"]) == address.tile_x
        and int(r["tile_y"]) == address.tile_y
        and int(r["chunk"]) == chunk
        and r["kind"] == address.kind
        and bool(r["present"])
    ]


def list_present_kinds(
    archive_root: Path | str,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    chunk: int | None,
    *,
    rev_id: str | None = None,
) -> list[str]:
    root = Path(archive_root)
    resolved = resolve_revision(root, build_id, rev_id)
    chunk_value = -1 if chunk is None else chunk
    rows = pq.read_table(root / "catalog.parquet").to_pylist()
    return sorted(
        {
            r["kind"]
            for r in rows
            if r["rev_id"] == resolved
            and r["map"] == map_name
            and int(r["tile_x"]) == tile_x
            and int(r["tile_y"]) == tile_y
            and int(r["chunk"]) == chunk_value
            and bool(r["present"])
        }
    )


def fetch(
    archive_root: Path | str,
    address: Address,
    *,
    rev_id: str | None = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Return payload + metadata for one address (contracts/addressing.md Â§5)."""
    root = Path(archive_root)
    resolved = resolve_revision(root, address.build_id, rev_id)
    rows = _catalog_rows(root, resolved, address)
    if not rows:
        raise AddressNotFoundError(
            f"address {address.canonical()} is not present in revision {resolved}"
        )
    row = rows[0]
    spec = get_signal_spec(address.kind)
    array_path = root / "revisions" / resolved / "signals" / address.map / address.kind
    array = PlainZarrArray(array_path)
    index = resolve_index(address, spec)
    values = array.read_prefix(index)
    payload = np.ascontiguousarray(values).tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != row["payload_sha256"]:
        raise AddressNotFoundError(
            f"payload digest mismatch at {address.canonical()}: "
            f"stored {row['payload_sha256']} != read {digest}"
        )
    response: dict[str, Any] = {
        "address": address.canonical(),
        "kind": address.kind,
        "dtype": row["dtype"],
        "shape": list(np.shape(values)),
        "payload_sha256": digest,
        "payload": np.asarray(values).reshape(-1).tolist(),
        "metadata": {
            "area_id": row.get("area_id", -1),
            "mcnk_flags": row.get("mcnk_flags", -1),
            "liquid_type": row.get("liquid_type", -1),
            "era_profile": row["era_profile"],
            "source_path": row["source_path"],
            "source_sha256": row["source_sha256"],
            "derivation": row["derivation"],
            "rev_id": resolved,
            "schema_version": SCHEMA_VERSION,
        },
    }
    if include_raw:
        response["raw"] = None
        response["raw_available"] = False
        response["raw_reason"] = "raw custody blobs land in Phase 3 (T012/T013)"
    return response


def _parse_tile(text: str) -> tuple[int, int]:
    parts = text.split("_")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise AddressError(f"tile must be <x>_<y>, got {text!r}")
    return int(parts[0]), int(parts[1])


def _parse_chunk(value: Any) -> int | None:
    if value is None or value == "-":
        return None
    if isinstance(value, int):
        if not 0 <= value < CHUNKS_PER_TILE:
            raise AddressError(f"chunk must be 0..255, got {value}")
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        row, col = int(value[0]), int(value[1])
        if not (0 <= row < 16 and 0 <= col < 16):
            raise AddressError(f"chunk row,col must be 0..15, got {value}")
        return row * 16 + col
    raise AddressError(f"chunk must be an int, [row,col] or '-', got {value!r}")


def query(
    archive_root: Path | str,
    request: dict[str, Any],
    *,
    rev_id: str | None = None,
) -> dict[str, Any]:
    """Resolve the single request object (contracts/addressing.md §3).

    Resolution order is fixed: exact address, object resolution, exact-match
    stage, embedding stage. Embedding suggestions are Phase 5 and are returned
    as an explicit empty list with a reason, never as a fake match.
    """
    started = time.monotonic()
    root = Path(archive_root)
    build_id = request.get("build_id")
    if not build_id:
        raise AddressError("request must carry build_id (or rev_id)")
    resolved = resolve_revision(root, str(build_id), rev_id or request.get("rev_id"))
    map_name = str(request["map"])
    tile_x, tile_y = _parse_tile(str(request["tile"]))
    chunk = _parse_chunk(request.get("chunk"))
    cell = request.get("cell")
    if isinstance(cell, (list, tuple)):
        cell = int(cell[0]) * 9 + int(cell[1])
    kinds = request.get("kinds") or ["*"]
    if kinds == ["*"]:
        kinds = list_present_kinds(
            root, str(build_id), map_name, tile_x, tile_y, chunk, rev_id=resolved
        )
    addresses = []
    for kind in kinds:
        address = Address(
            build_id=str(build_id),
            map=map_name,
            tile_x=tile_x,
            tile_y=tile_y,
            chunk=chunk,
            kind=str(kind),
            cell=int(cell) if cell is not None else None,
        )
        addresses.append(
            fetch(
                root,
                address,
                rev_id=resolved,
                include_raw=bool(request.get("include_raw")),
            )
        )

    objects: list[dict[str, Any]] = []
    stages = ["exact-address"]
    selector = request.get("object")
    if selector:
        stages.append("object-resolution")
        objects.append(
            {
                "kind": selector.get("kind"),
                "unique_id": selector.get("unique_id"),
                "resolved": False,
                "reason": "object placement rows land in Phase 7 (ragged mddf/modf storage)",
                "terrain_address": f"{build_id}/{map_name}/{tile_x}_{tile_y}/"
                f"{'-' if chunk is None else chunk}/height_257",
            }
        )

    similar: list[dict[str, Any]] = []
    embedding_note = None
    if request.get("units"):
        stages.append("embedding")
        similar, embedding_note = _embedding_query(root, request, resolved, addresses)

    return {
        "request": request,
        "query_meta": {
            "wall_clock_s": round(time.monotonic() - started, 4),
            "rev_id": resolved,
            "schema_version": SCHEMA_VERSION,
            "stages_used": stages,
            "candidates_considered": len(addresses),
            "model_key": similar[0]["model_key"] if similar else None,
            "embedding_note": embedding_note,
        },
        "addresses": addresses,
        "objects": objects,
        "similar": similar,
    }


def _embedding_query(
    root: Path,
    request: dict[str, Any],
    rev_id: str,
    addresses: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Run the embedding stage; suggestions never suppress exact matches."""
    from .embed import pattern_vector, search

    units = [str(u) for u in request.get("units") or []]
    similar_to = request.get("similar_to")
    if similar_to:
        source = parse_address(str(similar_to))
        source_payload = fetch(root, source, rev_id=rev_id)["payload"]
        query_values = np.asarray(source_payload, dtype=np.float32)
    elif addresses:
        query_values = np.asarray(addresses[0]["payload"], dtype=np.float32)
    else:
        return [], "no query pattern available"

    results: list[dict[str, Any]] = []
    note = None
    for unit in units:
        key = _newest_model_key(root, unit)
        if key is None:
            note = f"no complete embedding index for unit {unit!r}"
            continue
        vector = pattern_vector(query_values)
        results.extend(search(root, key, unit, vector, top_k=int(request.get("top_k", 20))))
    return results, note


def _newest_model_key(root: Path, unit: str) -> str | None:
    embeddings = root / "embeddings"
    if not embeddings.is_dir():
        return None
    candidates = []
    for meta_path in embeddings.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("unit") == unit:
            candidates.append((meta.get("model_key", meta_path.parent.name), meta.get("rows", 0)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[0][0]
