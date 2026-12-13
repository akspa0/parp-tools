"""Archive-only reconstruction (Spec 316 Phase 6, T026–T027).

Reconstructs a tile's signals from archive reads only. The module never opens a
client MPQ, loose file or raw source; ``source_reads`` stays 0 by construction
and is reported by the CLI. The C# side turns these payloads into ADTs; the
ADT-level Spec 315 gates are operator-owned because they need a real client
reference.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .contracts import SCHEMA_VERSION, get_signal_spec
from .plainfile import PlainZarrArray

#: Incremented only if a client source is opened. It never is in this module.
SOURCE_READS = 0


def source_reads() -> int:
    return SOURCE_READS


def _catalog_rows(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> list[dict[str, Any]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        raise FileNotFoundError(f"no catalog.parquet under {archive}")
    return [
        row
        for row in pq.read_table(catalog).to_pylist()
        if row["rev_id"] == rev_id
        and row["map"] == map_name
        and int(row["tile_x"]) == tile_x
        and int(row["tile_y"]) == tile_y
        and bool(row["present"])
    ]


def reconstruct_tile(
    archive: Path | str,
    rev_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    *,
    kinds: set[str] | None = None,
) -> dict[str, Any]:
    """Read one tile's signals from the archive and verify every digest."""
    root = Path(archive)
    rows = _catalog_rows(root, rev_id, map_name, tile_x, tile_y)
    if kinds is not None:
        rows = [row for row in rows if row["kind"] in kinds]
    if not rows:
        raise LookupError(
            f"no stored signals for {map_name}/{tile_x}_{tile_y} in revision {rev_id}"
        )
    signals: list[dict[str, Any]] = []
    for row in rows:
        spec = get_signal_spec(row["kind"])
        array = PlainZarrArray(
            root / "revisions" / rev_id / "signals" / map_name / row["kind"]
        )
        chunk = int(row["chunk"])
        index = (tile_y, tile_x, chunk) if spec.is_chunk_level else (tile_y, tile_x)
        values = array.read_prefix(index)
        payload = np.ascontiguousarray(values).tobytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != row["payload_sha256"]:
            raise ValueError(
                f"digest mismatch for {row['kind']} chunk {chunk}: "
                f"stored {row['payload_sha256']} != read {digest}"
            )
        signals.append(
            {
                "kind": row["kind"],
                "chunk": chunk,
                "dtype": row["dtype"],
                "shape": list(np.shape(values)),
                "payload_sha256": digest,
                "payload_hex": payload.hex(),
            }
        )
    return {
        "build_id": _revision_build_id(root, rev_id),
        "rev_id": rev_id,
        "map": map_name,
        "tile": f"{tile_x}_{tile_y}",
        "signals": signals,
        "source_reads": source_reads(),
        "schema_version": SCHEMA_VERSION,
    }


def _revision_build_id(archive: Path, rev_id: str) -> str:
    meta = archive / "revisions" / rev_id / "zarr.json"
    if not meta.exists():
        return rev_id
    with meta.open("r", encoding="utf-8") as handle:
        return str(json.load(handle).get("attributes", {}).get("build_id", rev_id))


def _tiles(archive: Path, rev_id: str, map_name: str) -> list[tuple[int, int]]:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        return []
    rows = pq.read_table(catalog).to_pylist()
    return sorted(
        {
            (int(row["tile_x"]), int(row["tile_y"]))
            for row in rows
            if row["rev_id"] == rev_id and row["map"] == map_name and bool(row["present"])
        }
    )


def reconstruct_map(
    archive: Path | str,
    rev_id: str,
    map_name: str,
    out_dir: Path | str,
    *,
    kinds: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Reconstruct every stored tile of one map into JSON files."""
    root = Path(archive)
    target = Path(out_dir)
    tiles = _tiles(root, rev_id, map_name)
    summary = {
        "rev_id": rev_id,
        "map": map_name,
        "tiles": len(tiles),
        "signals": 0,
        "source_reads": source_reads(),
        "dry_run": dry_run,
        "schema_version": SCHEMA_VERSION,
    }
    if dry_run:
        return summary
    target.mkdir(parents=True, exist_ok=True)
    for tile_x, tile_y in tiles:
        tile = reconstruct_tile(
            root, rev_id, map_name, tile_x, tile_y, kinds=kinds
        )
        summary["signals"] += len(tile["signals"])
        (target / f"{map_name}_{tile_x}_{tile_y}.json").write_text(
            json.dumps(tile, indent=2), encoding="utf-8"
        )
    (target / "manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def compare_payloads(
    reconstructed: dict[str, Any], expected: Iterable[tuple[str, int, bytes]]
) -> list[dict[str, Any]]:
    """Compare reconstructed payloads with ``(kind, chunk, payload)`` references."""
    actual = {
        (signal["kind"], int(signal["chunk"])): bytes.fromhex(signal["payload_hex"])
        for signal in reconstructed["signals"]
    }
    failures = []
    for kind, chunk, payload in expected:
        key = (kind, chunk)
        if key not in actual:
            failures.append({"kind": kind, "chunk": chunk, "reason": "missing"})
        elif actual[key] != payload:
            failures.append({"kind": kind, "chunk": chunk, "reason": "payload_mismatch"})
    return failures
