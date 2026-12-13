"""DBC-resolved metadata lane (Spec 316 T047, FR08 + handoff §3).

The operator's preferred direction is to stop treating the 2012-era
``area_crosswalk.csv`` as authority and instead resolve names from the actual
DBC inputs on the fly, storing the result in the archive:

* ``metadata/<build_id>/area_names.parquet`` — AreaTable rows (id, name,
  parent id, continent/map id) read from ``dbc/<build_id>/AreaTable.parquet``;
* ``metadata/<build_id>/map_names.parquet`` — Map rows (id, directory name);
* ``derived/area_crosswalk/<src>__<dst>.parquet`` — a **derived, labelled**
  cross-era AreaID mapping with the match kind and confidence recorded per row.
  It is never source data and never overwrites the DBC tables.

Everything here is reproducible from the archive alone: the DBC lane writes the
raw tables, this lane only joins them.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import CHUNK_GRID, CHUNKS_PER_TILE, SCHEMA_VERSION
from .plainfile import PlainZarrArray

AREA_NAMES_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("area_id", pa.int32()),
        ("name", pa.string()),
        ("parent_id", pa.int32()),
        ("map_id", pa.int32()),
        ("source_dbc_sha256", pa.string()),
        ("resolver", pa.string()),
    ]
)

MAP_NAMES_SCHEMA = pa.schema(
    [
        ("build_id", pa.string()),
        ("map_id", pa.int32()),
        ("name", pa.string()),
        ("instance_type", pa.int32()),
        ("source_dbc_sha256", pa.string()),
        ("resolver", pa.string()),
    ]
)

CROSSWALK_SCHEMA = pa.schema(
    [
        ("src_build_id", pa.string()),
        ("dst_build_id", pa.string()),
        ("src_area_id", pa.int32()),
        ("src_name", pa.string()),
        ("src_parent_id", pa.int32()),
        ("src_map_id", pa.int32()),
        ("dst_area_id", pa.int32()),
        ("dst_name", pa.string()),
        ("dst_parent_id", pa.int32()),
        ("dst_map_id", pa.int32()),
        ("match_kind", pa.string()),
        ("confidence", pa.float32()),
        ("candidate_count", pa.int32()),
        ("derivation", pa.string()),
    ]
)

CROSSWALK_DERIVATION = "derived:area-crosswalk"

_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def _normalize(name: str) -> str:
    return _NORMALIZE_RE.sub("", name.lower())


def _dbc_path(archive: Path, build_id: str, table: str) -> Path:
    return archive / "dbc" / build_id / f"{table}.parquet"


def _metadata_path(archive: Path, build_id: str, table: str) -> Path:
    return archive / "metadata" / build_id / f"{table}.parquet"


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def build_name_tables(archive: Path | str, build_id: str) -> dict[str, Any]:
    """Write the per-revision area/map name tables from the DBC lane.

    Fails closed: a missing ``AreaTable``/``Map`` parquet is reported in
    ``missing`` and no table is invented. The DBC lane (``dbc`` verb) is the
    only producer of the raw rows.
    """
    root = Path(archive)
    target = root / "metadata" / build_id
    target.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    missing: list[str] = []

    area_rows = _read_parquet(_dbc_path(root, build_id, "AreaTable"))
    if area_rows:
        rows = [
            {
                "build_id": build_id,
                "area_id": int(row["id"]),
                "name": str(row.get("name", "")),
                "parent_id": int(row.get("parent_id", 0)),
                "map_id": int(row.get("map_id", -1)),
                "source_dbc_sha256": str(row.get("source_dbc_sha256", "")),
                "resolver": str(row.get("resolver", "WDBC")),
            }
            for row in area_rows
        ]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=AREA_NAMES_SCHEMA),
            target / "area_names.parquet",
        )
        written.append("area_names")
    else:
        missing.append("AreaTable")

    map_rows = _read_parquet(_dbc_path(root, build_id, "Map"))
    if map_rows:
        rows = [
            {
                "build_id": build_id,
                "map_id": int(row["id"]),
                "name": str(row.get("name", "")),
                "instance_type": int(row.get("parent_id", 0)),
                "source_dbc_sha256": str(row.get("source_dbc_sha256", "")),
                "resolver": str(row.get("resolver", "WDBC")),
            }
            for row in map_rows
        ]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=MAP_NAMES_SCHEMA),
            target / "map_names.parquet",
        )
        written.append("map_names")
    else:
        missing.append("Map")

    return {
        "build_id": build_id,
        "written": written,
        "missing": missing,
        "area_rows": len(area_rows),
        "map_rows": len(map_rows),
        "schema_version": SCHEMA_VERSION,
    }


def load_name_tables(archive: Path | str, build_id: str) -> dict[str, list[dict[str, Any]]]:
    """Load the resolved name tables, falling back to the raw DBC parquet."""
    root = Path(archive)
    areas = _read_parquet(_metadata_path(root, build_id, "area_names"))
    if not areas:
        areas = [
            {
                "build_id": build_id,
                "area_id": int(row["id"]),
                "name": str(row.get("name", "")),
                "parent_id": int(row.get("parent_id", 0)),
                "map_id": int(row.get("map_id", -1)),
                "source_dbc_sha256": str(row.get("source_dbc_sha256", "")),
                "resolver": str(row.get("resolver", "WDBC")),
            }
            for row in _read_parquet(_dbc_path(root, build_id, "AreaTable"))
        ]
    maps = _read_parquet(_metadata_path(root, build_id, "map_names"))
    if not maps:
        maps = [
            {
                "build_id": build_id,
                "map_id": int(row["id"]),
                "name": str(row.get("name", "")),
                "instance_type": int(row.get("parent_id", 0)),
                "source_dbc_sha256": str(row.get("source_dbc_sha256", "")),
                "resolver": str(row.get("resolver", "WDBC")),
            }
            for row in _read_parquet(_dbc_path(root, build_id, "Map"))
        ]
    return {"areas": areas, "maps": maps}


def _match_area(
    src: dict[str, Any],
    dst_by_name: dict[str, list[dict[str, Any]]],
    dst_by_norm: dict[str, list[dict[str, Any]]],
    dst_by_id: dict[int, dict[str, Any]],
    src_by_id: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    name = str(src.get("name", ""))
    if not name:
        return {
            "dst_area_id": -1,
            "dst_name": "",
            "dst_parent_id": -1,
            "dst_map_id": -1,
            "match_kind": "unmatched",
            "confidence": 0.0,
            "candidate_count": 0,
        }

    candidates = dst_by_name.get(name, [])
    kind = "exact_name"
    confidence = 0.95
    if not candidates:
        candidates = dst_by_norm.get(_normalize(name), [])
        kind = "normalized_name"
        confidence = 0.85
    if not candidates:
        return {
            "dst_area_id": -1,
            "dst_name": "",
            "dst_parent_id": -1,
            "dst_map_id": -1,
            "match_kind": "unmatched",
            "confidence": 0.0,
            "candidate_count": 0,
        }

    chosen = candidates[0]
    if len(candidates) > 1:
        src_parent_name = str(src_by_id.get(int(src.get("parent_id", 0)), {}).get("name", ""))
        if src_parent_name:
            same_parent = [
                candidate
                for candidate in candidates
                if str(dst_by_id.get(int(candidate.get("parent_id", 0)), {}).get("name", ""))
                == src_parent_name
            ]
            if same_parent:
                chosen = same_parent[0]
                kind = f"{kind}_parent"
                confidence = min(1.0, confidence + 0.05)

    return {
        "dst_area_id": int(chosen.get("area_id", -1)),
        "dst_name": str(chosen.get("name", "")),
        "dst_parent_id": int(chosen.get("parent_id", -1)),
        "dst_map_id": int(chosen.get("map_id", -1)),
        "match_kind": kind,
        "confidence": float(confidence),
        "candidate_count": len(candidates),
    }


def build_area_crosswalk(
    archive: Path | str,
    src_build_id: str,
    dst_build_id: str,
    *,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build the derived, labelled cross-era AreaID mapping.

    Matching order: exact name, then normalized name (case/punctuation
    insensitive). When several destination rows share a name, the row whose
    parent name matches the source parent wins and the kind is suffixed
    ``_parent``. Unmatched rows are recorded with ``dst_area_id = -1`` — never
    guessed.
    """
    root = Path(archive)
    src = load_name_tables(root, src_build_id)["areas"]
    dst = load_name_tables(root, dst_build_id)["areas"]
    if not src:
        raise ValueError(
            f"no AreaTable rows for {src_build_id}; run the `dbc` verb first"
        )
    if not dst:
        raise ValueError(
            f"no AreaTable rows for {dst_build_id}; run the `dbc` verb first"
        )

    dst_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dst_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in dst:
        dst_by_name[str(row.get("name", ""))].append(row)
        dst_by_norm[_normalize(str(row.get("name", "")))].append(row)
    dst_by_id = {int(row["area_id"]): row for row in dst}
    src_by_id = {int(row["area_id"]): row for row in src}

    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    ambiguous = 0
    for source in src:
        match = _match_area(source, dst_by_name, dst_by_norm, dst_by_id, src_by_id)
        counts[match["match_kind"]] += 1
        if match["candidate_count"] > 1:
            ambiguous += 1
        rows.append(
            {
                "src_build_id": src_build_id,
                "dst_build_id": dst_build_id,
                "src_area_id": int(source["area_id"]),
                "src_name": str(source.get("name", "")),
                "src_parent_id": int(source.get("parent_id", -1)),
                "src_map_id": int(source.get("map_id", -1)),
                "dst_area_id": match["dst_area_id"],
                "dst_name": match["dst_name"],
                "dst_parent_id": match["dst_parent_id"],
                "dst_map_id": match["dst_map_id"],
                "match_kind": match["match_kind"],
                "confidence": match["confidence"],
                "candidate_count": match["candidate_count"],
                "derivation": CROSSWALK_DERIVATION,
            }
        )

    target = Path(out_dir) if out_dir else root / "derived" / "area_crosswalk"
    target.mkdir(parents=True, exist_ok=True)
    stem = f"{src_build_id}__{dst_build_id}"
    pq.write_table(
        pa.Table.from_pylist(rows, schema=CROSSWALK_SCHEMA),
        target / f"{stem}.parquet",
    )
    summary = {
        "src_build_id": src_build_id,
        "dst_build_id": dst_build_id,
        "rows": len(rows),
        "matched": len(rows) - counts.get("unmatched", 0),
        "unmatched": counts.get("unmatched", 0),
        "ambiguous": ambiguous,
        "match_kinds": dict(sorted(counts.items())),
        "derivation": CROSSWALK_DERIVATION,
        "schema_version": SCHEMA_VERSION,
    }
    (target / f"{stem}.summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _revision_build_id(archive: Path, rev_id: str) -> str:
    path = archive / "revisions.parquet"
    if not path.exists():
        raise ValueError(f"{path} is missing; the archive has no published revisions")
    for row in pq.read_table(path).to_pylist():
        if row["rev_id"] == rev_id:
            return str(row["build_id"])
    raise ValueError(f"unknown revision {rev_id!r}")


def _read_area_grid(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> np.ndarray | None:
    path = archive / "revisions" / rev_id / "signals" / map_name / "area_id_16"
    if path.exists():
        try:
            grid = PlainZarrArray(path).read_prefix((tile_y, tile_x))
            return np.asarray(grid, dtype=np.int32).reshape(CHUNK_GRID, CHUNK_GRID)
        except (IndexError, FileNotFoundError):
            return None
    return None


def _catalog_area_ids(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> np.ndarray | None:
    catalog = archive / "catalog.parquet"
    if not catalog.exists():
        return None
    ids = np.full(CHUNKS_PER_TILE, -1, dtype=np.int32)
    found = False
    for row in pq.read_table(catalog).to_pylist():
        if (
            row["rev_id"] == rev_id
            and row["map"] == map_name
            and int(row["tile_x"]) == tile_x
            and int(row["tile_y"]) == tile_y
            and int(row["chunk"]) >= 0
            and bool(row["present"])
        ):
            ids[int(row["chunk"])] = int(row.get("area_id", -1))
            found = True
    return ids if found else None


def resolve_tile_areas(
    archive: Path | str,
    rev_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
) -> dict[str, Any]:
    """Resolve one tile's per-chunk AreaIDs to names from the archive alone."""
    root = Path(archive)
    build_id = _revision_build_id(root, rev_id)
    areas = load_name_tables(root, build_id)["areas"]
    by_id = {int(row["area_id"]): row for row in areas}

    grid = _read_area_grid(root, rev_id, map_name, tile_x, tile_y)
    if grid is not None:
        flat = grid.reshape(-1)
        source = "area_id_16"
    else:
        flat = _catalog_area_ids(root, rev_id, map_name, tile_x, tile_y)
        source = "catalog.area_id"
    if flat is None:
        raise ValueError(
            f"no area ids for {map_name}/{tile_x}_{tile_y} in revision {rev_id}"
        )

    chunks: list[dict[str, Any]] = []
    unresolved = 0
    distinct: set[int] = set()
    for chunk, area_id in enumerate(int(value) for value in flat):
        row = by_id.get(area_id)
        if row is None:
            unresolved += 1
        else:
            distinct.add(area_id)
        chunks.append(
            {
                "chunk": chunk,
                "row": chunk // CHUNK_GRID,
                "col": chunk % CHUNK_GRID,
                "area_id": area_id,
                "area_name": str(row.get("name", "")) if row else "",
                "parent_id": int(row.get("parent_id", -1)) if row else -1,
                "map_id": int(row.get("map_id", -1)) if row else -1,
            }
        )

    return {
        "rev_id": rev_id,
        "build_id": build_id,
        "map": map_name,
        "tile": f"{tile_x}_{tile_y}",
        "source": source,
        "chunks": chunks,
        "distinct_areas": len(distinct),
        "unresolved_chunks": unresolved,
        "schema_version": SCHEMA_VERSION,
    }
