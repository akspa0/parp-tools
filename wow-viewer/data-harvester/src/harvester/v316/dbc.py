"""DBC name tables (Spec 316 T030, FR08).

Reads classic WDBC files from a loose client root and writes
``dbc/<build_id>/<table>.parquet``. DB2 (Cataclysm+) tables are recorded as
unsupported rather than guessed; the C# `DbcTableLoader` remains the authority
for those.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import SCHEMA_VERSION

#: Tables the archive resolves names for (data-model §9).
TABLES: tuple[str, ...] = (
    "AreaTable",
    "Map",
    "LiquidType",
    "Light",
    "GroundEffectDoodad",
    "GroundEffectTexture",
    "TextureFileData",
    "ManifestInterfaceData",
)

DBC_SCHEMA = pa.schema(
    [
        ("table", pa.string()),
        ("id", pa.int32()),
        ("name", pa.string()),
        ("parent_id", pa.int32()),
        # AreaTable field 1 is ContinentID (the map the area belongs to). Other
        # tables leave it at -1 so the column is uniform across every table.
        ("map_id", pa.int32()),
        ("extra", pa.string()),
        ("source_dbc_sha256", pa.string()),
        ("resolver", pa.string()),
    ]
)


@dataclass(frozen=True)
class DbcTable:
    table: str
    rows: list[dict[str, Any]]
    source_sha256: str
    resolver: str


def _read_wdbc(path: Path) -> tuple[int, int, int, bytes]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"WDBC":
        raise ValueError(f"{path} is not a WDBC file")
    record_count, field_count, record_size, string_size = struct.unpack_from("<IIII", data, 4)
    header = 20
    records_end = header + record_count * record_size
    strings_end = records_end + string_size
    if strings_end > len(data):
        raise ValueError(f"{path} is truncated")
    return record_count, field_count, record_size, data


def _string(strings: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(strings):
        return ""
    end = strings.find(b"\x00", offset)
    if end < 0:
        end = len(strings)
    return strings[offset:end].decode("utf-8", errors="replace")


def read_table(path: Path, table: str) -> DbcTable:
    """Read one WDBC table into ``(id, name, parent_id, extra)`` rows."""
    record_count, field_count, record_size, data = _read_wdbc(path)
    header = 20
    records_end = header + record_count * record_size
    strings = data[records_end:]
    rows: list[dict[str, Any]] = []
    for index in range(record_count):
        offset = header + index * record_size
        record = data[offset : offset + record_size]
        if len(record) < 8:
            continue
        row_id = struct.unpack_from("<I", record, 0)[0]
        name_offset = struct.unpack_from("<I", record, 4)[0]
        parent_id = struct.unpack_from("<I", record, 8)[0] if field_count >= 3 else 0
        # AreaTable field 1 is ContinentID; every other table's field 1 is not a
        # map id (Map.dbc field 1 is the directory string offset), so it stays -1.
        map_id = (
            struct.unpack_from("<I", record, 4)[0]
            if table == "AreaTable" and field_count >= 2
            else -1
        )
        rows.append(
            {
                "table": table,
                "id": int(row_id),
                "name": _string(strings, name_offset),
                "parent_id": int(parent_id),
                "map_id": int(map_id),
                "extra": "",
                "source_dbc_sha256": hashlib.sha256(data).hexdigest(),
                "resolver": "WDBC",
            }
        )
    return DbcTable(
        table=table,
        rows=rows,
        source_sha256=hashlib.sha256(data).hexdigest(),
        resolver="WDBC",
    )


def build_dbc_tables(
    client_root: Path | str,
    build_id: str,
    archive: Path | str,
    *,
    tables: tuple[str, ...] = TABLES,
) -> dict[str, Any]:
    """Read every available WDBC table and write Parquet name tables."""
    root = Path(client_root)
    target = Path(archive) / "dbc" / build_id
    target.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    missing: list[str] = []
    for table in tables:
        path = root / "DBFilesClient" / f"{table}.dbc"
        if not path.exists():
            missing.append(table)
            continue
        try:
            parsed = read_table(path, table)
        except ValueError:
            missing.append(table)
            continue
        pq.write_table(pa.Table.from_pylist(parsed.rows, schema=DBC_SCHEMA), target / f"{table}.parquet")
        written.append(table)
    return {
        "build_id": build_id,
        "written": written,
        "missing": missing,
        "schema_version": SCHEMA_VERSION,
    }
