"""Run manifest for Spec 317 (T008).

``run.json`` carries the run identity and fingerprints; ``manifest.parquet``
carries one row per output tile. Absolute machine paths never appear in a row.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

MANIFEST_COLUMNS = (
    "tile_x",
    "tile_y",
    "action",
    "source",
    "model_key",
    "confidence",
    "curation_verdict",
    "curation_reason",
    "object_mask",
    "chunks_written",
    "missing_chunks",
    "donor_chunks",
    "estimate_chunks",
    "prior_chunks",
    "seam_max_error_yd",
    "mccv",
    "textures",
    "adt_sha256",
    "base_sha256",
)

ACTIONS = frozenset({"preserved", "rebuilt", "skipped"})
CURATION_VERDICTS = frozenset({"accepted", "rejected", "unavailable"})
OBJECT_MASK_STATES = frozenset({"present", "unavailable", "mask_implausible"})


class ManifestError(ValueError):
    """A manifest row or header violates the Spec 317 contract."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def fingerprint_dir(path: str | Path) -> str:
    """Hash the sorted (name, size) list of a directory; never the absolute path."""
    root = Path(path)
    if not root.is_dir():
        raise ManifestError(f"not a directory: {root}")
    digest = hashlib.sha256()
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if entry.is_file():
            digest.update(entry.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(entry.stat().st_size).encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()


@dataclass
class RunHeader:
    run_id: str
    started_utc: str
    finished_utc: str | None = None
    minimap_dir_fingerprint: str = ""
    base_dir_fingerprint: str = ""
    model_root_fingerprint: str = ""
    model_key: str = ""
    sam_model_key: str | None = None
    code_version: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "minimap_dir_fingerprint": self.minimap_dir_fingerprint,
            "base_dir_fingerprint": self.base_dir_fingerprint,
            "model_root_fingerprint": self.model_root_fingerprint,
            "model_key": self.model_key,
            "sam_model_key": self.sam_model_key,
            "code_version": self.code_version,
            "arguments": self.arguments,
            "counts": self.counts,
        }

    @classmethod
    def new(cls, run_id: str, **kwargs: Any) -> RunHeader:
        return cls(run_id=run_id, started_utc=_utc_now(), **kwargs)


def write_run_json(path: str | Path, header: RunHeader) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(header.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def read_run_json(path: str | Path) -> RunHeader:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunHeader(
        run_id=str(payload["run_id"]),
        started_utc=str(payload["started_utc"]),
        finished_utc=payload.get("finished_utc"),
        minimap_dir_fingerprint=str(payload.get("minimap_dir_fingerprint", "")),
        base_dir_fingerprint=str(payload.get("base_dir_fingerprint", "")),
        model_root_fingerprint=str(payload.get("model_root_fingerprint", "")),
        model_key=str(payload.get("model_key", "")),
        sam_model_key=payload.get("sam_model_key"),
        code_version=str(payload.get("code_version", "")),
        arguments=dict(payload.get("arguments", {})),
        counts=dict(payload.get("counts", {})),
    )


def _manifest_schema() -> pa.Schema:
    return pa.schema(
        [
            ("tile_x", pa.int32()),
            ("tile_y", pa.int32()),
            ("action", pa.string()),
            ("source", pa.string()),
            ("model_key", pa.string()),
            ("confidence", pa.float32()),
            ("curation_verdict", pa.string()),
            ("curation_reason", pa.string()),
            ("object_mask", pa.string()),
            ("chunks_written", pa.int32()),
            ("missing_chunks", pa.int32()),
            ("donor_chunks", pa.int32()),
            ("estimate_chunks", pa.int32()),
            ("prior_chunks", pa.int32()),
            ("seam_max_error_yd", pa.float32()),
            ("mccv", pa.bool_()),
            ("textures", pa.bool_()),
            ("adt_sha256", pa.string()),
            ("base_sha256", pa.string()),
        ]
    )


def write_manifest(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=lambda row: (int(row["tile_y"]), int(row["tile_x"])))
    table = pa.Table.from_pylist(ordered, schema=_manifest_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(Path(path)).to_pylist()


def validate_manifest(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Return named failures; an empty list means the manifest is valid."""
    failures: list[str] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        tile = (int(row["tile_x"]), int(row["tile_y"]))
        if tile in seen:
            failures.append(f"duplicate_tile:{tile[0]}_{tile[1]}")
        seen.add(tile)
        action = str(row["action"])
        if action not in ACTIONS:
            failures.append(f"bad_action:{tile[0]}_{tile[1]}:{action}")
        if not str(row.get("model_key") or "").strip():
            failures.append(f"missing_model_key:{tile[0]}_{tile[1]}")
        verdict = str(row.get("curation_verdict") or "")
        if verdict not in CURATION_VERDICTS:
            failures.append(f"bad_curation_verdict:{tile[0]}_{tile[1]}:{verdict}")
        if verdict != "accepted" and not str(row.get("curation_reason") or "").strip():
            failures.append(f"silent_drop:{tile[0]}_{tile[1]}")
        mask_state = str(row.get("object_mask") or "")
        if mask_state and mask_state not in OBJECT_MASK_STATES:
            failures.append(f"bad_object_mask:{tile[0]}_{tile[1]}:{mask_state}")
        if action == "rebuilt":
            if int(row.get("chunks_written") or 0) != 256:
                failures.append(f"chunks_written_not_256:{tile[0]}_{tile[1]}")
            if int(row.get("missing_chunks") or 0) != 0:
                failures.append(f"missing_chunks:{tile[0]}_{tile[1]}")
            parts = (
                int(row.get("donor_chunks") or 0)
                + int(row.get("estimate_chunks") or 0)
                + int(row.get("prior_chunks") or 0)
            )
            if parts != 256:
                failures.append(f"chunk_sources_not_256:{tile[0]}_{tile[1]}:{parts}")
            if not bool(row.get("mccv")):
                failures.append(f"missing_mccv:{tile[0]}_{tile[1]}")
        if action == "preserved":
            if str(row.get("adt_sha256") or "") != str(row.get("base_sha256") or ""):
                failures.append(f"preserved_hash_mismatch:{tile[0]}_{tile[1]}")
    return failures
