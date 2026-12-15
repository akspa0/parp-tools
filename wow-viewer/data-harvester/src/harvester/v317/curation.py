"""Curation wrapper for Spec 317 (T009).

One place that runs the v50/v60-style gates over a donor or a rebuilt tile and
returns a record with a **named** reason on any non-accepted verdict. The
semantics mirror ``harvester.mismatch_detector`` (height/normal mismatch),
``harvester.v16_curation`` (non-finite/denormal) and ``harvester.v50.verify_v18``
(has-flag truthfulness); this module is the single authority for the rebuild
lane and never silently drops a subject.

Required gates (finite, denormal, world bounds) always run. Optional gates
(height/normal, has-flag) run only when their input exists; an absent optional
gate is recorded ``unavailable`` and does not block the subject.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .heightio import GRID, WORLD_MAX_YD

MISMATCH_ANGLE_DEG = 35.0
MISMATCH_MIN_RELIEF_YD = 1.0
DENORMAL_ABS = 1e-30


class CurationError(ValueError):
    """A curation record violates the Spec 317 contract."""


class CurationVerdict(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class GateResult:
    name: str
    verdict: CurationVerdict
    detail: str = ""
    required: bool = True


@dataclass
class CurationRecord:
    subject: str
    gates: list[GateResult] = field(default_factory=list)
    verdict: CurationVerdict = CurationVerdict.ACCEPTED
    reason: str = ""
    difficulty_bucket: str | None = None
    relief_class: str | None = None

    def to_row(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "verdict": str(self.verdict),
            "reason": self.reason,
            "difficulty_bucket": self.difficulty_bucket,
            "relief_class": self.relief_class,
            "gates": ";".join(f"{gate.name}={gate.verdict}:{gate.detail}" for gate in self.gates),
        }


def relief_class_for(height: Any) -> str:
    values = np.asarray(height, dtype=np.float64)
    span = float(values.max() - values.min()) if values.size else 0.0
    if span < 1.0:
        return "flat"
    if span < 50.0:
        return "low"
    if span < 300.0:
        return "medium"
    return "high"


def analytic_normals(height: Any) -> np.ndarray:
    """``N = normalize(-dh/dx, -dh/dy, 1)`` on the dense grid."""
    values = np.asarray(height, dtype=np.float64)
    dy, dx = np.gradient(values)
    normals = np.stack((-dx, -dy, np.ones_like(values)), axis=-1)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals / np.where(length == 0.0, 1.0, length)


def _gate_finite(height: np.ndarray) -> GateResult:
    if not np.isfinite(height).all():
        return GateResult("finite", CurationVerdict.REJECTED, "non_finite_height")
    return GateResult("finite", CurationVerdict.ACCEPTED)


def _gate_denormal(height: np.ndarray) -> GateResult:
    nonzero = height[height != 0.0]
    if nonzero.size and float(np.abs(nonzero).min()) < DENORMAL_ABS:
        return GateResult("denormal", CurationVerdict.REJECTED, "denormal_height")
    return GateResult("denormal", CurationVerdict.ACCEPTED)


def _gate_world_bounds(height: np.ndarray) -> GateResult:
    if float(np.abs(height).max()) > WORLD_MAX_YD:
        return GateResult("world_bounds", CurationVerdict.REJECTED, "out_of_world_bounds")
    return GateResult("world_bounds", CurationVerdict.ACCEPTED)


def _gate_height_normal(height: np.ndarray, normals: Any | None) -> GateResult:
    if normals is None:
        return GateResult(
            "height_normal", CurationVerdict.UNAVAILABLE, "normals_absent", required=False
        )
    provided = np.asarray(normals, dtype=np.float64)
    if provided.shape != (GRID, GRID, 3):
        return GateResult(
            "height_normal",
            CurationVerdict.UNAVAILABLE,
            f"bad_shape:{provided.shape}",
            required=False,
        )
    relief = float(height.max() - height.min())
    if relief < MISMATCH_MIN_RELIEF_YD:
        return GateResult("height_normal", CurationVerdict.ACCEPTED, "flat_tile")
    analytic = analytic_normals(height)
    cosine = np.clip(np.sum(analytic * provided, axis=-1), -1.0, 1.0)
    mean_angle = float(np.degrees(np.arccos(cosine)).mean())
    if mean_angle > MISMATCH_ANGLE_DEG:
        return GateResult(
            "height_normal",
            CurationVerdict.REJECTED,
            f"height_normal_mismatch:{mean_angle:.1f}deg",
        )
    return GateResult("height_normal", CurationVerdict.ACCEPTED, f"{mean_angle:.1f}deg")


def _gate_has_flag(flags: dict[str, Any] | None) -> GateResult:
    if not flags:
        return GateResult("has_flag", CurationVerdict.UNAVAILABLE, "flags_absent", required=False)
    for name, payload in flags.items():
        claimed = bool(payload.get("claimed"))
        content = bool(payload.get("content"))
        if claimed and not content:
            return GateResult("has_flag", CurationVerdict.REJECTED, f"false_{name}_claims_present")
        if content and not claimed:
            return GateResult("has_flag", CurationVerdict.REJECTED, f"false_{name}_claims_absent")
    return GateResult("has_flag", CurationVerdict.ACCEPTED)


def _finish(subject: str, gates: list[GateResult], height: np.ndarray) -> CurationRecord:
    rejected = [gate for gate in gates if gate.verdict is CurationVerdict.REJECTED]
    unavailable = [
        gate for gate in gates if gate.verdict is CurationVerdict.UNAVAILABLE and gate.required
    ]
    if rejected:
        verdict = CurationVerdict.REJECTED
        reason = rejected[0].detail or rejected[0].name
    elif unavailable:
        verdict = CurationVerdict.UNAVAILABLE
        reason = "gate_unavailable:" + ",".join(gate.name for gate in unavailable)
    else:
        verdict = CurationVerdict.ACCEPTED
        reason = ""
    record = CurationRecord(
        subject=subject,
        gates=gates,
        verdict=verdict,
        reason=reason,
        relief_class=relief_class_for(height),
    )
    validate_record(record)
    return record


def curate_height_field(
    height: Any,
    *,
    subject: str = "tile",
    normals: Any | None = None,
    flags: dict[str, Any] | None = None,
) -> CurationRecord:
    """Run every gate over one height field and return the record."""
    values = np.asarray(height, dtype=np.float64)
    if values.shape != (GRID, GRID):
        raise CurationError(f"height must be ({GRID}, {GRID}), got {values.shape}")
    gates = [
        _gate_finite(values),
        _gate_denormal(values),
        _gate_world_bounds(values),
        _gate_height_normal(values, normals),
        _gate_has_flag(flags),
    ]
    return _finish(subject, gates, values)


def curate_donor(
    height: Any,
    *,
    build: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    normals: Any | None = None,
    flags: dict[str, Any] | None = None,
) -> CurationRecord:
    subject = f"donor:{build}/{map_name}/{tile_x}_{tile_y}"
    return curate_height_field(height, subject=subject, normals=normals, flags=flags)


def curate_donors(
    donors: Iterable[dict[str, Any]],
    *,
    normals_by_subject: Mapping[str, Any] | None = None,
    flags_by_subject: Mapping[str, dict[str, Any]] | None = None,
) -> list[CurationRecord]:
    """Run the gates on every donor tile before it can supply a residual (T029).

    A donor without a height field is recorded ``unavailable`` with a named reason, never
    silently skipped.
    """
    normals_by_subject = normals_by_subject or {}
    flags_by_subject = flags_by_subject or {}
    records: list[CurationRecord] = []
    for donor in donors:
        subject = (
            f"donor:{donor['build']}/{donor['map']}/"
            f"{int(donor['tile_x'])}_{int(donor['tile_y'])}"
        )
        height = donor.get("height_257")
        if height is None:
            record = CurationRecord(
                subject=subject,
                verdict=CurationVerdict.UNAVAILABLE,
                reason="height_absent",
            )
            validate_record(record)
            records.append(record)
            continue
        records.append(
            curate_height_field(
                height,
                subject=subject,
                normals=normals_by_subject.get(subject),
                flags=flags_by_subject.get(subject),
            )
        )
    return records


def validate_record(record: CurationRecord) -> None:
    if record.verdict is not CurationVerdict.ACCEPTED and not record.reason.strip():
        raise CurationError(f"silent_drop:{record.subject}")
    if record.verdict is CurationVerdict.ACCEPTED and record.reason.strip():
        raise CurationError(f"accepted_with_reason:{record.subject}")


def _curation_schema() -> pa.Schema:
    return pa.schema(
        [
            ("subject", pa.string()),
            ("verdict", pa.string()),
            ("reason", pa.string()),
            ("difficulty_bucket", pa.string()),
            ("relief_class", pa.string()),
            ("gates", pa.string()),
        ]
    )


def write_curation(path: str | Path, records: Iterable[CurationRecord]) -> None:
    rows = sorted((record.to_row() for record in records), key=lambda row: row["subject"])
    table = pa.Table.from_pylist(rows, schema=_curation_schema())
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


def read_curation(path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(Path(path)).to_pylist()
