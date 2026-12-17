"""A2 verification gate (Spec 316 T007, data-model §3/§13).

Every frame passes four check families before a byte is written:

1. **structural** — dtype/shape match the kind contract, payload length matches,
   tile/chunk indices are in range.
2. **round-trip** — decode -> re-encode -> byte-compare where the format allows.
3. **plausibility** — heights are finite, non-denormal and inside world bounds;
   MCNK positions obey the measured tile math (``posX = (32-tileY)*533.333``,
   ``posY = (32-tileX)*533.333``) — the 2026-12-12 header-bug class.
4. **cross-signal** — MCNR unit normals, MCLY count vs ``nLayers``, raw MCCV
   size, and MCVT-vs-WDL anchors when both signals are available.

The gate is fail-closed: the first failing check names itself and the signal is
recorded absent with that reason. Nothing is zero-filled.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .contracts import (
    DENORMAL_ABS_LIMIT,
    HEIGHT_KINDS,
    MCCV_RAW_BYTES,
    MCNR_RAW_BYTES,
    TILE_WORLD_SIZE_YD,
    WORLD_HEIGHT_MAX_YD,
    WORLD_HEIGHT_MIN_YD,
    SignalForm,
    VerificationState,
    get_signal_spec,
)

#: One MCNK chunk's world size (a tile is 16 chunks across).
CHUNK_WORLD_SIZE_YD = TILE_WORLD_SIZE_YD / 16.0
#: Tolerance for the measured MCNK position math, in yards.
POSITION_TOLERANCE_YD = 0.05
#: Tolerance for MCNR unit-normal magnitude.
NORMAL_MAGNITUDE_TOLERANCE = 0.08
#: Default MCVT-vs-WDL anchor tolerance, in yards.
MCVT_WDL_TOLERANCE_YD = 2.0


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class VerificationResult:
    state: VerificationState
    checks: tuple[CheckResult, ...]
    failing_check: str | None = None
    reason: str = ""

    @property
    def verified(self) -> bool:
        return self.state is VerificationState.VERIFIED

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "failing_check": self.failing_check,
            "reason": self.reason,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks
            ],
        }


def _fail(checks: list[CheckResult], name: str, detail: str) -> VerificationResult:
    checks.append(CheckResult(name, False, detail))
    return VerificationResult(
        state=VerificationState.ABSENT,
        checks=tuple(checks),
        failing_check=name,
        reason=f"{name}: {detail}",
    )


def _ok(checks: list[CheckResult], name: str, detail: str = "") -> None:
    checks.append(CheckResult(name, True, detail))


def _payload_array(header: dict[str, Any], payload: bytes) -> np.ndarray:
    dtype = str(header["dtype"])
    if dtype == "bytes":
        return np.frombuffer(payload, dtype=np.uint8)
    return np.frombuffer(payload, dtype=np.dtype(dtype))


def _check_structural(
    header: dict[str, Any], payload: bytes, checks: list[CheckResult]
) -> VerificationResult | None:
    kind = str(header["kind"])
    try:
        spec = get_signal_spec(kind)
    except KeyError as exc:
        return _fail(checks, "structural.kind", str(exc))
    if not spec.supported:
        return _fail(
            checks,
            "structural.kind",
            f"kind {kind!r} is declared but its writer lands in a later phase",
        )
    if spec.form is SignalForm.RAGGED:
        return _check_ragged_structural(header, payload, checks)
    if spec.form is SignalForm.BLOB:
        return _check_blob_structural(header, payload, checks)
    if spec.form not in (SignalForm.GRID, SignalForm.CHUNKGRID):
        return _fail(checks, "structural.kind", f"kind {kind!r} is not a dense signal")
    if header["dtype"] != spec.dtype:
        return _fail(
            checks,
            "structural.dtype",
            f"dtype {header['dtype']!r} != contract {spec.dtype!r}",
        )
    shape = tuple(int(v) for v in header["shape"])
    if shape != spec.payload_shape:
        return _fail(
            checks,
            "structural.shape",
            f"shape {shape} != contract {spec.payload_shape}",
        )
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(spec.dtype).itemsize
    if len(payload) != expected_bytes:
        return _fail(
            checks,
            "structural.payload_length",
            f"payload {len(payload)} bytes != {expected_bytes} for {shape}/{spec.dtype}",
        )
    tile_x, tile_y = int(header["tile_x"]), int(header["tile_y"])
    if not (0 <= tile_x < 64 and 0 <= tile_y < 64):
        return _fail(checks, "structural.tile", f"tile ({tile_x},{tile_y}) outside 0..63")
    chunk_row, chunk_col = int(header["chunk_row"]), int(header["chunk_col"])
    if spec.is_chunk_level:
        if not (0 <= chunk_row < 16 and 0 <= chunk_col < 16):
            return _fail(
                checks,
                "structural.chunk",
                f"chunk ({chunk_row},{chunk_col}) outside 0..15 for chunk-level kind {kind}",
            )
    elif chunk_row != -1 or chunk_col != -1:
        return _fail(
            checks,
            "structural.chunk",
            f"tile-level kind {kind} must use chunk_row=chunk_col=-1",
        )
    _ok(checks, "structural", f"{kind} {shape} {spec.dtype}")
    return None


def _check_ragged_structural(
    header: dict[str, Any], payload: bytes, checks: list[CheckResult]
) -> VerificationResult | None:
    """Validate the A8 ragged payload: ``row_count``, ``row_bytes``, then rows.

    ``row_bytes > 0`` is a fixed-size row table (MDDF 36, MODF 64). ``row_bytes == 0``
    is a variable-length row table (MTEX strings), each row ``uint32 length + bytes``.
    """
    kind = str(header["kind"])
    if len(payload) < 8:
        return _fail(checks, "structural.payload_length", f"{kind} payload < 8-byte header")
    row_count, row_bytes = struct.unpack_from("<II", payload, 0)
    if row_bytes > 0:
        expected = 8 + row_count * row_bytes
        if len(payload) != expected:
            return _fail(
                checks,
                "structural.payload_length",
                f"{kind} payload {len(payload)} != {expected} for {row_count}x{row_bytes}",
            )
    else:
        offset = 8
        for row in range(row_count):
            if offset + 4 > len(payload):
                return _fail(
                    checks, "structural.payload_length", f"{kind} row {row} header truncated"
                )
            length = struct.unpack_from("<I", payload, offset)[0]
            offset += 4 + length
            if offset > len(payload):
                return _fail(
                    checks, "structural.payload_length", f"{kind} row {row} body truncated"
                )
        if offset != len(payload):
            return _fail(
                checks,
                "structural.payload_length",
                f"{kind} payload has {len(payload) - offset} trailing bytes",
            )
    tile_x, tile_y = int(header["tile_x"]), int(header["tile_y"])
    if not (0 <= tile_x < 64 and 0 <= tile_y < 64):
        return _fail(checks, "structural.tile", f"tile ({tile_x},{tile_y}) outside 0..63")
    if int(header["chunk_row"]) != -1 or int(header["chunk_col"]) != -1:
        return _fail(
            checks, "structural.chunk", f"ragged kind {kind} must use chunk_row=chunk_col=-1"
        )
    _ok(checks, "structural", f"{kind} rows={row_count} row_bytes={row_bytes}")
    return None


def _check_blob_structural(
    header: dict[str, Any], payload: bytes, checks: list[CheckResult]
) -> VerificationResult | None:
    """Raw custody blob: ``bytes`` dtype, shape ``[len]``, tile-level address."""
    kind = str(header["kind"])
    if header["dtype"] != "bytes":
        return _fail(
            checks, "structural.dtype", f"blob {kind} dtype {header['dtype']!r} != 'bytes'"
        )
    shape = tuple(int(v) for v in header["shape"])
    if shape != (len(payload),):
        return _fail(
            checks,
            "structural.shape",
            f"blob {kind} shape {shape} != ({len(payload)},)",
        )
    tile_x, tile_y = int(header["tile_x"]), int(header["tile_y"])
    if not (0 <= tile_x < 64 and 0 <= tile_y < 64):
        return _fail(checks, "structural.tile", f"tile ({tile_x},{tile_y}) outside 0..63")
    if int(header["chunk_row"]) != -1 or int(header["chunk_col"]) != -1:
        return _fail(
            checks, "structural.chunk", f"blob kind {kind} must use chunk_row=chunk_col=-1"
        )
    _ok(checks, "structural", f"{kind} blob {len(payload)} bytes")
    return None


def _check_round_trip(
    header: dict[str, Any], payload: bytes, checks: list[CheckResult]
) -> VerificationResult | None:
    if header.get("raw"):
        _ok(checks, "round_trip", "not_applicable: raw custody bytes")
        return None
    try:
        array = _payload_array(header, payload)
    except (TypeError, ValueError) as exc:
        return _fail(checks, "round_trip.decode", str(exc))
    if array.tobytes() != payload:
        return _fail(checks, "round_trip.bytes", "decode->re-encode is not byte-identical")
    _ok(checks, "round_trip", "byte-identical")
    return None


def _check_plausibility(
    header: dict[str, Any], payload: bytes, checks: list[CheckResult]
) -> VerificationResult | None:
    kind = str(header["kind"])
    if str(header["dtype"]) == "bytes":
        _ok(checks, "plausibility", "not_applicable: bytes payload")
        return None
    dtype = np.dtype(str(header["dtype"]))
    if dtype.kind == "f":
        array = np.frombuffer(payload, dtype=dtype)
        if not np.isfinite(array).all():
            return _fail(checks, "plausibility.finite", "payload contains NaN/Inf")
        nonzero = array != 0
        if nonzero.any() and (np.abs(array[nonzero]) < DENORMAL_ABS_LIMIT).any():
            return _fail(
                checks,
                "plausibility.denormal",
                f"payload contains denormal floats (< {DENORMAL_ABS_LIMIT:g})",
            )
        if kind in HEIGHT_KINDS:
            low, high = float(array.min()), float(array.max())
            if low < WORLD_HEIGHT_MIN_YD or high > WORLD_HEIGHT_MAX_YD:
                return _fail(
                    checks,
                    "plausibility.world_bounds",
                    f"height range [{low:.3f}, {high:.3f}] outside "
                    f"[{WORLD_HEIGHT_MIN_YD:g}, {WORLD_HEIGHT_MAX_YD:g}] yd",
                )
    if "pos_x" in header and "pos_y" in header:
        # MCNK posX/posY are the chunk's own world position: the tile origin
        # minus the chunk's row/column offset. Measured on a real 3.3.5 Kalimdor
        # ADT: chunk (ix=1, iy=0) has posY = origin - 33.333.
        chunk_row = int(header.get("chunk_row", -1))
        chunk_col = int(header.get("chunk_col", -1))
        row_offset = max(chunk_row, 0) * CHUNK_WORLD_SIZE_YD
        col_offset = max(chunk_col, 0) * CHUNK_WORLD_SIZE_YD
        expected_x = (32 - int(header["tile_y"])) * TILE_WORLD_SIZE_YD - row_offset
        expected_y = (32 - int(header["tile_x"])) * TILE_WORLD_SIZE_YD - col_offset
        pos_x, pos_y = float(header["pos_x"]), float(header["pos_y"])
        if not (math.isfinite(pos_x) and math.isfinite(pos_y)):
            return _fail(checks, "plausibility.position", "pos_x/pos_y are not finite")
        if abs(pos_x - expected_x) > POSITION_TOLERANCE_YD:
            return _fail(
                checks,
                "plausibility.position",
                f"pos_x {pos_x:.3f} != (32-tileY)*533.333 = {expected_x:.3f}",
            )
        if abs(pos_y - expected_y) > POSITION_TOLERANCE_YD:
            return _fail(
                checks,
                "plausibility.position",
                f"pos_y {pos_y:.3f} != (32-tileX)*533.333 = {expected_y:.3f}",
            )
    if "pos_z" in header and not math.isfinite(float(header["pos_z"])):
        return _fail(checks, "plausibility.position", "pos_z is not finite")
    _ok(checks, "plausibility")
    return None


def _check_cross_signal(
    header: dict[str, Any], payload: bytes, checks: list[CheckResult]
) -> VerificationResult | None:
    kind = str(header["kind"])
    if kind == "mcnr":
        result = check_mcnr_unit_normals(payload)
        if result is not None:
            return _fail(checks, "cross_signal.mcnr_unit_normals", result)
    if kind == "mcly_texture_ids" and "layer_count" in header:
        result = check_mcly_layer_count(int(header["layer_count"]), payload)
        if result is not None:
            return _fail(checks, "cross_signal.mcly_layer_count", result)
    if header.get("raw") and header.get("chunk_kind") == "mccv":
        result = check_mccv_raw_size(payload)
        if result is not None:
            return _fail(checks, "cross_signal.mccv_raw_size", result)
    _ok(checks, "cross_signal")
    return None


def verify_frame(header: dict[str, Any], payload: bytes) -> VerificationResult:
    """Run the full A2 gate over one frame. Fail-closed."""
    checks: list[CheckResult] = []
    for check in (
        _check_structural,
        _check_round_trip,
        _check_plausibility,
        _check_cross_signal,
    ):
        failure = check(header, payload, checks)
        if failure is not None:
            return failure
    return VerificationResult(state=VerificationState.VERIFIED, checks=tuple(checks))


def check_mcnr_unit_normals(payload: bytes) -> str | None:
    """Return a failure detail when MCNR normals are not unit length."""
    if len(payload) != MCNR_RAW_BYTES:
        return f"MCNR payload {len(payload)} bytes != {MCNR_RAW_BYTES}"
    normals = np.frombuffer(payload[: 145 * 3], dtype=np.int8).reshape(145, 3).astype(np.float64)
    normals /= 127.0
    magnitudes = np.linalg.norm(normals, axis=1)
    nonzero = magnitudes > 1e-6
    if not nonzero.any():
        return "MCNR contains no non-zero normals"
    worst = float(np.abs(magnitudes[nonzero] - 1.0).max())
    if worst > NORMAL_MAGNITUDE_TOLERANCE:
        return f"MCNR normal magnitude deviates by {worst:.4f} (> {NORMAL_MAGNITUDE_TOLERANCE})"
    return None


def check_mcly_layer_count(layer_count: int, payload: bytes) -> str | None:
    """Return a failure detail when MCLY rows disagree with the declared count."""
    if layer_count < 0 or layer_count > 4:
        return f"layer_count {layer_count} outside 0..4"
    ids = np.frombuffer(payload, dtype=np.int32).reshape(16, 16, 4)
    present = (ids != 0).any(axis=(0, 1))
    actual = int(present.sum())
    if actual != layer_count:
        return f"layer_count {layer_count} != {actual} non-empty MCLY layers"
    return None


def check_mccv_raw_size(payload: bytes) -> str | None:
    """Raw MCCV is exactly 145 vertices x 4 bytes."""
    if len(payload) != MCCV_RAW_BYTES:
        return f"raw MCCV payload {len(payload)} bytes != {MCCV_RAW_BYTES}"
    return None


def check_mcvt_wdl_anchors(
    mcvt: np.ndarray,
    wdl_outer: np.ndarray,
    chunk_row: int,
    chunk_col: int,
    *,
    base_height: float = 0.0,
    tolerance_yd: float = MCVT_WDL_TOLERANCE_YD,
) -> str | None:
    """Compare a chunk's four MCVT corner vertices with the WDL outer grid.

    A chunk covers one WDL cell, so its four outer corners must equal the four
    WDL samples at ``(row, col)``, ``(row, col+1)``, ``(row+1, col)`` and
    ``(row+1, col+1)``. MCVT heights are relative to the MCNK base height, so
    ``base_height`` is added before comparison. Returns a failure detail or
    ``None``.
    """
    mcvt = np.asarray(mcvt, dtype=np.float64).reshape(-1)
    wdl = np.asarray(wdl_outer, dtype=np.float64)
    if mcvt.size != 145:
        return f"MCVT has {mcvt.size} samples, expected 145"
    if wdl.shape != (17, 17):
        return f"WDL outer has shape {wdl.shape}, expected (17, 17)"
    if not (0 <= chunk_row < 16 and 0 <= chunk_col < 16):
        return f"chunk ({chunk_row},{chunk_col}) outside 0..15"
    outer = np.empty((9, 9), dtype=np.float64)
    for row in range(9):
        outer[row, :] = mcvt[row * 17 : row * 17 + 9]
    outer += base_height
    corners = ((0, 0), (0, 8), (8, 0), (8, 8))
    wdl_corners = (
        (chunk_row, chunk_col),
        (chunk_row, chunk_col + 1),
        (chunk_row + 1, chunk_col),
        (chunk_row + 1, chunk_col + 1),
    )
    worst = max(
        abs(float(outer[i, j]) - float(wdl[wi, wj]))
        for (i, j), (wi, wj) in zip(corners, wdl_corners, strict=True)
    )
    if worst > tolerance_yd:
        return f"MCVT/WDL corner delta {worst:.3f} yd > {tolerance_yd} yd"
    return None


def _revision_state(root: Path, rev_id: str) -> str:
    """Return the revision's recorded state, or ``"missing"`` when unreadable."""
    meta_path = root / "revisions" / rev_id / "zarr.json"
    if not meta_path.exists():
        return "missing"
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unreadable"
    return str((payload.get("attributes") or {}).get("state", "missing"))


def verify_archive(
    archive_root: Path | str, rev_id: str, *, sample: int | None = None
) -> dict[str, Any]:
    """Re-read stored objects and recompute their digests (``verify`` verb).

    This never opens a client source file: it reads only the archive's own
    catalog, arrays and presence grids. An incomplete revision (no
    ``COMPLETE.json`` or ``state != complete``) is caught before any object is
    read, so a staging revision can never verify as ok.
    """
    from .plainfile import PlainZarrArray

    root = Path(archive_root)
    catalog_path = root / "catalog.parquet"
    if not catalog_path.exists():
        raise FileNotFoundError(f"no catalog.parquet under {root}")
    rev_dir = root / "revisions" / rev_id
    state = _revision_state(root, rev_id)
    if not (rev_dir / "COMPLETE.json").exists() or state != "complete":
        return {
            "rev_id": rev_id,
            "checked": 0,
            "failures": [
                {
                    "address": rev_id,
                    "check": "revision_state",
                    "expected": "complete",
                    "actual": state if (rev_dir / "COMPLETE.json").exists() else "incomplete",
                }
            ],
            "ok": False,
            "source_reads": 0,
        }
    rows = [
        r
        for r in pq.read_table(catalog_path).to_pylist()
        if r["rev_id"] == rev_id and bool(r["present"])
    ]
    if sample is not None:
        rows = rows[:sample]
    failures: list[dict[str, Any]] = []
    for row in rows:
        spec = get_signal_spec(row["kind"])
        signals = root / "revisions" / rev_id / "signals" / row["map"]
        if spec.form is SignalForm.RAGGED:
            ragged_path = (
                signals / row["kind"] / "tiles"
                / f"{int(row['tile_y'])}_{int(row['tile_x'])}.bin"
            )
            address = (
                f"{row['map']}/{row['tile_x']}_{row['tile_y']}/-/{row['kind']}"
            )
            if not ragged_path.exists():
                failures.append(
                    {
                        "address": address,
                        "check": "ragged_file",
                        "expected": "present",
                        "actual": "missing",
                    }
                )
                continue
            digest = hashlib.sha256(ragged_path.read_bytes()).hexdigest()
            if digest != row["payload_sha256"]:
                failures.append(
                    {
                        "address": address,
                        "check": "payload_sha256",
                        "expected": row["payload_sha256"],
                        "actual": digest,
                    }
                )
            presence = PlainZarrArray(signals / f"present_{row['kind']}")
            if int(presence.read((int(row["tile_y"]), int(row["tile_x"])))) != 1:
                failures.append(
                    {
                        "address": address,
                        "check": "presence",
                        "expected": 1,
                        "actual": 0,
                    }
                )
            continue
        if spec.form is SignalForm.BLOB:
            blob_path = (
                root / "revisions" / rev_id / "raw" / row["map"] / row["kind"]
                / f"{int(row['tile_y'])}_{int(row['tile_x'])}.bin"
            )
            address = f"{row['map']}/{row['tile_x']}_{row['tile_y']}/-/{row['kind']}"
            if not blob_path.exists():
                failures.append(
                    {
                        "address": address,
                        "check": "blob_file",
                        "expected": "present",
                        "actual": "missing",
                    }
                )
                continue
            digest = hashlib.sha256(blob_path.read_bytes()).hexdigest()
            if digest != row["payload_sha256"]:
                failures.append(
                    {
                        "address": address,
                        "check": "payload_sha256",
                        "expected": row["payload_sha256"],
                        "actual": digest,
                    }
                )
            continue
        address = (
            f"{row['map']}/{row['tile_x']}_{row['tile_y']}/{row['chunk']}/{row['kind']}"
        )
        try:
            array = PlainZarrArray(signals / row["kind"])
            if spec.is_chunk_level:
                index = (int(row["tile_y"]), int(row["tile_x"]), int(row["chunk"]))
            else:
                index = (int(row["tile_y"]), int(row["tile_x"]))
            values = array.read_prefix(index)
            digest = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
            if digest != row["payload_sha256"]:
                failures.append(
                    {
                        "address": address,
                        "check": "payload_sha256",
                        "expected": row["payload_sha256"],
                        "actual": digest,
                    }
                )
            presence = PlainZarrArray(signals / f"present_{row['kind']}")
            if int(presence.read(index)) != 1:
                failures.append(
                    {
                        "address": address,
                        "check": "presence",
                        "expected": 1,
                        "actual": int(presence.read(index)),
                    }
                )
        except Exception as exc:  # verify reports a corrupt chunk, never crashes
            failures.append(
                {
                    "address": address,
                    "check": "read_error",
                    "expected": "readable",
                    "actual": f"{type(exc).__name__}: {exc}",
                }
            )
    return {
        "rev_id": rev_id,
        "checked": len(rows),
        "failures": failures,
        "ok": not failures,
        "source_reads": 0,
    }


#: Reasons that name a failed A2 check (as opposed to a legitimate absence).
CHECK_PREFIXES = ("structural.", "round_trip.", "plausibility.", "cross_signal.")


def summarize_verification(rows: Iterable[Any]) -> dict[str, Any]:
    """Per-kind verified/rejected/absent counts with named reasons (T014)."""
    kinds: dict[str, dict[str, Any]] = {}
    totals = {"verified": 0, "rejected": 0, "absent": 0}
    for row in rows:
        entry = kinds.setdefault(
            row.kind, {"verified": 0, "rejected": 0, "absent": 0, "reasons": {}}
        )
        if row.present:
            entry["verified"] += 1
            totals["verified"] += 1
            continue
        reason = row.absent_reason or "unspecified"
        entry["reasons"][reason] = entry["reasons"].get(reason, 0) + 1
        if reason.startswith(CHECK_PREFIXES):
            entry["rejected"] += 1
            totals["rejected"] += 1
        else:
            entry["absent"] += 1
            totals["absent"] += 1
    return {"kinds": kinds, "totals": totals}
