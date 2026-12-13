"""``donor-stream-v1`` frame reader/writer (Spec 316 contracts/ingest.md §2).

Wire format::

    frame  := magic "D316" (4 bytes) | body_len (uint32 LE) | body
    body   := header_len (uint32 LE) | header (UTF-8 JSON) | payload (raw bytes)
    stream := frame* | "ENDS" (4 bytes) sentinel

The reader is strict: a bad magic, a truncated frame, a header/payload length
mismatch or a payload SHA-256 mismatch raises :class:`StreamProtocolError`.
Diagnostics never travel on the frame stream.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, BinaryIO

from .contracts import STREAM_VERSION, SignalForm, get_signal_spec

MAGIC = b"D316"
SENTINEL = b"ENDS"
_U32 = struct.Struct("<I")
#: Hard cap on one frame body (512 MiB) so a corrupt length cannot exhaust memory.
MAX_BODY_BYTES = 512 * 1024 * 1024

REQUIRED_HEADER_FIELDS: tuple[str, ...] = (
    "stream_version",
    "build_id",
    "map",
    "tile_x",
    "tile_y",
    "chunk_row",
    "chunk_col",
    "kind",
    "dtype",
    "shape",
    "payload_sha256",
    "source_path",
    "source_sha256",
    "source_bytes_sha256",
    "era_profile",
    "raw",
    "area_id",
    "mcnk_flags",
    "liquid_type",
    "wdl_region_id",
    "derivation",
)

#: Optional header fields used by the A2 plausibility checks.
OPTIONAL_HEADER_FIELDS: tuple[str, ...] = (
    "absent_reason",
    "pos_x",
    "pos_y",
    "pos_z",
    "layer_count",
    "chunk_kind",
)


class StreamProtocolError(RuntimeError):
    """A ``donor-stream-v1`` protocol violation (exit code 3)."""


@dataclass(frozen=True)
class Frame:
    """One decoded frame: JSON header plus raw payload bytes."""

    header: dict[str, Any]
    payload: bytes

    @property
    def kind(self) -> str:
        return str(self.header["kind"])

    @property
    def build_id(self) -> str:
        return str(self.header["build_id"])

    @property
    def map(self) -> str:
        return str(self.header["map"])

    @property
    def tile_x(self) -> int:
        return int(self.header["tile_x"])

    @property
    def tile_y(self) -> int:
        return int(self.header["tile_y"])

    @property
    def chunk_row(self) -> int:
        return int(self.header["chunk_row"])

    @property
    def chunk_col(self) -> int:
        return int(self.header["chunk_col"])

    @property
    def chunk(self) -> int:
        """Canonical MCNK index, or ``-1`` for tile-level kinds."""
        if self.chunk_row < 0 or self.chunk_col < 0:
            return -1
        return self.chunk_row * 16 + self.chunk_col

    @property
    def is_absent(self) -> bool:
        return bool(self.header.get("absent_reason"))

    @property
    def payload_sha256(self) -> str:
        return str(self.header["payload_sha256"])


def payload_digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def validate_header(header: dict[str, Any], payload: bytes) -> None:
    """Validate a header against the contract and its payload."""
    if not isinstance(header, dict):
        raise StreamProtocolError("frame header must be a JSON object")
    missing = [name for name in REQUIRED_HEADER_FIELDS if name not in header]
    if missing:
        raise StreamProtocolError(f"frame header missing required fields: {missing}")
    if header["stream_version"] != STREAM_VERSION:
        raise StreamProtocolError(
            f"unsupported stream_version {header['stream_version']!r}; expected {STREAM_VERSION!r}"
        )
    # Map-level raw blobs (raw_wdt/raw_wdl) carry tile_x = tile_y = -1.
    map_level = bool(header.get("raw")) and header["kind"] in ("raw_wdt", "raw_wdl")
    for name in ("tile_x", "tile_y"):
        value = header[name]
        if map_level:
            if value != -1:
                raise StreamProtocolError(
                    f"{name} must be -1 for map-level {header['kind']}, got {value!r}"
                )
        elif not isinstance(value, int) or not 0 <= value < 64:
            raise StreamProtocolError(f"{name} must be an int in 0..63, got {value!r}")
    for name in ("chunk_row", "chunk_col"):
        value = header[name]
        if not isinstance(value, int) or not -1 <= value < 16:
            raise StreamProtocolError(f"{name} must be an int in -1..15, got {value!r}")
    if (header["chunk_row"] < 0) != (header["chunk_col"] < 0):
        raise StreamProtocolError("chunk_row and chunk_col must both be -1 or both be >= 0")
    shape = header["shape"]
    if not isinstance(shape, list) or any(not isinstance(v, int) or v < 0 for v in shape):
        raise StreamProtocolError(f"shape must be a list of non-negative ints, got {shape!r}")
    digest = header["payload_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise StreamProtocolError("payload_sha256 must be a 64-character hex digest")
    actual = payload_digest(payload)
    if actual != digest.lower():
        raise StreamProtocolError(
            f"payload_sha256 mismatch: header {digest} != payload {actual}"
        )
    if not header.get("raw"):
        spec = get_signal_spec(str(header["kind"]))
        if spec.supported:
            if header["dtype"] != spec.dtype:
                raise StreamProtocolError(
                    f"dtype {header['dtype']!r} does not match {spec.kind} ({spec.dtype})"
                )
            # Only dense forms have a payload shape. RAGGED carries
            # ``[row_count, row_bytes]`` (validated by verify._check_ragged_structural);
            # BLOB/TABLE carry opaque bytes. Absent frames for any form use [0].
            if spec.form in (SignalForm.GRID, SignalForm.CHUNKGRID) and tuple(shape) != spec.payload_shape:
                raise StreamProtocolError(
                    f"shape {tuple(shape)} does not match {spec.kind} ({spec.payload_shape})"
                )


def encode_frame(header: dict[str, Any], payload: bytes) -> bytes:
    """Encode one frame (magic + length + header + payload)."""
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = _U32.pack(len(header_bytes)) + header_bytes + payload
    if len(body) > MAX_BODY_BYTES:
        raise StreamProtocolError(f"frame body {len(body)} exceeds {MAX_BODY_BYTES} bytes")
    return MAGIC + _U32.pack(len(body)) + body


def write_frame(stream: BinaryIO, header: dict[str, Any], payload: bytes) -> None:
    stream.write(encode_frame(header, payload))


def write_sentinel(stream: BinaryIO) -> None:
    stream.write(SENTINEL)


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise StreamProtocolError(f"truncated stream: wanted {count} bytes, got {len(data)}")
    return data


def read_frame(stream: BinaryIO) -> Frame | None:
    """Read one frame, or ``None`` at the ``ENDS`` sentinel / clean EOF."""
    magic = stream.read(4)
    if not magic:
        return None
    if magic == SENTINEL:
        return None
    if magic != MAGIC:
        raise StreamProtocolError(f"bad frame magic {magic!r}; expected {MAGIC!r}")
    (body_len,) = _U32.unpack(_read_exact(stream, 4))
    if body_len > MAX_BODY_BYTES:
        raise StreamProtocolError(f"frame body {body_len} exceeds {MAX_BODY_BYTES} bytes")
    body = _read_exact(stream, body_len)
    (header_len,) = _U32.unpack(body[:4])
    if header_len > body_len - 4:
        raise StreamProtocolError(
            f"header_len {header_len} exceeds body length {body_len - 4}"
        )
    header_bytes = body[4 : 4 + header_len]
    payload = body[4 + header_len :]
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StreamProtocolError(f"frame header is not valid UTF-8 JSON: {exc}") from exc
    validate_header(header, payload)
    return Frame(header=header, payload=payload)


def read_frames(stream: BinaryIO) -> Iterator[Frame]:
    """Yield frames until the sentinel or EOF."""
    while True:
        frame = read_frame(stream)
        if frame is None:
            return
        yield frame


def frames_from_bytes(data: bytes) -> Iterator[Frame]:
    """Convenience wrapper for tests and captured streams."""
    yield from read_frames(io.BytesIO(data))


def make_header(
    *,
    build_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
    kind: str,
    dtype: str,
    shape: tuple[int, ...] | list[int],
    payload: bytes,
    source_path: str,
    source_sha256: str,
    era_profile: str,
    chunk_row: int = -1,
    chunk_col: int = -1,
    raw: bool = False,
    area_id: int = -1,
    mcnk_flags: int = -1,
    liquid_type: int = -1,
    wdl_region_id: int = -1,
    derivation: str = "harvested",
    source_bytes_sha256: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a contract-complete header for a payload."""
    header: dict[str, Any] = {
        "stream_version": STREAM_VERSION,
        "build_id": build_id,
        "map": map_name,
        "tile_x": tile_x,
        "tile_y": tile_y,
        "chunk_row": chunk_row,
        "chunk_col": chunk_col,
        "kind": kind,
        "dtype": dtype,
        "shape": list(shape),
        "payload_sha256": payload_digest(payload),
        "source_path": source_path,
        "source_sha256": source_sha256,
        "source_bytes_sha256": source_bytes_sha256 or payload_digest(payload),
        "era_profile": era_profile,
        "raw": raw,
        "area_id": area_id,
        "mcnk_flags": mcnk_flags,
        "liquid_type": liquid_type,
        "wdl_region_id": wdl_region_id,
        "derivation": derivation,
    }
    for name, value in extra.items():
        if name in OPTIONAL_HEADER_FIELDS:
            header[name] = value
        else:
            raise ValueError(f"unknown optional header field {name!r}")
    return header
