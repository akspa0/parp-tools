"""Synthetic era-format ADT fixtures for Spec 316 tests (T001).

These are **fixtures**, not a claim of full format support. They reproduce the
structural facts the Phase 1/2 code depends on:

* alpha 0.5.3 — headerless 256 x 145 float32 terrain (no MCNK headers);
* LK monolithic — MVER + MHDR + MCIN + 256 MCNK with the measured header layout
  (``posX`` 0x68, ``posY`` 0x6C, ``posZ`` 0x70) and an MCVT sub-chunk;
* Cataclysm split — an LK-shaped root plus ``_obj0`` / ``_tex0`` companions.

Heights are generated from a smooth deterministic field so MCVT outer vertices
agree with the tile's WDL outer grid.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from harvester.v316.stream import make_header, write_frame, write_sentinel

TILE_WORLD_SIZE = 533.3333333333334
FIXED_SHA = "0" * 64


def _field(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    return (
        40.0 * np.sin((x + seed) * 0.11)
        + 25.0 * np.cos((y - seed) * 0.07)
        + 0.05 * x * y
    )


def synthetic_wdl_outer(seed: int = 0) -> np.ndarray:
    """A 17x17 tile-level outer height grid in yards."""
    coords = np.arange(17, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    return _field(gx, gy, seed).astype(np.float32)


def synthetic_mcvt(
    seed: int = 0, chunk_row: int = 0, chunk_col: int = 0, base_height: float = 0.0
) -> np.ndarray:
    """A 145-sample MCVT payload whose 4 chunk corners match the WDL outer grid.

    A chunk covers one WDL cell, so its 9x9 outer vertices are the bilinear
    interpolation of the four WDL corner samples; the 8x8 inner vertices are the
    average of their four outer neighbours.
    """
    wdl = synthetic_wdl_outer(seed).astype(np.float64)
    c00 = wdl[chunk_row, chunk_col]
    c01 = wdl[chunk_row, chunk_col + 1]
    c10 = wdl[chunk_row + 1, chunk_col]
    c11 = wdl[chunk_row + 1, chunk_col + 1]
    outer = np.empty((9, 9), dtype=np.float64)
    for i in range(9):
        u = i / 8.0
        for j in range(9):
            v = j / 8.0
            outer[i, j] = (
                (1 - u) * (1 - v) * c00
                + (1 - u) * v * c01
                + u * (1 - v) * c10
                + u * v * c11
            )
    values = np.zeros(145, dtype=np.float64)
    for row in range(9):
        values[row * 17 : row * 17 + 9] = outer[row]
    for row in range(8):
        values[row * 17 + 9 : row * 17 + 17] = (
            outer[row, :8] + outer[row, 1:] + outer[row + 1, :8] + outer[row + 1, 1:]
        ) / 4.0
    return (values - base_height).astype(np.float32)


def synthetic_height_257(seed: int = 0) -> np.ndarray:
    coords = np.arange(257, dtype=np.float64) / 16.0
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    return _field(gx, gy, seed).astype(np.float32)


def synthetic_mcnr() -> bytes:
    normals = np.zeros((145, 3), dtype=np.int8)
    normals[:, 2] = 127
    return normals.tobytes() + b"\x00" * 13


def synthetic_mcly(layer_count: int = 1) -> bytes:
    ids = np.zeros((16, 16, 4), dtype=np.int32)
    for layer in range(layer_count):
        ids[:, :, layer] = 100 + layer
    return ids.tobytes()


def _mcnk(
    tile_x: int,
    tile_y: int,
    chunk_row: int,
    chunk_col: int,
    seed: int,
    base_height: float,
) -> bytes:
    mcvt = synthetic_mcvt(seed, chunk_row, chunk_col, base_height)
    mcvt_chunk = b"MCVT" + struct.pack("<I", mcvt.nbytes) + mcvt.tobytes()
    header = bytearray(128)
    struct.pack_into("<I", header, 0x00, 0)  # flags
    struct.pack_into("<I", header, 0x04, chunk_col)  # indexX
    struct.pack_into("<I", header, 0x08, chunk_row)  # indexY
    struct.pack_into("<I", header, 0x0C, 1)  # nLayers
    # MCNK offsets are relative to the MCNK chunk start (the FourCC), matching
    # LkAdtWriter: the MCVT FourCC sits at 128, its payload at 136.
    struct.pack_into("<I", header, 0x14, 136)  # ofsHeight (MCVT payload)
    struct.pack_into("<I", header, 0x18, 0)  # ofsNormal (absent)
    struct.pack_into("<I", header, 0x34, 394)  # areaid
    struct.pack_into("<H", header, 0x3C, 0)  # holes
    struct.pack_into("<I", header, 0x58, 128 + len(mcvt_chunk))  # sizeMCNK
    # MCNK posX/posY are the chunk's own world position: tile origin minus the
    # chunk's row/column offset (the A2 gate checks this exact formula).
    struct.pack_into(
        "<f", header, 0x68,
        (32 - tile_y) * TILE_WORLD_SIZE - chunk_row * (TILE_WORLD_SIZE / 16),
    )  # posX
    struct.pack_into(
        "<f", header, 0x6C,
        (32 - tile_x) * TILE_WORLD_SIZE - chunk_col * (TILE_WORLD_SIZE / 16),
    )  # posY
    struct.pack_into("<f", header, 0x70, base_height)  # posZ
    payload = bytes(header) + mcvt_chunk
    return b"MCNK" + struct.pack("<I", len(payload)) + payload


def lk_mcvt_payloads(seed: int = 0) -> list[bytes]:
    """The 256 MCVT payloads in the same order :func:`build_lk_adt` writes them."""
    payloads = []
    for chunk_row in range(16):
        for chunk_col in range(16):
            base = float((chunk_row * 16 + chunk_col) % 7) * 3.0
            payloads.append(synthetic_mcvt(seed, chunk_row, chunk_col, base).tobytes())
    return payloads


def build_lk_adt(tile_x: int, tile_y: int, seed: int = 0) -> bytes:
    """A synthetic LK monolithic ADT with 256 MCNK + MCVT."""
    mver = b"MVER" + struct.pack("<II", 4, 18)
    mhdr = b"MHDR" + struct.pack("<I", 64) + b"\x00" * 64
    chunks = []
    for chunk_row in range(16):
        for chunk_col in range(16):
            base = float((chunk_row * 16 + chunk_col) % 7) * 3.0
            chunks.append(_mcnk(tile_x, tile_y, chunk_row, chunk_col, seed, base))
    mcin_offset = len(mver) + len(mhdr)
    mcin_entries = []
    offset = mcin_offset + 8 + 256 * 16
    for chunk in chunks:
        mcin_entries.append(struct.pack("<IIII", offset, len(chunk), 0, 0))
        offset += len(chunk)
    mcin = b"MCIN" + struct.pack("<I", 256 * 16) + b"".join(mcin_entries)
    return mver + mhdr + mcin + b"".join(chunks)


def _mcnk_with_mcrf(
    tile_x: int,
    tile_y: int,
    chunk_row: int,
    chunk_col: int,
    seed: int,
    base_height: float,
    doodad_ref: int,
) -> bytes:
    """One MCNK carrying MCVT plus an MCRF subchunk with a single doodad ref."""
    mcvt = synthetic_mcvt(seed, chunk_row, chunk_col, base_height)
    mcvt_chunk = b"MCVT" + struct.pack("<I", mcvt.nbytes) + mcvt.tobytes()
    mcrf_payload = struct.pack("<ii", 1, 0) + struct.pack("<i", doodad_ref)
    mcrf_chunk = b"MCRF" + struct.pack("<I", len(mcrf_payload)) + mcrf_payload
    header = bytearray(128)
    struct.pack_into("<I", header, 0x00, 0)  # flags
    struct.pack_into("<I", header, 0x04, chunk_col)  # indexX
    struct.pack_into("<I", header, 0x08, chunk_row)  # indexY
    struct.pack_into("<I", header, 0x0C, 1)  # nLayers
    struct.pack_into("<I", header, 0x14, 136)  # ofsHeight (MCVT payload)
    struct.pack_into("<I", header, 0x18, 0)  # ofsNormal (absent)
    # Same convention as ofsHeight: the offset lands on the subchunk payload
    # (header + MCVT chunk + MCRF's own 8-byte tag/size).
    struct.pack_into("<I", header, 0x20, 128 + len(mcvt_chunk) + 8)  # ofsMcrf
    struct.pack_into("<I", header, 0x34, 394)  # areaid
    struct.pack_into("<I", header, 0x38, 1)  # nDoodadRefs
    struct.pack_into("<H", header, 0x3C, 0)  # holes
    struct.pack_into("<I", header, 0x58, 128 + len(mcvt_chunk) + len(mcrf_chunk))
    struct.pack_into(
        "<f", header, 0x68,
        (32 - tile_y) * TILE_WORLD_SIZE - chunk_row * (TILE_WORLD_SIZE / 16),
    )  # posX
    struct.pack_into(
        "<f", header, 0x6C,
        (32 - tile_x) * TILE_WORLD_SIZE - chunk_col * (TILE_WORLD_SIZE / 16),
    )  # posY
    struct.pack_into("<f", header, 0x70, base_height)  # posZ
    payload = bytes(header) + mcvt_chunk + mcrf_chunk
    return b"MCNK" + struct.pack("<I", len(payload)) + payload


def build_lk_adt_with_signals(tile_x: int, tile_y: int, seed: int = 0) -> bytes:
    """A synthetic LK ADT carrying MFBO, MTEX, MDDF, MODF and per-chunk MCRF.

    Used by the signal-completeness end-to-end proof: the C# exporter must read
    these chunks and emit the corresponding archive signals.
    """
    mver = b"MVER" + struct.pack("<II", 4, 18)
    mhdr = b"MHDR" + struct.pack("<I", 64) + b"\x00" * 64
    chunks = []
    for chunk_row in range(16):
        for chunk_col in range(16):
            base = float((chunk_row * 16 + chunk_col) % 7) * 3.0
            if chunk_row == 0 and chunk_col == 0:
                chunks.append(
                    _mcnk_with_mcrf(tile_x, tile_y, chunk_row, chunk_col, seed, base, 0)
                )
            else:
                chunks.append(_mcnk(tile_x, tile_y, chunk_row, chunk_col, seed, base))
    mcin_offset = len(mver) + len(mhdr)
    mcin_entries = []
    offset = mcin_offset + 8 + 256 * 16
    for chunk in chunks:
        mcin_entries.append(struct.pack("<IIII", offset, len(chunk), 0, 0))
        offset += len(chunk)
    mcin = b"MCIN" + struct.pack("<I", 256 * 16) + b"".join(mcin_entries)

    # MFBO: two 3x3 int16 planes.
    mfbo_values = [int(v) for v in range(-4, 5)] + [int(v) for v in range(0, 9)]
    mfbo = b"MFBO" + struct.pack("<I", 36) + struct.pack("<18h", *mfbo_values)

    # MTEX: one texture path.
    mtex_name = b"tilesets/foo.blp\x00"
    mtex = b"MTEX" + struct.pack("<I", len(mtex_name)) + mtex_name

    # MDDF: one doodad at 100 yd in from the tile origin.
    x = (32 - tile_y) * TILE_WORLD_SIZE - 100.0
    y = (32 - tile_x) * TILE_WORLD_SIZE - 100.0
    mddf_row = struct.pack(
        "<iifff fff HH",
        0,
        1,
        17066.666 - x,
        0.0,
        17066.666 - y,
        0.0,
        0.0,
        0.0,
        1024,
        0,
    )
    mddf = b"MDDF" + struct.pack("<I", 36) + mddf_row

    # MODF: one WMO at 150 yd in.
    wx = x + 50.0
    wy = y + 50.0
    modf_row = struct.pack(
        "<iifff fff ffffff HHHH",
        0,
        2,
        17066.666 - wx,
        0.0,
        17066.666 - wy,
        0.0,
        0.0,
        0.0,
        17066.666 - (wy + 10),
        -5.0,
        17066.666 - (wx + 10),
        17066.666 - (wy - 10),
        5.0,
        17066.666 - (wx - 10),
        0,
        0,
        0,
        1024,
    )
    modf = b"MODF" + struct.pack("<I", 64) + modf_row

    return mver + mhdr + mcin + b"".join(chunks) + mfbo + mtex + mddf + modf


def build_alpha_adt(tile_x: int, tile_y: int, seed: int = 0) -> bytes:
    """A synthetic alpha 0.5.3 headerless terrain blob (256 x 145 float32)."""
    del tile_x, tile_y
    payload = bytearray()
    for chunk_row in range(16):
        for chunk_col in range(16):
            payload += synthetic_mcvt(seed, chunk_row, chunk_col, 0.0).tobytes()
    return bytes(payload)


def build_cata_split(tile_x: int, tile_y: int, seed: int = 0) -> dict[str, bytes]:
    """A synthetic Cataclysm split tile: root + ``_obj0`` + ``_tex0``."""
    root = build_lk_adt(tile_x, tile_y, seed)
    obj0 = b"MVER" + struct.pack("<II", 4, 18) + b"MDDF" + struct.pack("<I", 0)
    tex0 = b"MVER" + struct.pack("<II", 4, 18) + b"MTEX" + struct.pack("<I", 0)
    return {"root": root, "obj0": obj0, "tex0": tex0}


def frame_for(
    kind: str,
    payload: bytes,
    *,
    build_id: str = "3_0_1_8303",
    map_name: str = "Northrend",
    tile_x: int = 12,
    tile_y: int = 28,
    chunk_row: int = -1,
    chunk_col: int = -1,
    dtype: str = "float32",
    shape: tuple[int, ...] | None = None,
    era_profile: str = "lk-monolithic",
    source_path: str = "world/maps/northrend/northrend_12_28.adt",
    **extra,
) -> tuple[dict, bytes]:
    if shape is None:
        shape = (len(payload) // np.dtype(dtype).itemsize,)
    header = make_header(
        build_id=build_id,
        map_name=map_name,
        tile_x=tile_x,
        tile_y=tile_y,
        kind=kind,
        dtype=dtype,
        shape=shape,
        payload=payload,
        source_path=source_path,
        source_sha256=FIXED_SHA,
        era_profile=era_profile,
        chunk_row=chunk_row,
        chunk_col=chunk_col,
        **extra,
    )
    return header, payload


def write_stream(path: Path, frames: list[tuple[dict, bytes]]) -> Path:
    with path.open("wb") as handle:
        for header, payload in frames:
            write_frame(handle, header, payload)
        write_sentinel(handle)
    return path
