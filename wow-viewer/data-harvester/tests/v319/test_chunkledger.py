"""Spec 319 chunk-ledger tests: signature round-trip, rejections, invariant.

The fixture is a synthetic Spec 316 archive (plain-file zarr v3, no
compression) with one donor tile and a synthetic development-signals dir, plus
a hand-built paste atlas. No client archives, no ADT binaries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from harvester.v316.pastes import (
    ALPHA_QUANT,
    INSTANCE_SCHEMA,
    PATTERN_SCHEMA,
    RECORDS_PER_CHUNK,
    chunk_alpha_signature,
)
from harvester.v319.chunkledger import (
    CHANNELS,
    LEDGER_SCHEMA,
    LedgerRow,
    build_ledger,
    canonical_mcnr,
    dev_tiles,
    load_seeds,
    mcnr_is_degenerate,
    mcnr_signature,
    mcvt_signature,
    seed_addresses,
)

BUILD_ID = "test_build_donor"
REV_ID = "rev_fixture"
DONOR_MAP = "Donor"
DONOR_TILE = (5, 5)
DEV_TILE = (2, 3)
GRID = 8  # fixture tile-grid extent (real archive: 64)

RAMP = np.arange(RECORDS_PER_CHUNK, dtype=np.float32)  # 0..144
RAMP_OFFSET_DEV = RAMP + 3.0  # same shape, different absolute Z
RAMP_OFFSET_DONOR = RAMP + 1.0
INVERTED = (RECORDS_PER_CHUNK - 1) - RAMP  # different shape

NORM_A = ((np.arange(RECORDS_PER_CHUNK * 3) % 7) * 3 - 9).astype(np.int8).reshape(145, 3)
NORM_B = ((np.arange(RECORDS_PER_CHUNK * 3) % 5) * 11 - 22).astype(np.int8).reshape(145, 3)


def _norm_payload(norm: np.ndarray) -> np.ndarray:
    """A 448-byte raw MCNR payload: 145x3 int8 normals + 13 pad bytes."""
    out = np.zeros(448, dtype=np.uint8)
    flat = np.ascontiguousarray(norm, dtype=np.int8).reshape(-1).view(np.uint8)
    out[: flat.size] = flat
    return out


def _alpha_tile(paint_cells: dict[int, int]) -> np.ndarray:
    """A (256, 256, 4) alpha grid; paint_cells maps chunk -> layer 0 value."""
    tile = np.zeros((256, 256, 4), dtype=np.float32)
    for chunk, value in paint_cells.items():
        row, col = divmod(chunk, 16)
        tile[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, 0] = value
    return tile


def _mcvt_tile(chunks: dict[int, np.ndarray]) -> np.ndarray:
    tile = np.zeros((256, RECORDS_PER_CHUNK), dtype=np.float32)
    for chunk, values in chunks.items():
        tile[chunk] = values
    return tile


def _mcnr_tile(chunks: dict[int, np.ndarray]) -> np.ndarray:
    tile = np.zeros((256, 448), dtype=np.uint8)
    for chunk, norm in chunks.items():
        tile[chunk] = _norm_payload(norm)
    return tile


def _write_zarr_array(
    root: Path,
    name: str,
    *,
    shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    dtype: str,
    fill_value: int | float,
    chunks: dict[tuple[int, ...], np.ndarray],
) -> None:
    """Write one plain-file zarr v3 array (bytes codec, no compression)."""
    array_dir = root / name
    array_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunk_shape)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "data_type": dtype,
        "fill_value": fill_value,
    }
    (array_dir / "zarr.json").write_text(json.dumps(meta), encoding="utf-8")
    np_dtype = np.dtype(dtype)
    for coords, data in chunks.items():
        chunk_path = array_dir.joinpath("c", *(str(c) for c in coords))
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(np.ascontiguousarray(data, dtype=np_dtype).tobytes())


def _quant_mcvt(heights: np.ndarray) -> bytes:
    return np.round(np.asarray(heights, dtype=np.float64) * 100.0).astype(np.int32).tobytes()


def _quant_alpha_block(tile: np.ndarray, chunk: int) -> bytes:
    row, col = divmod(chunk, 16)
    block = tile[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :]
    return np.round(block * ALPHA_QUANT).astype(np.uint8).tobytes()


PAINT_A = _alpha_tile({5: 1.0, 8: 1.0})
PAINT_B = _alpha_tile({7: 0.5})  # distinct paint: quantised 2, not 4
MCVT_SHA = hashlib.sha256(_quant_mcvt(RAMP)).hexdigest()
MCNR_SHA = hashlib.sha256(np.ascontiguousarray(NORM_A, dtype=np.int8).tobytes()).hexdigest()
ALPHA_SHA = hashlib.sha256(_quant_alpha_block(PAINT_A, 5)).hexdigest()
PATTERN_ID = "aaaaaaaaaaaaaaaa"


def _donor_chunks() -> dict[str, dict[tuple[int, ...], np.ndarray]]:
    donor_mcvt = _mcvt_tile({5: RAMP, 7: RAMP_OFFSET_DONOR})
    donor_mcnr = _mcnr_tile({5: NORM_A, 7: NORM_B})
    donor_alpha = PAINT_A.copy()
    for chunk, values in {7: PAINT_B}.items():
        row, col = divmod(chunk, 16)
        donor_alpha[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :] = values[
            row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :
        ]
    return {
        "mcvt": {(DONOR_TILE[1], DONOR_TILE[0], 0, 0): donor_mcvt},
        "mcnr": {(DONOR_TILE[1], DONOR_TILE[0], 0, 0): donor_mcnr},
        "alpha_256": {(DONOR_TILE[1], DONOR_TILE[0], 0, 0, 0): donor_alpha},
    }


def _dev_chunks() -> dict[str, dict[tuple[int, ...], np.ndarray]]:
    tx, ty = DEV_TILE
    dev_mcvt = _mcvt_tile(
        {5: RAMP, 6: np.full(RECORDS_PER_CHUNK, 10.0), 7: RAMP_OFFSET_DEV, 8: INVERTED}
    )
    dev_mcnr = _mcnr_tile({5: NORM_A, 7: NORM_B, 8: NORM_A})
    dev_alpha = PAINT_A.copy()
    row, col = divmod(7, 16)
    dev_alpha[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :] = PAINT_B[
        row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16, :
    ]
    present = np.ones(256, dtype=np.uint8)
    return {
        "mcvt": {(ty, tx, 0, 0): dev_mcvt},
        "mcnr": {(ty, tx, 0, 0): dev_mcnr},
        "alpha_256": {(ty, tx, 0, 0, 0): dev_alpha},
        "present_mcvt": {(ty, tx, 0): present},
    }


def _write_atlas(archive: Path) -> None:
    patterns = pa.Table.from_pylist(
        [
            {
                "pattern_id": PATTERN_ID,
                "signal": "mcvt",
                "chunk_count": 2,
                "tile_count": 1,
                "mcvt_sha256": MCVT_SHA,
                "mcnr_sha256": MCNR_SHA,
                "alpha_sha256": ALPHA_SHA,
                "mcly_tuple": [],
                "first_address": f"{BUILD_ID}/{DONOR_MAP}/5_5/5/mcvt",
            }
        ],
        schema=PATTERN_SCHEMA,
    )
    instances = pa.Table.from_pylist(
        [
            {
                "pattern_id": PATTERN_ID,
                "signal": "mcvt",
                "block_id": "bbbbbbbbbbbbbbbb",
                "build_id": BUILD_ID,
                "map": DONOR_MAP,
                "tile_x": DONOR_TILE[0],
                "tile_y": DONOR_TILE[1],
                "chunk": 5,
                "block_width": 1,
                "block_height": 1,
                "address": f"{BUILD_ID}/{DONOR_MAP}/5_5/5/mcvt",
            }
        ],
        schema=INSTANCE_SCHEMA,
    )
    atlas = archive / "pastes"
    atlas.mkdir(parents=True, exist_ok=True)
    pq.write_table(patterns, atlas / "patterns.parquet")
    pq.write_table(instances, atlas / "instances.parquet")


@pytest.fixture()
def fixture(tmp_path: Path) -> dict[str, Path]:
    """Synthetic archive + dev signals + atlas + seeds file."""
    archive = tmp_path / "archive"
    rev = archive / "revisions" / REV_ID
    rev.mkdir(parents=True)
    (rev / "zarr.json").write_text(
        json.dumps({"attributes": {"build_id": BUILD_ID}}), encoding="utf-8"
    )
    signals = rev / "signals" / DONOR_MAP
    donor = _donor_chunks()
    _write_zarr_array(
        signals, "mcvt", shape=(GRID, GRID, 256, 145), chunk_shape=(1, 1, 256, 145),
        dtype="float32", fill_value=0.0, chunks=donor["mcvt"],
    )
    _write_zarr_array(
        signals, "mcnr", shape=(GRID, GRID, 256, 448), chunk_shape=(1, 1, 256, 448),
        dtype="uint8", fill_value=0, chunks=donor["mcnr"],
    )
    _write_zarr_array(
        signals, "alpha_256", shape=(GRID, GRID, 256, 256, 4), chunk_shape=(1, 1, 256, 256, 4),
        dtype="float32", fill_value=0.0, chunks=donor["alpha_256"],
    )
    _write_atlas(archive)

    dev = tmp_path / "dev"
    dev_chunks = _dev_chunks()
    _write_zarr_array(
        dev, "mcvt", shape=(GRID, GRID, 256, 145), chunk_shape=(1, 1, 256, 145),
        dtype="float32", fill_value=0.0, chunks=dev_chunks["mcvt"],
    )
    _write_zarr_array(
        dev, "mcnr", shape=(GRID, GRID, 256, 448), chunk_shape=(1, 1, 256, 448),
        dtype="uint8", fill_value=0, chunks=dev_chunks["mcnr"],
    )
    _write_zarr_array(
        dev, "alpha_256", shape=(GRID, GRID, 256, 256, 4), chunk_shape=(1, 1, 256, 256, 4),
        dtype="float32", fill_value=0.0, chunks=dev_chunks["alpha_256"],
    )
    _write_zarr_array(
        dev, "present_mcvt", shape=(GRID, GRID, 256), chunk_shape=(1, 1, 256),
        dtype="uint8", fill_value=0, chunks=dev_chunks["present_mcvt"],
    )

    # A second dev dir without the alpha kind: its alpha rows are absent_signal.
    dev2 = tmp_path / "dev2"
    _write_zarr_array(
        dev2, "mcvt", shape=(GRID, GRID, 256, 145), chunk_shape=(1, 1, 256, 145),
        dtype="float32", fill_value=0.0, chunks=dev_chunks["mcvt"],
    )
    _write_zarr_array(
        dev2, "present_mcvt", shape=(GRID, GRID, 256), chunk_shape=(1, 1, 256),
        dtype="uint8", fill_value=0, chunks=dev_chunks["present_mcvt"],
    )

    seeds = tmp_path / "seeds.json"
    seeds.write_text(
        json.dumps(
            {
                "spec": "319-northrend-prealpha-remix",
                "regions": [
                    {
                        "name": "fixture-region",
                        "source": "mosaic-hand-label",
                        "dev_tiles": [[DEV_TILE[0], DEV_TILE[1]]],
                        "donor_rev": REV_ID,
                        "donor_map": DONOR_MAP,
                        "offset": {
                            "dx": DONOR_TILE[0] - DEV_TILE[0],
                            "dy": DONOR_TILE[1] - DEV_TILE[1],
                        },
                        "weight": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return {"archive": archive, "dev": dev, "dev2": dev2, "seeds": seeds}


def _rows(out: Path) -> list[dict]:
    return pq.read_table(out).to_pylist()


def _find(rows: list[dict], chunk: int, channel: str) -> dict:
    matches = [
        row
        for row in rows
        if row["chunk_x"] == chunk % 16
        and row["chunk_y"] == chunk // 16
        and row["channel"] == channel
    ]
    assert len(matches) == 1, f"expected one {channel} row for chunk {chunk}"
    return matches[0]


# -- signature extraction round-trip (T004) -----------------------------------


def test_mcvt_signature_round_trips_to_atlas_hash(fixture: dict[str, Path]) -> None:
    from harvester.v316.plainfile import PlainZarrArray

    mcvt = PlainZarrArray(fixture["dev"] / "mcvt").read_prefix((DEV_TILE[1], DEV_TILE[0]))
    assert mcvt.shape == (256, 145)
    assert mcvt_signature(mcvt, 5) == MCVT_SHA
    assert mcvt_signature(mcvt, 7) != MCVT_SHA  # absolute-Z offset splits the hash


def test_mcnr_signature_uses_canonical_435_bytes(fixture: dict[str, Path]) -> None:
    from harvester.v316.plainfile import PlainZarrArray

    mcnr = PlainZarrArray(fixture["dev"] / "mcnr").read_prefix((DEV_TILE[1], DEV_TILE[0]))
    assert mcnr.shape == (256, 448)
    canonical = canonical_mcnr(mcnr, 5)
    assert canonical.shape == (145, 3)
    assert mcnr_signature(mcnr, 5) == MCNR_SHA
    assert hashlib.sha256(mcnr[5].tobytes()).hexdigest() != MCNR_SHA  # pad bytes excluded


def test_alpha_signature_extends_v316_key(fixture: dict[str, Path]) -> None:
    from harvester.v316.plainfile import PlainZarrArray

    alpha = PlainZarrArray(fixture["dev"] / "alpha_256").read_prefix(
        (DEV_TILE[1], DEV_TILE[0])
    )
    assert alpha.shape == (256, 256, 4)
    assert hashlib.sha256(
        np.round(alpha[0:16, 80:96, :] * ALPHA_QUANT).astype(np.uint8).tobytes()
    ).hexdigest() == ALPHA_SHA
    assert chunk_alpha_signature(alpha, 5) == ALPHA_SHA[:16]
    assert chunk_alpha_signature(alpha, 6) == ""  # unpainted chunk


def test_dev_tiles_enumerates_present_tiles(fixture: dict[str, Path]) -> None:
    assert dev_tiles(fixture["dev"]) == [DEV_TILE]


def test_mcnr_uniform_up_normals_are_degenerate() -> None:
    """All-up (0,0,127) normals carry no information (real blank-tile case)."""
    payload = np.tile(np.array([0, 0, 127], dtype=np.int8), 145)
    mcnr = np.zeros((256, 448), dtype=np.uint8)
    mcnr[3, :435] = payload.view(np.uint8)
    assert mcnr_is_degenerate(mcnr, 3)
    varied = _mcnr_tile({4: NORM_A})
    assert not mcnr_is_degenerate(varied, 4)


# -- atlas query + rejections (T005/T006) -------------------------------------


def test_exact_match_scored_on_all_channels(fixture: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ledger.parquet"
    summary = build_ledger(fixture["archive"], fixture["dev"], out, tiles=[DEV_TILE])
    rows = _rows(out)
    for channel in CHANNELS:
        row = _find(rows, 5, channel)
        assert row["rejected_reason"] is None
        assert row["score"] == pytest.approx(1.0)
        assert row["exact"] is True
        assert row["donor_map"] == DONOR_MAP
        assert (row["donor_tile_x"], row["donor_tile_y"]) == DONOR_TILE
        assert (row["donor_chunk_x"], row["donor_chunk_y"]) == (5, 0)
    assert summary["exact_hits"] >= 3


def test_degenerate_chunks_rejected(fixture: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ledger.parquet"
    build_ledger(fixture["archive"], fixture["dev"], out, tiles=[DEV_TILE])
    rows = _rows(out)
    for channel in CHANNELS:
        row = _find(rows, 6, channel)
        assert row["rejected_reason"] == "degenerate"
        assert row["score"] is None
        assert row["donor_rev"] is None


def test_no_candidates_rejected_below_gate(fixture: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ledger.parquet"
    build_ledger(fixture["archive"], fixture["dev"], out, tiles=[DEV_TILE])
    rows = _rows(out)
    for channel in CHANNELS:
        row = _find(rows, 7, channel)
        assert row["rejected_reason"] == "below_gate"


def test_cross_channel_candidate_scores_real_shape_difference(
    fixture: dict[str, Path], tmp_path: Path
) -> None:
    """Chunk 8's normals/alpha hit the atlas; its inverted sculpt scores low."""
    out = tmp_path / "ledger.parquet"
    build_ledger(fixture["archive"], fixture["dev"], out, tiles=[DEV_TILE])
    rows = _rows(out)
    mcnr_row = _find(rows, 8, "mcnr")
    assert mcnr_row["rejected_reason"] is None
    assert mcnr_row["exact"] is True
    assert mcnr_row["score"] == pytest.approx(1.0)
    mcvt_row = _find(rows, 8, "mcvt")
    assert mcvt_row["rejected_reason"] == "below_gate"  # 0.04 << gate 0.5
    alpha_row = _find(rows, 8, "alpha")
    assert alpha_row["score"] == pytest.approx(1.0)
    assert alpha_row["exact"] is True


def test_seeds_shortlist_scores_when_prefilter_misses(
    fixture: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "ledger.parquet"
    build_ledger(
        fixture["archive"],
        fixture["dev"],
        out,
        tiles=[DEV_TILE],
        seeds_path=fixture["seeds"],
    )
    rows = _rows(out)
    for channel in CHANNELS:
        row = _find(rows, 7, channel)
        assert row["rejected_reason"] is None
        assert row["exact"] is False
        assert row["donor_map"] == DONOR_MAP
        assert (row["donor_tile_x"], row["donor_tile_y"]) == DONOR_TILE
        assert (row["donor_chunk_x"], row["donor_chunk_y"]) == (7, 0)
        assert row["score"] == pytest.approx(1.0)  # mean-removed MAE: same shape


def test_absent_signal_rejection(fixture: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ledger2.parquet"
    build_ledger(fixture["archive"], fixture["dev2"], out, tiles=[DEV_TILE])
    rows = _rows(out)
    row = _find(rows, 5, "alpha")
    assert row["rejected_reason"] == "absent_signal:alpha"
    mcvt_row = _find(rows, 5, "mcvt")
    assert mcvt_row["rejected_reason"] is None  # other channels still scored
    assert mcvt_row["score"] == pytest.approx(1.0)


def test_scored_or_rejected_invariant(fixture: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "ledger.parquet"
    build_ledger(fixture["archive"], fixture["dev"], out, tiles=[DEV_TILE])
    rows = _rows(out)
    assert len(rows) == 256 * 3
    for raw in rows:
        row = LedgerRow(**raw)
        row.validate()  # raises unless exactly one of score / rejected_reason
        assert (row.score is not None) != (row.rejected_reason is not None)


def test_ledger_row_validation_rejects_both_and_neither() -> None:
    base = {
        "tile_x": 0, "tile_y": 0, "chunk_x": 0, "chunk_y": 0, "channel": "mcvt",
        "donor_rev": None, "donor_map": None, "donor_tile_x": None, "donor_tile_y": None,
        "donor_chunk_x": None, "donor_chunk_y": None, "score": None, "exact": False,
        "rejected_reason": None,
    }
    with pytest.raises(ValueError, match="scored or rejected"):
        LedgerRow(**base).validate()  # neither
    with pytest.raises(ValueError, match="scored or rejected"):
        LedgerRow(**{**base, "score": 1.0, "rejected_reason": "degenerate"}).validate()
    with pytest.raises(ValueError, match="unknown rejection reason"):
        LedgerRow(**{**base, "rejected_reason": "mystery"}).validate()
    with pytest.raises(ValueError, match="finite"):
        LedgerRow(**{**base, "score": float("nan")}).validate()


def test_seed_addresses_and_loader(fixture: dict[str, Path]) -> None:
    regions = load_seeds(fixture["seeds"])
    assert len(regions) == 1
    addresses = seed_addresses(regions, DEV_TILE[0], DEV_TILE[1], 7)
    assert len(addresses) == 1
    assert (addresses[0].tile_x, addresses[0].tile_y) == DONOR_TILE
    assert addresses[0].chunk == 7
    assert seed_addresses(regions, 0, 0, 7) == []  # dev tile outside the region


def test_ledger_schema_matches_data_model() -> None:
    names = [field.name for field in LEDGER_SCHEMA]
    assert names == [
        "tile_x", "tile_y", "chunk_x", "chunk_y", "channel", "donor_rev", "donor_map",
        "donor_tile_x", "donor_tile_y", "donor_chunk_x", "donor_chunk_y", "score",
        "exact", "rejected_reason",
    ]
