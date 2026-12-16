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
    VERDICT_SCHEMA,
    ChunkVerdict,
    LedgerRow,
    aggregate_verdicts,
    alpha_block,
    build_ledger,
    canonical_mcnr,
    dev_dump_tiles,
    dev_tiles,
    flag_region_consistency,
    load_dev_alpha,
    load_dev_chunkdump,
    load_seeds,
    mcnr_is_degenerate,
    mcnr_signature,
    mcvt_dump_is_degenerate,
    mcvt_signature,
    read_dev_tile_dumps,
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
        "exact", "rejected_reason", "inconsistent_region",
    ]


def test_merge_atlases_unions_indexes_and_instances() -> None:
    from harvester.v319.chunkledger import DonorAddress, PasteAtlas, merge_atlases

    shared = DonorAddress(rev=REV_ID, map=DONOR_MAP, tile_x=1, tile_y=1, chunk=0)
    primary = PasteAtlas(
        by_mcvt={"mcvt-hash": ["p1"]},
        by_mcnr={},
        by_alpha={},
        instances={"p1": [shared]},
    )
    extra = PasteAtlas(
        by_mcvt={},
        by_mcnr={"mcnr-hash": ["p2"]},
        by_alpha={"alpha-hash": ["p1", "p3"]},
        instances={"p1": [shared], "p3": [shared]},
    )
    merged = merge_atlases(primary, extra)
    assert merged.by_mcvt == {"mcvt-hash": ["p1"]}
    assert merged.by_mcnr == {"mcnr-hash": ["p2"]}
    assert merged.by_alpha == {"alpha-hash": ["p1", "p3"]}
    assert merged.instances["p1"] == [shared]  # deduplicated, deterministic
    assert merged.instances["p3"] == [shared]


def test_verdict_schema_matches_data_model() -> None:
    names = [field.name for field in VERDICT_SCHEMA]
    assert names == [
        "tile_x", "tile_y", "chunk_x", "chunk_y", "verdict", "winner_rev", "winner_map",
        "winner_tile_x", "winner_tile_y", "winner_chunk_x", "winner_chunk_y",
        "consensus_ratio", "conflict_policy",
    ]


# -- dump-based dev source (T003a) ---------------------------------------------


def _write_chunkdump(path: Path, base: np.ndarray, mcvt: np.ndarray) -> None:
    """One ``<stem>_chunkdump.bin``: 256 x [base, mcvt[145]] little-endian float32."""
    record = np.zeros((256, 146), dtype="<f4")
    record[:, 0] = base
    record[:, 1:] = mcvt
    path.write_bytes(record.tobytes())


def test_load_dev_chunkdump_round_trip(tmp_path: Path) -> None:
    base = np.zeros(256, dtype=np.float32)
    mcvt = np.zeros((256, 145), dtype=np.float32)
    base[5] = 12.5
    mcvt[5] = RAMP
    path = tmp_path / "development_2_3_chunkdump.bin"
    _write_chunkdump(path, base, mcvt)

    dump = load_dev_chunkdump(path)
    assert dump.shape == (256, 146)
    assert float(dump[5, 0]) == 12.5
    assert np.allclose(dump[5, 1:], RAMP)
    assert float(dump[0, 0]) == 0.0 and np.all(dump[0, 1:] == 0.0)

    # Blank chunk: all-zero MCVT and zero base → degenerate.
    assert mcvt_dump_is_degenerate(dump[:, 1:], 0, dump[:, 0])
    # Sculpted chunk → not degenerate.
    assert not mcvt_dump_is_degenerate(dump[:, 1:], 5, dump[:, 0])
    # Flat at a non-zero elevation keeps its absolute-Z information (dump rule).
    base_flat = np.zeros(256, dtype=np.float32)
    base_flat[6] = 50.0
    assert not mcvt_dump_is_degenerate(dump[:, 1:], 6, base_flat)


def test_load_dev_chunkdump_rejects_bad_size(tmp_path: Path) -> None:
    path = tmp_path / "bad_chunkdump.bin"
    path.write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="must be 149504 bytes"):
        load_dev_chunkdump(path)


def test_load_dev_alpha_round_trip(tmp_path: Path) -> None:
    grid = np.zeros((256, 256, 4), dtype="<f4")
    grid[0:16, 80:96, 0] = 1.0  # chunk 5's 16x16 block (row 0, col 5), layer 0
    path = tmp_path / "development_2_3_alpha.bin"
    path.write_bytes(grid.tobytes())

    alpha = load_dev_alpha(path)
    assert alpha.shape == (256, 256, 4)
    block = alpha_block(alpha, 5)
    assert block.shape == (16, 16, 4)
    assert block[0, 0, 0] == np.round(1.0 * ALPHA_QUANT)  # quantised like the zarr path
    assert alpha_block(alpha, 6).max() == 0  # unpainted chunk


def test_dev_dump_tiles_enumerates_stems(tmp_path: Path) -> None:
    _write_chunkdump(tmp_path / "development_2_3_chunkdump.bin", np.zeros(256, np.float32),
                     np.zeros((256, 145), np.float32))
    _write_chunkdump(tmp_path / "development_10_18_chunkdump.bin", np.zeros(256, np.float32),
                     np.zeros((256, 145), np.float32))
    (tmp_path / "development_2_3_alpha.bin").write_bytes(b"")  # non-chunkdump ignored
    assert dev_dump_tiles(tmp_path) == [(2, 3), (10, 18)]


def test_read_dev_tile_dumps_missing_chunkdump_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no chunkdump"):
        read_dev_tile_dumps(tmp_path, None, 2, 3)


def test_alpha_dump_path_matches_tex0_stem(tmp_path: Path) -> None:
    """Dir-mode alpha dumps are named ``<map>_<x>_<y>_tex0_alpha.bin``."""
    from harvester.v319.chunkledger import _alpha_dump_path

    tex0 = tmp_path / "development_2_3_tex0_alpha.bin"
    tex0.write_bytes(b"")
    assert _alpha_dump_path(tmp_path, 2, 3) == tex0
    plain = tmp_path / "development_4_5_alpha.bin"
    plain.write_bytes(b"")
    assert _alpha_dump_path(tmp_path, 4, 5) == plain  # single-file dump fallback
    assert _alpha_dump_path(tmp_path, 9, 9) is None


def test_dump_ledger_scores_and_rejects(
    fixture: dict[str, Path], tmp_path: Path
) -> None:
    """The dump dev source mirrors the zarr fixture: exact hits, dump-rule
    degeneracy, seeds scoring, and absent mcnr — over the same donor atlas."""
    chunkdump_dir = tmp_path / "dev-chunkdump"
    alpha_dir = tmp_path / "dev-alpha"
    chunkdump_dir.mkdir()
    alpha_dir.mkdir()

    base = np.zeros(256, dtype=np.float32)
    mcvt = np.zeros((256, 145), dtype=np.float32)
    base[5] = 3.0
    mcvt[5] = RAMP
    base[7] = 1.0
    mcvt[7] = RAMP  # same shape as donor chunk 7 (mean-removed)
    mcvt[8] = INVERTED
    base[9] = 50.0  # flat at elevation: mcvt zeros, base non-zero → scored, not degenerate
    _write_chunkdump(chunkdump_dir / f"development_{DEV_TILE[0]}_{DEV_TILE[1]}_chunkdump.bin", base, mcvt)
    (alpha_dir / f"development_{DEV_TILE[0]}_{DEV_TILE[1]}_alpha.bin").write_bytes(
        PAINT_A.astype("<f4").tobytes()
    )

    out = tmp_path / "ledger-dump.parquet"
    summary = build_ledger(
        fixture["archive"],
        None,
        out,
        tiles=[DEV_TILE],
        seeds_path=fixture["seeds"],
        dev_chunkdump_dir=chunkdump_dir,
        dev_alpha_dir=alpha_dir,
    )
    assert summary["dev_source"] == "dumps"
    rows = _rows(out)
    assert len(rows) == 256 * 3

    # Chunk 5: sculpted + painted → exact hits on both dumped channels.
    mcvt_row = _find(rows, 5, "mcvt")
    assert mcvt_row["rejected_reason"] is None
    assert mcvt_row["exact"] is True
    assert mcvt_row["score"] == pytest.approx(1.0)
    alpha_row = _find(rows, 5, "alpha")
    assert alpha_row["rejected_reason"] is None
    assert alpha_row["exact"] is True
    # mcnr is never dumped → absent signal, other channels unaffected.
    assert _find(rows, 5, "mcnr")["rejected_reason"] == "absent_signal:mcnr"

    # Chunk 6: blank (all-zero MCVT, zero base) → dump-rule degenerate.
    assert _find(rows, 6, "mcvt")["rejected_reason"] == "degenerate"
    assert _find(rows, 6, "alpha")["rejected_reason"] == "degenerate"

    # Chunk 7: same sculpt as donor chunk 5's pattern → exact hit, scored 1.0.
    row7 = _find(rows, 7, "mcvt")
    assert row7["rejected_reason"] is None
    assert row7["exact"] is True
    assert row7["score"] == pytest.approx(1.0)

    # Chunk 8: inverted sculpt scores low against the alpha-driven candidate.
    assert _find(rows, 8, "mcvt")["rejected_reason"] == "below_gate"
    assert _find(rows, 8, "alpha")["score"] == pytest.approx(1.0)

    # Chunk 9: flat at elevation 50 → NOT degenerate under the dump rule; the
    # seeds shortlist scores it against the donor's flat chunk.
    row9 = _find(rows, 9, "mcvt")
    assert row9["rejected_reason"] is None
    assert row9["exact"] is False
    assert row9["score"] == pytest.approx(1.0)

    for raw in rows:
        LedgerRow(**raw).validate()


# -- verdict aggregation (T009) ------------------------------------------------


def _scored_row(
    tile: tuple[int, int],
    chunk: int,
    channel: str,
    donor_tile: tuple[int, int],
    donor_chunk: int,
    *,
    donor_map: str = DONOR_MAP,
    rev: str = REV_ID,
    score: float = 0.9,
) -> LedgerRow:
    return LedgerRow(
        tile_x=tile[0], tile_y=tile[1], chunk_x=chunk % 16, chunk_y=chunk // 16,
        channel=channel, donor_rev=rev, donor_map=donor_map,
        donor_tile_x=donor_tile[0], donor_tile_y=donor_tile[1],
        donor_chunk_x=donor_chunk % 16, donor_chunk_y=donor_chunk // 16,
        score=score, exact=False, rejected_reason=None,
    )


def _rejected_row(tile: tuple[int, int], chunk: int, channel: str, reason: str) -> LedgerRow:
    return LedgerRow(
        tile_x=tile[0], tile_y=tile[1], chunk_x=chunk % 16, chunk_y=chunk // 16,
        channel=channel, donor_rev=None, donor_map=None, donor_tile_x=None,
        donor_tile_y=None, donor_chunk_x=None, donor_chunk_y=None, score=None,
        exact=False, rejected_reason=reason,
    )


def test_aggregate_verdicts_agree_is_sourced() -> None:
    rows = [
        _scored_row(DEV_TILE, 5, "mcvt", DONOR_TILE, 5, score=1.0),
        _scored_row(DEV_TILE, 5, "alpha", DONOR_TILE, 5, score=1.0),
        _scored_row(DEV_TILE, 5, "mcnr", DONOR_TILE, 5, score=0.8),
    ]
    verdicts = aggregate_verdicts(rows)
    assert len(verdicts) == 1
    verdict = verdicts[0]
    assert (verdict.tile_x, verdict.tile_y, verdict.chunk_x, verdict.chunk_y) == (
        DEV_TILE[0], DEV_TILE[1], 5, 0
    )
    assert verdict.verdict == "sourced"
    assert verdict.consensus_ratio == pytest.approx(1.0)
    assert verdict.winner_rev == REV_ID
    assert verdict.winner_map == DONOR_MAP
    assert (verdict.winner_tile_x, verdict.winner_tile_y) == DONOR_TILE
    assert (verdict.winner_chunk_x, verdict.winner_chunk_y) == (5, 0)
    assert verdict.conflict_policy is None
    verdict.validate()


def test_aggregate_verdicts_disagree_is_contested() -> None:
    """Two channels naming different donors: ratio 0.5 < gate → contested."""
    rows = [
        _scored_row(DEV_TILE, 5, "mcvt", DONOR_TILE, 5, score=0.9),
        _scored_row(DEV_TILE, 5, "alpha", (9, 9), 2, score=0.7),
    ]
    verdict = aggregate_verdicts(rows)[0]
    assert verdict.verdict == "contested"
    assert verdict.consensus_ratio == pytest.approx(0.5)
    # Winner is still reported (highest total score; deterministic tie-break).
    assert (verdict.winner_tile_x, verdict.winner_tile_y) == DONOR_TILE
    verdict.validate()


def test_aggregate_verdicts_majority_agreement_is_sourced() -> None:
    rows = [
        _scored_row(DEV_TILE, 5, "mcvt", DONOR_TILE, 5),
        _scored_row(DEV_TILE, 5, "alpha", DONOR_TILE, 5),
        _scored_row(DEV_TILE, 5, "mcnr", (9, 9), 2),
    ]
    verdict = aggregate_verdicts(rows)[0]
    assert verdict.verdict == "sourced"
    assert verdict.consensus_ratio == pytest.approx(2 / 3)
    assert (verdict.winner_tile_x, verdict.winner_tile_y) == DONOR_TILE
    # A stricter gate turns the same majority into a contest.
    contested = aggregate_verdicts(rows, consensus_gate=0.75)[0]
    assert contested.verdict == "contested"
    assert contested.consensus_ratio == pytest.approx(2 / 3)


def test_aggregate_verdicts_no_candidate_is_hole() -> None:
    rows = [
        _rejected_row(DEV_TILE, 5, "mcvt", "degenerate"),
        _rejected_row(DEV_TILE, 5, "alpha", "below_gate"),
        _rejected_row(DEV_TILE, 5, "mcnr", "absent_signal:mcnr"),
    ]
    verdict = aggregate_verdicts(rows)[0]
    assert verdict.verdict == "hole"
    assert verdict.consensus_ratio == 0.0
    assert verdict.winner_rev is None and verdict.winner_map is None
    assert verdict.winner_tile_x is None and verdict.winner_chunk_x is None
    verdict.validate()


def test_consensus_ratio_bounds_and_deterministic_order() -> None:
    rows: list[LedgerRow] = []
    for chunk in range(8):
        for index, channel in enumerate(CHANNELS):
            if (chunk + index) % 2 == 0:
                rows.append(_scored_row(DEV_TILE, chunk, channel, DONOR_TILE, chunk))
            else:
                rows.append(_rejected_row(DEV_TILE, chunk, channel, "below_gate"))
    verdicts = aggregate_verdicts(rows)
    assert len(verdicts) == 8
    order = [(v.tile_x, v.tile_y, v.chunk_x, v.chunk_y) for v in verdicts]
    assert order == sorted(order)  # sorted row order (determinism FR-6)
    for verdict in verdicts:
        assert 0.0 <= verdict.consensus_ratio <= 1.0
        verdict.validate()


def test_chunk_verdict_validation_rejects_bad_state() -> None:
    base = {
        "tile_x": 0, "tile_y": 0, "chunk_x": 0, "chunk_y": 0, "verdict": "sourced",
        "winner_rev": REV_ID, "winner_map": DONOR_MAP, "winner_tile_x": 5,
        "winner_tile_y": 5, "winner_chunk_x": 0, "winner_chunk_y": 0,
        "consensus_ratio": 1.0, "conflict_policy": None,
    }
    with pytest.raises(ValueError, match="unknown verdict"):
        ChunkVerdict(**{**base, "verdict": "maybe"}).validate()
    with pytest.raises(ValueError, match="consensus_ratio"):
        ChunkVerdict(**{**base, "consensus_ratio": 1.5}).validate()
    with pytest.raises(ValueError, match="winning donor"):
        ChunkVerdict(**{**base, "winner_rev": None}).validate()
    with pytest.raises(ValueError, match="no winner"):
        ChunkVerdict(**{**base, "verdict": "hole"}).validate()


# -- region-consistency flags (T008) --------------------------------------------


def test_region_consistency_flags_non_neighbouring_donors() -> None:
    rows = [
        _scored_row((2, 3), 0, "mcvt", (5, 5), 0),  # neighbour 1 adjacent → consistent
        _scored_row((2, 3), 1, "mcvt", (5, 5), 1),  # neighbour 2 far → flagged
        _scored_row((2, 3), 2, "mcvt", (9, 9), 0),  # neighbour 1 far → flagged
        _scored_row((2, 3), 4, "mcvt", (5, 5), 3),  # no scored same-channel neighbour
    ]
    flagged = flag_region_consistency(rows, {(2, 3)})
    by_chunk = {row.chunk_y * 16 + row.chunk_x: row for row in flagged}
    assert by_chunk[0].inconsistent_region is False
    assert by_chunk[1].inconsistent_region is True
    assert by_chunk[2].inconsistent_region is True
    assert by_chunk[4].inconsistent_region is False
    # The flag never demotes a scored row to a rejection.
    for row in flagged:
        assert row.rejected_reason is None and row.score is not None


def test_region_consistency_across_tile_border() -> None:
    """Chunk 15 (x-edge) of tile (2,3) neighbours chunk 0 of tile (3,3)."""
    rows = [
        _scored_row((2, 3), 15, "mcvt", (5, 5), 15),  # donor global (95, 80)
        _scored_row((3, 3), 0, "mcvt", (6, 5), 0),  # donor global (96, 80): adjacent
        _scored_row((3, 3), 1, "mcvt", (5, 5), 0),  # donor global (80, 80): far
    ]
    flagged = flag_region_consistency(rows, {(2, 3), (3, 3)})
    assert flagged[0].inconsistent_region is False  # consistent east neighbour
    assert flagged[1].inconsistent_region is True  # west neighbour (row 2) is far
    assert flagged[2].inconsistent_region is True
    # Neighbour tile outside the run: no cross-border evidence, no flag.
    lone = flag_region_consistency(rows, {(2, 3)})
    assert all(row.inconsistent_region is False for row in lone)


def test_region_consistency_flags_cross_map_and_cross_rev_donors() -> None:
    rows = [
        _scored_row((2, 3), 0, "mcvt", (5, 5), 0, donor_map="MapA"),
        _scored_row((2, 3), 1, "mcvt", (5, 5), 1, donor_map="MapB"),
        _scored_row((2, 3), 16, "mcvt", (5, 5), 0),
        _scored_row((2, 3), 17, "mcvt", (5, 5), 1, rev="rev_other"),
    ]
    flagged = flag_region_consistency(rows, {(2, 3)})
    by_chunk = {row.chunk_y * 16 + row.chunk_x: row for row in flagged}
    assert by_chunk[0].inconsistent_region is True  # different donor map
    assert by_chunk[1].inconsistent_region is True
    assert by_chunk[16].inconsistent_region is True  # different revision
    assert by_chunk[17].inconsistent_region is True


def test_region_consistency_ignores_rejected_and_other_channel_rows() -> None:
    rows = [
        _scored_row((2, 3), 0, "mcvt", (9, 9), 0),
        _rejected_row((2, 3), 1, "mcvt", "degenerate"),  # never votes, never flagged
        _scored_row((2, 3), 1, "alpha", (5, 5), 1),  # other channel: not compared
    ]
    flagged = flag_region_consistency(rows, {(2, 3)})
    assert all(row.inconsistent_region is False for row in flagged)


# -- build_ledger verdict view integration (T009) --------------------------------


def test_build_ledger_writes_verdicts_view(
    fixture: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "ledger.parquet"
    summary = build_ledger(fixture["archive"], fixture["dev"], out, tiles=[DEV_TILE])
    ledger_rows = _rows(out)
    assert all(row["inconsistent_region"] is False for row in ledger_rows)

    verdicts = _rows(out.parent / "chunk-verdicts.parquet")
    assert len(verdicts) == 256
    by_chunk = {row["chunk_y"] * 16 + row["chunk_x"]: row for row in verdicts}
    # Chunk 5: all three channels exact-hit the same donor → sourced.
    verdict5 = by_chunk[5]
    assert verdict5["verdict"] == "sourced"
    assert verdict5["consensus_ratio"] == pytest.approx(1.0)
    assert (verdict5["winner_tile_x"], verdict5["winner_tile_y"]) == DONOR_TILE
    # Chunk 8: mcvt below_gate; mcnr + alpha agree on donor chunk 5 → sourced.
    verdict8 = by_chunk[8]
    assert verdict8["verdict"] == "sourced"
    assert verdict8["consensus_ratio"] == pytest.approx(1.0)
    assert (verdict8["winner_chunk_x"], verdict8["winner_chunk_y"]) == (5, 0)
    # Chunk 6: degenerate on every channel → hole.
    verdict6 = by_chunk[6]
    assert verdict6["verdict"] == "hole"
    assert verdict6["winner_rev"] is None and verdict6["consensus_ratio"] == 0.0
    # Chunk 7: no candidates without seeds → hole.
    assert by_chunk[7]["verdict"] == "hole"
    assert summary["verdicts"] == {"sourced": 2, "contested": 0, "hole": 254}
    assert summary["inconsistent_region"] == 0
    for raw in verdicts:
        ChunkVerdict(**raw).validate()
