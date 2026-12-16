"""Spec 319 stitch-plan tests (T015/T016): policy, plan contract, determinism."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from harvester.v319.chunkledger import LEDGER_SCHEMA, LedgerRow
from harvester.v319.stitch import (
    CONFLICT_POLICY_V1,
    MAP_NAME,
    PLAN_SPEC,
    ChunkEntry,
    ChunkSource,
    StitchPlan,
    TilePlan,
    build_stitch_plan,
    load_verified_transfers,
    plan_to_dict,
    resolve_chunk,
    write_plan,
)

DEV_TILE = (33, 44)


def _scored_row(chunk: int, channel: str, donor: tuple[str, str, int, int, int, int], score: float = 0.9) -> LedgerRow:
    rev, donor_map, d_tx, d_ty, d_cx, d_cy = donor
    return LedgerRow(
        tile_x=DEV_TILE[0],
        tile_y=DEV_TILE[1],
        chunk_x=chunk % 16,
        chunk_y=chunk // 16,
        channel=channel,
        donor_rev=rev,
        donor_map=donor_map,
        donor_tile_x=d_tx,
        donor_tile_y=d_ty,
        donor_chunk_x=d_cx,
        donor_chunk_y=d_cy,
        score=score,
        exact=False,
        rejected_reason=None,
    )


def _rejected_row(chunk: int, channel: str, reason: str) -> LedgerRow:
    return LedgerRow(
        tile_x=DEV_TILE[0],
        tile_y=DEV_TILE[1],
        chunk_x=chunk % 16,
        chunk_y=chunk // 16,
        channel=channel,
        donor_rev=None,
        donor_map=None,
        donor_tile_x=None,
        donor_tile_y=None,
        donor_chunk_x=None,
        donor_chunk_y=None,
        score=None,
        exact=False,
        rejected_reason=reason,
    )


DONOR_A = ("revA", "Northrend", 26, 25, 0, 0)
DONOR_B = ("revB", "Azeroth", 5, 5, 3, 3)


# -- constants ----------------------------------------------------------------


def test_conflict_policy_v1_is_frozen() -> None:
    assert CONFLICT_POLICY_V1 == "score-then-coherence"
    assert MAP_NAME == "northrend_prealpha"
    assert PLAN_SPEC == "319-northrend-prealpha-remix"


# -- resolve_chunk (T012) -----------------------------------------------------


def test_resolve_chunk_agreement_is_sourced() -> None:
    rows = [_scored_row(0, "mcvt", DONOR_A), _scored_row(0, "alpha", DONOR_A)]
    entry = resolve_chunk(rows, consensus_gate=0.6)
    assert entry.verdict == "sourced"
    assert entry.source is not None
    assert entry.source.map == "Northrend"
    assert entry.source.tile_x == 26 and entry.source.tile_y == 25
    assert entry.hole_reason is None


def test_resolve_chunk_no_rows_is_no_candidate_hole() -> None:
    entry = resolve_chunk([], consensus_gate=0.6)
    assert entry.verdict == "hole"
    assert entry.hole_reason == "no_candidate"
    assert entry.source is None


def test_resolve_chunk_rejected_rows_are_below_gate_hole() -> None:
    rows = [_rejected_row(0, "mcvt", "below_gate"), _rejected_row(0, "alpha", "degenerate")]
    entry = resolve_chunk(rows, consensus_gate=0.6)
    assert entry.verdict == "hole"
    assert entry.hole_reason == "below_gate"


def test_resolve_chunk_disagreement_resolves_by_total_score() -> None:
    rows = [
        _scored_row(0, "mcvt", DONOR_A, score=0.95),
        _scored_row(0, "alpha", DONOR_B, score=0.60),
        _scored_row(0, "mcnr", DONOR_B, score=0.60),
    ]
    entry = resolve_chunk(rows, consensus_gate=0.6)
    # 2 of 3 channels vote DONOR_B: ratio 0.667 >= gate → sourced without policy.
    assert entry.verdict == "sourced"
    assert entry.source is not None
    assert (entry.source.rev, entry.source.map) == ("revB", "Azeroth")


def test_resolve_chunk_contested_score_wins() -> None:
    rows = [
        _scored_row(0, "mcvt", DONOR_A, score=0.99),
        _scored_row(0, "alpha", DONOR_B, score=0.51),
    ]
    entry = resolve_chunk(rows, consensus_gate=0.6)
    assert entry.verdict == "sourced"
    assert entry.source is not None
    assert (entry.source.rev, entry.source.map) == ("revA", "Northrend")


def test_resolve_chunk_coherence_overrides_score() -> None:
    rows = [
        _scored_row(0, "mcvt", DONOR_A, score=0.99),
        _scored_row(0, "alpha", DONOR_B, score=0.51),
    ]
    # Two neighbours already resolved to Azeroth: coherence overrides the score winner.
    entry = resolve_chunk(rows, consensus_gate=0.6, neighbour_winners=["Azeroth", "Azeroth", None, None])
    assert entry.verdict == "sourced"
    assert entry.source is not None
    assert (entry.source.rev, entry.source.map) == ("revB", "Azeroth")


def test_resolve_chunk_coherence_needs_two_neighbours() -> None:
    rows = [
        _scored_row(0, "mcvt", DONOR_A, score=0.99),
        _scored_row(0, "alpha", DONOR_B, score=0.51),
    ]
    entry = resolve_chunk(rows, consensus_gate=0.6, neighbour_winners=["Azeroth", None, None, None])
    assert entry.source is not None
    assert entry.source.map == "Northrend"


def test_resolve_chunk_coherence_without_candidate_keeps_score_winner() -> None:
    rows = [
        _scored_row(0, "mcvt", DONOR_A, score=0.99),
        _scored_row(0, "alpha", DONOR_B, score=0.51),
    ]
    entry = resolve_chunk(rows, consensus_gate=0.6, neighbour_winners=["Kalimdor", "Kalimdor", None, None])
    assert entry.source is not None
    assert entry.source.map == "Northrend"


def test_resolve_chunk_rejects_unknown_policy() -> None:
    with pytest.raises(ValueError, match="unsupported conflict policy"):
        resolve_chunk([], consensus_gate=0.6, policy="majority-vote")


# -- plan contract (T013/T014) ------------------------------------------------


def _write_ledger(tmp_path: Path, rows: list[LedgerRow]) -> Path:
    path = tmp_path / "chunk-ledger.parquet"
    pq.write_table(pa.Table.from_pylist([row.__dict__ for row in rows], schema=LEDGER_SCHEMA), path)
    return path


def _full_tile_rows(donor=DONOR_A) -> list[LedgerRow]:
    rows = []
    for chunk in range(256):
        for channel in ("mcvt", "alpha"):
            rows.append(_scored_row(chunk, channel, donor))
    return rows


def test_build_stitch_plan_byte_copy_fast_path(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path, _full_tile_rows())
    plan, report = build_stitch_plan(ledger, consensus_gate=0.6)
    assert len(plan.tiles) == 1
    tile = plan.tiles[0]
    assert (tile.tile_x, tile.tile_y) == DEV_TILE
    assert tile.mode == "byte-copy"
    assert tile.donor == {"rev": "revA", "map": "Northrend", "tile_x": 26, "tile_y": 25}
    assert tile.chunks == ()
    assert tile.coverage == {"sourced": 256, "holes": 0}
    assert report["by_mode"] == {"byte-copy": 1}
    assert report["chunks_sourced"] == 256


def test_build_stitch_plan_chunk_stitch_with_holes(tmp_path: Path) -> None:
    rows = _full_tile_rows()
    # Chunks 0 and 1 lose every channel: holes with named reasons. Chunk 2
    # matches a second donor so the byte-copy fast path cannot fire.
    for chunk in (0, 1):
        rows = [row for row in rows if (row.chunk_y * 16 + row.chunk_x) != chunk]
        rows.append(_rejected_row(chunk, "mcvt", "below_gate"))
    rows = [row for row in rows if (row.chunk_y * 16 + row.chunk_x) != 2]
    rows.append(_scored_row(2, "mcvt", DONOR_B))
    rows.append(_scored_row(2, "alpha", DONOR_B))
    ledger = _write_ledger(tmp_path, rows)
    plan, report = build_stitch_plan(ledger, consensus_gate=0.6)
    tile = plan.tiles[0]
    assert tile.mode == "chunk-stitch"
    assert len(tile.chunks) == 256
    assert tile.coverage == {"sourced": 254, "holes": 2}
    assert tile.chunks[0].verdict == "hole" and tile.chunks[0].hole_reason == "below_gate"
    assert tile.chunks[2].verdict == "sourced"
    assert report["chunks_hole"] == 2


def test_build_stitch_plan_mixed_donors_chunk_stitch(tmp_path: Path) -> None:
    rows = _full_tile_rows(DONOR_A)
    # Chunk 5 matches a different donor tile on both channels.
    rows = [row for row in rows if (row.chunk_y * 16 + row.chunk_x) != 5]
    rows.append(_scored_row(5, "mcvt", DONOR_B))
    rows.append(_scored_row(5, "alpha", DONOR_B))
    ledger = _write_ledger(tmp_path, rows)
    plan, _ = build_stitch_plan(ledger, consensus_gate=0.6)
    tile = plan.tiles[0]
    assert tile.mode == "chunk-stitch"
    assert tile.chunks[5].source is not None
    assert (tile.chunks[5].source.tile_x, tile.chunks[5].source.tile_y) == (5, 5)
    assert tile.chunks[0].source is not None
    assert (tile.chunks[0].source.tile_x, tile.chunks[0].source.tile_y) == (26, 25)


def test_build_stitch_plan_skips_zero_coverage_tiles(tmp_path: Path) -> None:
    rows = [_rejected_row(chunk, "mcvt", "below_gate") for chunk in range(256)]
    ledger = _write_ledger(tmp_path, rows)
    plan, report = build_stitch_plan(ledger, consensus_gate=0.6)
    assert plan.tiles == ()
    assert report["tiles_skipped"] == ["33_44"]


def test_build_stitch_plan_verified_transfer_byte_copy(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path, [])  # no ledger rows at all
    transfers = {(33, 44): {"map": "Northrend", "tile_x": 26, "tile_y": 25, "corr": 0.92}}
    plan, report = build_stitch_plan(
        ledger, consensus_gate=0.6, verified_transfers=transfers, verified_rev="3_0_1_8303"
    )
    assert len(plan.tiles) == 1
    tile = plan.tiles[0]
    assert tile.mode == "byte-copy"
    assert tile.donor == {"rev": "3_0_1_8303", "map": "Northrend", "tile_x": 26, "tile_y": 25}
    assert tile.coverage == {"sourced": 0, "holes": 256}
    assert plan.donor_builds == ("3_0_1_8303",)


def test_build_stitch_plan_tiles_filter(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path, _full_tile_rows())
    plan, _ = build_stitch_plan(ledger, consensus_gate=0.6, tiles=[(50, 43)])
    assert plan.tiles == ()


def test_build_stitch_plan_donor_builds_union(tmp_path: Path) -> None:
    rows = _full_tile_rows(DONOR_A)
    rows = [row for row in rows if (row.chunk_y * 16 + row.chunk_x) != 5]
    rows.append(_scored_row(5, "mcvt", DONOR_B))
    rows.append(_scored_row(5, "alpha", DONOR_B))
    ledger = _write_ledger(tmp_path, rows)
    plan, _ = build_stitch_plan(ledger, consensus_gate=0.6)
    assert plan.donor_builds == ("revA", "revB")


# -- determinism + JSON shape --------------------------------------------------


def test_plan_json_is_deterministic(tmp_path: Path) -> None:
    rows = _full_tile_rows()
    for chunk in (0, 17, 255):
        rows = [row for row in rows if (row.chunk_y * 16 + row.chunk_x) != chunk]
        rows.append(_scored_row(chunk, "mcvt", DONOR_B))
        rows.append(_scored_row(chunk, "alpha", DONOR_B))
    ledger = _write_ledger(tmp_path, rows)
    plan_a, _ = build_stitch_plan(ledger, consensus_gate=0.6)
    plan_b, _ = build_stitch_plan(ledger, consensus_gate=0.6)
    path_a = write_plan(plan_a, tmp_path / "a.json")
    path_b = write_plan(plan_b, tmp_path / "b.json")
    assert path_a.read_bytes() == path_b.read_bytes()


def test_plan_json_contract_shape(tmp_path: Path) -> None:
    ledger = _write_ledger(tmp_path, _full_tile_rows())
    plan, _ = build_stitch_plan(ledger, consensus_gate=0.6)
    payload = plan_to_dict(plan)
    assert set(payload) == {"spec", "map_name", "donor_builds", "consensus_gate", "conflict_policy", "tiles"}
    tile = payload["tiles"][0]
    assert set(tile) == {"tile_x", "tile_y", "mode", "donor", "coverage"}
    assert tile["donor"] == {"rev": "revA", "map": "Northrend", "tile_x": 26, "tile_y": 25}


def test_plan_tiles_sorted_by_y_then_x(tmp_path: Path) -> None:
    # A second tile (34, 43) fully sourced from revC; (33, 44) stays on DONOR_A.
    rows = _full_tile_rows(DONOR_A)
    extra = [
        LedgerRow(
            tile_x=34,
            tile_y=43,
            chunk_x=chunk % 16,
            chunk_y=chunk // 16,
            channel="mcvt",
            donor_rev="revC",
            donor_map="Kalimdor",
            donor_tile_x=1,
            donor_tile_y=1,
            donor_chunk_x=0,
            donor_chunk_y=0,
            score=0.9,
            exact=False,
            rejected_reason=None,
        )
        for chunk in range(256)
    ]
    ledger = _write_ledger(tmp_path, rows + extra)
    plan, _ = build_stitch_plan(ledger, consensus_gate=0.6)
    order = [(tile.tile_y, tile.tile_x) for tile in plan.tiles]
    assert order == sorted(order)
    # Contract order is (tile_y, tile_x): tile (34,43) with y=43 comes first.
    assert [(t.tile_x, t.tile_y) for t in plan.tiles] == [(34, 43), (33, 44)]


# -- validation rejections -----------------------------------------------------


def test_tile_plan_rejects_wrong_chunk_count() -> None:
    tile = TilePlan(
        tile_x=0,
        tile_y=0,
        mode="chunk-stitch",
        donor=None,
        chunks=(ChunkEntry("hole", None, "no_candidate"),),
        coverage={"sourced": 0, "holes": 255},
    )
    with pytest.raises(ValueError, match="256 chunk entries"):
        tile.validate()


def test_tile_plan_rejects_byte_copy_with_chunks() -> None:
    tile = TilePlan(
        tile_x=0,
        tile_y=0,
        mode="byte-copy",
        donor={"rev": "r", "map": "m", "tile_x": 0, "tile_y": 0},
        chunks=(ChunkEntry("hole", None, "no_candidate"),),
        coverage={"sourced": 0, "holes": 256},
    )
    with pytest.raises(ValueError, match="byte-copy"):
        tile.validate()


def test_chunk_entry_rejects_hole_without_reason() -> None:
    entry = ChunkEntry("hole", None, None)
    with pytest.raises(ValueError, match="hole reason"):
        entry.validate(0)


def test_chunk_entry_rejects_unknown_verdict() -> None:
    entry = ChunkEntry("contested", None, None)
    with pytest.raises(ValueError, match="unknown verdict"):
        entry.validate(0)


def test_stitch_plan_rejects_unsorted_tiles() -> None:
    tile = TilePlan(0, 0, "byte-copy", {"rev": "r", "map": "m", "tile_x": 0, "tile_y": 0}, (), {"sourced": 0, "holes": 256})
    other = TilePlan(0, 5, "byte-copy", {"rev": "r", "map": "m", "tile_x": 0, "tile_y": 0}, (), {"sourced": 0, "holes": 256})
    plan = StitchPlan(PLAN_SPEC, MAP_NAME, ("r",), 0.6, CONFLICT_POLICY_V1, (other, tile))
    with pytest.raises(ValueError, match="sorted"):
        plan.validate()


def test_stitch_plan_rejects_bad_gate() -> None:
    tile = TilePlan(0, 0, "byte-copy", {"rev": "r", "map": "m", "tile_x": 0, "tile_y": 0}, (), {"sourced": 0, "holes": 256})
    plan = StitchPlan(PLAN_SPEC, MAP_NAME, ("r",), 1.5, CONFLICT_POLICY_V1, (tile,))
    with pytest.raises(ValueError, match="consensus_gate"):
        plan.validate()


# -- verified transfer CSV -----------------------------------------------------


def test_load_verified_transfers_parses_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "donor-transfer-provenance.csv"
    csv_path.write_text(
        "target_tile,donor_map,donor_tile,corr,status,source_path,bytes,sha256,error\n"
        "43_50,PVPLordaeron,27_29,0.999,transferred,World\\Maps\\PVPLordaeron\\x.adt,123,abc,\n"
        "24_15,Azjol_LowerCity,30_32,0.9638,donor-adt-missing,,0,,no donor ADT\n",
        encoding="utf-8",
    )
    transfers = load_verified_transfers(csv_path)
    assert transfers == {(43, 50): {"map": "PVPLordaeron", "tile_x": 27, "tile_y": 29, "corr": 0.999}}


def test_chunk_source_round_trip() -> None:
    source = ChunkSource(rev="revA", map="Northrend", tile_x=26, tile_y=25, chunk_x=3, chunk_y=4, score=0.9)
    entry = ChunkEntry(verdict="sourced", source=source, hole_reason=None)
    entry.validate(7)
    assert entry.source.chunk_x == 3
