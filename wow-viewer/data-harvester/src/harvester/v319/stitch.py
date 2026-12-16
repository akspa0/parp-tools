"""Stitch plan (Spec 319 US2a, tasks T012-T014).

Turns the US1 chunk ledger into the JSON stitch plan consumed by the C#
``development-chunk-stitch`` verb (contracts/stitch-plan.md). Every placed tile
is either a ``byte-copy`` fast path (one donor (rev, map, tile) covers 100% of
the tile's sourced chunks, or a Spec 318 verified whole-tile transfer covers the
tile) or a ``chunk-stitch`` with 256 ordered chunk entries, each a source or a
hole with a named reason.

Consensus/conflict policy ``score-then-coherence`` (v1): when the scored
channels agree on one donor at or above the consensus gate the chunk is sourced;
when they disagree the higher total score wins unless region coherence (>= 2 of
4 neighbours' winners sharing one donor map) overrides it; a chunk with no
scored ledger row is a hole.

Python never writes ADT binaries; this module only produces the plan.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .chunkledger import (
    CONSENSUS_GATE_DEFAULT,
    LedgerRow,
    aggregate_verdicts,
)

#: v1 policy (T012): channel agreement -> sourced; disagreement -> policy
#: resolution; no candidate -> hole.
CONFLICT_POLICY_V1 = "score-then-coherence"

#: The remix map's name (data-model.md StitchPlan.map_name).
MAP_NAME = "northrend_prealpha"

#: Plan contract identity (contracts/stitch-plan.md top-level ``spec``).
PLAN_SPEC = "319-northrend-prealpha-remix"

HOLE_REASONS = frozenset({"no_candidate", "below_gate", "contested_unresolved"})

CHUNKS_PER_TILE = 256

#: Minimum agreeing neighbours that trigger the coherence override.
COHERENCE_MIN_NEIGHBOURS = 2


@dataclass(frozen=True)
class ChunkSource:
    """A sourced chunk's donor identity + score (contract chunk entry)."""

    rev: str
    map: str
    tile_x: int
    tile_y: int
    chunk_x: int
    chunk_y: int
    score: float


@dataclass(frozen=True)
class ChunkEntry:
    """One of a tile's 256 chunk entries: a source or a hole, never neither."""

    verdict: str  # "sourced" | "hole"
    source: ChunkSource | None
    hole_reason: str | None

    def validate(self, index: int) -> None:
        if self.verdict == "sourced":
            if self.source is None or self.hole_reason is not None:
                raise ValueError(f"chunk {index}: sourced entry needs a source and no hole reason")
        elif self.verdict == "hole":
            if self.source is not None or self.hole_reason not in HOLE_REASONS:
                raise ValueError(f"chunk {index}: hole entry needs a named hole reason")
        else:
            raise ValueError(f"chunk {index}: unknown verdict {self.verdict!r}")


@dataclass(frozen=True)
class TilePlan:
    """One placed tile: byte-copy fast path or 256-entry chunk stitch."""

    tile_x: int
    tile_y: int
    mode: str  # "byte-copy" | "chunk-stitch"
    donor: dict[str, str | int] | None
    chunks: tuple[ChunkEntry, ...]
    coverage: dict[str, int]  # {"sourced": int, "holes": int}

    def validate(self) -> None:
        if self.mode == "byte-copy":
            if self.donor is None or self.chunks:
                raise ValueError(f"tile {self.tile_x}_{self.tile_y}: byte-copy needs a donor and no chunk entries")
            if set(self.donor) != {"rev", "map", "tile_x", "tile_y"}:
                raise ValueError(f"tile {self.tile_x}_{self.tile_y}: byte-copy donor fields {sorted(self.donor)}")
        elif self.mode == "chunk-stitch":
            if self.donor is not None or len(self.chunks) != CHUNKS_PER_TILE:
                raise ValueError(
                    f"tile {self.tile_x}_{self.tile_y}: chunk-stitch needs 256 chunk entries, got {len(self.chunks)}"
                )
            for index, entry in enumerate(self.chunks):
                entry.validate(index)
        else:
            raise ValueError(f"tile {self.tile_x}_{self.tile_y}: unknown mode {self.mode!r}")
        if set(self.coverage) != {"sourced", "holes"} or self.coverage["sourced"] + self.coverage["holes"] != CHUNKS_PER_TILE:
            raise ValueError(f"tile {self.tile_x}_{self.tile_y}: coverage must partition 256 chunks")


@dataclass(frozen=True)
class StitchPlan:
    """The JSON contract consumed by ``development-chunk-stitch`` (T016)."""

    spec: str
    map_name: str
    donor_builds: tuple[str, ...]
    consensus_gate: float
    conflict_policy: str
    tiles: tuple[TilePlan, ...]

    def validate(self) -> None:
        if self.spec != PLAN_SPEC:
            raise ValueError(f"plan spec must be {PLAN_SPEC!r}, got {self.spec!r}")
        if self.conflict_policy != CONFLICT_POLICY_V1:
            raise ValueError(f"unsupported conflict policy {self.conflict_policy!r}")
        if not math.isfinite(self.consensus_gate) or not 0.0 <= self.consensus_gate <= 1.0:
            raise ValueError(f"consensus_gate must be in [0, 1], got {self.consensus_gate}")
        order = [(tile.tile_y, tile.tile_x) for tile in self.tiles]
        if order != sorted(order):
            raise ValueError("tiles must be sorted by (tile_y, tile_x)")
        if len(set(order)) != len(order):
            raise ValueError("duplicate tile entries")
        for tile in self.tiles:
            tile.validate()


# -- row access ---------------------------------------------------------------


def _row_field(row: Any, name: str) -> Any:
    """Read a field from a ledger row (dataclass attribute or mapping key)."""
    if isinstance(row, dict):
        return row.get(name)
    return getattr(row, name, None)


def _is_scored(row: Any) -> bool:
    return _row_field(row, "rejected_reason") is None and _row_field(row, "donor_rev") is not None


def _address(row: Any) -> tuple[str, str, int, int, int, int]:
    return (
        str(_row_field(row, "donor_rev")),
        str(_row_field(row, "donor_map")),
        int(_row_field(row, "donor_tile_x")),
        int(_row_field(row, "donor_tile_y")),
        int(_row_field(row, "donor_chunk_x")),
        int(_row_field(row, "donor_chunk_y")),
    )


def _tally(rows: list[Any]) -> dict[tuple[str, str, int, int, int, int], list[float]]:
    """Group scored rows by donor address, keeping their channel scores."""
    tally: dict[tuple[str, str, int, int, int, int], list[float]] = defaultdict(list)
    for row in rows:
        if _is_scored(row):
            tally[_address(row)].append(float(_row_field(row, "score")))
    return tally


def _rank(tally: dict[tuple[str, str, int, int, int, int], list[float]]):
    """Deterministic ranking: most channel votes, then highest total score, then address."""
    return sorted(tally.items(), key=lambda item: (-len(item[1]), -sum(item[1]), item[0]))


def _coherent_map(neighbour_winners: list[str | None]) -> str | None:
    """The donor map shared by >= 2 of the chunk's resolved neighbours, if any."""
    counts: dict[str, int] = defaultdict(int)
    for winner in neighbour_winners:
        if winner:
            counts[winner] += 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if ranked and ranked[0][1] >= COHERENCE_MIN_NEIGHBOURS:
        return ranked[0][0]
    return None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


# -- policy (T012) ------------------------------------------------------------


def resolve_chunk(
    channel_rows: dict[str, object] | list[object],
    consensus_gate: float,
    policy: str = CONFLICT_POLICY_V1,
    neighbour_winners: list[str | None] | None = None,
) -> ChunkEntry:
    """Resolve one dev chunk's per-channel ledger rows into a chunk entry (T012).

    ``channel_rows`` maps channel name -> ledger row (or is a plain iterable of
    rows). A chunk with rows but no scored row is a ``below_gate`` hole; a chunk
    with no rows at all is a ``no_candidate`` hole. Agreement at or above the
    gate sources the chunk; disagreement resolves by total score unless
    ``neighbour_winners`` carries a coherent donor map (>= 2 of 4 neighbours)
    that also has a candidate.
    """
    if policy != CONFLICT_POLICY_V1:
        raise ValueError(f"unsupported conflict policy {policy!r}")
    rows = list(channel_rows.values()) if isinstance(channel_rows, dict) else list(channel_rows)
    tally = _tally(rows)
    if not tally:
        reason = "below_gate" if rows else "no_candidate"
        return ChunkEntry(verdict="hole", source=None, hole_reason=reason)

    ranked = _rank(tally)
    (rev, donor_map, d_tx, d_ty, d_cx, d_cy), votes = ranked[0]
    ratio = len(votes) / len(rows)
    if ratio >= consensus_gate:
        return _sourced_entry(rev, donor_map, d_tx, d_ty, d_cx, d_cy, votes)

    # Contested: score-then-coherence. The score winner stands unless a coherent
    # neighbour map (>= 2 of 4) disagrees and has a candidate of its own.
    winner = ranked[0]
    coherent = _coherent_map(neighbour_winners or [])
    if coherent is not None and coherent != winner[0][1]:
        coherent_ranked = [item for item in ranked if item[0][1] == coherent]
        if coherent_ranked:
            winner = coherent_ranked[0]
    (rev, donor_map, d_tx, d_ty, d_cx, d_cy), votes = winner
    return _sourced_entry(rev, donor_map, d_tx, d_ty, d_cx, d_cy, votes)


def _sourced_entry(
    rev: str,
    donor_map: str,
    d_tx: int,
    d_ty: int,
    d_cx: int,
    d_cy: int,
    votes: list[float],
) -> ChunkEntry:
    return ChunkEntry(
        verdict="sourced",
        source=ChunkSource(
            rev=rev,
            map=donor_map,
            tile_x=d_tx,
            tile_y=d_ty,
            chunk_x=d_cx,
            chunk_y=d_cy,
            score=_mean(votes),
        ),
        hole_reason=None,
    )


# -- verified whole-tile transfers (Spec 318 seeds) ----------------------------


def load_verified_transfers(csv_path: str | Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Parse a Spec 318 ``donor-transfer-provenance.csv`` into byte-copy donors.

    Only rows with ``status == transferred`` become donors; the CSV's
    ``target_tile``/``donor_tile`` are ``x_y`` pairs. The donor ``rev`` is filled
    by the caller (the CSV does not carry one).
    """
    transfers: dict[tuple[int, int], dict[str, Any]] = {}
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "transferred":
                continue
            tx_text, _, ty_text = (row.get("target_tile") or "").partition("_")
            dx_text, _, dy_text = (row.get("donor_tile") or "").partition("_")
            if not tx_text or not ty_text or not dx_text or not dy_text:
                continue
            transfers[(int(tx_text), int(ty_text))] = {
                "map": row["donor_map"],
                "tile_x": int(dx_text),
                "tile_y": int(dy_text),
                "corr": float(row["corr"]),
            }
    return transfers


# -- plan builder (T013/T014) --------------------------------------------------


def _load_ledger(ledger_path: str | Path) -> list[dict[str, Any]]:
    return pq.read_table(ledger_path).to_pylist()


def _load_verdicts(verdicts_path: str | Path) -> dict[tuple[int, int, int, int], dict[str, Any]]:
    verdicts = pq.read_table(verdicts_path).to_pylist()
    return {
        (v["tile_x"], v["tile_y"], v["chunk_x"], v["chunk_y"]): v
        for v in verdicts
    }


def _neighbour_winner_maps(
    tile_x: int,
    tile_y: int,
    chunk_x: int,
    chunk_y: int,
    verdicts: dict[tuple[int, int, int, int], dict[str, Any]],
    run_tiles: set[tuple[int, int]],
) -> list[str | None]:
    """The resolved winner maps of the chunk's (up to) 4 neighbours."""
    winners: list[str | None] = []
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nx, ny = chunk_x + dx, chunk_y + dy
        if 0 <= nx < 16 and 0 <= ny < 16:
            verdict = verdicts.get((tile_x, tile_y, nx, ny))
        else:
            # Cross-tile neighbours only count when the neighbour tile is in the
            # run; the wrapped coordinate is the neighbour chunk across the border.
            ntx, nty = tile_x + (1 if dx == 1 else -1 if dx == -1 else 0), tile_y + (
                1 if dy == 1 else -1 if dy == -1 else 0
            )
            if (ntx, nty) not in run_tiles:
                verdict = None
            else:
                wx, wy = (0 if dx == 1 else 15 if dx == -1 else nx), (
                    0 if dy == 1 else 15 if dy == -1 else ny
                )
                verdict = verdicts.get((ntx, nty, wx, wy))
        if verdict is not None and verdict["verdict"] == "sourced":
            winners.append(verdict["winner_map"])
        else:
            winners.append(None)
    return winners


def build_stitch_plan(
    ledger_path: str | Path,
    consensus_gate: float = CONSENSUS_GATE_DEFAULT,
    policy: str = CONFLICT_POLICY_V1,
    map_name: str = MAP_NAME,
    verdicts_path: str | Path | None = None,
    verified_transfers: dict[tuple[int, int], dict[str, Any]] | None = None,
    verified_rev: str = "3_0_1_8303",
    tiles: list[tuple[int, int]] | None = None,
) -> tuple[StitchPlan, dict[str, Any]]:
    """Aggregate the ledger into a stitch plan per contracts/stitch-plan.md (T013).

    Returns ``(plan, report)``. ``report`` carries the coverage summary and the
    tiles that were skipped (no sourced chunks and no verified transfer).
    A tile with a Spec 318 verified whole-tile transfer is placed ``byte-copy``
    from that donor even when the ledger has no rows for it (blank development
    tiles carry no matchable signal). Otherwise the byte-copy fast path needs
    one donor (rev, map, tile) covering 100% of the tile's sourced chunks.
    """
    if policy != CONFLICT_POLICY_V1:
        raise ValueError(f"unsupported conflict policy {policy!r}")
    rows = _load_ledger(ledger_path)
    by_chunk: dict[tuple[int, int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_chunk[(row["tile_x"], row["tile_y"], row["chunk_x"], row["chunk_y"])].append(row)

    if verdicts_path is not None:
        verdicts = _load_verdicts(verdicts_path)
    else:
        ledger_rows = [LedgerRow(**row) for row in rows]
        verdicts = {
            (v.tile_x, v.tile_y, v.chunk_x, v.chunk_y): {
                "verdict": v.verdict,
                "winner_rev": v.winner_rev,
                "winner_map": v.winner_map,
                "winner_tile_x": v.winner_tile_x,
                "winner_tile_y": v.winner_tile_y,
                "winner_chunk_x": v.winner_chunk_x,
                "winner_chunk_y": v.winner_chunk_y,
            }
            for v in aggregate_verdicts(ledger_rows, consensus_gate=consensus_gate)
        }

    verified = verified_transfers or {}
    if tiles is not None:
        tile_list = sorted(set(tiles), key=lambda t: (t[1], t[0]))
    else:
        tile_list = sorted({(t[0], t[1]) for t in by_chunk} | set(verified), key=lambda t: (t[1], t[0]))
    run_tiles = set(tile_list)

    placed: list[TilePlan] = []
    skipped: list[str] = []
    for tile_x, tile_y in tile_list:
        verified_donor = verified.get((tile_x, tile_y))
        entries: list[ChunkEntry] = []
        sourced = 0
        donor_addresses: set[tuple[str, str, int, int]] = set()
        for chunk in range(CHUNKS_PER_TILE):
            chunk_x, chunk_y = chunk % 16, chunk // 16
            chunk_rows = by_chunk.get((tile_x, tile_y, chunk_x, chunk_y), [])
            verdict = verdicts.get((tile_x, tile_y, chunk_x, chunk_y))
            if verified_donor is None and verdict is not None and verdict["verdict"] == "sourced":
                # Fast path: the pre-aggregated verdict already agrees at the gate.
                entries.append(
                    _sourced_entry(
                        verdict["winner_rev"],
                        verdict["winner_map"],
                        verdict["winner_tile_x"],
                        verdict["winner_tile_y"],
                        verdict["winner_chunk_x"],
                        verdict["winner_chunk_y"],
                        [
                            float(_row_field(row, "score"))
                            for row in chunk_rows
                            if _is_scored(row)
                            and _address(row)
                            == (
                                verdict["winner_rev"],
                                verdict["winner_map"],
                                verdict["winner_tile_x"],
                                verdict["winner_tile_y"],
                                verdict["winner_chunk_x"],
                                verdict["winner_chunk_y"],
                            )
                        ],
                    )
                )
            elif verified_donor is None and verdict is not None and verdict["verdict"] == "hole":
                scored = [row for row in chunk_rows if _is_scored(row)]
                reason = "no_candidate" if not chunk_rows else ("below_gate" if not scored else "no_candidate")
                entries.append(ChunkEntry(verdict="hole", source=None, hole_reason=reason))
            else:
                neighbours = _neighbour_winner_maps(
                    tile_x, tile_y, chunk_x, chunk_y, verdicts, run_tiles
                )
                entries.append(resolve_chunk(chunk_rows, consensus_gate, policy, neighbours))
            if entries[-1].verdict == "sourced":
                sourced += 1
                assert entries[-1].source is not None
                src = entries[-1].source
                donor_addresses.add((src.rev, src.map, src.tile_x, src.tile_y))

        coverage = {"sourced": sourced, "holes": CHUNKS_PER_TILE - sourced}
        if verified_donor is not None:
            placed.append(
                TilePlan(
                    tile_x=tile_x,
                    tile_y=tile_y,
                    mode="byte-copy",
                    donor={
                        "rev": verified_rev,
                        "map": verified_donor["map"],
                        "tile_x": verified_donor["tile_x"],
                        "tile_y": verified_donor["tile_y"],
                    },
                    chunks=(),
                    coverage=coverage,
                )
            )
        elif sourced == 0:
            skipped.append(f"{tile_x}_{tile_y}")
        elif len(donor_addresses) == 1:
            rev, donor_map, d_tx, d_ty = next(iter(donor_addresses))
            placed.append(
                TilePlan(
                    tile_x=tile_x,
                    tile_y=tile_y,
                    mode="byte-copy",
                    donor={"rev": rev, "map": donor_map, "tile_x": d_tx, "tile_y": d_ty},
                    chunks=(),
                    coverage=coverage,
                )
            )
        else:
            placed.append(
                TilePlan(
                    tile_x=tile_x,
                    tile_y=tile_y,
                    mode="chunk-stitch",
                    donor=None,
                    chunks=tuple(entries),
                    coverage=coverage,
                )
            )

    plan = StitchPlan(
        spec=PLAN_SPEC,
        map_name=map_name,
        donor_builds=tuple(sorted({entry.source.rev for tile in placed for entry in tile.chunks if entry.source} | {tile.donor["rev"] for tile in placed if tile.donor})),
        consensus_gate=consensus_gate,
        conflict_policy=policy,
        tiles=tuple(placed),
    )
    plan.validate()
    report = _coverage_report(plan, skipped)
    return plan, report


def _coverage_report(plan: StitchPlan, skipped: list[str]) -> dict[str, Any]:
    """Coverage tracking (T014): mode split, sourced/hole totals, donor spread."""
    by_mode: dict[str, int] = defaultdict(int)
    sourced_total = 0
    holes_total = 0
    donor_maps: dict[str, int] = defaultdict(int)
    for tile in plan.tiles:
        by_mode[tile.mode] += 1
        sourced_total += tile.coverage["sourced"]
        holes_total += tile.coverage["holes"]
        if tile.donor:
            donor_maps[str(tile.donor["map"])] += 1
        else:
            for entry in tile.chunks:
                if entry.source:
                    donor_maps[entry.source.map] += 1
    return {
        "tiles_placed": len(plan.tiles),
        "tiles_skipped": sorted(skipped),
        "by_mode": dict(sorted(by_mode.items())),
        "chunks_sourced": sourced_total,
        "chunks_hole": holes_total,
        "donor_maps": dict(sorted(donor_maps.items(), key=lambda item: (-item[1], item[0]))),
        "donor_builds": list(plan.donor_builds),
    }


# -- deterministic JSON (contracts/stitch-plan.md) -----------------------------


def plan_to_dict(plan: StitchPlan) -> dict[str, Any]:
    """The JSON object shape of the plan (sorted keys applied at dump time)."""
    return {
        "spec": plan.spec,
        "map_name": plan.map_name,
        "donor_builds": list(plan.donor_builds),
        "consensus_gate": plan.consensus_gate,
        "conflict_policy": plan.conflict_policy,
        "tiles": [
            {
                "tile_x": tile.tile_x,
                "tile_y": tile.tile_y,
                "mode": tile.mode,
                **({"donor": dict(tile.donor)} if tile.donor else {}),
                **(
                    {
                        "chunks": [
                            {
                                "verdict": entry.verdict,
                                **({"source": _source_dict(entry.source)} if entry.source else {}),
                                **({"hole_reason": entry.hole_reason} if entry.hole_reason else {}),
                            }
                            for entry in tile.chunks
                        ]
                    }
                    if tile.mode == "chunk-stitch"
                    else {}
                ),
                "coverage": dict(tile.coverage),
            }
            for tile in plan.tiles
        ],
    }


def _source_dict(source: ChunkSource) -> dict[str, Any]:
    return {
        "rev": source.rev,
        "map": source.map,
        "tile_x": source.tile_x,
        "tile_y": source.tile_y,
        "chunk_x": source.chunk_x,
        "chunk_y": source.chunk_y,
        "score": source.score,
    }


def write_plan(plan: StitchPlan, out: str | Path) -> Path:
    """Write the plan JSON deterministically: sorted keys, stable row order."""
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan_to_dict(plan), sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return path
