"""Stitch plan (Spec 319 US2a) — consensus/conflict policy interface only.

The full implementation is T012–T014; this module freezes the interface the
ledger (US1) and the C# writer (T017) will code against
(contracts/stitch-plan.md). Nothing here reads or writes a ledger yet.
"""

from __future__ import annotations

from dataclasses import dataclass

#: v1 policy (tasks T012): channel agreement → sourced; disagreement → policy
#: resolution; no candidate → hole.
CONFLICT_POLICY_V1 = "score-then-coherence"

#: The remix map's name (data-model.md StitchPlan.map_name).
MAP_NAME = "northrend_prealpha"

HOLE_REASONS = frozenset({"no_candidate", "below_gate", "contested_unresolved"})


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


@dataclass(frozen=True)
class TilePlan:
    """One placed tile: byte-copy fast path or 256-entry chunk stitch."""

    tile_x: int
    tile_y: int
    mode: str  # "byte-copy" | "chunk-stitch"
    donor: dict[str, str | int] | None
    chunks: tuple[ChunkEntry, ...]
    coverage: dict[str, int]  # {"sourced": int, "holes": int}


@dataclass(frozen=True)
class StitchPlan:
    """The JSON contract consumed by ``development-chunk-stitch`` (T017)."""

    spec: str
    map_name: str
    donor_builds: tuple[str, ...]
    consensus_gate: float
    conflict_policy: str
    tiles: tuple[TilePlan, ...]


def resolve_chunk(
    channel_rows: dict[str, object],
    consensus_gate: float,
    policy: str = CONFLICT_POLICY_V1,
) -> ChunkEntry:
    """Resolve one dev chunk's per-channel ledger rows into a chunk entry (T012)."""
    raise NotImplementedError("T012 implements the score-then-coherence policy")


def build_stitch_plan(
    ledger_path: str,
    consensus_gate: float,
    policy: str = CONFLICT_POLICY_V1,
    map_name: str = MAP_NAME,
) -> StitchPlan:
    """Aggregate the ledger into a stitch plan per contracts/stitch-plan.md (T013)."""
    raise NotImplementedError("T013 implements the stitch-plan writer")
