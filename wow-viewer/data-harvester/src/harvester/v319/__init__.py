"""Spec 319 — pre-alpha Northrend remix map.

Chunk-ledger foundation: dev-side chunk signature extraction from the Spec 316
zarr signals, atlas query (exact-hash prefilter + scored shortlist), and named
rejections. Stitching (US2) lives in :mod:`harvester.v319.stitch` as an
interface stub until T012–T014.
"""

from .chunkledger import (
    CHANNELS,
    LedgerRow,
    build_ledger,
    load_seeds,
    validate_ledger_rows,
)
from .stitch import (
    CONFLICT_POLICY_V1,
    ChunkEntry,
    ChunkSource,
    StitchPlan,
    TilePlan,
    build_stitch_plan,
    resolve_chunk,
)

__all__ = [
    "CHANNELS",
    "CONFLICT_POLICY_V1",
    "ChunkEntry",
    "ChunkSource",
    "LedgerRow",
    "StitchPlan",
    "TilePlan",
    "build_ledger",
    "build_stitch_plan",
    "load_seeds",
    "resolve_chunk",
    "validate_ledger_rows",
]
