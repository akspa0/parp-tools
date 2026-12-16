# Data Model: Pre-Alpha Northrend Remix Map

**Feature**: `319-northrend-prealpha-remix` | **Date**: 2026-12-16

## Entities

### ChunkLedgerRow (parquet, one row per dev chunk per evidence channel)

| Field | Type | Notes |
|---|---|---|
| tile_x, tile_y | int32 | development tile |
| chunk_x, chunk_y | int32 | 0..15 within the tile |
| channel | string | `mcvt` \| `alpha` \| `mcnr` |
| donor_rev | string | zarr revision id |
| donor_map | string | |
| donor_tile_x, donor_tile_y | int32 | |
| donor_chunk_x, donor_chunk_y | int32 | 0..15 |
| score | float32 | channel-specific (MAE-derived similarity or exact-hash hit) |
| exact | bool | exact-hash prefilter hit |
| rejected_reason | string? | `absent_signal:*`, `degenerate`, `below_gate` |

Validation: chunk coords in range; score finite; a row is either scored or carries a rejection
reason — never both, never neither.

### ChunkVerdict (derived view, one row per dev chunk)

| Field | Type | Notes |
|---|---|---|
| tile_x, tile_y, chunk_x, chunk_y | int32 | |
| verdict | string | `sourced` \| `contested` \| `hole` |
| winner_rev/map/tile/chunk | | highest-consensus donor |
| consensus_ratio | float32 | agreement across channels / candidates |
| conflict_policy | string? | set when `contested` resolved by policy |

### StitchPlan (JSON, input to the C# writer)

| Field | Type | Notes |
|---|---|---|
| map_name | string | `northrend_prealpha` |
| tiles | list | one entry per placed tile |
| tiles[].tile_x, tile_y | int32 | position on the remix grid |
| tiles[].mode | string | `byte-copy` \| `chunk-stitch` |
| tiles[].donor (byte-copy) | object | rev/map/tile (whole-tile fast path) |
| tiles[].chunks (chunk-stitch) | list[256] | per chunk: source (rev/map/tile/chunk) or `hole` |
| tiles[].coverage | object | sourced / hole counts |

Validation: every tile has exactly 256 chunk entries; every chunk entry is a source or `hole`.

### RemixMapFolder (output)

```text
output/exports/northrend-prealpha/
├── northrend_prealpha.wdt
├── northrend_prealpha.wdl
├── World/Maps/northrend_prealpha/northrend_prealpha_<x>_<y>.adt
├── minimaps/northrend_prealpha_<x>_<y>.png
└── manifest.parquet   # per-tile + per-chunk provenance
```

### RemixManifest (parquet)

Per-tile rows: tile position, mode, donor summary, coverage, adt_sha256.
Per-chunk rows: tile/chunk position, verdict, source (rev/map/tile/chunk), score, or hole marker.

## Relationships

- `ChunkLedgerRow` → aggregates → `ChunkVerdict` → selects → `StitchPlan` → drives →
  `RemixMapFolder` → described by → `RemixManifest`.
- `CopiedRegion` (Spec 318) seeds the ledger: region members' chunks inherit a prior toward the
  region's donor map/offset (a weighting, not a constraint).

## State Transitions (chunk verdict)

```text
(unmatched) → sourced      when consensus ≥ gate and channels agree
(unmatched) → contested    when channels disagree → conflict policy resolves → sourced | hole
(unmatched) → hole         when no candidate passes the gate
```
