# Contract: Stitch Plan (Spec 319)

**Producer**: `scripts/v319_stitch_plan.py` (Python)
**Consumer**: `development-chunk-stitch` (C# `DevelopmentChunkStitchSupport`)
**Format**: JSON, UTF-8, sorted keys, stable row order (determinism requirement FR-6).

## Top-level object

| Field | Type | Required | Notes |
|---|---|---|---|
| `spec` | string | yes | `"319-northrend-prealpha-remix"` |
| `map_name` | string | yes | `"northrend_prealpha"` |
| `donor_builds` | string[] | yes | zarr revision ids / client build labels used |
| `consensus_gate` | number | yes | 0..1 |
| `conflict_policy` | string | yes | `score-then-coherence` (v1) |
| `tiles` | array | yes | see below; sorted by (tile_y, tile_x) |

## Tile entry

| Field | Type | Required | Notes |
|---|---|---|---|
| `tile_x`, `tile_y` | int | yes | position on the remix grid |
| `mode` | string | yes | `byte-copy` or `chunk-stitch` |
| `donor` | object | byte-copy | `{rev, map, tile_x, tile_y}` |
| `chunks` | array[256] | chunk-stitch | ordered chunk_y*16+chunk_x |
| `coverage` | object | yes | `{sourced: int, holes: int}` |

## Chunk entry (chunk-stitch mode)

| Field | Type | Notes |
|---|---|---|
| `verdict` | string | `sourced` or `hole` |
| `source` | object | `{rev, map, tile_x, tile_y, chunk_x, chunk_y, score}` — required when `sourced` |
| `hole_reason` | string | required when `hole` (`no_candidate`, `below_gate`, `contested_unresolved`) |

## Consumer obligations

- Validate: 256 chunk entries per tile; every entry fully specified; no unknown fields ignored.
- Write deterministically: identical plans produce byte-identical ADTs.
- Emit `manifest.parquet` rows for every chunk (source or hole) — FR-7.
- Exit non-zero only on contract violations or write errors; holes are not errors.
