# Contract: Direct Remix Plan (Epic 321 T012 / US3)

This contract documents the historical prototype. US3 now requires the original development base
and preservation of donor paint for whole-tile fills. [Corrected US3 contract](../spec.md#user-story-3--direct-donor-reads-for-development-map-restoration-priority-p3)

**Producer**: an external planner (out of scope for T012; the plan is a hand-authored or
generated JSON document).
**Consumer**: `inspect development-direct-remix` (C# `DevelopmentDirectRemixSupport`).
**Format**: JSON, UTF-8, sorted keys, stable row order (determinism requirement).

This is the **direct client → output** plan. Every fine datum written to the output ADT comes
from either the donor ADT bytes in the client MPQ (heights, normals, shadow, vertex colours,
liquid, flags, hole mask) or the native PAINT1 dump (MCLY layer stack + 64×64 MCAL alpha).
There is no coarse index, no downsampled alpha field and no archive root in this contract:
the command accepts only `--plan` and `--out`.

A plan writes **one or many tiles** in a single run. The multi-tile form is the preferred form;
the original single-tile form remains accepted for backward compatibility.

## Top-level object (both forms)

| Field | Type | Required | Notes |
|---|---|---|---|
| `spec` | string | yes | `"321-epic-native-client-signal-path"` |
| `map_name` | string | yes | output map name (e.g. `"northrend_prealpha"`) |
| `client_root` | string | yes | donor client root; comma-separated roots are tried in order |
| `build` | string | yes | donor client build label (provenance only) |
| `paint_dir` | string | yes | directory holding `<map>_<x>_<y>_paint.bin` PAINT1 dumps |
| `tiles` | array | multi-tile only | the tile list; see below |

Exactly one of two shapes is accepted:

- **Multi-tile**: top level has `tiles` and none of `tile_x`, `tile_y`, `donor`, `chunks`, `coverage`.
- **Single-tile (legacy)**: top level has `tile_x`, `tile_y`, `donor`, `chunks`, `coverage` and no `tiles`.

Unknown fields are rejected in either shape.

## Tile entry (`tiles[]`)

| Field | Type | Required | Notes |
|---|---|---|---|
| `tile_x`, `tile_y` | int | yes | target tile on the remix grid |
| `donor` | object | yes | `{map, tile_x, tile_y}` — the donor tile read from the MPQ for this target |
| `chunks` | array[256] | yes | ordered by `chunk_y * 16 + chunk_x` |
| `coverage` | object | yes | `{sourced: int, holes: int}`; must partition 256 |

## Donor entry

| Field | Type | Notes |
|---|---|---|
| `map` | string | donor map name used to build the MPQ virtual path |
| `tile_x`, `tile_y` | int | donor tile coordinates |

## Chunk entry

Reuses the `verdict` / `source` / `hole_reason` vocabulary of
[Spec 319's stitch plan](../../319-northrend-prealpha-remix/contracts/stitch-plan.md), with
the zarr `rev` replaced by the native `build` label.

| Field | Type | Notes |
|---|---|---|
| `verdict` | string | `sourced` or `hole` |
| `source` | object | `{build, map, tile_x, tile_y, chunk_x, chunk_y}` — required when `sourced`; a native donor address |
| `hole_reason` | string | required when `hole`; one of `no_candidate`, `below_gate`, `contested_unresolved` |

## Consumer obligations

- Validate strictly: 256 chunk entries per tile; every entry fully specified; unknown fields
  rejected; every `source` must name the top-level `build` and its own tile's donor
  `map`/`tile_x`/`tile_y`.
- Read each donor ADT from the client MPQ through `IArchiveCatalog` / `MpqArchiveCatalog` only.
- Read each native PAINT1 dump from `paint_dir`; reject bad magic, truncation and trailing bytes.
- Write deterministically: identical plans produce byte-identical ADTs, WDT, WDL and manifest.
- Write a valid LK ADT through `LkAdtWriter.BuildBytePreserving` / `WriteBytePreserving` per tile.
- Write **one** `<map>.wdt` and **one** `<map>.wdl` declaring every successfully written tile
  (`LkWdtWriter.Build(placedTiles, ...)` / `WdlWriter.Build(wdlTiles)`), mirroring
  `DevelopmentChunkStitchSupport.Assemble`.
- Write **one** `manifest.parquet` with `N` tile rows and `256*N` chunk rows for `N` written tiles
  (`RemixStitchManifest.ManifestRow`), in plan order.
- In multi-tile mode, a tile whose donor ADT or PAINT1 dump is missing is recorded as a named
  skip in the summary and does not abort the run; the WDT/WDL/manifest cover only written tiles.
  In legacy single-tile mode the same condition is a hard error (exit 2), preserving the original
  contract.
- Exit non-zero only on contract violations, missing legacy inputs or write errors; holes are
  not errors.
- Never read a coarse index or downsampled alpha field on the fine path.

## Summary (stdout JSON)

The command prints one JSON object with `plan_tiles`, `tiles_written`, `skips`, `wdt_tiles`,
`adt_valid`, `validation_failures`, `chunks_sourced`, `chunks_hole`, `wdt`, `wdl` and `manifest`.
