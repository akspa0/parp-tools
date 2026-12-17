# Contract: Direct Remix Plan (Epic 321 T012 / US3)

**Producer**: an external planner (out of scope for T012; the plan is a hand-authored or
generated JSON document).
**Consumer**: `inspect development-direct-remix` (C# `DevelopmentDirectRemixSupport`).
**Format**: JSON, UTF-8, sorted keys, stable row order (determinism requirement).

This is the **direct client → output** plan. Every fine datum written to the output ADT comes
from either the donor ADT bytes in the client MPQ (heights, normals, shadow, vertex colours,
liquid, flags, hole mask) or the native PAINT1 dump (MCLY layer stack + 64×64 MCAL alpha).
There is no coarse index, no downsampled alpha field and no archive root in this contract:
the command accepts only `--plan` and `--out`.

## Top-level object

| Field | Type | Required | Notes |
|---|---|---|---|
| `spec` | string | yes | `"321-epic-native-client-signal-path"` |
| `map_name` | string | yes | output map name (e.g. `"northrend_prealpha"`) |
| `tile_x`, `tile_y` | int | yes | target tile on the remix grid |
| `client_root` | string | yes | donor client root; comma-separated roots are tried in order |
| `build` | string | yes | donor client build label (provenance only) |
| `donor` | object | yes | `{map, tile_x, tile_y}` — the single donor tile read from the MPQ |
| `paint_dir` | string | yes | directory holding `<map>_<x>_<y>_paint.bin` PAINT1 dumps |
| `chunks` | array[256] | yes | ordered by `chunk_y * 16 + chunk_x` |
| `coverage` | object | yes | `{sourced: int, holes: int}`; must partition 256 |

## Donor entry

| Field | Type | Notes |
|---|---|---|
| `map` | string | donor map name used to build the MPQ virtual path |
| `tile_x`, `tile_y` | int | donor tile coordinates |

## Chunk entry

Reuses the `verdict` / `source` / `hole_reason` vocabulary of
[Spec 319's stitch plan](../../../319-northrend-prealpha-remix/contracts/stitch-plan.md), with
the zarr `rev` replaced by the native `build` label.

| Field | Type | Notes |
|---|---|---|
| `verdict` | string | `sourced` or `hole` |
| `source` | object | `{build, map, tile_x, tile_y, chunk_x, chunk_y}` — required when `sourced`; a native donor address |
| `hole_reason` | string | required when `hole`; one of `no_candidate`, `below_gate`, `contested_unresolved` |

## Consumer obligations

- Validate strictly: 256 chunk entries per tile; every entry fully specified; unknown fields
  rejected; every `source` must name the plan-level `build`/`map`/`tile_x`/`tile_y`.
- Read the donor ADT from the client MPQ through `IArchiveCatalog` / `MpqArchiveCatalog` only.
- Read the native PAINT1 dump from `paint_dir`; reject bad magic, truncation and trailing bytes.
- Write deterministically: identical plans produce byte-identical ADTs, WDT, WDL and manifest.
- Write a valid LK ADT through `LkAdtWriter.BuildBytePreserving` / `WriteBytePreserving`, plus
  the minimal `<map>.wdt` / `<map>.wdl` pair and `manifest.parquet` with one row per tile and
  one row per chunk (source or hole).
- Exit non-zero only on contract violations, missing donor inputs or write errors; holes are
  not errors.
- Never read a coarse index or downsampled alpha field on the fine path.
