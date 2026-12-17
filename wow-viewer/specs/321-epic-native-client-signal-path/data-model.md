# Phase 1 Data Model — Epic 321 Native Client Signal Path

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [research.md](research.md)

## Entities

### NativePaintDump (C# command)

| Field | Type | Notes |
|---|---|---|
| `client_root` | string | runtime input (never hardcoded) |
| `map` | string | the donor map name |
| `tiles` | string? | optional `x_y,...`; empty = whole map |
| `output_dir` | string | under `wow-viewer/output/` |
| `written` / `skipped` | int | the run summary |

**Validation**: deterministic (two runs byte-identical); a missing ADT is a named skip.

### PAINT1 (the dump format)

| Field | Type | Notes |
|---|---|---|
| magic | 6 bytes | `PAINT1` |
| tileX / tileY | int32 | the tile coordinates |
| chunkCount | int32 | 256 |
| chunks | 256 × layerCount × layer | layer = textureId, flags, alphaMapOffset, effectId, 4096 alpha bytes |

**Validation**: strict parse (`load_native_paint`); no trailing bytes.

### PaintRegion (the matching unit)

| Field | Type | Notes |
|---|---|---|
| `tile_x` / `tile_y` | int | the dev tile |
| `members` | tuple[int] | the 4-connected painted chunks |
| `row_min` / `col_min` / `height` / `width` | int | the bbox |
| `field` | float32 (h*64, w*64) | max alpha over layers 1.. |
| `mask` | bool (h*64, w*64) | `field > threshold` |
| `density` / `mass` | float | the painted density / mass |

### DonorCoarseIndex (the zarr coarse index)

| Field | Type | Notes |
|---|---|---|
| `descriptors` | float32 (N, 64) | L2-normalized 8×8 descriptors |
| `build_ids` / `map_names` | tuple[str] | the address |
| `build_index` / `map_index` / `tile_x` / `tile_y` / `chunk` | int16 (N,) | the address |
| `densities` | float32 (N,) | the painted density |

### PaintRegionCandidate (the match)

| Field | Type | Notes |
|---|---|---|
| `dev_tile_x` / `dev_tile_y` | int | the dev tile |
| `dev_row_min` / `dev_col_min` / `dev_height` / `dev_width` | int | the region bbox |
| `donor_build` / `donor_map` / `donor_tile_x` / `donor_tile_y` | str/int | the donor |
| `offset_row` / `offset_col` | int | the constant chunk offset |
| `consensus_chunks` | int | the offset votes |
| `masked_mae` / `masked_corr` / `mask_iou` / `density_ratio` | float | the masked similarity |
| `score` | float | the weighted score |
| `donor_source` | str | `native` or `alpha_256` (new) |

## Relationships

```mermaid
flowchart LR
    C["Client MPQ/CASC"] --> D["C# native-paint-dump"]
    D --> P["PAINT1 (native 64x64)"]
    P --> M["Python paint_regions matcher"]
    Z["zarr alpha_256 (coarse index)"] --> M
    M --> L["paint-region-ledger"]
    L --> S["contact sheet (native-vs-native)"]
```
