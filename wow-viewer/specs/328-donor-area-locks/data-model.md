# Data Model — Spec 328

## DonorLockManifest (v1)

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | `1`; unknown higher versions are rejected with a named reason. |
| `map_name` | string | Target map name (e.g. `development`). Mismatch is reported as a warning and entries still resolve by tile coordinate. |
| `locks` | list\<DonorLockEntry\> | Ordered lock entries; later entry wins on overlapping target+channel+chunk. |

## DonorLockEntry

| Field | Type | Meaning |
|---|---|---|
| `layer_index` | int | 0-based index of the source Cartography layer. |
| `layer_name` | string | Donor map identifier (`PhaseLayerSettings.MapName`), e.g. `Azeroth`, `Northrend`, or `dat:<dir>`. Never an absolute client root. |
| `donor_tile_x` / `donor_tile_y` | int | `[0, 63]` donor tile coordinates. |
| `target_tile_x` / `target_tile_y` | int | `[0, 63]` target tile coordinates. |
| `channels` | int | `PhaseDataChannel` bitmask; `0` is a reported no-op. |
| `chunk_mask_hex` | string? | 64 hex chars (256-bit 16×16 chunk mask), or `null` for all chunks. |
| `locked` | bool | Must be `true` for export; non-locked placements are excluded. |
| `included` | bool | Excluded entries (`false`) are skipped. |
| `z_offset` / `z_scale` | float | Layer/per-placement world-Z translation and scale. |
| `rotation_degrees` | float | Layer rotation, degrees. |
| `mirror_horizontal` / `mirror_vertical` | bool | Layer mirror flags. |
| `tile_offset_x` / `tile_offset_y` | int | Whole-layer tile shift applied when `use_placed_tiles_only` is false. |
| `use_placed_tiles_only` | bool | Whether placed targets are exclusive. |
| `group_transform` | object? | Optional authored donor-group transform metadata (review-only for exact-grid v1). |

## ResolvedLockDecision

| Field | Type | Meaning |
|---|---|---|
| `target_tile` | (int, int) | Target tile coordinate. |
| `chunk_index` | int | `chunkY * 16 + chunkX`. |
| `channel_winner` | PhaseDataChannel | Authoritative lock channels for this chunk (OR of winning entries). |
| `winning_entry_index` | int | Index into `locks`. |
| `diagnostic` | string? | Named reason for conflict, invalid coordinate, unresolved donor, or unfulfilled channel. |

## Transfer Counters (additions to existing reports)

| Counter | Meaning |
|---|---|
| `AppliedLocks` | Valid lock entries applied. |
| `ConflictedLocks` | Entries superseded by a later lock on overlapping target/channel/chunk. |
| `UnfulfilledLocks` | Entries whose donor tile/channels could not be read. |
| `RejectedFloatingLiquidChunks` | Donor liquid chunks rejected by terrain-conformance gate. |
| `TextureMccvDropouts` | Chunks failing the post-transfer texture/MCCV invariant. |
| `SuppressedLockedAreaObjects` | Automatic object candidates suppressed by a locked area that excludes objects. |

## Validation Rules

- Coordinates outside `[0, 63]` ⇒ entry rejected with `invalid_coordinate`.
- Empty chunk mask (`PhaseChunkMask.None`) ⇒ entry rejected with `empty_chunk_mask`.
- `channels == None` ⇒ `no_op_lock`, reported and skipped.
- Missing/unreadable donor tile ⇒ `unresolved_donor`, reported; build continues.
- Later layer and later placement in list order win; every superseded entry is reported with `superseded_by_index`.
