# Draft: `wowdev.wiki` `ADT/v18` Follow-Ups & Era Extensions

**Baseline `wowdev.wiki` Articles:** [ADT/v18](https://wowdev.wiki/ADT/v18) · [Alpha](https://wowdev.wiki/Alpha) · [WDT](https://wowdev.wiki/WDT) · [WMO](https://wowdev.wiki/WMO)

Status: draft addendum (not a full rewrite of `ADT/v18`).

## `wowdev.wiki` Baseline vs. Modifications

| Area | `wowdev.wiki` Baseline Assumption ([ADT/v18](https://wowdev.wiki/ADT/v18)) | Verified / Codebase Modification |
|---|---|---|
| **64-bit high-res holes (`0x10000`)** | Legacy `ushort` mask at `MCNK +0x3C`. | When `mcnkFlags & 0x10000` (5.3+), the 64-bit `ulong` hole mask lives at **`MCNK +0x14`** (overwriting the `ofsMCVT`/`ofsMCNR` union). |
| **`MCNR` advance & sparse `MCCV`** | Lists `0x1B3` (435B) `MCNR` + 13B padding. | `3.3.5a` clients advance `0x1C0` regardless of `0x1B3`, **except** sparse `3.x`/`4.x` `MCNK`s where `MCCV` sits directly at `+435`; Cataclysm+ `_tex0` uses headerless `MCNK` streams. |
| **Chunk padding** | Some tools pad odd-byte IFF chunks. | Real shipped ADTs do not odd-byte pad chunks between IFF headers (verified across `1,225` ADTs). |
| **`MH2O` `+0x02` field** | Often read directly as `LiquidVertexFormat`. | In `4.x+` (e.g., MoP `5.0.1`), `+0x02` (`liquid_object_or_lvf`) can be a `LiquidObject` DBC ID requiring resolution via `LiquidObject → LiquidType → LiquidMaterial`. |
| **`MDDL` vs `MCDD` & `MCXH`** | Subchunks sometimes conflated across formats. | `MCDD` (`8` or `32`B) is the `MCNK` detail-doodad mask; `MDDL` is a **WMO** root chunk; `MCXH` is not a real chunk (height-blend params live in `MTXP`). |

## Why This Exists

Recent Alpha stabilization work did not mainly change `ADT/v18`, but it did clarify a few spots where the later page is the right long-term home for terminology that the Alpha page currently under-explains.

## Proposed Follow-Ups

### 1. `predominantTexture` should explicitly mention the Alpha page

The `MCNK` header entry at `0x040` on `ADT/v18` already documents:

> `predominantTexture` / `predTex` / `ReallyLowQualityTextureingMap`

Add a short cross-note:

> The Alpha page's `predTex[8]` field is the earlier member of the same data family.

That would stop Alpha readers from treating `predTex` as isolated or mysterious.

Editorial rule for this case:

> Reuse the existing `ADT/v18` terminology here. This is not a case for introducing a new tooling-driven name.

### 2. Keep the low-detail terrain wording broader than only detail doodads

The current `ADT/v18` note emphasizes detail doodads. That is useful, but for future editors it should stay broad enough to cover terrain-Lod-facing behavior too.

Suggested wording change:

> This field selects the predominant layer per low-detail subcell and is used by low-detail terrain behavior, including detail-doodad selection.

This matches current Alpha-era runtime observations better than a doodad-only description.

### 3. `MDDF` / `MODF` coordinate notes should stay compatible with Alpha-native wording

The `ADT/v18` page already carries the right coordinate-family explanation. When the Alpha page is refreshed, the two pages should not drift on these points:

- `MapOrigin = 32 * TILESIZE`
- file-space `x/z` are inverted into world planar coordinates
- both doodads and WMOs carry the 180-degree yaw offset in the native placement transform

The pages do not need identical prose, but they should not imply different native transforms.

### 4. `MCRF` culling notes should remain prominent

The `ADT/v18` page already says that objects missing from `MCRF` are not drawn. That same rule mattered heavily in Alpha work, so this is a place to preserve strong wording, not weaken it.

Suggested editorial stance:

> Keep the visibility and culling warning direct. Tool authors routinely underestimate how authoritative `MCRF` is for runtime object visibility.

### 5. 64-bit High-Resolution Holes (`0x10000`, 5.3+) (`Verified`)

When `MCNK` header flags include `0x10000` (`HighResHoles`, WoW 5.3+ / WoW: Forever 1.60.1), the chunk uses a **64-bit little-endian `ulong` mask at `MCNK` header offset `+0x14`** (overwriting the legacy `ofsMCVT` / `ofsMCNR` offset union) instead of the legacy 16-bit `ushort` hole mask at `+0x3C`.

### 6. `MCNK` Subchunk Advance Rules, Sparse `MCCV`, and Unpadded Chunks (`Verified`)

- **Subchunk advance rules:** `3.3.5a` requires `MCNR` to advance `0x1C0` bytes (`448`B, including `13`B padding) even when its chunk header declares `0x1B3` (`435`B), and falls back to `Header.SizeMcal - 8` / `Header.SizeMcsh` for `MCAL`/`MCSH`. `5.0.1` uses `DeclaredSize`, and Cataclysm+ `_tex0.adt` files use headerless `MCNK` streams (including `MCMS`).
- **Sparse `MCCV` recovery:** In `3.x`/`4.x` sparse `MCNK`s where `MCCV` sits immediately after an unpadded `435`-byte `MCNR`, strict `0x1C0` advance misses `MCCV` unless fallback recovery probes `+435`.
- **No odd-byte chunk padding:** Real shipped ADTs do not pad odd-sized chunks between IFF headers (verified across `1,225` ADTs).

### 7. Split ADT & Modern Extension Notes (`4.x`–`11.x`) (`Verified`)

- **Split ADTs:** `5.0.1` root ADTs carry `MHDR`, `MAMP`, `MDDF`, `MODF`, `MMDX`, `MMID`, `MWMO`, `MWID`, `MFBO`, `MH2O`, and `MBMH`/`MBMI`/`MBMV`; `_tex0.adt` carries `MCNK`, `MTEX`, `MTXF`, `MTXP`.
- **8.1+ FileDataID Terrain & Placements:** `MDID`/`MHID` replace filename-indexed texture lists; `MDDF` flag `0x40` and `MODF` flag `0x8` mark FileDataID placements; WDT `MAID` stores 8 `uint32` FileDataIDs per tile (`root`, `obj0`, `obj1`, `tex0`, `lod`, `mapTexture`, `mapTextureN`, `minimap`).
- **`MH2O` LVF Resolution:** `4.x+` `MH2O` offset `+0x02` (`liquid_object_or_lvf`) can encode a `LiquidObject` DBC ID rather than a raw vertex format index; resolve via `LiquidObject → LiquidType → LiquidMaterial` or MoP heightmaps are dropped.

### 8. Subchunk Clarifications (`MCBB`, `MCDD`, `MDDL`, `MCXH`) (`Verified`)

- `MCNK` supports `MCBB` (20-byte blend-batch records, count `<= 0xFF`) and `MCDD` (detail doodad mask, `8` or `32` bytes).
- `MDDL` (detail doodad occlusion/placement) is a **WMO** root chunk, not an ADT chunk.
- `MCXH` is not a real ADT chunk; height-blend parameters live in `MTXP`.

## Reference Implementation (`wow-viewer`)

- Research notes: `wow-viewer/docs/architecture/alpha-wdt-ghidra-research-2026-05-10.md`, `alpha-placement-coordinate-transforms-2026-05-09.md`
- Core & IO: `wow-viewer/src/core/WowViewer.Core/Maps/TerrainHoleMath.cs`, `McnkFlagDecoder.cs`; `WowViewer.Core.IO/Lk/Mcnk.cs`, `Maps/LkAdtReader.cs`, `Maps/LkAdtWriter.cs`, `Maps/MopAdtChunkParser.cs`, `Maps/AdtTextureReader.cs`, `Maps/AdtLiquidReader.cs`, `Dbc/LiquidVertexFormatChain.cs`, `Casc/CascArchiveCatalog.cs`, `Wmo/WmoMddlReader.cs`; viewer adapter `WoWViewer/Terrain/StandardTerrainAdapter.cs`.
