# Draft: `wowdev.wiki` Alpha (`0.5.3`–`0.5.5`) Refresh

**Baseline `wowdev.wiki` Articles:** [Alpha](https://wowdev.wiki/Alpha) · [WDT](https://wowdev.wiki/WDT) · [ADT/v18](https://wowdev.wiki/ADT/v18) · [WMO](https://wowdev.wiki/WMO) · [M2 / MDX](https://wowdev.wiki/M2)

## `wowdev.wiki` Baseline vs. Modifications

| Area | `wowdev.wiki` Baseline Assumption ([Alpha](https://wowdev.wiki/Alpha) / [WDT](https://wowdev.wiki/WDT)) | Verified / Codebase Modification |
|---|---|---|
| **WDT `MPHD`** | Shared WDT documentation models `MPHD` as LK flags (`0x1` = WMO-only). | Alpha `MPHD` stores `(mdxCount, mdnmOffset, wmoCount, monmOffset)`; reading LK bit `0x1` falsely marks any odd-MDX-count Alpha map as WMO-only. |
| **WDT `MDNM`/`MONM` padding** | Odd-byte padding is sometimes assumed between IFF chunks. | Top-level Alpha WDT chunks are contiguous without odd-byte padding between headers (readers should still tolerate legacy odd alignment on `MVER`/`MPHD`). |
| **`MAIN` ordering** | Cell ordering is often left implicit. | `64×64` `MAIN` and embedded `16×16` chunk tables are row-major (`tileY * 64 + tileX`). |
| **Headerless `MCNK` subchunks** | Later ADTs wrap every subchunk in `FourCC + size`. | Only `MCLY` and `MCRF` carry 8-byte `FourCC + size` wrappers; `MCVT`, `MCNR`, `MCSH`, `MCAL`, `MCLQ`, and `MCSE` are raw headerless payloads at header offsets. |
| **`MCNK` size limit & `MCRF`** | Size budget and doodad ownership are omitted. | Alpha client enforces `MCNK < 15,000` bytes; doodads are single-owner in `MCRF` (`nDoodadRefs` then `nMapObjRefs`), reassigned to neighbor chunks when a chunk hits the limit. |
| **`MCSE` & `MCLQ`** | LK `MCSE` uses `0x1C`B records; `MCLQ` sizes vary. | Alpha `0.5.3` `MCSE` uses **`0x34`-byte** records (joined to `SoundWaterType`); `MCLQ` is fixed **`0x324` (`804`) bytes** per chunk with liquid flags `0x04\|0x08\|0x10\|0x20`. |
| **`MDDF`/`MODF` rotation** | +180° yaw offset is often conflated with on-disk values. | Disk rotation axes map as `(fileRot.x, fileRot.z, fileRot.y)` without adding `180°` on disk; `+180°` yaw belongs to the client render transform. |

## Proposed Changes

1. **Top-level WDT layout (`Verified`)**:

> For Alpha 0.5.3, top-level WDT chunks are contiguous. Do not odd-byte pad `MDNM`, `MONM`, or other top-level chunks between headers (`AlphaWdtWriter` writes them contiguously; `AlphaWdtReader` still tolerates odd-byte alignment on `MVER`/`MPHD`).

2. **Alpha `MPHD` header semantics (`Verified`)**:

> Alpha `MPHD` does **not** carry LK WDT flags (`WdtSummaryReader.cs`). It stores `(mdxCount, mdnmOffset, wmoCount, monmOffset)`. Reading LK flag bit `0x1` out of Alpha `MPHD` falsely classifies any odd-MDX-count Alpha map as WMO-only.

3. **`MAIN` ordering (`Verified`)**:

> The 64x64 `MAIN` table should state its cell ordering explicitly. Canonical `AlphaWdtReader` and `WdtTileIndexReader` use row-major tile indexing (`tileY * 64 + tileX`), and the embedded 16x16 chunk tables are likewise row-major. *(Note: legacy `AlphaTerrainAdapter` internally indexes `MAIN` as `tileX * 64 + tileY` and swaps `(tileY, tileX)`.)*

4. **`MCRF` layout (`Verified`)**:

> `MCRF` is one contiguous array. The first `nDoodadRefs` entries index the ADT-part `MDDF` table, and the next `nMapObjRefs` entries index the ADT-part `MODF` table. Name resolution still comes through `MDNM` and `MONM` via the placement tables.

5. **Verified `MDDF` and `MODF` placement transform (`Verified`)**:

```text
world.x = MapOrigin - filePos.z
world.y = MapOrigin - filePos.x
world.z = filePos.y

fileRot -> axis remap: (fileRot.x, fileRot.z, fileRot.y)
```

Native order (client runtime applies a 180-degree yaw offset to `rot.z` during rendering; on-disk readers/writers `AlphaWdtReader`/`AlphaWdtWriter` map `(fileRot.x, fileRot.z, fileRot.y)` without altering stored degrees):

```text
Translate -> RotateZ -> RotateY -> RotateX
```

6. **Alpha `MCNK` header & headerless subchunks (`Verified`)**:

> Alpha 0.5.3 `MCNK` headers store: `+0x0C` `radius`, `+0x10` `nLayers`, `+0x14` `nDoodadRefs`, `+0x18..+0x34` post-header-relative offsets/sizes, `+0x38` packed `areaId` (`zone << 16 | subzone`), `+0x3C` `nMapObjRefs`, `+0x40` `holes`, `+0x44..0x53` `predTex[8]`, `+0x54..0x5B` `noEffectDoodad[8]`, `+0x5C` `offsSndEmitters`, `+0x60` `nSndEmitters`, `+0x64` `offsLiquid`, `+0x68/0x6C` `Position.Z`. Only `MCLY` and `MCRF` carry 8-byte `FourCC + size` wrappers; `MCVT`, `MCNR`, `MCSH`, `MCAL`, `MCLQ`, and `MCSE` are raw headerless payloads at their header offsets.

7. **`MCLQ` & `MCSE` Alpha record sizes (`Verified`)**:

> In 0.5.3, `MCLQ` is a fixed-size `0x324`-byte payload (`804` bytes) per chunk when present; MCNK liquid bits `0x04 | 0x08 | 0x10 | 0x20` (`0x3C`) mark liquid presence (`McnkFlagDecoder` / `AlphaLiquidTypeCodec`). Alpha `MCSE` uses **`0x34`-byte** records (vs `0x1C` in LK) and looks up `SoundWaterType` via `AlphaSoundWaterTypeCatalogReader`.

8. **Alpha `MCNK` payload-limit & neighbor reassignment (`Verified`)**:

> Alpha `MCNK` payloads must stay below `15000` bytes (`AlphaClientMaxMcnkPayloadSize`). This is a client-side load constraint, not just a writer preference. When object refs pressure the chunk budget, writers must preserve stable placement ownership, trim duplicate overlap refs, and reassign single-owner doodad refs to adjacent chunks if needed.

9. **Placement-ref ownership (`Verified`)**:

> Alpha doodads are single-owner in chunk `MCRF` and should keep their preserved owning chunk when converting from later formats. WMOs still use overlap-based multi-chunk references.

10. **`predTex` (`Working interpretation`)**:

> `predTex[8]` is the Alpha-era predominant-texture / low-detail terrain map, matching the same data family later documented on `ADT/v18` as `predominantTexture` / `predTex` / `ReallyLowQualityTextureingMap`. Runtime observation suggests this data participates in low-detail terrain or texture selection as full terrain detail fades in, though the exact native distance constant still needs a symbol-level note.

11. **`noEffectDoodad` (`Verified`)**:

> `noEffectDoodad[8]` is the Alpha-era bitset matching the later `noEffectDoodad` / `MCDD` family and should be documented as an explicit behavior-control field.

12. **Alpha WMO v14 (`Verified`)**:

> Alpha WMOs ship as monolithic `MOMO` containers with `44`-byte `MOMT`, `40`-byte `MOGI`, `32`-byte `MOLT` (no quaternion), `4`-byte `MOPY`, `MOIN` (instead of `MOVI`), `128`-byte (`0x80`) `MOGP` headers, v14 `MOBA` layout, `MOLV`/`MOLM` (`8`B)/`MOLD` lightmaps, and face-local `MOVT` normalization when `MOVT.Count == MOPY.Count * 3`.

13. **Alpha MDX (`0.5.3`–`0.9.x`) (`Verified`)**:

> Alpha `MDLX` files use `GEOS` v1300 (`UVAS` direct UV block, optional `UVBS`, `BIDX`/`BWGT`) or v1500 (two-pass fixed headers + packed vertices), `ATSQ` geoset animations (`KGAO`/`KGAC`), and in `0.5.3` `GEOS` parsing exhibit non-tagged footer lookahead and `1`-byte vs `4`-byte `PTYP` differences.

## Alignment Notes

- Keep `predTex` terminology aligned with `ADT/v18` `predominantTexture`.
- Call out that Alpha `MCVT` heights are absolute.
- Call out the Alpha `MCNK < 15000` compatibility ceiling.
- Keep Alpha `MCLQ` specifics local to the Alpha page.

## Reference Implementation (`wow-viewer`)

- Research notes: `wow-viewer/docs/architecture/alpha-wdt-ghidra-research-2026-05-10.md`, `alpha-placement-coordinate-transforms-2026-05-09.md`, `alpha-mcnk-flags-and-metadata-plan.md`
- Readers & writers: `wow-viewer/src/core/WowViewer.Core.IO/Maps/AlphaWdtReader.cs`, `AlphaWdtWriter.cs` (frozen), `AlphaTerrainAdapter.cs` (internally indexes `MAIN` transposed as `tileX * 64 + tileY`), `WdtSummaryReader.cs`, `AdtMcseReader.cs`, `AlphaLiquidTypeCodec.cs`, `Converters/WmoV14ToV17Converter.cs`, and `Mdx/MdxFile.cs`.
