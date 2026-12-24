# Spec 326 Phase 1 Receipt — Standalone MinimapLab C# Project (2026-12-23)

## Scope

Phase 1 (`T001`–`T007`): standalone C# project folder `wow-viewer/tools/minimap-lab/` built directly on `WowViewer.Core` and `WowViewer.Core.IO` using `WoWViewer`'s exact `ArchiveCatalogBootstrapper.Bootstrap(...)` path (reading internal MPQ `(listfile)` entries, patch MPQs, `Map.dbc`, `Md5TranslateResolver`, Standard LK ADTs, and Alpha 0.5.3 monolithic WDTs).

## Files Created / Modified

Created:
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/ViewerClientSession.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapDbcDiscovery.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapDiscoveryHelpers.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/NpyWriter.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/TileFactorExtractor.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/FactorExportWriter.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/NpyWriterTests.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MapDiscoveryTests.cs`
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/FactorExportTests.cs`

Modified:
- `wow-viewer/WowViewer.slnx` (added `/tools/minimap-lab/` solution folder with both projects)

## Exact Commands & Exit Status

| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --verbosity normal` | `0` | Build 0 Error(s) (`WowViewer.Tool.MinimapLab` + `WowViewer.Tool.MinimapLab.Tests` 0 warnings) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build --logger "console;verbosity=detailed"` | `0` | `Total tests: 13, Passed: 13` (0.83 s) |
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug -v minimal` | `0` | `0 Error(s)` (34.28 s) |
| `I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/bin/Debug/net10.0/WowViewer.Tool.MinimapLab.exe --help` | `0` | Prints `probe` and `export-factors` usage cleanly |

## Criterion → Evidence Table

| Criterion | Evidence |
|---|---|
| Viewer-identical archive boot (`ArchiveCatalogBootstrapper.Bootstrap`) | `ViewerClientSession.cs` boots `MpqArchiveCatalog` through `ArchiveCatalogBootstrapper.Bootstrap(...)`, extracting internal MPQ `(listfile)` entries and merging `Map.dbc`, `Md5TranslateResolver`, and scanned/loose WDTs. |
| Standards-compliant NumPy v1.0 `.npy` output | `NpyWriterTests.Write2D_*` and `Write3D_*` pass (magic, v1.0, 64-byte alignment, `<f4` little-endian C-order payload). |
| Map discovery & CLI tile-list parsing | 10 `MapDiscoveryTests` pass (`ExtractMapDirectoriesFromMd5Index`, `TryExtractMapDirectoryFromWdtPath`, `ParseTileList` valid + malformed + out-of-range). |
| Per-tile intrinsic factor synthesis (`A_albedo`, `S_shade`, `I_clean`, `m_water`, `m_obj`, `.npy`, `meta.json`, `preview.png`) | `FactorExportTests.WriteTile_SyntheticSlopedTerrain_EmitsAllFactorsWithExpectedDimensionsAndShading` passes (verifies 256×256 factors, 1024×256 preview, flat unlit `a_albedo` vs sloped `s_shade`, and shaded `i_clean`). |
| Zero frozen-reader or `WorldScene`/`ViewerApp` edits | `git status -s` shows only `WowViewer.slnx`, `specs/326-minimap-factor-workbench/`, and `tools/minimap-lab/`. |

## Open / Operator-Owned Proof

- **T008 (Operator-owned)**: Real-client `probe` and bounded `export-factors --limit 4` runs on local 3.3.5, 0.5.3, and 3.0.1 client roots, plus visual inspection of `preview.png`. Build and synthetic unit tests do not prove real-client MPQ data behavior.

---

## Amendment A1 Receipt (`T007b` — Layered `.trs`/`.txt` `md5translate` + WDT-Independent Hidden ADT Discovery, 2026-12-23)

### Files Created / Updated
- Created: `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/LayeredMd5Translate.cs`
- Created: `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/LayeredMd5TranslateTests.cs`
- Updated: `MapDiscoveryHelpers.cs`, `ViewerClientSession.cs`, `Program.cs`, `MapDiscoveryTests.cs`
- Zero frozen files modified (`MpqArchiveCatalog.cs`, `Md5TranslateResolver.cs` untouched).

### Exact Command & Exit Status
| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --logger "console;verbosity=detailed"` | `0` | Build 0 errors / 0 warnings in `MinimapLab`; `Total tests: 30, Passed: 30` (1.41 s) |

### Criterion → Evidence Table
| Criterion | Evidence |
|---|---|
| Layered `md5translate.txt` + `.trs` across all MPQ copies (`ReadFileCopiesLowestFirst`) + loose files with last-write-precedence & ordered fallbacks | `LayeredMd5TranslateTests` (2/2 passed) + `MapDiscoveryTests.DiscoverMaps_FindsWdtLessLooseMapHiddenAdtsAndLayeredLooseMd5Translate` (passed) |
| WDT-independent tile discovery finding hidden ADTs not in WDT `MAIN` and WDT-less maps | `MapDiscoveryTests.TryParseRootAdtPath_*` (14 cases passed) + `DiscoverMaps_FindsWdtLessLooseMapHiddenAdtsAndLayeredLooseMd5Translate` (`WdtTileCount == 0`, `HiddenAdtTileCount == 2`, `OccupiedTileCount == 2`, `ResolvableMinimapCount == 1`, `TotalMapMinimapCount == 2`) |

---

## Viewer Layered `md5translate` Fix Receipt (2026-12-23)

### Files Updated
- `wow-viewer/src/core/WowViewer.Core.IO/Files/Md5TranslateResolver.cs` (added `Md5TranslateIndex.AddOrOverride` / `AddOrOverrideVariants` and `Md5TranslateResolver.TryLoadLayered`)
- `wow-viewer/src/viewer/WoWViewer/Workbench/Services/DataSourceSession/DataSourceSessionService.cs` (`InitializeMinimapSupport` switched to `Md5TranslateResolver.TryLoadLayered` with `IArchiveCatalog.ReadFileCopiesLowestFirst` + listfile-discovered `*md5translate*.txt`/`.trs` + layer logging)
- `wow-viewer/src/viewer/WoWViewer/Rendering/MinimapRenderer.cs` (`TryReadTileData` now iterates `_md5Index.GetHashCandidates(plainPath)` in priority order instead of single `PlainToHash.TryGetValue`)
- `wow-viewer/tests/WowViewer.Core.Tests/Md5TranslateResolverTests.cs` (added `TryLoadLayered_MergesBaseExpansionPatchAndLooseAcrossTxtAndTrsWithPatchPrecedence`)

### Exact Commands & Exit Status
| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~Md5TranslateResolverTests" --logger "console;verbosity=detailed"` | `0` | `Total tests: 5, Passed: 5` (3.43 s) |
| `dotnet build I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug -v minimal` | `0` | `0 Error(s)` (28.56 s) |

### Operator-Owned Proof
- Launch `WoWViewer` against a 3.0.1 client root, verify the DBC log line `Loaded layered MD5 Translate Index: ... from N layer(s): ...`, and visually confirm 3.0.1 minimaps render. *(Confirmed 2026-12-23 by operator screenshot showing 3.0.1 Northrend continent minimap at 59 FPS.)*

---

## Amendment A2 Receipt (`T007c` — Binary-Verified WotLK `MPHD & 0x04` Weighted Terrain Alpha Blending, 2026-12-23)

### Binary Reverse-Engineering Evidence (`3.0.1.8303` / `3.3.0.10958` `Wow.exe` via Rizin)
- `0x0072d81c..0x0072d894` → `0x00702030` (`0x00702099`): extracts `(MPHD.Flags & 0x04) != 0` (`adt_has_big_alpha`). When set, selects `Shaders\Pixel\terrain1w.bls`..`terrain4w.bls` (weighted blend); when clear, selects `terrain1.bls`..`terrain4.bls` (sequential `mix()`). Confirmed `Terrain1w_1..4` remain in `3.3.0.10958`.
- `0x0071fe38..0x0071fe56` and `0x0071e728..0x0071e740` (`CMapChunk::UnpackAlphaShadowBits`): computes base layer weight `w0 = max(0, 255 - a1 - a2 - a3)` — convex weighted sum `color = w0*c0 + a1*c1 + a2*c2 + a3*c3` (layer-order-invariant across chunk seams, eliminates dark base-layer bleed-through when `a1 + a2 == 1`).
- `0x007208d3`: requires `(MCLY.Flags & 0x100)` (`UseAlpha`) before reading `MCAL + alphaMapOffset`.

### Files Modified
- `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainChunkData.cs` (added `UseWeightedAlpha`)
- `wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs` (propagated `UseWeightedAlpha = (_mphdFlags & 0x4u) != 0`; added `MclyFlags.UseAlpha` guard in `ExtractAlphaMaps`)
- `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainMeshBuilder.cs` (propagated `UseWeightedAlpha` onto `TerrainChunkMesh`)
- `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainTileMesh.cs` (added `UseWeightedAlpha`)
- `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainTileMeshBuilder.cs` (propagated `UseWeightedAlpha` onto `TerrainTileMesh`)
- `wow-viewer/src/viewer/WoWViewer/Terrain/TerrainRenderer.cs` (added `uniform int uUseWeightedAlpha;` + convex weighted-sum branch to both `CreateTerrainShader()` and `CreateTileTerrainShader()`)
- `wow-viewer/src/core/WowViewer.Core.IO/Maps/TerrainMinimapCompositor.cs` (added `bool UseWeightedAlpha = false` to `TerrainMinimapCompositionOptions` + weighted-sum branch in `BlendLayers`)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/TileFactorExtractor.cs` (added cached `ReadWdtMphdFlags(byte[])`, sets `WdtMphdFlags` & `UseWeightedAlpha`)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/FactorExportWriter.cs` & `Program.cs` (wired `UseWeightedAlpha` into `TerrainMinimapCompositionOptions` and `meta.json`)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/FactorExportTests.cs` (added 6 regression test cases)
- Zero frozen readers or `WorldScene`/`ViewerApp` modified.

### Exact Commands & Exit Status
| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --logger "console;verbosity=detailed"` | `0` | `Total tests: 36, Passed: 36` (1.84 s) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~TerrainMinimapCompositor\|FullyQualifiedName~Md5TranslateResolver" --logger "console;verbosity=detailed"` | `0` | `Total tests: 36, Passed: 36` (1.32 s) |
| `dotnet build I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug -v minimal` | `0` | `0 Error(s)` (19.17 s), 0 new warnings in edited files |

### Criterion → Evidence Table
| Criterion | Evidence |
|---|---|
| Weighted alpha eliminates dark layer-0 bleed when `a1 = 0.5, a2 = 0.5` while preserving sequential `Lerp` when disabled | `FactorExportTests.WeightedAlpha_ThreeLayerOverlap_EliminatesBaseLayerBleedAndPropagatesThroughExport` passes (sequential `RGB ∈ [189,193]`; weighted `RGB == 255`; `a_albedo.png` and `meta.json` verified) |
| WDT `MPHD` chunk parser handles forward (`MPHD`) and on-disk little-endian (`DHPM`) magic and missing/truncated inputs | `FactorExportTests.ReadWdtMphdFlags_*` (5 cases passed) |
| Existing compositor and layered `md5translate` behavior preserved | `WowViewer.Core.Tests` filtered `TerrainMinimapCompositor\|Md5TranslateResolver`: 36/36 passed |
| Viewer builds cleanly with weighted-alpha shader + `MCLY.UseAlpha` guard | `WoWViewer.csproj` build 0 errors (19.17 s) |

### Operator-Owned Proof
- Launch rebuilt `WoWViewer` on 3.0.1 Northrend and visually confirm: (1) Crystalsong Forest tile `31_19` snow contour rings disappear, and (2) Icecrown Glacier tile `27_19` chunk-border texture seams blend cleanly. *(Confirmed 2026-12-23 by operator live visual check: "looks perfect".)*

---

## Amendment A3 Receipt (`T007d` — Core.IO `AdtMcalDecoder` RLE Tail-Truncation & `useBigAlpha` Plumbing Fix, 2026-12-23)

### Visual Diagnosis on Real 3.0.1 Northrend `preview.png`
- First real-client smoke export on 3.0.1 Northrend (`31_19`, `27_19`) showed ~25 horizontal dark bars along chunk bottom rows in `27_19` and 1 thin black bar in `31_19` (`i_clean` / `a_albedo`), absent in `i_real` and `WoWViewer`.
- Root cause: `AdtTextureReader.Read` hardcoded `defaultBigAlpha: false` for monolithic ADTs, and `AdtMcalDecoder.DecodeLayer` clamped `nextOffset = offset + 2048` on last-layer RLE-compressed (`0x200`) streams whose compressed payloads were `2049..4095` bytes, truncating the bottom alpha rows to `0`.

### Files Modified
- `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtMcalDecoder.cs` (never clamp `nextOffset` on `0x200` compressed layers; respect `doNotFixAlphaMap` on `Compressed`/`BigAlpha`; support `63x63` `ExpandFixedBigAlpha` in `LichKingStrict` when `!doNotFixAlphaMap`)
- `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTextureReader.cs` (added optional `bool? defaultBigAlpha = null`)
- `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs` (added optional `bool? useBigAlpha = null` forwarded to `AdtTextureReader.Read`)
- `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/TileFactorExtractor.cs` (forwards WDT `MPHD & 0x04` as `useBigAlpha` into `AdtTensorPackBuilder.BuildFromBytes`)
- `wow-viewer/tests/WowViewer.Core.Tests/AdtMcalDecoderTests.cs` (added `DecodeLayer_CompressedLastLayerExceeding2048Bytes_DoesNotTruncateTailRows`)

### Exact Commands & Exit Status
| Command | Exit Code | Result |
|---|---:|---|
| `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~AdtMcal\|FullyQualifiedName~AdtTexture\|FullyQualifiedName~TerrainMinimapCompositor" --logger "console;verbosity=detailed"` | `0` | `Total tests: 44, Passed: 44` (1.22 s) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --logger "console;verbosity=detailed"` | `0` | `Total tests: 36, Passed: 36` (1.12 s) |
| `WowViewer.Tool.MinimapLab.exe export-factors --client-root <3.0.1-root> --build 3.0.1.8303 --map Northrend --tiles 31_19,27_19 --out .../output/minimap-lab/factors-smoke` | `0` | `2/2` tiles exported (`6/6`, `7/7` BLPs); visual inspection of `31_19/preview.png` & `27_19/preview.png` confirms all horizontal dark bars eliminated |
