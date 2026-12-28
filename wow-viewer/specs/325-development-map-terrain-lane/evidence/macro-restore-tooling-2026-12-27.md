# §9.2 Receipt — Local C# Macro Minimap Matching & Congealed Restoration Tooling (2026-12-27)

## Result

Implemented `macro-restore` in C# inside `WowViewer.Tool.MinimapLab`: reusable macro matcher service, match-only command with JSON manifest + visual overlay, explicit `--apply` congealed output path, minimal dispatch in `Program.cs`, and 6 focused xUnit tests. No Python data operations, no new datastores, no hardcoded client paths, no 3.3.5 data, no commits.

**Premise correction (stated plainly):** the task described 90 + 21 = 111 extracted donor maps. On disk there are **109 map directories** (89 under `minimaps-all-301`, 20 under `minimaps-all-053`), of which **43 contain minimap PNGs** (5,995 PNGs total; 66 directories are empty). All 109 directories / 43 populated maps were scanned.

**Delegation note:** the default delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was not available in this harness; this bounded slice was implemented directly in the primary context (`tencent/hy4.1-flash`) rather than delegated.

## Files changed

| File | Role |
|---|---|
| [`MacroMinimapMatcher.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroMinimapMatcher.cs) | 64×64 mosaic construction at 8 px/tile, validity masking, exact masked NCC (coarse-to-fine direct correlation), peak extraction, non-overlapping congealed region selection |
| [`MacroRestoreCommand.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroRestoreCommand.cs) | `macro-restore` CLI, canonical 3.0.1/0.5.3 provenance guard, JSON manifest, overlay PNG, explicit `--apply` congealed ADT/minimap writer with MCCV painting |
| [`Program.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs) | One dispatch line + usage lines |
| [`MacroMinimapMatcherTests.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MacroMinimapMatcherTests.cs) | 6 focused tests |
| This file | §9.2 receipt |

Generated match-only artifacts (project-managed output root):
[`macro-matches.json`](../../../output/tmp/macro-restore-match-2026-12-27/macro-matches.json),
[`macro-matches-overlay.png`](../../../output/tmp/macro-restore-match-2026-12-27/macro-matches-overlay.png),
plus W=12 evidence runs `output/tmp/macro-restore-match-w12-r50-2026-12-27/` and `output/tmp/macro-restore-match-w12-r40-2026-12-27/`.

## Exact commands and exit status

| # | Command | Exit |
|---|---|---:|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 (0 errors, 20 pre-existing warnings) |
| 2 | `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build` | 0 (206 passed, 0 failed, 0 skipped) |
| 3 | `dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug --no-build -- macro-restore --development-minimaps I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-301 --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-053 --out I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-match-2026-12-27` | 0 (221.2 s) |
| 4 | Same as #3 with `--min-r 0.50 --window-tiles 12 --max-regions 24 --out I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-match-w12-r50-2026-12-27` | 0 |
| 5 | Same as #3 with `--min-r 0.40 --window-tiles 12 --max-regions 40 --out I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-match-w12-r40-2026-12-27` | 0 |

Command #3 real stdout:

```text
Development mosaic: validTiles=2140, validPixels=86814
Donor maps discovered: 43 across 2 root(s)
Raw macro candidates (r >= 0.500): 6232
Selected non-overlapping macro regions: 24
Wrote manifest: I:\parp\parp-tools\wow-viewer\output\tmp\macro-restore-match-2026-12-27\macro-matches.json
Wrote overlay:  I:\parp\parp-tools\wow-viewer\output\tmp\macro-restore-match-2026-12-27\macro-matches-overlay.png
Match-only mode: no ADT or minimap output written (pass --apply to write congealed output).
```

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Reusable C# mosaic + validity mask | `MacroMinimapMatcher.BuildMosaic` / `BuildMosaicFromReader` / `Downsample`; test `BuildMosaicFromReader_ExcludesBlackAndFlatTiles_KeepsTexturedSnow` passes (textured snow 48/64 valid, flat-white interior 0, black 0). Real run: 2,140 valid development tiles, 86,814 valid pixels. |
| Masked NCC at arbitrary sub-tile offsets | `MacroMinimapMatcher.MaskedNcc` + `FindCandidates` (coarse 4 px/tile stride 2 px, full-res ±4 px refinement, donor windows at every tile boundary). Test `FindCandidates_RecoversSyntheticShiftedPatchAtNonTileAlignedOffset` recovers exact (+2.375, −1.625)-tile offset with r > 0.95. |
| Non-overlapping congealed macro regions | `SelectNonOverlappingRegions` rejects overlapping development tile rectangles and same-donor overlapping donor rectangles; test `SelectNonOverlappingRegions_KeepsHighestCorrelationAndRejectsOverlaps` passes. Real run: 6,232 raw candidates → 24 disjoint regions; overlay PNG visually confirms 24 labeled non-overlapping rectangles. |
| Canonical provenance guard (3.0.1 / 0.5.3 only, never 3.3.5) | `MacroRestoreCommand.EnsureCanonicalDonorRoot` rejects any root containing `3.3.5`, `3_3_5`, or `335`; test `EnsureCanonicalDonorRoot_Rejects335_Allows301And053` passes. Both real runs used only `minimaps-all-301` and `minimaps-all-053`. |
| JSON manifest + overlay PNG | `WriteManifest` / `WriteOverlayPng`; test `WriteManifestAndOverlay_EmitsExpectedFieldsAndPng` passes; real `macro-matches.json` + 512×512 `macro-matches-overlay.png` written. |
| `--apply` congealed output, real ADTs verbatim, MCCV painting, no fusion/quilting | `ApplyCongealedRegions` copies `original_development` ADTs verbatim, skips any tile with a real ADT, writes whole donor ADTs at the region's coherent offset, paints 580-byte MCCV on chunks lacking texture layers via `TerrainVertexLattice.ResolveDenseCoordinates`, and copies the donor minimap PNG. Test `ApplyCongealedRegions_CopiesRealAdtsVerbatimAndPaintsMccvOnMissingTiles` passes on a synthetic fixture (real ADT byte-identical, donor tile MCCV flag 0x40 + 580 bytes + relocated PosX/PosY). **No `--apply` was run on the real corpus** — donor pastes remain operator-owned. |
| Build / tests | Command #1: 0 errors. Command #2: 206/206 passed. |

## Real match output (all extracted donor maps)

Default run (`--min-r 0.50`, windows 4/6/8/12 tiles, top 12 of 24 selected non-overlapping regions; offset = donor − development in tiles):

| Donor map | Era | Window (tiles) | r | Offset (dx, dy) tiles | Dev size | Dev tiles [x0..x1, y0..y1] | Valid px |
|---|---|---:|---:|---|---|---|---:|
| PVPZone04 | 301 | 4 | 0.985 | (-23.000, -11.000) | 4×4 | [51..54, 39..42] | 245 |
| DeadminesInstance | 301 | 4 | 0.981 | (12.125, 20.000) | 3×4 | [20..22, 12..15] | 213 |
| Valgarde70 | 301 | 4 | 0.981 | (-21.000, 7.875) | 4×3 | [50..53, 23..25] | 189 |
| HellfireRampart | 301 | 4 | 0.953 | (12.375, -1.125) | 3×3 | [16..18, 34..36] | 325 |
| Azeroth | 053 | 4 | 0.936 | (9.375, 4.875) | 3×3 | [30..32, 40..42] | 401 |
| Azeroth | 053 | 4 | 0.936 | (14.000, 27.000) | 4×4 | [11..14, 30..33] | 197 |
| Kalimdor | 053 | 4 | 0.928 | (-1.000, -17.875) | 4×3 | [25..28, 49..51] | 205 |
| AhnQirajTemple | 301 | 4 | 0.928 | (-25.000, 12.000) | 4×4 | [52..55, 35..38] | 272 |
| Azeroth | 053 | 4 | 0.927 | (17.000, -5.000) | 4×4 | [23..26, 38..41] | 162 |
| Azeroth | 301 | 4 | 0.917 | (6.500, 42.375) | 3×3 | [20..22, 9..11] | 229 |
| Kalimdor | 053 | 4 | 0.916 | (17.375, 4.875) | 3×3 | [9..11, 48..50] | 204 |
| StratholmeCOT | 301 | 4 | 0.915 | (-25.500, 10.375) | 3×3 | [55..57, 18..20] | 326 |

Larger coherent 12×12 macro regions (`--window-tiles 12 --min-r 0.50`, command #4):

| Donor map | Era | Window (tiles) | r | Offset (dx, dy) tiles | Dev tiles [x0..x1, y0..y1] | Valid px |
|---|---|---:|---:|---|---|---:|
| Kalimdor | 053 | 12 | 0.661 | (-22.875, 5.000) | [46..56, 15..26] | 1564 |
| Azeroth | 053 | 12 | 0.593 | (15.125, 26.000) | [19..29, 4..15] | 1655 |
| Kalimdor | 301 | 12 | 0.504 | (-2.500, 20.250) | [38..48, 3..13] | 1958 |

At `--min-r 0.40 --window-tiles 12` (command #5), a Northrend 301 12×12 region appears at r=0.487, offset (+16.375, −18.875), dev [10..20, 42..52], donor [26..37, 23..34], 1,775 valid px — near the prototype's 8×8 (+17.5, −20.0) peak. The prototype's 12×12 (+2.38, +16.0) r=0.540 peak is not selected by greedy non-overlapping selection because higher-r Kalimdor/Azeroth regions claim overlapping development tiles; exact r values also differ slightly from the Python prototype because this C# implementation builds the 8 px/tile mosaic directly with ImageSharp Bicubic + 5×5 box blur rather than resizing a 24 px/tile mosaic with PIL BILINEAR + GaussianBlur(2). No matching criteria or regeneration procedure were invented or fixed by this tooling.

## Exact PowerShell 7 commands

Match-only (default; writes `macro-matches.json` + `macro-matches-overlay.png`, no ADT/minimap output):

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug -- `
  macro-restore `
  --development-minimaps I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap `
  --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-301 `
  --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-053 `
  --out I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-match-2026-12-27 `
  --min-r 0.50 --window-tiles 4,6,8,12
```

Explicit `--apply` (operator-owned; copies `original_development` real ADTs verbatim and writes congealed donor macro regions into missing tiles only, with MCCV painted where no texturing exists):

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug -- `
  macro-restore `
  --development-minimaps I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap `
  --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-301 `
  --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-053 `
  --donor-adt-root <loose-301-adt-root> `
  --donor-adt-root <loose-053-adt-root> `
  --out <congealed-output-dir> `
  --min-r 0.50 --window-tiles 4,6,8,12 --apply
```

`<loose-301-adt-root>` / `<loose-053-adt-root>` must be 3.0.1 / 0.5.3 loose map roots containing `<map>/<map>_<x>_<y>.adt` (and optional `_tex0.adt` / `_obj0.adt`); the provenance guard rejects any root containing `335`, `3_3_5`, or `3.3.5`.

## Proof boundary

Compilation, unit tests, and read-only match-only runs are proven above. No donor ADT paste, model output, runtime/visual/FPS/audio check, or real-client proof was performed on the canonical corpus. Exact donor-matching criteria and the regeneration procedure remain unsettled per Amendment A4.

---

## Addendum 2026-12-28 — `--client-root` MPQ donor ADT source for `--apply`

### Result

Added repeatable `--client-root <dir>` to `macro-restore` as an additional donor ADT source for `--apply`, so the approved 3.0.1 / 0.5.3 client roots work directly without loose donor ADT folders. Loose `--donor-adt-root` remains supported and both source kinds may be combined. No matching criteria, region selection, or Amendment A4 rule was changed. No client paths are hardcoded in source; no `--apply` was run on the real corpus.

Client MPQ resolution uses `ViewerClientSession` (`MpqArchiveCatalog` + `LayeredMd5TranslateLoader` / `LayeredMd5TranslateIndex`, the MinimapLab layered equivalent of `Md5TranslateResolver`) via `MacroRestoreCommand.TryReadClientAdtFamily`:

- Standard LK (3.0.1): reads `World\Maps\<map>\<map>_<x>_<y>.adt` plus optional `_tex0.adt` / `_obj0.adt`, with layered `md5translate` hash-path fallback.
- Alpha 0.5.3: tile payloads live inside `World\Maps\<map>\<map>.wdt`; `AlphaWdtReader.TryReadTile` + `AlphaToLkConverter.ConvertTile` produce the LK ADT payload consumed by the unchanged `LkAdtReader.Read` / MCCV / writer path.
- `EnsureCanonicalDonorRoot` is applied to every `--client-root` as well as every `--donor-adt-root`, rejecting `335`, `3_3_5`, and `3.3.5`.

### Files changed in this addendum

| File | Role |
|---|---|
| [`MacroRestoreCommand.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroRestoreCommand.cs) | `--client-root` parsing + provenance guard, `ParseAdtSourceOptions`, `ApplyCongealedRegions` optional `clientRoots`, `TryReadClientAdtFamily` / `ReadClientMapFile` |
| [`MacroMinimapMatcherTests.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MacroMinimapMatcherTests.cs) | `ParseAdtSourceOptions_RepeatableClientRootAndLooseRoot_EnforcesProvenanceGuard` |
| This file | Addendum + exact operator `--apply` command |

### Exact PowerShell 7 `--apply` command (operator-owned)

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug -- `
  macro-restore `
  --development-minimaps I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap `
  --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-301 `
  --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-053 `
  --client-root 'H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft' `
  --client-root 'H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft' `
  --out <congealed-output-dir> `
  --min-r 0.50 --window-tiles 4,6,8,12 --apply
```

`--donor-adt-root <loose-root>` may be added alongside `--client-root`; loose roots are checked first, then client sessions in option order. `--apply` now requires at least one of `--donor-adt-root` or `--client-root`.

### Exact commands and exit status (addendum)

| # | Command | Exit |
|---|---|---:|
| 6 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 (0 errors, 608 pre-existing warnings) |
| 7 | `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build` | 0 (207 passed, 0 failed, 0 skipped) |
| 8 | `pwsh -NoProfile -File I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-client-probe-2026-12-28.ps1` | 0 (bounded read-only probe, no ADTs written) |

Command #8 real stdout:

```text
H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft Northrend_32_23: ok=True root=1590306 tex0=0 obj0=0 parsedChunks=256
H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft Azeroth_29_52: ok=True root=4036166 tex0=0 obj0=0 parsedChunks=256
```

### Criterion → evidence (addendum)

| Criterion | Evidence |
|---|---|
| Repeatable `--client-root` + loose `--donor-adt-root` coexistence | `ParseAdtSourceOptions` returns both lists in order; test `ParseAdtSourceOptions_RepeatableClientRootAndLooseRoot_EnforcesProvenanceGuard` passes (207/207 total). |
| 3.3.5 provenance guard on `--client-root` | Same test asserts `ArgumentException` containing `3.3.5` for `3.3.5a`, `WoW_3_3_5`, and `WoW335`, plus `DirectoryNotFoundException` for a missing client root. |
| Real client MPQ donor ADT resolution | Command #8: 3.0.1 `Northrend_32_23` root ADT 1,590,306 bytes → 256 MCNK chunks; 0.5.3 `Azeroth_29_52` alpha WDT tile → 4,036,166-byte LK ADT → 256 MCNK chunks. Read-only; no output ADTs written. |
| Amendment A4 unchanged | Matching, region selection, MCCV painting, and congealed write rules in `MacroRestoreCommand` / `MacroMinimapMatcher` are untouched; only the donor ADT byte source gained a client-session path. |

### Proof boundary (addendum)

Build, unit tests, and the bounded read-only client MPQ probe are proven above. No `--apply` was executed on the canonical corpus; congealed donor pastes remain operator-owned.
