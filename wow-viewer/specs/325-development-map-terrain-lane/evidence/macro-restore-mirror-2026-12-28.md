# `macro-restore` mirror/reflection mode receipt (2026-12-28)

**Operator-directed bounded extension:** add reflection transforms (`none`, `flipx`, `flipy`, `rot180`) to structural matching so mirrored donor prefabs can be found (operator observation: the development map mirrors an area leading to Ironforge and renames the frozen river "Cracktown River"). Matching criteria and scoring are unchanged: Sobel `|gx|+|gy|` structural NCC, 8/12-tile windows, `0.40` valid-fraction thresholds, coarse stride 2, refine radius 4. No new rules, no 3.3.5 data, no `--apply` on the real corpus.

## Files changed

- [`MacroMinimapMatcher.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroMinimapMatcher.cs:30) — `MirrorMode` enum (`None`, `FlipX`, `FlipY`, `Rotate180`); `MacroMatchOptions.MirrorModes` (default all four); `MirrorMode` field on `MacroMatchCandidate` and `MacroRegion` (default `None`); `MirrorCoordinate` and mirrored `ExtractTemplate` reflecting both `Feature` and `Validity` before coarse and full NCC; deduplication key includes mirror mode; `MatchAll` logs active mirror modes.
- [`MacroRestoreCommand.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroRestoreCommand.cs:35) — `--mirror-modes none,flipx,flipy,rot180` CLI option (default all four); `WriteManifest` emits `mirror_modes` and per-region `mirror_mode`; `WritePairSheetPng` reflects the donor patch and labels `MIRROR=<mode>` on each row; `ApplyCongealedRegions` maps donor tile coordinates and RGB minimap/MCCV data through the mirror transform and reports `skippedMirroredDonorAdts`; `ApplyResult` gains `SkippedMirroredDonorAdts`.
- [`MacroMinimapMatcherTests.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MacroMinimapMatcherTests.cs:222) — 5 new focused tests: synthetic shifted+mirrored patch recovery for all 3 reflections, `--mirror-modes` parsing, manifest mirror fields, pair sheet mirror label + reflected donor pixels, and mirrored apply (reflected PNG + skipped ADT) plus coordinate/RGB helper checks.

## Commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | 0 Error(s), 20 pre-existing warning(s) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build` | 0 | Passed! Failed: 0, Passed: 216, Skipped: 0, Total: 216 |
| `dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug --no-build -- macro-restore --development-minimaps I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-301 --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-053 --out I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-mirror-2026-12-28` | 0 | `Development mosaic: validTiles=1481, validPixels=45740`; `Mirror modes: none,flipx,flipy,rot180`; `Donor maps discovered: 43 across 2 root(s)`; `Raw macro candidates (r >= 0.500): 25`; `Selected non-overlapping macro regions: 3` |

Match-only run (`applied: false` in manifest); no `--apply`, no ADT or minimap output written. Manifest: [`macro-matches.json`](../../../output/tmp/macro-restore-mirror-2026-12-28/macro-matches.json). Overlay: [`macro-matches-overlay.png`](../../../output/tmp/macro-restore-mirror-2026-12-28/macro-matches-overlay.png). **Pair sheet for operator visual verification:** [`macro-match-pairs.png`](../../../output/tmp/macro-restore-mirror-2026-12-28/macro-match-pairs.png).

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Mirror modes configurable, all four default | `MacroMatchOptions.EffectiveMirrorModes` defaults to `[none, flipx, flipy, rot180]`; `--mirror-modes none,flipx,flipy,rot180` parsed by `ParseMirrorModes`; manifest `mirror_modes` contains all four; test `ParseMirrorModes_DefaultsToAllFourAndAcceptsExplicitList` passes. |
| Reflection applied consistently to donor feature and validity before NCC | `ExtractTemplate` uses `MirrorCoordinate(col, row, size, mirror, out srcCol, out srcRow)` for both `mosaic.Feature[src]` and `mosaic.Validity[src]`; coarse and full extraction use the same mirror; test `FindCandidates_RecoversSyntheticShiftedAndMirroredPatch` recovers a shifted+reflected aperiodic landmark at offset `(6.5, 4.0)` with `r > 0.95` for `FlipX`, `FlipY`, and `Rotate180`. |
| Pair sheet shows reflected donor patch and mirror label | `RenderPatch` applies `MirrorCoordinate` per output pixel; `WritePairSheetPng` draws `MIRROR=<mode>`; test `WritePairSheetPng_LabelsAndReflectsMirroredDonorPatch` asserts red/green halves swap under `FlipX` and label glyphs exist. Real pair sheet row #2 is labeled `MIRROR=FLIPX` and displays the reflected Kalimdor 053 patch. |
| Manifest records mirror mode | `WriteManifest` emits `mirror_modes` and per-region `mirror_mode`; test `WriteManifestAndOverlay_EmitsExpectedFieldsAndPng` asserts `mirror_mode == "flipx"`; real manifest records `mirror_mode` on all 3 regions. |
| `--apply` safe for mirrored regions | `TransformDonorTileCoordinate` reflects donor tile indices within the region window; `ApplyMirrorToRgb` reflects 256×256 minimap RGB used for MCCV painting and mirrored PNG output; mirrored regions write the reflected minimap PNG and increment `skippedMirroredDonorAdts` instead of copying a donor ADT. Test `ApplyCongealedRegions_MirroredRegionWritesReflectedMinimapAndSkipsDonorAdt` asserts `SkippedMirroredDonorAdts == 4`, `DonorTilesWritten == 0`, no `development_12_12.adt` written, and reflected PNG pixels. **Donor ADT reflection is not implemented:** reflecting MCSE placements, WMO transforms, vertex normals and liquid/alpha layers together is not clean, so mirrored donor ADT copies are skipped and reported rather than writing a wrong-orientation ADT. |
| Unchanged structural criteria and provenance | Sobel NCC, `[8, 12]` windows, `0.40` fractions, 3.0.1/0.5.3 only; 43 donor maps discovered; no 3.3.5 root; `EnsureCanonicalDonorRoot` and `ParseAdtSourceOptions` guard tests pass. |

## Top structural + mirror matches (all 43 populated donor maps, default options)

| # | Donor map | Era | Mirror | Window (tiles) | r | Offset (tiles) | Dev bbox (tiles, `dev_px`) | Donor bbox (tiles, `donor_px`) | Valid px |
|---:|---|---|---|---:|---:|---|---|---|---:|
| 1 | Azeroth | 301 | none | 8 | 0.656676 | (+6.125, −17.125) | x 25..31, y 48..54 (`199,377`) | x 31..38, y 30..37 (`248,240`) | 864 |
| 2 | Kalimdor | 053 | flipx | 8 | 0.549808 | (−14.875, −22.125) | x 49..55, y 43..49 (`391,337`) | x 34..41, y 20..27 (`272,160`) | 811 |
| 3 | Kalimdor | 053 | none | 8 | 0.512122 | (−27.000, +18.750) | x 52..59, y 24..30 (`416,186`) | x 25..32, y 42..49 (`200,336`) | 775 |

Compared to the translation-only structural run (`2` selected regions: Azeroth 301 `none` `0.656676`, Kalimdor 301 `none` `0.518139`), adding reflections produced `25` raw candidates and `3` selected regions, including a new `flipx` candidate (#2, Kalimdor 053 `0.549808`) that displaced the prior Kalimdor 301 `none` match.

**Visual status (not claimed as verified real matches):** inspect [`macro-match-pairs.png`](../../../output/tmp/macro-restore-mirror-2026-12-28/macro-match-pairs.png). Row #2 (`MIRROR=FLIPX`) correctly shows the horizontally reflected donor patch, but dev (blue river/outline shapes over white blank tiles) vs donor (crater and surrounding green/brown terrain) does not show convincing terrain alignment; rows #1 and #3 also remain unconvincing. `macro-restore --apply` must **not** be run on the real corpus until a pair is visually confirmed.
