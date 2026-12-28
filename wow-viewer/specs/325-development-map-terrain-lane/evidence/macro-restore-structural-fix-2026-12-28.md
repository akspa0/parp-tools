# `macro-restore` structural matching fix receipt (2026-12-28)

**Operator-directed bounded fix (Amendment A4 preserved):** replace raw-luminance NCC with a Sobel gradient/edge structural channel, require 8/12-tile windows by default, reject text/UI and blank/dark-uniform tiles, and emit side-by-side dev-vs-donor patch pairs from the tool itself. No new matching rules, no 3.3.5 data, no `--apply` on the real corpus.

## Files changed

- [`MacroMinimapMatcher.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroMinimapMatcher.cs:13) — `MacroMosaic.Feature` Sobel `|gx|+|gy|` channel; `MaskedNcc` and `ExtractTemplate` use `Feature`; `EffectiveWindowTiles` default `[8, 12]`; interior-only validity with flat/blank, dark-uniform and near-white-with-dark-text rejection; valid-fraction defaults lowered to `0.40` to match interior coverage (36/64 px per 8 px/tile tile).
- [`MacroRestoreCommand.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/MacroRestoreCommand.cs:59) — CLI `--window-tiles` default `[8, 12]`; `WritePairSheetPng` emits `macro-match-pairs.png` from the actual dev and donor minimap PNGs with map/era/r/offset/bbox/valid labels.
- [`MacroMinimapMatcherTests.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/MacroMinimapMatcherTests.cs:39) — 4 new focused tests (window default, structural preference over color, artifact rejection, pair-sheet generation).

## Commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 | 0 Error(s), 20 pre-existing warning(s) |
| `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug --no-build` | 0 | Passed! Failed: 0, Passed: 211, Skipped: 0, Total: 211 |
| `dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug --no-build -- macro-restore --development-minimaps I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-301 --donor-minimaps-root I:/parp/parp-tools/wow-viewer/output/tmp/minimaps-all-053 --out I:/parp/parp-tools/wow-viewer/output/tmp/macro-restore-structural-2026-12-28` | 0 | `Development mosaic: validTiles=1481, validPixels=45740`; `Donor maps discovered: 43 across 2 root(s)`; `Raw macro candidates (r >= 0.500): 4`; `Selected non-overlapping macro regions: 2` |

Match-only run; no `--apply`, no ADT or minimap output written. Manifest: [`macro-matches.json`](../../../output/tmp/macro-restore-structural-2026-12-28/macro-matches.json). Overlay: [`macro-matches-overlay.png`](../../../output/tmp/macro-restore-structural-2026-12-28/macro-matches-overlay.png). **Pair sheet for operator visual verification:** [`macro-match-pairs.png`](../../../output/tmp/macro-restore-structural-2026-12-28/macro-match-pairs.png).

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Structural channel rewards aligned edges, not color histograms | `ComputeStructuralFeature` returns Sobel `\|gx\|+\|gy\|`; `MaskedNcc` reads `dev.Feature` and feature templates. Test `StructuralFeature_RejectsColorMatchWithMisalignedEdges`: identical ramp + relocated 8×8 dark blob gives raw luminance `r > 0.80` but structural `r < 0.30`. |
| Large windows by default, explicit override preserved | `MacroMatchOptions.EffectiveWindowTiles == [8, 12]` and CLI default `[8, 12]`; test `EffectiveWindowTiles_DefaultsToLargeWindows_AllowsExplicitOverride` passes; manifest `window_tiles: [8, 12]`; no 4×4 matches in output. |
| Text/UI and dark/blank rejection, textured snow retained | `ComputeValidity` rejects tiles with `meanInteriorFeature < 2`, `mean > 205 && strong-edge density > 0.12`, or `mean < 45 && meanInteriorFeature < 4`; tests `BuildMosaicFromReader_RejectsTextUiAndDarkUniformTiles_KeepsTexturedSnow` and `BuildMosaicFromReader_ExcludesBlackAndFlatTiles_KeepsTexturedSnow` pass. The prior `"Nothi..."` text-vs-snow match is absent from the default run. |
| Side-by-side pair sheet from actual PNGs | `WritePairSheetPng` produced 896×300 PNG with dev left / donor right and `#n MAP (ERA)`, `R`, `W`, `OFF`, `DEV`, `DON`, `VALID` labels; test `WritePairSheetPng_EmitsSideBySideDevAndDonorPatchesFromActualPngs` asserts patch pixels come from the supplied PNGs. |
| Shifted textured patch recovered | `FindCandidates_RecoversSyntheticShiftedPatchAtNonTileAlignedOffset` passes at `(-2.375, +1.625)` tiles with `r > 0.95`. |
| 3.3.5 excluded, provenance guard intact | Only `minimaps-all-301` and `minimaps-all-053` roots passed; `EnsureCanonicalDonorRoot_Rejects335_Allows301And053` and `ParseAdtSourceOptions_RepeatableClientRootAndLooseRoot_EnforcesProvenanceGuard` pass. |

## Top structural matches (all 43 populated donor maps, default options)

| # | Donor map | Era | Window (tiles) | r | Offset (tiles) | Dev bbox (tiles) | Donor bbox (tiles) | Valid px |
|---:|---|---|---:|---:|---|---|---|---:|
| 1 | Azeroth | 301 | 8 | 0.656676 | (+6.125, −17.125) | x 25..31, y 48..54 (`dev_px` 199,377) | x 31..38, y 30..37 (`donor_px` 248,240) | 864 |
| 2 | Kalimdor | 301 | 8 | 0.518139 | (−19.000, −6.000) | x 55..62, y 22..29 (`dev_px` 440,176) | x 36..43, y 16..23 (`donor_px` 288,128) | 837 |

**Visual status (not claimed as verified real matches):** inspect [`macro-match-pairs.png`](../../../output/tmp/macro-restore-structural-2026-12-28/macro-match-pairs.png). Pair #1 does not show convincing terrain alignment (dev dark patch + white blank tiles vs donor green terrain/lake). Pair #2 shows a partial plausible landmark alignment in the lower half (circular crater and adjacent green/brown terrain) but still requires operator visual confirmation. `macro-restore --apply` must **not** be run on the real corpus until a pair is visually confirmed.
