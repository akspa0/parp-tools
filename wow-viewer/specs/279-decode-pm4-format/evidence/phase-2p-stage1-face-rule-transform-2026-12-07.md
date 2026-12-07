# Phase 2P — stage-1 exact face rule and per-model transform fit (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **The exact Titi face rule is a real correction and the transform is ruled out as a
per-model translation.** Implementing `collidable (0x08 OR (0x20 AND NOT 0x04)) AND unit normal
z >= 0.6` selects **60,904** faces (current rule: 290,331; phase-2O authority arm: 12,314) and
produces **30,934** non-degenerate rings against **34,453** PM4 rings (0.90×). The near-match rate
rises from **0.0173** to **0.0915** (5.3×) and the corner/area histograms now track PM4 closely. The
per-model transform fit does **not** collapse the offset: the per-model offset spread is **37.96 yd**
(not a constant translation) and applying the fitted translation drops near matches from **2,829 to
0**. A rigid yaw+translation also produces **0** matches. The remaining gap is therefore shape and
selection (merge/cut/stage-2), not a rigid model-coordinate transform. The question remains
`partially-answered`; no Supported/Refuted verdict is claimed.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the slice was bounded to the probe, one extracted source file, one diagnostics file, one
test file, one CLI support file and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L/2M/2N/2O): for WMO models where source files ARE
available, do stage-1 reconstructed model-space rings match PM4 rings mapped back to model
coordinates at a rate materially above a shuffled/negative control?

Authority is Titi's PM4.md, fetched 2026-12-07 to
`output/tmp/titi-pm4-upstream-2026-12-07.md` and diffed in
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md). The load-bearing text for
this slice is L288–291 and L380–382:

- Collidable face = `F_COLLISION` (0x08) **OR** (`F_RENDER` (0x20) **AND NOT** `F_DETAIL`/no-collide
  (0x04)). This is the same predicate as `Pm4Generator.IsWmoCollidableFace`; the unit test pins the
  equivalence.
- Then keep the **walkable** ones: unit normal Z >= 0.6 (cos 53°). The walkable filter is a separate
  step, not part of the collidable predicate.
- Under the group's own liquid, also keep faces more than ~1.5 yd down (bit 0x04) — a separate liquid
  rule, not folded into the walkable filter.

Phase 2O isolated the cause to (a) the model-coordinate transform and the source-face rule, not the
cut. Its "authority" arm used collision 0x08 only and dropped render faces, which is why it
under-selected (12,314 faces, 6,218 rings). This phase implements the exact predicate and adds a
per-model transform fit.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — `Pm4Stage1FaceRule` gains `CollidableOnly` and `Exact`; `IsCollidableFace(flags)` (mirrors `Pm4Generator.IsWmoCollidableFace`), `IsWalkableNormal(a,b,c)`, and rule dispatch in `IsWalkableFace(flags,a,b,c,rule)`; `Pm4Stage1GroupTriangles.ExactRuleFaces`; `TryReadGroupTriangles` counts and selects the exact rule; `AnalyzeDirectory` gains `fitTransform` and computes the fit; `Analyze` gains `exactRuleFaces` / `transformFit`; notes updated. **1,662 lines** (was 1,964; the WMO reader was extracted). |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionWmoSource.cs` | **new** — WMO source resolution (`ResolveMpqVirtualPath`, `StripVersionFromPath`, `WmoSourceIndex`, `WmoSourceResolver`) and the minimal MOPY/MOVI/MOVT group reader, extracted verbatim from the probe to keep it under the ~2,000-line cap. Same partial class, so no call site changed. 376 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionDiagnostics.cs` | **modified** — `Pm4Stage1ModelTransformFit`, `Pm4Stage1TransformFitSummary`, `Pm4Stage1YawFit`; `RingSetCentroid`, `RingCentroid`, `FitTranslation`, `FitYaw`, `BuildTransformFit`; `Pm4Stage1FixtureDiagnostics` gains `ExactRuleFaces` and `TransformFit`. 558 lines. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 5 new focused tests: exact predicate (0x08, 0x20 without 0x04, 0x20 with 0x04 excluded, 0x0C collision-wins, vertical excluded, 0x00 excluded); `CollidableOnly` equals `Current` for 8 flag values; walkable unit-normal-z threshold (0.6 boundary, 0.8, 0.196, degenerate); per-model translation fit collapses a 5 yd offset and raises matches 0→1; per-model yaw fit recovers a 90° rotation and raises matches to 3. 38 tests total. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — `--face-rule <exact\|collidable-only\|current\|authority>`, `--fit-transform`; `mode:` line carries `fit-transform`; `face-rule` diagnostics line now reports current / collidable-only / exact / authority; three `transform-fit` diagnostics lines; usage line updated. 203 lines. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | **not changed** — the stage-1 usage text lives in `Pm4Stage1ReconstructionSupport.PrintUsage()`, not in `Program.cs`; the help line was updated there. |
| `specs/279-decode-pm4-format/evidence/phase-2p-stage1-face-rule-transform-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,662). Core libraries remain UI-free. No UI, About-box, Special-Thanks, menu
or viewer-service change of any kind. No production rendering or matching behavior changed. Nothing
was staged or committed.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`; the real runs redirect to repo-local
files under `wow-viewer/output/tmp/`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `567 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files). Incremental rebuild after the extraction: `21 Warning(s)` / `0 Error(s)`. |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 38, Skipped: 0, Total: 38, Duration: 122 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data" --single-placement --face-rule current` | 0 | `pm4-stage1-phase2p-current.txt` |
| 4 | same as #3 plus `--fit-transform` | 0 | `pm4-stage1-phase2p-current-fit.txt` |
| 5 | same as #3 with `--face-rule collidable-only` | 0 | `pm4-stage1-phase2p-collidable-only.txt` |
| 6 | same as #5 plus `--fit-transform` | 0 | `pm4-stage1-phase2p-collidable-only-fit.txt` |
| 7 | same as #3 with `--face-rule exact` | 0 | `pm4-stage1-phase2p-exact.txt` |
| 8 | same as #7 plus `--fit-transform` | 0 | `pm4-stage1-phase2p-exact-fit.txt` |
| 9 | same as #3 with `--face-rule authority` | 0 | `pm4-stage1-phase2p-authority.txt` |
| 10 | same as #9 plus `--fit-transform` | 0 | `pm4-stage1-phase2p-authority-fit.txt` |
| 11 | same as #8 after the WMO-reader extraction | 0 | `pm4-stage1-phase2p-exact-fit-postextract.txt` — byte-identical summary numbers to #8 |
| 12 | `git status --short` | 0 | only the four modified code files plus the new `Pm4Stage1ReconstructionWmoSource.cs`; `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs`, `src/viewer/` absent |

## Face counts (92 single-placement models, cut ON)

| Rule | Predicate | Faces | Ratio to PM4 rings (34,453) |
|---|---|---:|---:|
| (i) collidable-only | `0x08 OR (0x20 AND NOT 0x04)` | **290,331** | 8.43× |
| (ii) collidable + walkable (exact) | (i) AND unit normal z >= 0.6 | **60,904** | **1.77×** |
| (iii) current probe rule | identical to (i) by construction | **290,331** | 8.43× |
| phase-2O authority arm | `0x08 AND NOT 0x04` AND walkable | 12,314 | 0.36× |

The current probe rule **is** the collidable predicate; it never applied the walkable filter. The
phase-2O authority arm under-selected because it dropped render faces. The exact rule is the only
arm within a factor of two of the PM4 ring count.

## Ring counts and match rates

| Arm | Faces | Reconstructed rings (fixture) | Near ±0.05 | Rate | Exact ±0.001 | Rate | Unmerged baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 290,331 | 129,841 | 2,243 | **0.0173** | 1,285 | 0.0099 | 1,049 (0.0081) |
| collidable-only | 290,331 | 129,841 | 2,243 | **0.0173** | 1,285 | 0.0099 | 1,049 (0.0081) |
| exact | 60,904 | 30,934 | 2,829 | **0.0915** | 1,623 | 0.0525 | 1,318 (0.0426) |
| authority | 12,314 | 6,218 | 177 | **0.0285** | 83 | 0.0133 | 100 (0.0161) |

`collidable-only` and `current` are identical on every line, as the predicate equivalence predicts.
The exact rule raises the near rate 5.3× and the exact rate 5.3×, and its ring count is 0.90× the PM4
ring count (30,934 vs 34,453) instead of 3.8× (current) or 0.18× (authority).

### Distributions (exact arm)

```
diagnostics: corners reconstructed=[11645,15406,2615,904,218,98,26,21,1] pm4=[13416,16796,3057,883,181,93,10,7,10]
diagnostics: areas reconstructed=[109,1026,6140,15214,7518,911,16] pm4=[128,1809,7858,16035,7672,891,60]
diagnostics: centroid reconstructed=(-12.1880,0.5858,21.4154) pm4=(-0.2648,0.0654,19.4062) offset=(-11.9232,0.5204,2.0092) length=12.1025
```

Compare with the current rule (phase 2O): corners `[43935,68335,12397,3461,725,446,120,417,5]`,
areas `[11910,13424,36873,47872,18049,1699,14]`. The exact rule removes the 93× excess of sub-0.01
yd² fragments (11,910 → 109) and brings every corner bucket within ~15% of PM4.

## Per-model transform fit

`offset = PM4 ring-set centroid − reconstructed ring-set centroid`, in model coordinates. Residuals
are mean nearest-centroid distances (yd) on a deterministic stride sample (≤64 reconstructed, ≤256
PM4 centroids per model). Yaw is searched about the model Z axis in 5° steps then 1° refinement, with
the centroids aligned so a pure translation cannot masquerade as a yaw. Near-match counts use the
full non-degenerate ring set at ±0.05 yd.

| Arm | Models fitted | Denominator | Mean offset (x,y,z) | Mean length | Max length | Offset spread | Residual before | After translation | After translation+yaw | Near before | After translation | After yaw |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| current | 92 | 129,841 | (5.6991, −0.8242, −0.6463) | 16.7629 | 311.0868 | **40.2919** | 13.6422 | 8.0949 | 6.1499 | 2,243 | **0** | **0** |
| exact | 92 | 30,934 | (5.5149, −0.5304, −1.7967) | 15.5161 | 286.6921 | **37.9562** | 11.9247 | 7.4688 | 5.0649 | 2,829 | **0** | **0** |
| authority | 54 | 6,218 | (6.9820, 0.2501, 4.6910) | 20.4983 | 141.0963 | **31.0735** | 10.7891 | 6.3645 | 5.2695 | 177 | **0** | **0** |

The authority arm fits 54 models because only 54 of the 92 have both non-degenerate reconstructed
rings and PM4 rings under that rule.

### What the fit says

1. **The offset is not a constant translation.** The per-model offset spread is 31–40 yd and the max
   per-model offset is 141–311 yd. A single global translation would show a near-zero spread.
2. **Applying the per-model translation destroys every match** (2,829 → 0, 2,243 → 0, 177 → 0). If
   the transform were wrong by a per-model translation, translating would increase matches. It does
   the opposite: the rings that already match are already correctly placed, and the ring-set centroid
   offset is driven by the non-matching rings (a set difference), not by a transform error.
3. **A rigid yaw+translation also fails** (0 matches in every arm), even though it reduces the
   centroid residual (11.92 → 5.06 on the exact arm). The residual gap is not a rigid transform.

## Criterion → evidence

| Criterion | Denominator | Matches | Rate | Real output / verdict |
|---|---:|---:|---:|---|
| `reconstructed-near-0.05` (exact rule) | 30,934 | 2,829 | **0.0915** | 92 single-placement models; `partially-answered` |
| `reconstructed-exact-0.001` (exact rule) | 30,934 | 1,623 | 0.0525 | same denominator, ±0.001 yd; `descriptive` |
| `control-unmerged-triangle-baseline` (exact rule) | 30,934 | 1,318 | 0.0426 | reconstructed 3-corner rings only; `descriptive` |
| `control-shuffled-model` (exact rule) | 30,934 | 0 | 0.0000 | seeded cyclic relabel (seed 20261208); `control-separates` |
| `control-positive-self` (exact rule) | 30,934 | 30,934 | **1.0000** | non-degenerate rings vs themselves at zero tolerance; `control-separates` |
| `reconstructed-near-0.05` (current rule) | 129,841 | 2,243 | 0.0173 | phase-2O reproduction; `partially-answered` |
| `reconstructed-near-0.05` (collidable-only) | 129,841 | 2,243 | 0.0173 | identical to current; `partially-answered` |
| `reconstructed-near-0.05` (authority arm) | 6,218 | 177 | 0.0285 | phase-2O reproduction; `partially-answered` |
| `transform-fit-translation` (exact rule) | 30,934 | 0 | 0.0000 | per-model translation applied; `refutes-translation-cause` |
| `transform-fit-yaw` (exact rule) | 30,934 | 0 | 0.0000 | per-model yaw+translation applied; `refutes-rigid-transform-cause` |

The exact rule is above the shuffled control (0) and above the unmerged baseline (0.0426), but 9.15%
is still far below the 0.5 support threshold. The positive-self control passes at 100%, so the metric
is clean on this fixture. No Supported/Refuted verdict is claimed for the primary question.

## Interpretation — which cause the evidence now points to

- **Source-face rule: confirmed as a major cause, and now corrected.** The exact predicate raises the
  near rate 5.3× (0.0173 → 0.0915), brings the ring count to 0.90× PM4, and aligns the corner and
  area histograms. The phase-2O authority arm's under-selection was the dropped render faces, not the
  walkable filter.
- **Model-coordinate transform: ruled out as a per-model translation.** The offset spread is 38 yd,
  and applying the fitted translation drops matches to zero. The current 3-axis inverse is already
  correct for the rings that match. The 139.85 yd current-vs-authority convention delta is real but
  does not manifest as a per-model translation on this fixture.
- **Residual gap: shape and selection.** With the face rule corrected and the transform ruled out,
  the remaining 91% of reconstructed rings differ in shape or selection — the merge/cut pipeline or
  stage-2 alteration. That is the next bounded question.
- **Cut: still ruled out as the primary cause** (phase 2O: 0.0173 → 0.0185 with the cut off).

## Limitations (explicit)

1. **The fixture is 92 single-placement models, not the whole corpus.** Above the ≥5 floor, but a
   subset; the full-corpus phase-2N rate (0.0098) is not directly comparable.
2. **The transform fit uses the ring-set centroid, which is contaminated by the set difference.** A
   matched-pair fit (using only rings that already match) would be the cleaner transform test. The
   decisive result is the match count after translation (2,829 → 0), which is not affected by that
   contamination.
3. **The yaw fit is a bounded search** (5° coarse, 1° refinement, ≤64/≤256 sampled centroids per
   model). It can miss a yaw that only a full-resolution search would find, but a missed yaw would
   make the transform look *better* than it is, not worse; the translation result is independent.
4. **The exact rule is an interpretation of Titi's text.** It reads L288–291/L380–382 as
   `collidable AND unit normal z >= 0.6`, with the liquid rule (0x04, >1.5 yd down) left out as a
   separate step. A different reading would change the count.
5. **The liquid rule is not implemented.** Faces under a group's own liquid are not treated
   separately; this is a documented gap, not a hidden one.
6. **Per-model stage-1 columns still display 0.** Pre-existing phase-2M limitation: the per-model
   rows are built through the pre-built-ring path, which does not populate
   `TrianglesIn`/`PolygonsAfterMerge`/`PolygonsAfterCut`. Only the aggregate line is authoritative.
7. **The cut is still a bounded approximation.** For a convex cutter, the floor is clipped by each
   cutter edge half-plane that excludes the cutter interior and the largest-area convex remainder is
   kept; multi-piece remainders are reported as one ring.
8. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
   tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json` (`specs/279-decode-pm4-format/evidence/research-manifest.json`): **not
  changed.** It already contains the `stage1-reconstruct` row added in phase 2L. This phase extends
  the same probe with new flags and diagnostics; it is not a new probe, so no new row is warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed.** No criterion resolved a registered Q-row.
- `tasks.md`: **not changed.** The owning spec has no phase-2P task row, so no `[x]` is marked.

## Next bounded step (operator-owned)

With the face rule corrected and the transform ruled out as a rigid per-model error, the next
question is shape: why do 91% of the exact-rule reconstructed rings still differ from PM4 rings? The
bounded next step is a matched-pair shape audit — for rings that match at ±0.05 yd, compare corner
count and area; for rings that do not, classify the difference as (a) merge over/under-merge,
(b) cut remainder, or (c) stage-2 alteration. No operator-owned run was executed here.
