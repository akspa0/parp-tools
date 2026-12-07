# Phase 2S — stage-1 cut-remainder refinement (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **The cut-remainder class was inflated by one-way containment and the guards
materially correct it.** On the same 92-model exact-rule fixture, the phase-2R cut-remainder bucket
of **6,917 (24.61%)** splits into **718 genuine cut remainders (2.55%)** and **6,199 containment
artifacts (22.06%)**. The two-way overlap guard fails 4,577 of the 6,917 old cut candidates (66.2%)
and the boundary-contact guard fails 5,496 (79.5%); only 718 (10.4%) pass both. Over-merge
(2,076, 7.39%), under-merge (2,943, 10.47%), stage-2 (107, 0.38%) and unclassified (16,062, 57.15%)
are unchanged, so the attributed total stays 12,043 (42.85%). The question remains
`partially-answered`; no Supported/Refuted verdict is claimed.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the slice was bounded to one alignment file, one enum file, two probe/diagnostics files,
one test file, one CLI support file and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L–2R): for WMO models where source files ARE available,
do stage-1 reconstructed model-space rings match PM4 rings mapped back to model coordinates at a rate
materially above a shuffled/negative control?

Phase 2R left **cut remainder at 24.61%** and explicitly flagged it as inflated by one-way
containment in very large PM4 rings (a 1.59 yd² reconstructed ring inside a 2,308.97 yd² PM4 ring).
This phase is the bounded refinement that phase 2R named as the next step. Authority is Titi's PM4.md
(fetched 2026-12-07, delta receipt
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md)); the guards are a local
diagnostic, not a new authority.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1RingSetAlignment.cs` | **modified** — added `Pm4Stage1RefinedClassCounts`, `Pm4Stage1RingSetRefinement`, `RingSetContainmentAreaRatioThreshold = 0.1`, `BuildRingSetRefinedAlignment`, `ClassifyRefinedCut`, `HasBoundaryContact`, `ToRefinedCounts`, and a shared `BuildRingSetCore` used by both the phase-2R and phase-2S builders. 740 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ShapeAudit.cs` | **modified** — `Pm4Stage1ShapeClass` gains `ContainmentArtifact` appended last so existing enum indices stay stable. 428 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionDiagnostics.cs` | **modified** — `Pm4Stage1FixtureDiagnostics` gains `RingSetRefinement`; `BuildFixtureDiagnostics` gains a `ringSetRefinement` parameter and passes it through. Existing output shape unchanged. 513 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — `Analyze` gains `ringSetRefinement`; `AnalyzeDirectory` gains `shapeAuditManyRefined` and calls `BuildRingSetRefinedAlignment` when set. No production matching or rendering path changed. 1,531 lines. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 7 new focused tests: tiny-ring-in-huge-ring → containment artifact; genuine boundary cut → cut remainder; two-way overlap pass; boundary-contact pass/fail; over-merge/under-merge unchanged; matching control; shuffled control. 61 tests total. 1,151 lines. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — `--shape-audit-many-refined` flag; six `diagnostics: shape-audit-many-refined ...` lines plus bounded examples; usage line updated. 220 lines. |
| `specs/279-decode-pm4-format/evidence/phase-2s-stage1-cut-refinement-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,531, the probe). Core libraries remain UI-free. No UI, About-box,
Special-Thanks, menu or viewer-service change of any kind. No production rendering or matching
behavior changed. Nothing was staged or committed.

## Classifier (phase-2S refined cut rule)

The phase-2R many-to-many alignment is unchanged: for each non-matching reconstructed ring `R`, every
PM4 ring `P` whose XY bounding box overlaps `R` is clipped (Sutherland–Hodgman, convex) and the
two-way coverage is measured:

- `coverage(R) = |area(R ∩ P)| / |area(R)|`
- `coverage(P) = |area(P ∩ R)| / |area(P)|`

`RingSetCoverageThreshold = 0.8`. Precedence is over-merge, under-merge, cut, stage-2, unclassified.
The phase-2S change is confined to the cut branch:

| Class | Operational rule |
|---|---|
| Over-merge | Unchanged from phase 2R. |
| Under-merge | Unchanged from phase 2R. |
| Cut remainder | A one-way candidate (`coverage(R) >= 0.8` with `coverage(P) < 0.8`, or the reverse) that passes **both** guards: `min(area(R),area(P)) / max(area(R),area(P)) >= 0.1` **and** at least one reconstructed corner lies within `0.05 yd` of the PM4 ring boundary. |
| Containment artifact | A one-way candidate exists but no one-way candidate passes both guards. This is a selection/shape mismatch, not a stage-1 cut. |
| Stage-2 alteration | Unchanged from phase 2R. |
| Unclassified | Unchanged from phase 2R. |
| Match | Unchanged; control-only outcome. |

The two guards are documented choices, not fitted constants. The boundary-contact test is
`DistanceToRingBoundaryXY(corner, P) <= NearToleranceYards`; a shared edge implies its endpoints are
on the boundary, so the corner test also covers the shared-edge case. The guard counters are per ring:
a ring "passes" a guard when at least one one-way candidate passes it, and is a cut remainder only
when a single candidate passes both.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`; the real runs redirect to repo-local files
under `wow-viewer/output/tmp/`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `568 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files). |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 61, Skipped: 0, Total: 61, Duration: 143 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data" --single-placement --face-rule exact --shape-audit-many-refined` | 0 | full output `wow-viewer/output/tmp/pm4-stage1-phase2s-cut-refinement.txt` |
| 4 | same as #3 with `--shape-audit-many --shape-audit-many-refined` | 0 | full output `wow-viewer/output/tmp/pm4-stage1-phase2s-cut-refinement-both.txt`; the phase-2R `shape-audit-many` line reproduces exactly (cut-remainder=6917) |
| 5 | `git status --short -- <named files>` | 0 | six modified code/test files; no other file |
| 6 | `git status --short -- "*MpqArchiveCatalog.cs" "*IArchiveReader.cs" "*AlphaWdtWriter.cs" "*WorldScene.cs" "*ViewerApp.cs" "wow-viewer/src/viewer/"` | 0 | empty (no frozen reader, no god-class, no UI file) |

## Real corpus output (exact arm, cut ON, 92 single-placement models)

```
mode: cut=on single-placement-only=true face-rule=Exact fit-transform=false
stage1: triangles-in=60904 groups-in=261 after-merge=32367 after-cut=31431 step-groups-removed=5
rings: reconstructed=31150 pm4-compared=34453 exact=1623 near=2829 unmerged-baseline=1318
diagnostics: shape-audit-many-refined models=92 non-matching=28105 matching=2829 over-merge=2076 under-merge=2943 cut-remainder=718 containment-artifact=6199 stage2=107 unclassified=16062
diagnostics: shape-audit-many-refined shares over-merge=0.0739 under-merge=0.1047 cut-remainder=0.0255 containment-artifact=0.2206 stage2=0.0038 unclassified=0.5715
diagnostics: shape-audit-many-refined guards cut-candidates=6917 two-way-pass=2340 two-way-fail=4577 boundary-pass=1421 boundary-fail=5496
diagnostics: shape-audit-many-refined control-matching match=2829 over-merge=0 under-merge=0 cut-remainder=0 containment-artifact=0 stage2=0 unclassified=0
diagnostics: shape-audit-many-refined control-shuffled rings=30934 match=0 over-merge=624 under-merge=1112 cut-remainder=149 containment-artifact=3427 stage2=0 unclassified=25622
```

The phase-2P/2Q/2R aggregate numbers reproduce exactly: 60,904 exact-rule faces, 30,934 non-degenerate
reconstructed rings, 34,453 PM4 rings, 2,829 near matches (0.0915), 1,623 exact (0.0525), 1,318
unmerged baseline (0.0426). The refined class counts sum to the denominator:
`2076 + 2943 + 718 + 6199 + 107 + 16062 = 28105`.

### Class counts and shares (denominator = 28,105 non-matching rings)

| Class | Count | Share | Shuffled count | Shuffled share | Real / shuffled |
|---|---:|---:|---:|---:|---:|
| Over-merge | **2,076** | **0.0739** | 624 | 0.0202 | **3.66×** |
| Under-merge | **2,943** | **0.1047** | 1,112 | 0.0359 | **2.91×** |
| Cut remainder | **718** | **0.0255** | 149 | 0.0048 | **5.30×** |
| Containment artifact | **6,199** | **0.2206** | 3,427 | 0.1108 | **1.99×** |
| Stage-2 alteration | **107** | **0.0038** | 0 | 0.0000 | n/a (shuffled 0) |
| Unclassified | **16,062** | **0.5715** | 25,622 | 0.8283 | 0.69× |
| **Attributed total** | **12,043** | **0.4285** | 5,312 | 0.1717 | 2.50× |

The shuffled denominator is 30,934 (all non-degenerate reconstructed rings); the matching control
denominator is 2,829. The attributed total is unchanged from phase 2R because
`cut remainder + containment artifact = 718 + 6,199 = 6,917`, the phase-2R cut count.

### Guard breakdown (the 6,917 phase-2R cut candidates)

| Outcome | Count | Share of 6,917 | Class |
|---|---:|---:|---|
| Pass two-way overlap | 2,340 | 0.3383 | — |
| Fail two-way overlap | 4,577 | 0.6617 | — |
| Pass boundary contact | 1,421 | 0.2054 | — |
| Fail boundary contact | 5,496 | 0.7946 | — |
| Pass both guards | **718** | **0.1038** | Cut remainder |
| Pass two-way only | 1,622 | 0.2345 | Containment artifact |
| Pass boundary only | 703 | 0.1016 | Containment artifact |
| Fail both guards | 3,874 | 0.5601 | Containment artifact |

The boundary-contact guard is the stronger discriminator (79.5% of old cut candidates fail it); the
two-way overlap guard fails 66.2%. Only 10.4% of the old cut bucket survives both guards.

### Recovery against phase 2R (same 28,105 denominator)

| Class | Phase 2R | Phase 2S | Delta |
|---|---:|---:|---:|
| Over-merge | 2,076 (0.0739) | 2,076 (0.0739) | 0 |
| Under-merge | 2,943 (0.1047) | 2,943 (0.1047) | 0 |
| Cut remainder | 6,917 (0.2461) | 718 (0.0255) | **−6,199** |
| Containment artifact | — | 6,199 (0.2206) | **+6,199** |
| Stage-2 alteration | 107 (0.0038) | 107 (0.0038) | 0 |
| Unclassified | 16,062 (0.5715) | 16,062 (0.5715) | 0 |

**Reclassification:** 6,199 of the 6,917 phase-2R cut remainders (89.6%) are containment artifacts.
The cut-remainder share falls from 24.61% to 2.55% (−22.06 percentage points). The unclassified
bucket is unchanged because the guards move rings into the new containment-artifact bucket, not into
unclassified.

### Concrete examples (from the real run)

| Class | Model | Ring | Corners R/P | Area R/P (yd²) | Ratio | Centroid dist (yd) | Detail |
|---|---|---:|---:|---|---:|---:|---|
| Containment artifact | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 0 | 4/6 | 1.5899 / 2308.9719 | 0.0007 | 12.8477 | candidates=5, coverage-r=1.00, coverage-p=0.00 |
| Containment artifact | same | 1 | 4/6 | 0.3004 / 2308.9719 | 0.0001 | 12.4135 | candidates=5, coverage-r=1.00, coverage-p=0.00 |
| Containment artifact | same | 2 | 4/6 | 7.4876 / 2308.9719 | 0.0032 | 22.5644 | candidates=3, coverage-r=1.00, coverage-p=0.00 |
| Cut remainder | same | 12 | 4/5 | 1.3720 / 8.4541 | 0.1623 | 10.4013 | candidates=7, coverage-r=0.93, coverage-p=0.15 |
| Cut remainder | `world/wmo/azeroth/buildings/duskwood_inn/duskwood_inn.wmo` | 41 | 6/4 | 10.1919 / 15.0524 | 0.6771 | 14.7273 | candidates=14, coverage-r=0.83, coverage-p=0.56 |
| Cut remainder | same | 106 | 4/4 | 1.7084 / 10.9227 | 0.1564 | 4.0689 | candidates=11, coverage-r=0.99, coverage-p=0.16 |
| Over-merge | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 20 | 4/4 | 39.5286 / 6.7610 | 5.8466 | 18.0743 | candidates=10, coverage-r=0.17, coverage-p=0.99 |
| Under-merge | `world/wmo/azeroth/buildings/duskwood_inn/duskwood_inn.wmo` | 60 | 3/3 | 7.2139 / 33.9804 | 0.2123 | 2.9911 | candidates=23, coverage-r=0.99, coverage-p=0.21 |
| Stage-2 | `world/wmo/azeroth/buildings/keepwall/wallpostruined01.wmo` | 24 | 4/4 | 7.3563 / 7.3594 | 0.9996 | 0.4181 | candidates=10, coverage-r=0.95, coverage-p=0.95 |

The phase-2R example (ring 0: 1.59 yd² inside 2,308.97 yd²) is now a containment artifact, which is
the intended correction. The surviving cut remainders are fragments with area ratios 0.16–0.68 and
`coverage-r` 0.83–0.99, i.e. the reconstructed ring is a substantial part of the PM4 ring and shares
its boundary.

## Controls

| Control | Denominator | Result | Verdict |
|---|---:|---|---|
| Matching rings (guard) | 2,829 | `match=2829`, every non-match bucket `0` (including containment-artifact) | `control-separates` |
| Shuffled-label pairing (seed 20261208) | 30,934 | `match=0`; over-merge 624, under-merge 1,112, cut 149, containment-artifact 3,427, stage-2 0, unclassified 25,622 | `control-separates` |

The matching control is a guard test: a ring that already matches at ±0.05 yd is returned as `Match`,
never forced into a non-match bucket. The shuffled control is the statistical control: every
attributed class has a higher real share than shuffled share (over-merge 3.66×, under-merge 2.91×,
cut 5.30×, containment artifact 1.99×). The cut-remainder separation improves from 2.13× in phase 2R
to 5.30× after the guards, which is the expected effect of removing the containment noise. The
containment-artifact class is only 1.99× the shuffled rate, so it is a real but weakly separated
residual, not a positive finding.

## Criterion → evidence

| Criterion | Denominator | Count | Share | Shuffled share | Real / shuffled | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `shape-audit-many-refined-over-merge` | 28,105 | 2,076 | **0.0739** | 0.0202 | 3.66× | `attributed` |
| `shape-audit-many-refined-under-merge` | 28,105 | 2,943 | **0.1047** | 0.0359 | 2.91× | `attributed-weak` |
| `shape-audit-many-refined-cut-remainder` | 28,105 | 718 | **0.0255** | 0.0048 | 5.30× | `attributed-weak` |
| `shape-audit-many-refined-containment-artifact` | 28,105 | 6,199 | **0.2206** | 0.1108 | 1.99× | `not-attributed` |
| `shape-audit-many-refined-stage2` | 28,105 | 107 | **0.0038** | 0.0000 | n/a | `not-separated` |
| `shape-audit-many-refined-unclassified` | 28,105 | 16,062 | **0.5715** | 0.8283 | 0.69× | `not-attributed` |
| `control-matching` | 2,829 | 2,829 match | 1.0000 | — | — | `control-separates` |
| `control-shuffled` | 30,934 | 0 match | 0.0000 | — | — | `control-separates` |
| `cut-reclassification` | 6,917 phase-2R cut | 6,199 | **0.8962** | — | — | `reclassified` |

## Interpretation — what the guards changed

- **The cut-remainder class was 89.6% containment artifact.** The phase-2R 24.61% cut share was
  dominated by tiny reconstructed rings wholly inside very large PM4 rings. The guards move 6,199 of
  the 6,917 old cut rings into the new containment-artifact bucket, leaving 718 genuine cut
  remainders (2.55%).
- **The boundary-contact guard is the stronger test.** 79.5% of old cut candidates have no
  reconstructed corner on the PM4 boundary; 66.2% fail the two-way area-ratio guard. Only 10.4% pass
  both. A genuine cut fragment keeps the original boundary corners, so this is the expected
  discriminator.
- **The surviving cut remainders are better separated.** The real/shuffled ratio rises from 2.13× to
  5.30×, and the examples are plausible fragments (area ratio 0.16–0.68, `coverage-r` 0.83–0.99).
- **The other classes are unchanged.** Over-merge, under-merge, stage-2 and unclassified counts are
  identical to phase 2R, so the refinement is confined to the cut branch as required.
- **The containment-artifact bucket is a residual, not a finding.** At 22.06% it is the second-largest
  class, but it is only 1.99× the shuffled rate. It is reported honestly as a selection/shape
  mismatch, not as evidence of a stage-1 cut.
- **The dominant outcome is still unclassified (57.15%).** The guards do not close the gap; they only
  make the cut number honest.

## Limitations (explicit)

1. **The fixture is 92 single-placement models, not the whole corpus.** The full-corpus phase-2N rate
   (0.0098) is not directly comparable.
2. **The guards are documented thresholds, not fitted constants.** The 0.1 area ratio and the 0.05 yd
   boundary tolerance are choices; a different threshold changes the cut/containment split.
3. **The boundary-contact test is corner-based.** A reconstructed ring could touch the PM4 boundary
   at a single incidental corner while being mostly interior; the two-way guard is the backstop, but
   neither guard is a proof of a cut.
4. **The guard counters are per ring, not per candidate.** A ring passes a guard when any one-way
   candidate passes it; the class requires a single candidate to pass both. The "pass two-way only"
   and "pass boundary only" rows are therefore not additive to the class counts by construction.
5. **The reverse one-way branch is also guarded.** A reconstructed ring that fully contains a PM4 ring
   (`coverage(P) >= 0.8`, `coverage(R) < 0.8`) usually fails the boundary-contact test and becomes a
   containment artifact. This is a deliberate conservative choice; it is not a claim that every such
   ring is a selection mismatch.
6. **Union coverage is still a capped sum, not a true polygon union.** Unchanged from phase 2R.
7. **The shuffled control is a model relabel, not a ring relabel.** It separates the classes but
   cannot separate stage-2 (shuffled 0).
8. **The matching control is a guard test.** Its non-match buckets are zero by construction.
9. **Per-model stage-1 columns still display 0.** Pre-existing phase-2M limitation; only the aggregate
   line is authoritative.
10. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
    tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json` (`specs/279-decode-pm4-format/evidence/research-manifest.json`): **not
  changed.** It already contains the `stage1-reconstruct` row (command `stage1-reconstruct`, added in
  phase 2L). This phase extends the same probe with a new flag and diagnostics; it is not a new probe,
  so no new row is warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed.** No criterion resolved a registered Q-row.
- `tasks.md`: **not changed.** The owning spec has no phase-2S task row, so no `[x]` is marked.

## Next bounded step (operator-owned)

The unclassified bucket (57.15%) remains the target, and the containment-artifact bucket (22.06%) is
now a named residual. The next bounded step is a **pair-level diagnostic on the containment-artifact
rings only**: for each, report the best two-way overlap, the corner-count delta, and whether the
reconstructed ring's corner set is a subset of the PM4 ring's corner set. That separates "tiny
fragment of a large PM4 ring" (selection gap) from "same corner set, different scale" (shape gap)
without adding new classes. No operator-owned run was executed here.
