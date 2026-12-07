# Phase 2R — stage-1 many-to-many ring-set alignment (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **The unclassified bucket is only modestly reduced.** Replacing the phase-2Q
nearest-centroid pairing with a many-to-many XY area-overlap alignment moves the 28,105 non-matching
exact-rule rings to **over-merge 2,076 (7.39%)**, **under-merge 2,943 (10.47%)**, **cut remainder
6,917 (24.61%)**, **stage-2 alteration 107 (0.38%)** and **unclassified 16,062 (57.15%)**. The
unclassified bucket falls from 18,238 (64.89%) to 16,062 (57.15%): **2,176 rings recovered, 11.93% of
the former unclassified bucket, 7.74 percentage points**. Most of that movement lands in
**cut remainder**, which is inflated by one-way containment in very large PM4 rings; stage-2
collapses from 2,516 to 107 for the same reason. The question remains `partially-answered`; no
Supported/Refuted verdict is claimed.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the slice was bounded to one new alignment file, two probe/diagnostics files, one test
file, one CLI support file and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L–2Q): for WMO models where source files ARE available,
do stage-1 reconstructed model-space rings match PM4 rings mapped back to model coordinates at a rate
materially above a shuffled/negative control?

Phase 2Q left 64.89% of the non-matching rings unclassified under nearest-centroid pairing. This
phase is the bounded many-to-many alignment that phase 2Q named as the next step. Authority is Titi's
PM4.md (fetched 2026-12-07, delta receipt
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md)); the alignment is a local
diagnostic, not a new authority.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1RingSetAlignment.cs` | **new** — `Pm4Stage1RingSetAlignment` record, `RingSetCoverageThreshold = 0.8`, `BuildRingSetAlignment`, `ClassifyRingSet`, `FindCutCandidate`, `FindStage2Candidate`, Sutherland–Hodgman `ConvexIntersectionAreaXY`, and a uniform `RingGrid` XY spatial index. 570 lines. Kept separate from the phase-2Q audit so both files stay under the ~2,000-line cap; same `partial` probe class. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionDiagnostics.cs` | **modified** — `Pm4Stage1FixtureDiagnostics` gains `RingSetAlignment`; `BuildFixtureDiagnostics` gains a `ringSetAlignment` parameter and passes it through. Existing output shape unchanged. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — `Analyze` and `AnalyzeDirectory` gain `ringSetAlignment`; `AnalyzeDirectory` gains `shapeAuditMany` and calls `BuildRingSetAlignment` when set. No production matching or rendering path changed. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 7 new focused tests: over-merge (one R = union of 2 P), under-merge (one P = union of 2 R), cut remainder (subset), stage-2 (same count, shifted), unclassified (partial overlap), matching control, shuffled control. 54 tests total. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — `--shape-audit-many` flag; four `diagnostics: shape-audit-many ...` lines plus bounded examples; usage line updated. |
| `specs/279-decode-pm4-format/evidence/phase-2r-stage1-ring-set-alignment-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,670, the probe). Core libraries remain UI-free. No UI, About-box,
Special-Thanks, menu or viewer-service change of any kind. No production rendering or matching
behavior changed. Nothing was staged or committed.

## Classifier (many-to-many operational definitions)

For each non-matching reconstructed ring `R` (matching rings are excluded and used only as a guard),
every PM4 ring `P` whose XY bounding box overlaps `R` is fetched from a uniform XY grid in model
coordinates. For each candidate pair the convex XY intersection is clipped with Sutherland–Hodgman
(the rings are convex by construction) and two coverages are measured:

- `coverage(R) = |area(R ∩ P)| / |area(R)|`
- `coverage(P) = |area(P ∩ R)| / |area(P)|`

`RingSetCoverageThreshold = 0.8`. Precedence is over-merge, under-merge, cut remainder, stage-2,
unclassified.

| Class | Operational rule |
|---|---|
| Over-merge | `>= 2` candidate PM4 rings each with `coverage(P_i) >= 0.8`, **and** the union coverage `coverage(R) >= 0.8`. Union coverage is approximated by the capped sum of pairwise `coverage(R)` values (PM4 rings are near-disjoint). |
| Under-merge | A single PM4 ring `P` has `>= 2` reconstructed rings each with `coverage(R_i) >= 0.8`, **and** the union `coverage(P) >= 0.8` (capped sum of pairwise `coverage(P)`). Every contributing `R_i` is labelled under-merge. |
| Cut remainder | `coverage(R) >= 0.8` with `coverage(P) < 0.8`, **or** `coverage(P) >= 0.8` with `coverage(R) < 0.8` (one ring is a strict subset of the other). |
| Stage-2 alteration | `R.Count == P.Count` and both coverages `>= 0.8`, but the pair is not a near match (so corners differ beyond the ±0.05 yd tolerance). |
| Unclassified | Anything else. Reported with its count; never forced into another bucket. |
| Match | `R` matches `P` at the near tolerance. Control-only outcome; the main audit classifies only non-matching rings. |

The 0.8 threshold and the capped-sum union approximation are documented choices, not fitted
constants. The threshold is a single parameter for all classes.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`; the real run redirects to a repo-local
file under `wow-viewer/output/tmp/`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug -t:Rebuild` | 0 | `Build succeeded.` / `607 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files). A prior incremental build reported 18 warnings / 0 errors; the tool DLL from an earlier session predated `Pm4Stage1RingSetAlignment.cs`, so the full rebuild is the authoritative binary. |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 54, Skipped: 0, Total: 54, Duration: 142 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data" --single-placement --face-rule exact --shape-audit-many` | 0 | full output `wow-viewer/output/tmp/pm4-stage1-phase2r-ring-set-alignment.txt` |
| 4 | `git status --short -- <named files>` | 0 | four modified code files plus the new `Pm4Stage1RingSetAlignment.cs`; no other file |
| 5 | `git status --short -- "*MpqArchiveCatalog.cs" "*IArchiveReader.cs" "*AlphaWdtWriter.cs" "*WorldScene.cs" "*ViewerApp.cs" "wow-viewer/src/viewer/"` | 0 | empty (no frozen reader, no god-class, no UI file) |

## Real corpus output (exact arm, cut ON, 92 single-placement models)

```
mode: cut=on single-placement-only=true face-rule=Exact fit-transform=false
stage1: triangles-in=60904 groups-in=261 after-merge=32367 after-cut=31431 step-groups-removed=5
rings: reconstructed=31150 pm4-compared=34453 exact=1623 near=2829 unmerged-baseline=1318
diagnostics: shape-audit-many models=92 non-matching=28105 matching=2829 over-merge=2076 under-merge=2943 cut-remainder=6917 stage2=107 unclassified=16062
diagnostics: shape-audit-many shares over-merge=0.0739 under-merge=0.1047 cut-remainder=0.2461 stage2=0.0038 unclassified=0.5715
diagnostics: shape-audit-many control-matching match=2829 over-merge=0 under-merge=0 cut-remainder=0 stage2=0 unclassified=0
diagnostics: shape-audit-many control-shuffled rings=30934 match=0 over-merge=624 under-merge=1112 cut-remainder=3576 stage2=0 unclassified=25622
```

The phase-2P/2Q aggregate numbers reproduce exactly: 60,904 exact-rule faces, 30,934 non-degenerate
reconstructed rings, 34,453 PM4 rings, 2,829 near matches (0.0915), 1,623 exact (0.0525), 1,318
unmerged baseline (0.0426). The many-to-many audit adds only the new lines. Class counts sum to the
denominator: `2076 + 2943 + 6917 + 107 + 16062 = 28105`.

### Class counts and shares (denominator = 28,105 non-matching rings)

| Class | Count | Share | Shuffled count | Shuffled share | Real / shuffled |
|---|---:|---:|---:|---:|---:|
| Over-merge | **2,076** | **0.0739** | 624 | 0.0202 | **3.66×** |
| Under-merge | **2,943** | **0.1047** | 1,112 | 0.0359 | **2.91×** |
| Cut remainder | **6,917** | **0.2461** | 3,576 | 0.1156 | **2.13×** |
| Stage-2 alteration | **107** | **0.0038** | 0 | 0.0000 | n/a (shuffled 0) |
| Unclassified | **16,062** | **0.5715** | 25,622 | 0.8283 | 0.69× |
| **Attributed total** | **12,043** | **0.4285** | 5,312 | 0.1717 | 2.50× |

The shuffled denominator is 30,934 (all non-degenerate reconstructed rings); the matching control
denominator is 2,829.

### Recovery against phase 2Q (same 28,105 denominator)

| Class | Phase 2Q | Phase 2R | Delta |
|---|---:|---:|---:|
| Over-merge | 3,998 (0.1423) | 2,076 (0.0739) | −1,922 |
| Under-merge | 3,087 (0.1098) | 2,943 (0.1047) | −144 |
| Cut remainder | 266 (0.0095) | 6,917 (0.2461) | **+6,651** |
| Stage-2 alteration | 2,516 (0.0895) | 107 (0.0038) | −2,409 |
| Unclassified | 18,238 (0.6489) | 16,062 (0.5715) | **−2,176** |
| Attributed total | 9,867 (0.3511) | 12,043 (0.4285) | +2,176 |

**Recovery:** 2,176 of the former 18,238 unclassified rings are now attributed = **11.93%** of the
former unclassified bucket, or **7.74 percentage points** of the denominator. The net attributed
gain equals the unclassified loss exactly, but it is concentrated in cut remainder (+6,651), which
also absorbs 2,409 former stage-2 rings and part of the former over-merge count. The unclassified
bucket is still the largest single outcome (57.15%).

### Concrete examples (from the real run)

| Class | Model | Ring | Corners R/P | Area R/P (yd²) | Ratio | Centroid dist (yd) | Detail |
|---|---|---:|---:|---|---:|---:|---|
| Over-merge | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 20 | 4/4 | 39.5286 / 6.7610 | 5.8466 | 18.0743 | candidates=10, coverage-r=0.17, coverage-p=0.99 |
| Over-merge | same | 22 | 3/4 | 39.2467 / 0.1842 | 213.0078 | 6.1016 | candidates=22, coverage-r=0.00, coverage-p=1.00 |
| Under-merge | `world/wmo/azeroth/buildings/duskwood_inn/duskwood_inn.wmo` | 60 | 3/3 | 7.2139 / 33.9804 | 0.2123 | 2.9911 | candidates=23, coverage-r=0.99, coverage-p=0.21 |
| Under-merge | same | 63 | 3/3 | 7.1673 / 33.9804 | 0.2109 | 4.5252 | candidates=17, coverage-r=0.82, coverage-p=0.17 |
| Cut remainder | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 0 | 4/6 | 1.5899 / 2308.9719 | 0.0007 | 12.8477 | candidates=5, coverage-r=1.00, coverage-p=0.00 |
| Cut remainder | same | 1 | 4/6 | 0.3004 / 2308.9719 | 0.0001 | 12.4135 | candidates=5, coverage-r=1.00, coverage-p=0.00 |
| Stage-2 | `world/wmo/azeroth/buildings/keepwall/wallpostruined01.wmo` | 24 | 4/4 | 7.3563 / 7.3594 | 0.9996 | 0.4181 | candidates=10, coverage-r=0.95, coverage-p=0.95 |
| Unclassified | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 9 | 5/4 | 18.2015 / 2.1719 | 8.3804 | 9.2758 | candidates=16, coverage-r=0.08, coverage-p=0.70 |

The representative pair shown for over-merge is the candidate with the largest `coverage(P)`, not the
aggregate union; the class is decided by `>= 2` PM4 rings at `coverage(P) >= 0.8` plus the capped-sum
`coverage(R) >= 0.8`, so a representative `coverage-r` below 0.8 (ring 20: 0.17) is expected.

## Controls

| Control | Denominator | Result | Verdict |
|---|---:|---|---|
| Matching rings (guard) | 2,829 | `match=2829`, every non-match bucket `0` | `control-separates` |
| Shuffled-label pairing (seed 20261208) | 30,934 | `match=0`; over-merge 624, under-merge 1,112, cut 3,576, stage-2 0, unclassified 25,622 | `control-separates` |

The matching control is a guard test: a ring that already matches at ±0.05 yd is returned as
`Match`, never forced into a non-match bucket. The shuffled control is the statistical control: every
attributed class has a higher real share than shuffled share (over-merge 3.66×, under-merge 2.91×,
cut 2.13×), so the alignment is not merely reproducing the pairing structure. The separation is
weakest for cut remainder (2.13×) and stage-2 cannot be separated because the shuffled count is 0
(the 107 real stage-2 rings are all same-count, two-way ≥0.8 overlaps that the shuffled pairing does
not produce).

## Criterion → evidence

| Criterion | Denominator | Count | Share | Shuffled share | Real / shuffled | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `shape-audit-many-over-merge` | 28,105 | 2,076 | **0.0739** | 0.0202 | 3.66× | `attributed` |
| `shape-audit-many-under-merge` | 28,105 | 2,943 | **0.1047** | 0.0359 | 2.91× | `attributed-weak` |
| `shape-audit-many-cut-remainder` | 28,105 | 6,917 | **0.2461** | 0.1156 | 2.13× | `attributed-weak` |
| `shape-audit-many-stage2` | 28,105 | 107 | **0.0038** | 0.0000 | n/a | `not-separated` |
| `shape-audit-many-unclassified` | 28,105 | 16,062 | **0.5715** | 0.8283 | 0.69× | `not-attributed` |
| `control-matching` | 2,829 | 2,829 match | 1.0000 | — | — | `control-separates` |
| `control-shuffled` | 30,934 | 0 match | 0.0000 | — | — | `control-separates` |
| `recovery-vs-2q` | 18,238 former unclassified | 2,176 | **0.1193** | — | — | `partial` |

## Interpretation — what the many-to-many alignment changed

- **Unclassified fell only 7.74 pp (18,238 → 16,062).** The many-to-many alignment recovers 11.93%
  of the former unclassified bucket, not the majority. The bucket is still the single largest
  outcome at 57.15%.
- **Cut remainder is now the second-largest class (24.61%) and the main destination of the
  recovered rings.** The representative examples are reconstructed rings fully inside a very large
  PM4 ring (ring 0: 1.59 yd² inside 2,308.97 yd², `coverage-r=1.00`, `coverage-p=0.00`). By the task's
  literal definition ("R is a strict subset of one PM4 ring") these are cut remainders, and they are
  2.13× the shuffled rate, but the bucket is inflated by one-way containment in large PM4 rings and
  should not be read as 6,917 genuine stage-1 cuts.
- **Stage-2 collapsed from 2,516 to 107.** Most phase-2Q stage-2 rings were same-count rings with
  near-equal area and a small shift; under the many-to-many two-way ≥0.8 rule they now have only
  one-way coverage and fall into cut remainder. Stage-2 is therefore not separated by this
  classifier (shuffled 0), and the 107 survivors are the cleanest float32-scale cases.
- **Over-merge fell from 3,998 to 2,076 but remains the best-separated attributed class (3.66×).**
  The examples are large reconstructed rings that contain or cover several small PM4 rings, which is
  the intended over-merge signature.
- **Under-merge is stable (3,087 → 2,943) and still weakly separated (2.91×).** The examples are
  fragments mostly inside a larger PM4 ring that share it with other fragments; the union-coverage
  guard keeps the class honest.
- **The dominant outcome is still unclassified (57.15%).** The alignment does not close the gap.
  Most of the residual is still shape/selection that neither the one-to-one nor the many-to-many
  coverage test captures.

## Limitations (explicit)

1. **The fixture is 92 single-placement models, not the whole corpus.** The full-corpus phase-2N rate
   (0.0098) is not directly comparable.
2. **Union coverage is a capped sum, not a true polygon union.** `coverage(R)` for over-merge and
   `coverage(P)` for under-merge are approximated by the capped sum of pairwise intersections. PM4
   rings are near-disjoint, so the approximation is close, but overlapping PM4 rings could
   over-count.
3. **Cut remainder is inflated by one-way containment in large PM4 rings.** The literal definition
   labels any reconstructed ring fully inside a much larger PM4 ring as cut remainder. The examples
   show a 1.59 yd² ring inside a 2,308.97 yd² ring; this is a selection/shape mismatch, not
   necessarily a stage-1 cut. The 24.61% share should be read with that caveat.
4. **The 0.8 coverage threshold is a documented choice, not a fitted constant.** A different
   threshold changes the split, especially at the cut/under-merge boundary.
5. **`FindCutCandidate` returns the first candidate with one-way coverage ≥ 0.8.** It does not prefer
   the largest or the nearest one-way relation, so the representative example can be an incidental
   bounding-box neighbour. The class count is not affected (any qualifying candidate yields cut), but
   the example's PM4 ring may be the wrong one.
6. **The shuffled control is a model relabel, not a ring relabel.** It pairs each model with another
   model's PM4 rings. It separates over-merge, under-merge and cut, but it cannot separate stage-2
   (shuffled 0).
7. **The matching control is a guard test.** It returns `Match` for rings that already match, so its
   non-match buckets are zero by construction. The shuffled control is the statistical control.
8. **The cut is still a bounded approximation.** For a convex cutter, the floor is clipped by each
   cutter edge half-plane that excludes the cutter interior and the largest-area convex remainder is
   kept; multi-piece remainders are reported as one ring.
9. **Per-model stage-1 columns still display 0.** Pre-existing phase-2M limitation: the per-model
   rows are built through the pre-built-ring path, which does not populate
   `TrianglesIn`/`PolygonsAfterMerge`/`PolygonsAfterCut`. Only the aggregate line is authoritative.
10. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic
    unit tests prove arithmetic and wiring only (§9.2).
11. **The authoritative run required a clean rebuild.** An incremental build left the tool DLL older
    than `Pm4Stage1RingSetAlignment.cs`; that stale DLL also printed the phase-2Q one-to-one
    `shape-audit` block. After `-t:Rebuild`, only `shape-audit-many` prints. The many-to-many class
    counts were identical before and after the rebuild; only the stray one-to-one print changed.

## Register and manifest

- `research-manifest.json` (`specs/279-decode-pm4-format/evidence/research-manifest.json`): **not
  changed.** It already contains the `stage1-reconstruct` row (command `stage1-reconstruct`, added in
  phase 2L). This phase extends the same probe with a new flag and diagnostics; it is not a new
  probe, so no new row is warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed.** No criterion resolved a registered Q-row.
- `tasks.md`: **not changed.** The owning spec has no phase-2Q/2R task row, so no `[x]` is marked.

## Next bounded step (operator-owned)

The unclassified bucket (57.15%) remains the target. The next bounded step is a **pair-level
diagnostic on the unclassified rings only**, now using the many-to-many candidate set: for each
unclassified ring, report the best two-way overlap, the corner-count delta, and whether any
candidate PM4 ring shares the ring's corner set. That separates "no overlapping PM4 ring" (genuine
selection gap) from "overlapping but different shape" (genuine shape gap) without adding new classes.
A separate, equally bounded check is to re-run the cut-remainder bucket with a **minimum PM4 area
ratio** guard so the large-PM4 containment effect is reported separately from true cuts. No
operator-owned run was executed here.
