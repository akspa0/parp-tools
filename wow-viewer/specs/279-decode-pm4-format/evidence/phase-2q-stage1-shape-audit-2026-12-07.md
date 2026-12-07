# Phase 2Q — stage-1 matched-pair shape audit (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **The remaining 91% gap is only partly attributable.** On the exact-rule
single-placement fixture (92 models, 30,934 non-degenerate reconstructed rings, 2,829 near matches),
the 28,105 non-matching rings classify as **over-merge 3,998 (14.23%)**, **under-merge 3,087
(10.98%)**, **cut remainder 266 (0.95%)**, **stage-2 alteration 2,516 (8.95%)** and **unclassified
18,238 (64.89%)**. All four attributed classes are separated by the shuffled-label control (real
share > shuffled share), but the largest single outcome is unclassified, so the classifier does
**not** close the gap. The dominant *attributed* cause is **over-merge** (14.23%, 2.80× the shuffled
rate); cut remainder is negligible (0.95%). The question remains `partially-answered`; no
Supported/Refuted verdict is claimed.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the slice was bounded to one new classifier file, one diagnostics file, one probe file,
one test file, one CLI support file and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L–2P): for WMO models where source files ARE available,
do stage-1 reconstructed model-space rings match PM4 rings mapped back to model coordinates at a
rate materially above a shuffled/negative control?

Phase 2P corrected the source-face rule (collidable `0x08 OR (0x20 AND NOT 0x04)` AND unit normal
z >= 0.6) and ruled out a rigid per-model transform. It left the residual gap attributed to "shape
and selection (merge/cut/stage-2)". This phase is the bounded matched-pair shape audit that phase 2P
named as the next step. Authority is Titi's PM4.md (fetched 2026-12-07, delta receipt
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md)); the classifier is a local
diagnostic, not a new authority.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ShapeAudit.cs` | **new** — `Pm4Stage1ShapeClass` (Match, OverMerge, UnderMerge, CutRemainder, Stage2Alteration, Unclassified), `Pm4Stage1ShapeClassCounts`, `Pm4Stage1ShapeExample`, `Pm4Stage1ShapeAudit`; `ClassifyRingShape`, `BuildShapeAudit`, nearest-centroid pairing, XY point-in-polygon, boundary distance, coverage and containment helpers. 468 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionDiagnostics.cs` | **modified** — `Pm4Stage1FixtureDiagnostics` gains `ShapeAudit`; `BuildFixtureDiagnostics` gains a `shapeAudit` parameter and passes it through. Existing output shape unchanged. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — `Analyze` gains `shapeAudit`; `AnalyzeDirectory` gains `shapeAudit` and calls `BuildShapeAudit` when set. No production matching or rendering path changed. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 9 new focused tests: over-merge by containment, over-merge by coverage, under-merge, cut remainder, stage-2, unclassified, matching control, shuffled control, and an in-model over-merge count. 47 tests total. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — `--shape-audit` flag; four `diagnostics: shape-audit ...` lines plus bounded examples; `Share` helper; usage line updated. The `mode:` line was intentionally left unchanged. |
| `specs/279-decode-pm4-format/evidence/phase-2q-stage1-shape-audit-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,666, the probe). Core libraries remain UI-free. No UI, About-box,
Special-Thanks, menu or viewer-service change of any kind. No production rendering or matching
behavior changed. Nothing was staged or committed.

## Classifier (operational definitions)

For each non-matching reconstructed ring `R`, the nearest PM4 ring `P` by centroid is found in model
coordinates. `ratio = |area(R)| / |area(P)|`; `ShapeAreaRatioThreshold = 1.5`; boundary/containment
tolerance is the near tolerance (0.05 yd). Precedence is over-merge, under-merge, cut remainder,
stage-2, unclassified.

| Class | Operational rule |
|---|---|
| Over-merge | `(ratio >= 1.5 AND every P corner is inside R or within 0.05 yd of R's boundary)` **OR** `(R covers >= 2 PM4 centroids AND ratio >= 1.0)`. |
| Under-merge | `ratio <= 1/1.5` AND `>= 2` non-matching reconstructed rings share `P` as nearest AND `R`'s centroid lies inside `P` (or within 0.05 yd of its boundary). |
| Cut remainder | `ratio <= 1/1.5` AND `>= 50%` of `R`'s corners lie within 0.05 yd of `P`'s boundary. |
| Stage-2 alteration | `R.Count == P.Count` AND `ratio` within `1/1.5 .. 1.5` AND centroid distance `<= 5.0 yd` AND not explained by the classes above. |
| Unclassified | Anything else. Reported with its count; never forced into another bucket. |
| Match | `R` matches `P` at the near tolerance. Control-only outcome; the main audit classifies only non-matching rings. |

The guards (`ratio >= 1.0` for coverage, centroid-inside for under-merge, area/co-location for
stage-2) are interpretations of the phase-2P wording, not fitted constants. They were added because
the unguarded classifier failed its own shuffled control (see "Classifier refinement" below).

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`; the real run redirects to a repo-local
file under `wow-viewer/output/tmp/`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `567 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files). |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 47, Skipped: 0, Total: 47, Duration: 141 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data" --single-placement --face-rule exact --shape-audit` | 0 | full output `wow-viewer/output/tmp/pm4-stage1-phase2q-shape-audit.txt` |
| 4 | `git status --short -- <named files>` | 0 | four modified code files plus the new `Pm4Stage1ShapeAudit.cs`; no frozen/god-class/UI file |
| 5 | `git status --short -- <frozen and UI files>` | 0 | empty (no `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs`, `src/viewer/`) |

## Real corpus output (exact arm, cut ON, 92 single-placement models)

```
mode: cut=on single-placement-only=true face-rule=Exact fit-transform=false
stage1: triangles-in=60904 groups-in=261 after-merge=32367 after-cut=31431 step-groups-removed=5
rings: reconstructed=31150 pm4-compared=34453 exact=1623 near=2829 unmerged-baseline=1318
diagnostics: fixture single-placement-models=92 models-compared=92 reconstructed-rings=30934 pm4-rings=34453
diagnostics: shape-audit models=92 non-matching=28105 matching=2829 over-merge=3998 under-merge=3087 cut-remainder=266 stage2=2516 unclassified=18238
diagnostics: shape-audit shares over-merge=0.1423 under-merge=0.1098 cut-remainder=0.0095 stage2=0.0895 unclassified=0.6489
diagnostics: shape-audit control-matching match=2829 over-merge=0 under-merge=0 cut-remainder=0 stage2=0 unclassified=0
diagnostics: shape-audit control-shuffled rings=30934 match=0 over-merge=1573 under-merge=1447 cut-remainder=8 stage2=181 unclassified=27725
```

The phase-2P aggregate numbers reproduce exactly: 60,904 exact-rule faces, 30,934 non-degenerate
reconstructed rings, 34,453 PM4 rings, 2,829 near matches (0.0915), 1,623 exact (0.0525), 1,318
unmerged baseline (0.0426). The shape audit adds only the new lines.

### Class counts and shares (denominator = 28,105 non-matching rings)

| Class | Count | Share | Shuffled count | Shuffled share | Real / shuffled |
|---|---:|---:|---:|---:|---:|
| Over-merge | **3,998** | **0.1423** | 1,573 | 0.0508 | **2.80×** |
| Under-merge | **3,087** | **0.1098** | 1,447 | 0.0468 | **2.35×** |
| Cut remainder | **266** | **0.0095** | 8 | 0.0003 | **36.6×** |
| Stage-2 alteration | **2,516** | **0.0895** | 181 | 0.0059 | **15.3×** |
| Unclassified | **18,238** | **0.6489** | 27,725 | 0.8962 | 0.72× |
| **Attributed total** | **9,867** | **0.3511** | 3,209 | 0.1037 | 3.39× |

The shuffled denominator is 30,934 (all non-degenerate reconstructed rings); the matching control
denominator is 2,829.

### Concrete examples (from the real run)

| Class | Model | Ring | Corners R/P | Area R/P (yd²) | Ratio | Centroid dist (yd) | Detail |
|---|---|---:|---:|---|---:|---:|---|
| Over-merge | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 9 | 5/5 | 18.2015 / 8.4541 | 2.1530 | 4.3053 | covered=3, boundary=0.20 |
| Over-merge | same | 17 | 3/3 | 39.2466 / 37.3123 | 1.0518 | 3.5520 | covered=2 |
| Under-merge | same | 0 | 4/4 | 1.5899 / 6.1423 | 0.2588 | 3.2499 | centroid inside P, shared>=2 |
| Under-merge | same | 1 | 4/4 | 0.3004 / 6.1423 | 0.0489 | 1.3859 | centroid inside P, shared>=2 |
| Cut remainder | `world/wmo/azeroth/buildings/guardtower/guardtower_destroyed_construction.wmo` | 49 | 4/5 | 9.6409 / 21.3371 | 0.4518 | 1.7085 | boundary=0.50 |
| Cut remainder | `world/wmo/azeroth/buildings/redridge_stable/redridge_stable.wmo` | 90 | 3/4 | 0.0059 / 0.4223 | 0.0139 | 0.3966 | boundary=0.67 |
| Stage-2 | `world/wmo/azeroth/buildings/duskwood_barn/duskwood_barn_closed.wmo` | 21 | 4/4 | 40.3163 / 40.3099 | 1.0002 | 0.0052 | float32-scale shift |
| Stage-2 | same | 22 | 3/3 | 39.2467 / 39.2487 | 0.9999 | 2.0988 | covered=8, shifted 2.1 yd |
| Unclassified | same | 4 | 4/4 | 7.4876 / 1.3740 | 5.4496 | 4.0760 | ratio too large for stage-2, not contained |

## Controls

| Control | Denominator | Result | Verdict |
|---|---:|---|---|
| Matching rings (guard) | 2,829 | `match=2829`, every non-match bucket `0` | `control-separates` |
| Shuffled-label pairing (seed 20261208) | 30,934 | `match=0`; over-merge 1,573, under-merge 1,447, cut 8, stage-2 181, unclassified 27,725 | `control-separates` |

The matching control is a guard test: a ring that already matches at ±0.05 yd is returned as
`Match`, never forced into a non-match bucket. The shuffled control is the statistical control: every
attributed class has a higher real share than shuffled share, so the classifier is not merely
reproducing the pairing structure. The separation is weakest for under-merge (2.35×) and strongest
for cut remainder (36.6×).

## Classifier refinement (why the final numbers differ from the first run)

The first run used the phase-2P wording literally (nearest-centroid pairing, `>= 2` sharing, same
corner count) and produced **under-merge 10,129 (36.04%)** and **stage-2 6,587 (23.44%)**. Its own
shuffled control produced **more** under-merge (13,058) and comparable stage-2 (6,316), so those two
buckets were not separated and could not be attributed. Two guards were added, in two steps:

| Run | Over-merge | Under-merge | Cut | Stage-2 | Unclassified | Shuffled under-merge | Shuffled stage-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 — literal wording | 5,869 | 10,129 | 200 | 6,587 | 5,320 | 13,058 | 6,316 |
| 2 — + centroid-inside (under-merge), + co-location (stage-2) | 5,869 | 2,640 | 227 | 4,370 | 14,999 | 1,329 | 886 |
| 3 — + coverage area guard (over-merge), + area guard (stage-2) | **3,998** | **3,087** | **266** | **2,516** | **18,238** | **1,447** | **181** |

Run 1 is reported here because it is the honest baseline: the literal wording over-counts
under-merge and stage-2. Runs 2 and 3 are the guarded classifier; run 3 is the receipted result. The
guards move rings into unclassified, not into another attributed class, which is the conservative
direction.

## Criterion → evidence

| Criterion | Denominator | Count | Share | Shuffled share | Real / shuffled | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `shape-audit-over-merge` | 28,105 | 3,998 | **0.1423** | 0.0508 | 2.80× | `attributed` |
| `shape-audit-under-merge` | 28,105 | 3,087 | **0.1098** | 0.0468 | 2.35× | `attributed-weak` |
| `shape-audit-cut-remainder` | 28,105 | 266 | **0.0095** | 0.0003 | 36.6× | `attributed-tiny` |
| `shape-audit-stage2` | 28,105 | 2,516 | **0.0895** | 0.0059 | 15.3× | `attributed` |
| `shape-audit-unclassified` | 28,105 | 18,238 | **0.6489** | 0.8962 | 0.72× | `not-attributed` |
| `control-matching` | 2,829 | 2,829 match | 1.0000 | — | — | `control-separates` |
| `control-shuffled` | 30,934 | 0 match | 0.0000 | — | — | `control-separates` |

## Interpretation — which cause dominates

- **Over-merge is the largest attributed cause (14.23%).** It is 2.80× the shuffled rate and the
  examples are plausible: a reconstructed ring that is larger than the nearest PM4 ring and contains
  it, or a ring that covers two or more PM4 centroids and is at least as large as the nearest one.
- **Under-merge is second (10.98%) but weaker (2.35×).** The examples are fragments whose centroid
  lies inside a larger PM4 ring and which share that ring with at least one other fragment. The
  class is real but the separation is the weakest of the four.
- **Stage-2 alteration is third (8.95%) and well separated (15.3×).** The examples are same-corner
  rings with near-equal area and a small centroid shift (0.005–3 yd), consistent with float32
  placement or a local clip.
- **Cut remainder is negligible (0.95%).** It is strongly separated (36.6×) but too small to be the
  dominant cause. This is consistent with phase 2O, which already ruled the cut out as the primary
  cause.
- **The dominant outcome is unclassified (64.89%).** The classifier does not close the gap. The
  remaining two-thirds of the non-matching rings are not explained by the four classes; they are
  reported as unclassified rather than forced. The gap is therefore **partly** attributed: over-merge
  is the largest single cause, but most of the residual is still shape/selection that this classifier
  does not capture.

## Limitations (explicit)

1. **The fixture is 92 single-placement models, not the whole corpus.** The full-corpus phase-2N rate
   (0.0098) is not directly comparable.
2. **The classifier is a local diagnostic, not an authority.** The thresholds (1.5 area ratio, 0.5
   boundary fraction, 5 yd stage-2 co-location) are documented choices, not fitted constants. A
   different threshold changes the split.
3. **Nearest-centroid pairing is coarse.** A reconstructed ring can be nearest to a PM4 ring it does
   not belong to. The guards reduce this, but they do not eliminate it; the unclassified bucket is
   the honest residual.
4. **The shuffled control is a model relabel, not a ring relabel.** It pairs each model with another
   model's PM4 rings. It separates all four classes, but it is not a perfect null for the
   nearest-centroid pairing structure.
5. **The matching control is a guard test.** It returns `Match` for rings that already match, so its
   non-match buckets are zero by construction. It proves the guard, not the classifier's statistical
   specificity; the shuffled control is the statistical control.
6. **The cut is still a bounded approximation.** For a convex cutter, the floor is clipped by each
   cutter edge half-plane that excludes the cutter interior and the largest-area convex remainder is
   kept; multi-piece remainders are reported as one ring.
7. **Per-model stage-1 columns still display 0.** Pre-existing phase-2M limitation: the per-model
   rows are built through the pre-built-ring path, which does not populate
   `TrianglesIn`/`PolygonsAfterMerge`/`PolygonsAfterCut`. Only the aggregate line is authoritative.
8. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
   tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json` (`specs/279-decode-pm4-format/evidence/research-manifest.json`): **not
  changed.** It already contains the `stage1-reconstruct` row added in phase 2L. This phase extends
  the same probe with a new flag and diagnostics; it is not a new probe, so no new row is warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed.** No criterion resolved a registered Q-row.
- `tasks.md`: **not changed.** The owning spec has no phase-2Q task row, so no `[x]` is marked.

## Next bounded step (operator-owned)

The unclassified bucket (64.89%) is the next target. The bounded next step is a **pair-level
diagnostic on the unclassified rings only**: for each unclassified ring, report the nearest PM4
ring's corner count, area ratio, centroid distance, and whether the ring is a subset of a PM4 ring's
corner set. That separates "wrong nearest PM4 ring" from "genuinely different shape" without adding
new classes. No operator-owned run was executed here.
