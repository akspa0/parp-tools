# Phase 2O — stage-1 controlled fixture: cut, transform and face-rule separation (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **The cut is ruled out as the primary cause; the model-coordinate transform and the
source-face rule are both implicated.** A single-placement fixture (92 models, ≥5 required) was run
with cut ON and cut OFF. The near-match rate moves only from **0.0173** (cut ON) to **0.0185** (cut
OFF), so the cut approximation is not what suppresses the metric. The constants audit found two much
larger discrepancies: the current 3-axis inverse differs from the authority `Rz(rot[1] + 180°)`
inverse by up to **139.85 yd**, and the current MOPY-flag face rule selects **290,331** faces where
the authority rule selects **12,314** (23.6×). The authority-rule arm raises the near rate to
**0.0285** but under-selects rings (6,218 vs 34,453 PM4 rings), so neither face rule is correct. No
Supported/Refuted verdict is claimed; the question remains `partially-answered`.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the slice was bounded to the probe, one extracted diagnostics file, one test file, one
CLI support file, one help line and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L/2M/2N): for WMO models where source files ARE
available, do stage-1 reconstructed model-space rings match PM4 rings mapped back to model
coordinates at a rate materially above a shuffled/negative control?

Authority is Titi's PM4.md L313–355, fetched 2026-12-07 to
`output/tmp/titi-pm4-upstream-2026-12-07.md` and diffed in
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md). The load-bearing text is
the generation recipe at PM4.md L260–266: take the WMO's collision triangles, leave out MOPY 0x04,
keep faces with **normal z ≥ 0.6**, merge into convex polygons of up to 10 vertices, and place them
with **`world = Rz(rot[1] + 180°) · local + position`**. That text is an external claim, not a local
receipt. A local resource (client decompilation) was consulted read-only for the walkable-slope
constants; per operator instruction it is not cited by path.

Phase 2N established that the metric is clean (positive-self 1.0000) and the uncapped run is fast
(266.8 s), but the near rate was 0.0098 against a 0.0043 unmerged baseline. This phase builds the
controlled fixture that separates the three candidate causes: (a) the model-coordinate transform,
(b) the cut approximation, (c) stage-2 alteration.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — `Reconstruct(groups, applyCut)` overload (cut OFF keeps the per-group merge, step-group removal and final merge); `Pm4Stage1FaceRule` (`Current` / `Authority`) and `IsWalkableFace(flags, a, b, c, rule)`; `WalkableNormalZ = 0.6`; `Pm4Stage1GroupTriangles` carries current/authority face counts; `AnalyzeDirectory` gains `applyCut`, `singlePlacementOnly`, `faceRule`; single-placement filter from MODF placement counts; `TryBuildRing` reports the model→placement→model round-trip residual and the current-vs-authority transform delta; `Analyze` carries the new diagnostics. 1,964 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionDiagnostics.cs` | **new** — `Pm4Stage1FixtureDiagnostics` record, `ToPlacementCoordinates` (forward transform for the round-trip residual), `SelectSinglePlacementModels`, `BuildFixtureDiagnostics` (corner histogram 3..10/11+, area histogram 7 buckets, unweighted mean ring centroids, face-rule counts, transform deltas). 196 lines. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 7 new focused tests: no-cut skips the cut step and preserves merged area; single-placement selector keeps only one-placement models; corner/area histograms; constant centroid offset detection; model→placement→model round-trip; authority face rule requires an upward collision face; `Analyze` includes diagnostics. 33 tests total. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — `--no-cut` / `--cut <on\|none>`, `--single-placement`, `--face-rule <current\|authority>`; `mode:` line; `diagnostics:` fixture/corner/area/centroid/transform/face-rule lines. Existing output lines unchanged. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | help line only (added the new flags). |
| `specs/279-decode-pm4-format/evidence/phase-2o-stage1-controlled-fixture-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,964). Core libraries remain UI-free. No UI, About-box, Special-Thanks, menu
or viewer-service change of any kind. No production rendering or matching behavior changed. Nothing
was staged or committed.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`; the real runs redirect to repo-local
files under `wow-viewer/output/tmp/`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `568 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files). |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 33, Skipped: 0, Total: 33, Duration: 148 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data" --single-placement` | 0 | cut ON, current face rule; full output `wow-viewer/output/tmp/pm4-stage1-phase2o-cut-on.txt` |
| 4 | same as #3 plus `--no-cut` | 0 | cut OFF, current face rule; full output `wow-viewer/output/tmp/pm4-stage1-phase2o-cut-off.txt` |
| 5 | same as #3 plus `--face-rule authority` | 0 | cut ON, authority face rule; full output `wow-viewer/output/tmp/pm4-stage1-phase2o-cut-on-authority.txt` |
| 6 | `git status --short -- <named files>` | 0 | only the four code files above plus the new diagnostics file; `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs` absent |

## Real corpus output

### Cut ON, current face rule (command 3)

```
mpq: root=H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data; internal listfile entries=179318; known files=177796
mode: cut=on single-placement-only=true face-rule=Current
files: 616 (with MSUR 309); MSUR polygons: 518092
models: distinct=92 source-available=92 missing-source=0
sources: loose=0 mpq=92 missing=0
stage1: triangles-in=290331 groups-in=261 after-merge=164567 after-cut=144732 step-groups-removed=0
rings: reconstructed=142439 pm4-compared=34453 exact=1285 near=2243 unmerged-baseline=1049
diagnostics: merge-pair-checks=580460 cutter-tests=11490934 match-comparisons=4572 degenerate-rings=12598
diagnostics: fixture single-placement-models=92 models-compared=92 reconstructed-rings=129841 pm4-rings=34453
diagnostics: corners reconstructed=[43935,68335,12397,3461,725,446,120,417,5] pm4=[13416,16796,3057,883,181,93,10,7,10]
diagnostics: areas reconstructed=[11910,13424,36873,47872,18049,1699,14] pm4=[128,1809,7858,16035,7672,891,60]
diagnostics: centroid reconstructed=(-11.2270,0.6374,22.6521) pm4=(-0.2648,0.0654,19.4062) offset=(-10.9622,0.5720,3.2459) length=11.4469
diagnostics: transform round-trip-max-residual=0.003281 samples=256242 convention-max-delta=139.851654 convention-samples=256242
diagnostics: face-rule current=290331 authority=12314
controls: shuffle seed=20261208; near tolerance=+/-0.05 yd; exact tolerance=+/-0.001 yd
```

### Cut OFF, current face rule (command 4)

```
mode: cut=off single-placement-only=true face-rule=Current
stage1: triangles-in=290331 groups-in=261 after-merge=164567 after-cut=164567 step-groups-removed=0
rings: reconstructed=162961 pm4-compared=34453 exact=1680 near=2857 unmerged-baseline=1348
diagnostics: merge-pair-checks=717701 cutter-tests=0 match-comparisons=5803 degenerate-rings=8358
diagnostics: fixture single-placement-models=92 models-compared=92 reconstructed-rings=154603 pm4-rings=34453
diagnostics: corners reconstructed=[64480,79391,6680,2454,489,552,123,434,0] pm4=[13416,16796,3057,883,181,93,10,7,10]
diagnostics: areas reconstructed=[11734,14724,47121,58525,20646,1829,24] pm4=[128,1809,7858,16035,7672,891,60]
diagnostics: centroid reconstructed=(-10.4790,0.6471,22.0930) pm4=(-0.2648,0.0654,19.4062) offset=(-10.2141,0.5817,2.6868) length=10.5776
diagnostics: transform round-trip-max-residual=0.003281 samples=256242 convention-max-delta=139.851654 convention-samples=256242
diagnostics: face-rule current=290331 authority=12314
```

### Cut ON, authority face rule (command 5, constants-audit arm)

```
mode: cut=on single-placement-only=true face-rule=Authority
stage1: triangles-in=12314 groups-in=261 after-merge=6388 after-cut=6304 step-groups-removed=13
rings: reconstructed=6241 pm4-compared=34453 exact=83 near=177 unmerged-baseline=100
diagnostics: merge-pair-checks=16562 cutter-tests=118427 match-comparisons=360 degenerate-rings=23
diagnostics: fixture single-placement-models=92 models-compared=92 reconstructed-rings=6218 pm4-rings=34453
diagnostics: corners reconstructed=[2589,2813,495,197,69,36,6,13,0] pm4=[13416,16796,3057,883,181,93,10,7,10]
diagnostics: areas reconstructed=[9,53,772,3105,2021,257,1] pm4=[128,1809,7858,16035,7672,891,60]
diagnostics: centroid reconstructed=(-22.6553,1.6270,10.9781) pm4=(-0.2648,0.0654,19.4062) offset=(-22.3905,1.5616,-8.4281) length=23.9751
diagnostics: transform round-trip-max-residual=0.003281 samples=256242 convention-max-delta=139.851654 convention-samples=256242
diagnostics: face-rule current=290331 authority=12314
```

## Distribution and offset comparison (the key diagnostic)

| Metric | Cut ON, current | Cut OFF, current | Cut ON, authority | PM4 |
|---|---:|---:|---:|---:|
| Single-placement models | 92 | 92 | 92 | 92 |
| Reconstructed rings (non-degenerate) | 129,841 | 154,603 | 6,218 | 34,453 |
| Corner histogram 3 / 4 / 5 / 6 / 7 / 8 / 9 / 10 / 11+ | 43,935 / 68,335 / 12,397 / 3,461 / 725 / 446 / 120 / 417 / 5 | 64,480 / 79,391 / 6,680 / 2,454 / 489 / 552 / 123 / 434 / 0 | 2,589 / 2,813 / 495 / 197 / 69 / 36 / 6 / 13 / 0 | 13,416 / 16,796 / 3,057 / 883 / 181 / 93 / 10 / 7 / 10 |
| Area histogram `<0.01 / <0.1 / <1 / <10 / <100 / <1000 / ≥1000` yd² | 11,910 / 13,424 / 36,873 / 47,872 / 18,049 / 1,699 / 14 | 11,734 / 14,724 / 47,121 / 58,525 / 20,646 / 1,829 / 24 | 9 / 53 / 772 / 3,105 / 2,021 / 257 / 1 | 128 / 1,809 / 7,858 / 16,035 / 7,672 / 891 / 60 |
| Reconstructed centroid (model yd) | (-11.2270, 0.6374, 22.6521) | (-10.4790, 0.6471, 22.0930) | (-22.6553, 1.6270, 10.9781) | (-0.2648, 0.0654, 19.4062) |
| Centroid offset (reconstructed − PM4) | (-10.9622, 0.5720, 3.2459) | (-10.2141, 0.5817, 2.6868) | (-22.3905, 1.5616, -8.4281) | — |
| Centroid offset length (yd) | **11.4469** | **10.5776** | **23.9751** | — |
| Transform round-trip max residual (yd) | 0.003281 | 0.003281 | 0.003281 | — |
| Current-vs-authority transform max delta (yd) | **139.851654** | **139.851654** | **139.851654** | — |
| Face-rule current / authority | 290,331 / 12,314 | 290,331 / 12,314 | 290,331 / 12,314 | — |

The distributions do **not** match. The current rule produces 3.8× more rings than PM4 and 93× more
rings below 0.01 yd² (11,910 vs 128), i.e. many tiny wall/edge fragments. The authority rule produces
0.18× as many rings as PM4, i.e. it under-selects. The centroid offset is not a single global
translation: it changes with the face rule (11.45 → 23.98 yd), which is what a per-placement
transform error looks like when the ring set changes.

## Criterion → evidence

| Criterion | Denominator | Matches | Rate | Real output / verdict |
|---|---:|---:|---:|---|
| `reconstructed-near-0.05` (cut ON, current) | 129,841 | 2,243 | **0.0173** | 92 single-placement models; `partially-answered` |
| `reconstructed-exact-0.001` (cut ON, current) | 129,841 | 1,285 | 0.0099 | same denominator, ±0.001 yd; `descriptive` |
| `control-unmerged-triangle-baseline` (cut ON, current) | 129,841 | 1,049 | 0.0081 | reconstructed 3-corner rings only; `descriptive` |
| `control-shuffled-model` (cut ON, current) | 129,841 | 0 | 0.0000 | seeded cyclic relabel (seed 20261208); `control-separates` |
| `control-positive-self` (cut ON, current) | 129,841 | 129,841 | **1.0000** | non-degenerate rings vs themselves at zero tolerance; `control-separates` |
| `reconstructed-near-0.05` (cut OFF, current) | 154,603 | 2,857 | **0.0185** | cut removed; `partially-answered` |
| `reconstructed-exact-0.001` (cut OFF, current) | 154,603 | 1,680 | 0.0109 | cut removed; `descriptive` |
| `control-unmerged-triangle-baseline` (cut OFF, current) | 154,603 | 1,348 | 0.0087 | cut removed; `descriptive` |
| `reconstructed-near-0.05` (cut ON, authority) | 6,218 | 177 | **0.0285** | authority face rule; `partially-answered` |
| `reconstructed-exact-0.001` (cut ON, authority) | 6,218 | 83 | 0.0133 | authority face rule; `descriptive` |
| `control-unmerged-triangle-baseline` (cut ON, authority) | 6,218 | 100 | 0.0161 | authority face rule; `descriptive` |

The primary rate is above the shuffled control (0) and above the unmerged baseline in every arm, but
it is far below the 0.5 support threshold. The positive-self control passes at 100% in the cut-ON
current arm, so the ring-identity metric is clean on this fixture. No Supported/Refuted verdict is
claimed.

## Constants audit (operator request)

The operator asked whether the constants and the underlying understanding are right. The audit
compared the probe's constants with the PM4.md authority and a local resource (client decompilation,
read-only, not cited by path).

| Constant / rule | Probe value | Authority | Finding |
|---|---|---|---|
| Walkable face rule | MOPY 0x08 collision **or** 0x20 render without 0x04 | Collision triangles, leave out 0x04, keep **unit normal z ≥ 0.6** | **Mismatch.** The probe never checks normal z and includes render-only faces. On the fixture the current rule selects 290,331 faces; the authority rule selects 12,314 (23.6×). |
| Walkable normal threshold | not implemented | 0.6 (PM4.md) | **Missing.** Added as `WalkableNormalZ = 0.6` and an opt-in `Authority` rule. |
| Placement transform | `RotZ(π) · RotX · RotY · RotZ · Translate` inverse | `world = Rz(rot[1] + 180°) · local + position` | **Mismatch for non-Z rotations.** The current-vs-authority max delta is 139.85 yd over 256,242 PM4 rings. For Z-only placements the two agree. |
| Plane tolerance | 1/6 yd | 1/6 yd (Titi) | Match. |
| Inward bend | 0.2 mm | 0.2 mm (Titi) | Match. |
| Max corners | 10 | 10 (PM4.md) | Match. |
| Cut depth window | 0.1–2 yd | 0.1–2 yd (Titi) | Match. |
| Min cut area | 0.005 yd² | 0.005 yd² (Titi) | Match. |
| Weld | 2 mm | 2 mm (Titi) | Match. |
| Near / exact tolerance | 0.05 / 0.001 yd | stage-probe tolerances | Match (metric choice, not a geometry constant). |

The two mismatches are large enough to dominate the metric. The face-rule mismatch changes the input
geometry by 23.6×; the transform mismatch moves model-space corners by up to 139.85 yd. The cut
constants themselves match the authority.

## Interpretation — which of (a)/(b)/(c)

- **(b) Cut approximation: ruled out as the primary cause.** Cut ON vs cut OFF moves the near rate
  from 0.0173 to 0.0185 (+0.12 pp), the exact rate from 0.0099 to 0.0109, and the centroid offset
  from 11.45 to 10.58 yd. The cut changes the ring set (142,439 → 162,961 reconstructed rings) but
  does not rescue the match rate. The cut is a bounded approximation, but it is not what suppresses
  the metric.
- **(a) Model-coordinate transform: implicated.** The current 3-axis inverse is self-consistent
  (round-trip residual 0.0033 yd) but differs from the authority `Rz(rot[1] + 180°)` inverse by up
  to 139.85 yd. The centroid offset is 10.6–11.4 yd (current) and 24.0 yd (authority). A per-placement
  transform error of this size is sufficient to explain a near-zero exact rate.
- **(c) Stage-2 alteration: not excluded, but not needed to explain the gap.** The face-rule and
  transform discrepancies are large enough to explain the low rate before stage-2 is invoked. The
  fixture cannot separate stage-2 from these two because the input geometry is already wrong.
- **Fourth cause (new, not in the original list): source-face selection.** The current rule
  over-selects by 3.8× relative to PM4 ring count and produces 93× more sub-0.01 yd² rings; the
  authority rule under-selects by 5.5×. Neither rule reproduces the PM4 ring count. This is a
  pipeline/understanding defect upstream of the cut, and it is the dominant distribution mismatch.

The evidence therefore points to **(a) the transform plus the source-face rule**, not (b) the cut.
Stage-2 remains a residual possibility only after the transform and face rule are corrected.

## Limitations (explicit)

1. **The fixture is 92 single-placement models, not the whole corpus.** That is above the ≥5 floor,
   but it is a subset. The full-corpus phase-2N rate (0.0098) is not directly comparable to the
   fixture rate (0.0173) because the fixture removes multi-placement models.
2. **The authority face rule is an interpretation.** PM4.md says "take its collision triangles. MOPY
   flag 0x04 triangles are left out; those with normal z ≥ 0.6 are walkable." The implementation
   reads that as `(flags & 0x08) != 0 && (flags & 0x04) == 0 && unit normal z ≥ 0.6`. A different
   reading (e.g. render faces included) would change the authority count.
3. **The authority transform is a single-Z-rotation inverse.** PM4.md gives
   `world = Rz(rot[1] + 180°) · local + position`; the probe's current transform is the full
   `Pm4Generator.BuildPlacementTransform` inverse. The 139.85 yd delta is the max over all PM4 rings;
   it is not a per-model constant.
4. **The centroid offset is an unweighted mean of ring centroids.** It is a summary, not a per-model
   fit. A per-model offset table would be the next diagnostic.
5. **The cut is still a bounded approximation.** For a convex cutter, the floor is clipped by each
   cutter edge half-plane that excludes the cutter interior and the largest-area convex remainder is
   kept; multi-piece remainders are reported as one ring.
6. **Per-model stage-1 columns still display 0.** Pre-existing phase-2M limitation: the per-model
   rows are built through the pre-built-ring path, which does not populate
   `TrianglesIn`/`PolygonsAfterMerge`/`PolygonsAfterCut`. Only the aggregate line is authoritative.
7. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
   tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json`: **not changed by this slice.** It already contains the
  `stage1-reconstruct` row added in phase 2L. This phase extends the same probe with new flags and
  diagnostics; it is not a new probe, so no new row is warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed.** No criterion resolved a registered Q-row.
- `tasks.md`: **not changed.** The owning spec has no phase-2N/2O task row, so no `[x]` is marked.

## Next bounded step (operator-owned)

Correct the two constants before any further corpus run: (1) implement the authority face rule
(collision 0x08, no 0x04, unit normal z ≥ 0.6) as the default and re-run the single-placement
fixture; (2) add a per-model transform fit that compares the current 3-axis inverse with the
authority `Rz(rot[1] + 180°)` inverse and reports the offset per placement, not just the global mean.
Only after those two are settled is a stage-2 arm meaningful. No operator-owned run was executed
here.
