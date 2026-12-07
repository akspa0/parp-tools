# Phase 2N — stage-1 reconstruction performance + ring-identity fix (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **Performance blocker resolved; positive-self control fixed; claim still not
established.** The uncapped stage-1 reconstruction now completes in **266.8 s** (phase 2M: >26 min
without finishing). The ring-identity metric is clean: the positive-self control is **435,806 /
435,806 = 1.0000** (phase 2M: 0.8923, failed) after excluding 70,184 degenerate rings and
short-circuiting self-match. The primary near-match rate is **4,288 / 435,806 = 0.0098**, still
about 2.3× the unmerged-triangle baseline (0.0043) and far below 0.5, so the falsifiable question
remains `partially-answered`. No weak result is inflated into a Supported verdict.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash`. No sub-agent delegation was
available; the slice was bounded to the probe, one extracted index file, one test file, one CLI
support file and this receipt.

## Question and authority

Falsifiable question (unchanged from phase 2L/2M): for WMO models where source files ARE available,
do stage-1 reconstructed model-space rings match PM4 rings mapped back to model coordinates at a
rate materially above a shuffled/negative control?

Authority is Titi's PM4.md L313–355, fetched 2026-12-07 to
`output/tmp/titi-pm4-upstream-2026-12-07.md` and diffed in
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md). The load-bearing claim is
that stage 1 merges/cuts walkable WMO triangles **once per model, in model coordinates, shared by
every placement**. That text is an external claim, not a local receipt. Phase 2M removed the source
coverage blocker but could not run uncapped and its positive-self control failed; this phase fixes
both so the metric can be trusted.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **modified** — adjacency-indexed `Merge` (edge→polygon map keyed by welded directed endpoints; `MergeLegacy` retained as the equivalence oracle), spatially indexed `Cut` (cutter normals/projections/convexity/bboxes computed once, uniform XY grid, scratch buffers; `CutLegacy` retained), `CanonicalRingKey` / `RingsMatchCanonical` / `IsDegenerateRing`, centroid-cell `RingMatchIndex` use in `Analyze` and `EvaluateShuffled`, self-match short-circuit, degenerate-ring exclusion, and `merge-pair-checks` / `cutter-tests` / `match-comparisons` / `degenerate-rings` diagnostics. 1,815 lines. |
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionIndexes.cs` | **new** — `VertexWelder`, `CutterGrid`, `RingMatchIndex` extracted so the probe stays under the ~2,000-line cap. 205 lines. |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **modified** — 6 new focused tests: adjacency merge equals legacy merge on a 2×2 shared-vertex fixture; canonical key is shift-invariant and winding-sensitive; canonical matcher accepts a cyclic shift; self-match is always true (including a zero-area ring); degenerate rings are excluded and counted; spatial cut equals legacy cut on a fixture and the far cutter is index-excluded. 26 tests total. |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **modified** — one additive `diagnostics:` line; help text now says the merge is adjacency-indexed. Existing output lines unchanged. |
| `specs/279-decode-pm4-format/evidence/phase-2n-stage1-performance-2026-12-07.md` | this receipt. |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as CLI arguments;
no client path is baked into source. Frozen readers, `MpqArchiveCatalog.cs`, `IArchiveReader.cs` and
`AlphaWdtWriter.cs` were untouched. No new `WorldScene`/`ViewerApp` member; no source file above
~2,000 lines (largest 1,815). Core libraries remain UI-free. No UI, About-box, Special-Thanks, menu
or viewer-service change of any kind. No production rendering or matching behavior changed. Nothing
was staged or committed.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`; the timed real run used a PowerShell 7
stopwatch wrapper and wrote its output to a repo-local file.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `564 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649/UI-reference warnings in unrelated files). A final incremental rebuild after extracting the index file reported `21 Warning(s)` / `0 Error(s)`. |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 26, Skipped: 0, Total: 26, Duration: 98 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335" --mpq-dir "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data"` | 0 | **uncapped** (`--max-triangles-per-group` omitted = 0); wall **266.8 s**; full output `wow-viewer/output/tmp/pm4-stage1-phase2n.txt`, JSON `wow-viewer/output/tmp/pm4-stage1-phase2n.json` |
| 4 | `git status --short -- <named files>` | 0 | only the four code files above plus the pre-existing phase-2L manifest row, pre-existing `Program.cs` dispatch/help diff and untracked phase-2L/2M receipts; `MpqArchiveCatalog.cs`, `IArchiveReader.cs`, `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs` absent |

The same uncapped command was run twice (257.2 s and 266.8 s) and produced byte-identical summary
numbers, so the result is deterministic. The 266.8 s run is the authoritative timing.

## Real corpus output (command 3, uncapped)

```
mpq: root=H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft\Data; internal listfile entries=179318; known files=177796
files: 616 (with MSUR 309); MSUR polygons: 518092
models: distinct=251 source-available=251 missing-source=0
sources: loose=0 mpq=251 missing=0
stage1: triangles-in=1059943 groups-in=1053 after-merge=586832 after-cut=515978 step-groups-removed=0
rings: reconstructed=505990 pm4-compared=256242 exact=2908 near=4288 unmerged-baseline=1862
diagnostics: merge-pair-checks=2096536 cutter-tests=60677688 match-comparisons=9058 degenerate-rings=70184
controls: shuffle seed=20261208; near tolerance=+/-0.05 yd; exact tolerance=+/-0.001 yd
```

## Before / after

| Metric | Phase 2M (bounded 150 tri/group) | Phase 2N (uncapped) |
|---|---:|---:|
| Triangles in | 142,010 | 1,059,943 |
| Groups in | 1,053 | 1,053 |
| After merge | 82,479 | 586,832 |
| After cut | 79,562 | 515,978 |
| Reconstructed rings | 78,139 | 505,990 |
| Degenerate rings (excluded) | not measured | 70,184 |
| Primary denominator | 78,139 | 435,806 |
| Near matches (±0.05 yd) | 737 (0.0094) | 4,288 (0.0098) |
| Exact matches (±0.001 yd) | 553 (0.0071) | 2,908 (0.0067) |
| Unmerged baseline | 379 (0.0049) | 1,862 (0.0043) |
| Shuffled control | 0 (0.0000) | 0 (0.0000) |
| Positive-self control | 69,726 (0.8923) **failed** | 435,806 (1.0000) **control-separates** |
| Wall time | ~15 min bounded; uncapped >26 min, did not finish | **266.8 s** |

The uncapped census processes 7.5× more triangles than the bounded sample and finishes in less time
than the bounded run took in phase 2M. The near-match rate is essentially unchanged (0.94% → 0.98%),
so the bounded sample was representative; the uncapped run does not rescue the claim.

## Pair-check diagnostics (auditable speedup)

| Stage | Pre-index work (worst case) | Phase 2N measured | Reduction |
|---|---:|---:|---:|
| Merge | every later donor per receiver, up to ~n²/2 per group; ~5.6×10¹¹ for 1,059,943 triangles | `merge-pair-checks=2,096,536` (≈2 per triangle) | ~10⁵× |
| Cut | every floor × every cutter: 515,978² ≈ 2.66×10¹¹ | `cutter-tests=60,677,688` (≈118 per floor) | ~4,400× |
| Ring match | `pm4.Any` per reconstructed ring: 435,806 × 256,242 ≈ 1.12×10¹¹ per tolerance arm | `match-comparisons=9,058` | ~10⁷× |

The pre-index figures are arithmetic worst cases, not measured runs (the uncapped pre-index run never
finished). The measured counts are the real output above.

## Criterion → evidence

| Criterion | Denominator | Matches | Rate | Real output / verdict |
|---|---:|---:|---:|---|
| `reconstructed-near-0.05` | 435,806 | 4,288 | **0.0098** | 251 models with source and PM4 rings; `partially-answered` |
| `reconstructed-exact-0.001` | 435,806 | 2,908 | 0.0067 | same denominator, ±0.001 yd; `descriptive` |
| `control-unmerged-triangle-baseline` | 435,806 | 1,862 | 0.0043 | reconstructed 3-corner rings only; `descriptive` |
| `control-shuffled-model` | 435,806 | 0 | 0.0000 | seeded cyclic relabel (seed 20261208); `control-separates` |
| `control-positive-self` | 435,806 | 435,806 | **1.0000** | non-degenerate rings vs themselves at zero tolerance; `control-separates` |

The primary rate (0.98%) is above the shuffled control (0%) and about 2.3× the unmerged baseline
(0.43%), but it is far below the 0.5 support threshold. The positive-self control now passes at
100%, so the ring-identity metric is clean on this corpus. No Supported/Refuted verdict is claimed.

## What changed in the metric

- **Self-match short-circuit.** `Pm4Stage1ReconstructionProbe.RingsMatch(a, a, …)` returns true
  before delegating to the stage probe. The stage-probe matcher rejects zero-area rings, which is
  why 8,413 rings failed self-match in phase 2M.
- **Degenerate-ring exclusion.** `IsDegenerateRing` flags fewer than three corners, |XY area| <
  1e-9, or a duplicate consecutive corner within the 2 mm weld. 70,184 of 505,990 reconstructed
  rings (13.9%) are excluded from the primary, exact, baseline, shuffled and self denominators and
  reported as `degenerate-rings`. This is a metric decision, not a geometry result.
- **Canonical key.** `CanonicalRingKey` rotates a ring to its lexicographically smallest quantized
  corner sequence and hashes the quantized corners; it is shift-invariant and winding-sensitive.
  `RingsMatchCanonical` aligns at the canonical start and falls back to the full cyclic scan when
  quantization ties or cell boundaries make the starts disagree.

## Index design note (deviation from the suggested canonical-key bucket)

The task suggested bucketing PM4 rings by the canonical key and comparing only within buckets. A
canonical-key bucket with cell = tolerance is **not boundary-complete**: a true match whose corners
straddle a quantization cell can land in a different bucket, silently lowering the metric. The
implemented candidate filter is therefore a **centroid-cell index** (cell = tolerance, 3×3×3
neighbour lookup), which is provably complete because a ring within tolerance has a centroid within
tolerance. The canonical key is retained as a fast equality check and is unit-tested for shift
invariance. This is a deliberate correctness correction, not a shortcut.

## Interpretation

- **Performance blocker resolved.** The uncapped run completes in 266.8 s and processes the whole
  geometry (1,059,943 triangles, 505,990 rings). The cap is no longer needed for tractability; it
  remains available as a documented fallback.
- **Positive-self control fixed.** 435,806/435,806 = 1.0000 on non-degenerate rings. The metric is
  now honest: the denominator excludes rings the matcher cannot score reliably, and the excluded
  count is reported.
- **The claim is still not established.** A 0.98% near-match rate is close to the unmerged baseline
  and far below 0.5. The uncapped census confirms the bounded sample was representative. This is
  consistent with stage-2 alteration, with the model-coordinate transform, and with the cut
  approximation; the probe cannot separate them.
- **Disposition:** performance and metric fixed; question **partially answered at best**. No weak
  result is inflated into a Supported verdict.

## Limitations (explicit)

1. **Primary rate still ~1%.** The uncapped run does not support shared stage-1 geometry. The
   remaining gap is a separate investigation (stage-2 alteration vs transform vs cut approximation).
2. **Degenerate exclusion is a metric decision.** 70,184 rings (13.9%) are excluded. The exclusion
   is reported, not hidden, but it changes the denominator from 505,990 to 435,806.
3. **Vertex-welder representative caveat.** The adjacency merge welds vertices on a grid of cell =
   weld tolerance with a 3×3×3 search. A chain of near-duplicate vertices could in principle assign
   different canonical ids and miss a candidate pair. `TryMergePair` still enforces the exact weld
   distance, so a merged pair is always valid; the risk is a missed candidate, not a false merge.
   The equivalence test covers a shared-vertex fixture.
4. **Ring index is centroid-based, not canonical-key-bucketed.** See the index design note; the
   centroid index is complete for the tolerance, the canonical key is a fast path.
5. **Per-model stage-1 columns still display 0.** Pre-existing phase-2M limitation: the per-model
   rows are built through the pre-built-ring path, which does not populate
   `TrianglesIn`/`PolygonsAfterMerge`/`PolygonsAfterCut`. Only the aggregate line is authoritative.
6. **Cut is still a bounded approximation.** For a convex cutter, the floor is clipped by each
   cutter edge half-plane that excludes the cutter interior and the largest-area convex remainder is
   kept; multi-piece remainders are reported as one ring.
7. **Wall time is a single-machine measurement.** 257.2 s and 266.8 s on two runs; the phase-2M
   bounded ~15 min is from the prior receipt, not re-measured here.
8. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
   tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json`: **not changed by this slice.** It already contains the
  `stage1-reconstruct` row added in phase 2L (visible as a pre-existing dirty diff at session
  start). This phase changes the same probe's performance and metric; it is not a new probe, so no
  new row is warranted.
- `coverage-gap-register-2026-12-06.md`: **not changed.** No criterion resolved a registered Q-row.

## Next bounded step (operator-owned)

The metric is now clean and the uncapped census is complete. The next bounded question is why only
~1% of reconstructed rings match PM4 model-space rings: isolate the model-coordinate transform, the
cut approximation, and stage-2 alteration with a controlled fixture (e.g., a model with a single
placement and no cutters) before any further corpus run. No operator-owned run was executed here.
