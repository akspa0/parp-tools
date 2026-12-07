# Phase 2L — direct stage-1 reconstruction test (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **Inconclusive — coverage blocker.** The probe and its synthetic tests are built and
passing, but **0 of 251** PM4 ring-level models have a matching WMO source file in the operator-supplied
root. No real stage-1 reconstruction was exercised, so the falsifiable question is unanswered. Per the
task's stop rule, no weak result is inflated into a verdict.

**Model pinning:** AGENTS.md §2 default `openrouter/deepseek/deepseek-v4.1-flash-1017` is **not
available in this harness**; the fallback used is `tencent/hy4-flash` (current mode model). No
sub-agent delegation was available; the slice was bounded to one probe, one test file, one CLI support
file, a dispatch line, this receipt and one manifest row.

## Question and authority

Falsifiable question: for WMO models where source files ARE available, do stage-1 reconstructed
model-space rings match PM4 rings mapped back to model coordinates at a rate materially above a
shuffled/negative control?

Authority is Titi's PM4.md L313–355, fetched 2026-12-07 to
`output/tmp/titi-pm4-upstream-2026-12-07.md` and diffed in
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md). The load-bearing claim is
that stage 1 merges/cuts walkable WMO triangles **once per model, in model coordinates, shared by
every placement**; stage 2 fans from vertex 0, places in float32, cuts under other objects, clips to
tile and merges. That text is an external claim, not a local receipt. This is the discriminating
follow-up to phase 2K, which measured only a weak final-file correlation (8.88% vs 0% controls) and
could not separate shared stage-1 geometry from stage-2 alteration.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4Stage1ReconstructionProbe.cs` | **new** — read-only probe; MOPY/MOVI/MOVT source reader, directed merge, own-floor cut, step-group removal, PM4 model-space ring comparison, controls (1,092 lines) |
| `tests/WowViewer.Core.PM4.Tests/Pm4Stage1ReconstructionProbeTests.cs` | **new** — 13 focused synthetic tests (face flags, merge tolerance, convexity, straight corners, cut depth/area, step-group removal, controls, determinism) (251 lines) |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4Stage1ReconstructionSupport.cs` | **new** — thin `inspect pm4 stage1-reconstruct` CLI; `--wmo-dir` is an operator argument (109 lines) |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | dispatch case + help line only |
| `specs/279-decode-pm4-format/evidence/research-manifest.json` | one `registeredProbes` row for `stage1-reconstruct` (`rowId: null`) |
| `specs/279-decode-pm4-format/evidence/phase-2l-stage1-reconstruction-2026-12-07.md` | this receipt |

No PM4/ADT/WMO/M2 source data was written. `H:\CLIENTS` was read-only and passed as a CLI argument;
no client path is baked into source. Frozen readers and `AlphaWdtWriter.cs` were untouched. No new
`WorldScene`/`ViewerApp` member; no source file above ~2,000 lines (largest new file 1,092 lines).
Core libraries remain UI-free. No UI, About-box, Special-Thanks, menu or viewer-service change of any
kind. No production rendering or matching behavior changed. Nothing was staged or committed.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `21 Warning(s)` / `0 Error(s)` (pre-existing NU1902/CS8604/CS0649 in unrelated files) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~Stage1Reconstruction"` | 0 | `Passed! - Failed: 0, Passed: 13, Skipped: 0, Total: 13, Duration: 61 ms` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 stage1-reconstruct --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development --wmo-dir "H:\CLIENTS\WoW335"` | 0 | corpus report below |
| 4 | `git status --short -- <named files>` | 0 | only the five code/manifest files above; `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs`, frozen WMO readers and `Pm4Generator.cs` absent |

## Real corpus output (command 3)

```
files: 616 (with MSUR 309); MSUR polygons: 518092
models: distinct=251 source-available=0 missing-source=251
stage1: triangles-in=0 groups-in=0 after-merge=0 after-cut=0 step-groups-removed=0
rings: reconstructed=0 pm4-compared=0 exact=0 near=0 unmerged-baseline=0
controls: shuffle seed=20261208; near tolerance=+/-0.05 yd; exact tolerance=+/-0.001 yd
```

## Criterion → evidence

| Criterion | Denominator | Matches | Rate | Real output / verdict |
|---|---:|---:|---:|---|
| `reconstructed-near-0.05` | 0 | 0 | n/a | `models with source and PM4 rings=0`; `inconclusive` |
| `reconstructed-exact-0.001` | 0 | 0 | n/a | same zero denominator; `inconclusive` |
| `control-unmerged-triangle-baseline` | 0 | 0 | n/a | no reconstructed 3-corner rings; `inconclusive` |
| `control-shuffled-model` | 0 | 0 | n/a | `primary rate=n/a; shuffled rate=n/a`; `inconclusive` |
| `control-positive-self` | 0 | 0 | n/a | no reconstructed rings to self-compare; `inconclusive` |

Every denominator is zero because no model entered the comparison. The controls are reported as
`inconclusive`, not `control-separates` or `control-failed`: with no data they cannot discriminate.
No match rate is claimed, and none can be computed from this corpus.

## WMO source coverage (explicit)

- `H:\CLIENTS\WoW335` contains **147 `.wmo` files**, of which **1 is a root model** and **146 are
  group files**. The sole root is
  `World\wmo_parp\ironforge\ironforge.v17.wmo` (Cataclysm v17, `wmo_parp` directory).
- The PM4 corpus yields **251 distinct models at ring level** (models with at least one MSUR ring
  mapped to a placement). Phase 2K reported 262 distinct models at placement level; the difference
  is models with placements but no matched ring. This probe uses the ring-level denominator because
  only those models can enter a ring comparison.
- **0/251** ring-level models resolve to a WMO source file. The corpus model paths are WotLK 3.3.5
  `World\wmo\...` paths (e.g. `World\wmo\Azeroth\Buildings\GuardTower\GuardTower_intact.wmo`); the
  available root is a v17 `wmo_parp` model. No path or basename overlap exists.
- Consequently `triangles-in=0`, `groups-in=0`, and the reconstruction pipeline was never run on
  real WMO geometry in this pass. The 13 synthetic tests prove the arithmetic and wiring only.

## Interpretation

- **Not supported, not refuted.** The falsifiable question is unanswered because the required
  fixture class (WMO source for a PM4-referenced model) is absent. This is a coverage failure, not a
  negative result: a 0/0 match rate carries no evidence about stage 1.
- **What is established:** the probe can reconstruct rings from MOPY/MOVI/MOVT source triangles and
  compare them to PM4 model-space rings when a matching source file is supplied; the synthetic tests
  cover the merge tolerance, convexity, cut window, step-group removal and both controls.
- **Disposition:** **Inconclusive** (coverage blocker). Per the task's stop rule, the result is not
  inflated into a Supported/Refuted verdict.

## Limitations (explicit)

1. **Zero source coverage** is the binding limitation. A build-matched client root containing the
   WotLK `World\wmo\...` models referenced by the corpus is required; the operator owns supplying it.
2. **Real-data fidelity of the reconstruction is unverified.** The merge/cut/step-group pipeline ran
   only on synthetic triangles. Its behavior on real WMO group files (v14 vs v17 MOPY stride, 16-bit
   MOVI indices, multi-group models) has not been exercised by this run.
3. **Cut is a bounded approximation.** For a convex cutter, the floor is clipped by each cutter edge
   half-plane that excludes the cutter interior and the largest-area convex remainder is kept;
   multi-piece remainders are reported as one ring. This is documented in the probe, not hidden.
4. **PM4 ring extraction is a thin adapter.** The inverse transform, ring matcher and signed-area
   helper are reused from `Pm4GeneratorStageProbe`; the ADT/PM4 scan is re-implemented compactly
   because that probe exposes only aggregate reports. Unlike phase 2K, this adapter does not flag
   ambiguous multi-candidate placement assignments — it takes the smallest-area containing MODF box.
5. **Model identity is the resolved MWMO path** normalized to forward slashes and lowercase. Source
   resolution tries exact relative path, then basename with a `.vNN` suffix stripped. A build-matched
   root with different directory naming could still fail to resolve.
6. **No runtime, visual, FPS, GPU, audio or real-client proof is claimed.** Builds and synthetic unit
   tests prove arithmetic and wiring only (§9.2).

## Register and manifest

- `research-manifest.json`: one `registeredProbes` row added for `stage1-reconstruct` with
  `rowId: null` (new upstream claim, not one of the 37 register questions).
- `coverage-gap-register-2026-12-06.md`: **not changed**. No criterion resolved a registered Q-row.

## Next bounded step (operator-owned fixture)

Supply a read-only client root containing the WotLK WMO models referenced by the corpus, then re-run
command 3 with that root as `--wmo-dir`. The existing probe will report coverage, reconstruction
counts and the five criteria without code changes. No operator-owned run was executed here.
