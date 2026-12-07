# Phase 2K — generator stage-1 per-model ring probe (2026-12-07)

**Type:** §9.2-style research receipt. **Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`).
**Disposition:** **Partially answered** — a real per-model shared-ring signal is measurable and
separates cleanly from both negative controls, but only 8.88% of comparable rings have a match in
another placement of the same model. The claim is neither confirmed nor refuted by this corpus.

**Model pinning:** AGENTS.md §2 default is `openrouter/deepseek/deepseek-v4.1-flash-1017` at high
reasoning effort. That model is **not available in this harness**; the fallback used for this slice
is `tencent/hy4-flash` (current mode model). No sub-agent delegation was available in this harness;
the slice was bounded to one probe, one test file, one CLI support file and this receipt.

## Question and authority

Falsifiable question: for the same WMO model placed more than once, are PM4 MSUR polygon rings
identical (or near-identical) in **model coordinates** across placements, before stage-2 cuts?

Authority is Titi's PM4.md L313–355, fetched 2026-12-07 to
`output/tmp/titi-pm4-upstream-2026-12-07.md` and diffed in
[`titi-upstream-delta-2026-12-07.md`](titi-upstream-delta-2026-12-07.md). The load-bearing claim is
that stage 1 merges/cuts walkable WMO triangles **once per model, in model coordinates, shared by
every placement**; stage 2 then fans from vertex 0, places in float32, cuts under other objects,
clips to tile and merges. That text is an external claim, not a local receipt.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Research/Pm4GeneratorStageProbe.cs` | **new** — read-only probe; inverse MODF transform, ring matcher, controls, spatial index, bounded comparison caps |
| `tests/WowViewer.Core.PM4.Tests/Pm4GeneratorStageProbeTests.cs` | **new** — 9 focused tests (controls, tolerance, transform round-trip, empty/missing cases, determinism) |
| `tools/inspect/WowViewer.Tool.Inspect/Pm4GeneratorStageSupport.cs` | **new** — thin `inspect pm4 generator-stage` CLI |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | dispatch case + help line only |
| `specs/279-decode-pm4-format/evidence/research-manifest.json` | one `registeredProbes` row for `generator-stage` (`rowId: null`) |

No PM4/ADT/WMO/M2 source data was written. Frozen readers and `AlphaWdtWriter.cs` were untouched.
No new `WorldScene`/`ViewerApp` member; no source file above ~2,000 lines (probe 793 lines, tests
215 lines, CLI 103 lines). Core libraries remain UI-free. No production rendering or matching
behavior changed. Nothing was staged or committed.

## Commands and exit status

All commands run from `i:/parp/parp-tools` with `cmd.exe`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `Build succeeded.` / `0 Error(s)` (608 pre-existing warnings) |
| 2 | `dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~GeneratorStage"` | 0 | `Passed! - Failed: 0, Passed: 9, Skipped: 0, Total: 9` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 generator-stage --input wow-viewer/test_data/development/World/Maps/development --adt-dir wow-viewer/test_data/development/World/Maps/development` | 0 | corpus report below |
| 4 | same as 3 with `--transform no-half-turn` | 0 | identical primary rate `0.0888` (metric is invariant to the global half-turn) |
| 5 | `git status --short -- <named files>` | 0 | only the five files above; `AlphaWdtWriter.cs`, `WorldScene.cs`, `ViewerApp.cs` absent |

An earlier solution build attempt failed with `MSB3027`/`MSB3021` because a running
`ParpToolsWoWViewer` process held viewer DLLs; the retry after that process exited is the exit-0
build reported above. No source change was made to work around the lock.

## Real corpus output (command 3)

```
files: 616 (zero-byte 114, with MSUR 309, ADT tiles 426)
MSUR polygons: 518092; WMO placements: 1127; distinct models: 262
rings: matched=256242 unmatched=261850 absent-ADT=0 ambiguous=99968
comparable rings: 4985; ordered placement pairs: 786; transform=Generator; shuffle seed=20261207
```

## Criterion → evidence

| Criterion | Denominator | Matches | Rate | Real output / verdict |
|---|---:|---:|---:|---|
| `same-model-primary-0.05` | 36,442 | 3,236 | **0.0888** | 786 ordered placement pairs, 40 comparable models; `partially-answered` |
| `same-model-strict-0.001` | 36,442 | 2,758 | 0.0757 | same denominator, ±0.001 yd; `descriptive` |
| `same-model-translation-only` | 36,442 | 3,720 | 0.1021 | no-rotation sensitivity arm; `descriptive` |
| `control-positive-self` | 256,238 | 256,238 | 1.0000 | 4 degenerate (zero-area) rings excluded; `control-separates` |
| `control-different-model` | 1,815 | 0 | 0.0000 | placement-paired, equal opportunity; `control-separates` |
| `control-shuffled-model` | 22,335 | 0 | 0.0000 | seeded cyclic relabel (seed 20261207); `control-separates` |
| `model-local-extent-sanity` | 256,242 | 242,184 | 0.9451 | all corners within ±500 yd on each axis; `descriptive` |

The primary rate is ~infinitely above both negative controls (0/1,815 and 0/22,335), so the
same-model correspondence is not a chance artifact. It is also far below 1.0, and the strict and
translation-only arms do not change the picture materially.

## Interpretation

- **Supported:** there is a per-model component in the ring geometry. Two placements of the same
  resolved WMO model produce matching model-space rings 8.88% of the time against 0% under both
  cross-model and shuffled-label pairings. This is the signature expected if stage 1 is shared.
- **Not established:** the majority (91.12%) of comparable rings have no match in another
  placement. That is consistent with stage-2 cuts/clips/merges altering most rings, but it is also
  consistent with per-placement generation plus incidental repeated geometry. The probe cannot
  separate those two explanations from the final PM4 alone.
- **Disposition:** **Partially answered**, leaning toward a real shared stage-1 component but with
  the absolute match rate too low to confirm the claim as stated.

## Limitations (explicit)

1. **Placement matching is indirect.** A polygon is assigned to the smallest-area MODF bounds box
   containing its centroid. 261,850/518,092 polygons (50.5%) had no containing WMO box and were
   retained as unmatched; 99,968 matched rings (39.0%) had multiple equally-sized candidate boxes
   and are flagged ambiguous. Neither class enters the primary rate.
2. **Comparison caps.** To bound quadratic work, the primary arm uses at most 40 models, 12
   placements per model and 24 rings per placement. Excluded: 88 models, 6 placements, 73,178
   rings. The caps are deterministic and reported in the criterion detail, but the rate is a
   capped-sample estimate, not a whole-corpus census.
3. **Transform convention.** The inverse is copied from the local `Pm4Generator`
   (`RotZ(pi) * Scale * RotX * RotY * RotZ * Translate`), with WMO scale taken as unity. The
   no-half-turn arm gives identical rates because the half-turn is a global rotation that cancels
   in a same-model comparison; the metric therefore cannot arbitrate that convention. The
   translation-only arm is a shape-only sensitivity check, not a valid transform.
4. **Stage 2 is unobserved.** PM4 stores only post-stage-2 rings. The test sees the shared stage-1
   signal only where stage 2 left a ring intact; no stage-1 artifact is directly read.
5. **Ring definition.** Match requires equal corner count, equal signed-area winding and corners
   within tolerance under the best cyclic shift. A stage-2 merge that changes corner count is
   scored as a non-match even if the underlying floor is shared.
6. **Float32 quantization.** The round-trip test shows ~0.0005 yd of error from the `MapOrigin`
   subtraction at map scale; the ±0.001 yd strict arm is close to that noise floor.
7. **No runtime proof.** Builds and synthetic tests prove arithmetic and wiring only. No runtime,
   visual, FPS, GPU, audio or real-client proof is claimed; those remain operator-owned.

## Register and manifest

- `research-manifest.json`: one `registeredProbes` row added for `generator-stage` with
  `rowId: null` (new upstream claim, not one of the 37 register questions).
- `coverage-gap-register-2026-12-06.md`: **not changed**. The upstream delta receipt already
  records that the new generator section does not alter any Q-row status, and this probe produced
  no criterion that resolves a registered question.

## Follow-ups (not part of this receipt's evidence)

- The operator's stated direction — replace hand-curated PM4 human matching with an automated
  synthesis pipeline that authors PM4 data against existing game objects — is a new, larger
  effort. It should be specified through Spec Kit (`speckit-specify` → `speckit-plan` →
  `speckit-tasks`) as a separate bounded phase; no code for it was written here.
- An About-box credit line to Titi was added by the delegated slice but was not operator-directed
  and has been reverted; it is not part of this change set.
