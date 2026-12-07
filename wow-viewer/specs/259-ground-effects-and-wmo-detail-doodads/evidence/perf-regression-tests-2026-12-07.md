# Ground-effects performance fix — automated regression tests (2026-12-07)

## Purpose

The operator demanded: "automate the goddamn tests, goddamn it". This pass adds a repeatable,
headless test suite that locks in the decisions behind the 2026-12-07 ground-effects
performance fix so a silent revert cannot pass unnoticed. No GPU capture, client run or
real-client A/B was performed by this agent.

## Files changed

| File | Change |
|---|---|
| `wow-viewer/src/core/WowViewer.Core.Runtime/DetailDoodads/GroundEffectRenderPolicy.cs` | New. Pure, framework-independent policy: `GroundEffectRenderPath`, `SelectRenderPath`, `IsWithinDistance`, `ComputeFade`, `AdmitInstances`. XML comments state the maintenance contract with `GroundEffectSceneService.Render()`. |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/GroundEffects/GroundEffectSceneService.cs` | `Render()` now delegates path selection to `SelectRenderPath`, distance rejection to `IsWithinDistance`, and fade to `ComputeFade`. Instancing, fallback, deferred-load, GL state, density, distance defaults and placement are unchanged. 620 lines by `find /c /v ""` (< 2,000 ceiling). |
| `wow-viewer/tests/WowViewer.Core.Tests/DetailDoodads/GroundEffectRenderPolicyTests.cs` | New. 14 xUnit tests, including a source-level regression guard for the viewer file. |
| `wow-viewer/specs/259-ground-effects-and-wmo-detail-doodads/evidence/perf-regression-tests-2026-12-07.md` | This receipt. |

No `WorldScene`/`ViewerApp` member added. No frozen reader, `MdxRenderer`, `ModelRenderer`,
`M2Renderer`, `WorldAssetManager` or UI inventory file touched. Pre-existing dirty `imgui.ini`
files were not staged, committed or modified.

## Commands and exit status

Run from `i:/parp/parp-tools` on Windows (cmd.exe), 2026-12-07 UTC.

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `0 Error(s)`, `505 Warning(s)` (pre-existing), `Time Elapsed 00:00:21.57` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~GroundEffectRenderPolicyTests" --nologo` | 0 | `Passed! - Failed: 0, Passed: 14, Skipped: 0, Total: 14, Duration: 39 ms - WowViewer.Core.Tests.dll (net10.0)` |

Test count: **14 passed, 0 failed, 0 skipped**.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Pure policy lives in Core.Runtime | `GroundEffectRenderPolicy.cs` uses only `System.Numerics` and `DetailDoodadInstance`; no viewer, GL or asset-manager dependency. Compiles into `WowViewer.Core.Runtime.dll` (net10.0). |
| Path selection locked in | 4 tests: not-loaded defers (with and without GPU support), loaded+supported → `GpuInstanced`, loaded+unsupported → `PerInstanceFallback`. |
| Distance rejection locked in | 2 tests: inside/boundary/outside plus squared-distance correctness (diagonal `(6,8,0)` admitted at radius 10; `(6.1,8,0)` rejected; Manhattan-vs-Euclidean case). |
| Fade band locked in | 4 tests: inside and at fade-start = 1, midpoint = 0.5, at/beyond max = 0, degenerate spans finite and in `[0,1]`. Uses real viewer defaults (120 yd, fade start 95, span 25). |
| Admission + matrix locked in | 3 tests: mixed list admits only inside instances with correct fade, translation, scale and 90° rotation; empty list; all-outside list. |
| Silent revert of the perf fix is caught | `GroundEffectSceneService_SourceGuard_RetainsPerfFixAndPolicyWiring` reads the viewer source as text and asserts no `assetManager.GetMdx(`, and presence of `TryGetLoadedMdx`, `QueueMdxLoad`, `BeginGpuInstanceBatch`, plus all three `GroundEffectRenderPolicy.*` call sites. |
| Viewer cannot be referenced from Core tests | No `<Compile>` or `<ProjectReference>` change to `WowViewer.Core.Tests.csproj`; the guard reads source text only. |
| No visual/density/fade/placement change | Admission order, model-path resolution, batching, fade formula, matrix composition, GL state block and `GroundEffectDistance`/`GroundEffectDensity` defaults are unchanged; only the decision expressions were replaced with equivalent policy calls. |
| File size ceiling | `GroundEffectSceneService.cs` is 620 lines by `find /c /v ""`. |
| Builds and tests pass | Exit 0 for both commands above; 0 errors, 14/14 tests passed. |

## What this does NOT prove

These are headless unit tests and a text-level source guard. They lock in **logic and source
shape only**. They do **not** prove runtime behaviour, visual output, FPS, GPU instancing
actually executing, audio, or real-client behaviour. The operator A/B re-test in
[`perf-regression-fix-2026-12-07.md`](perf-regression-fix-2026-12-07.md) remains required:
rebuild, launch with `Azeroth.wdt` tile `34_24`, compare ground-effects OFF (60 FPS baseline)
against ON, fly across tile boundaries to check for load stalls, and visually compare the
25-unit fade band and placement against the pre-fix build.
