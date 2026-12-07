# Lighting cold-start instrumentation receipt — 2026-12-06

**Status: INSTRUMENTATION ONLY. No behavior fix applied. No runtime, visual, FPS or GPU proof is claimed.**

## Premise correction (stated plainly)

The operator report "it's the lighting, and it's horrific, sub-1fps" is **not** a sustained sub-1 FPS condition. The capture shows `Lighting median 0.01 ms, p99 0.02 ms, max 500.23 ms` and `frame 0: 546.2 ms <- Lighting (500.2 ms) GC 44.5 ms`. This is a **one-time cold-start stall on frame 0 only**; the `FPS 1` readout is instantaneous, sampled immediately after the 546 ms frame. GC 44.5 ms is a separate contributor on frame 0. The earlier WmoSubmission hypothesis is **refuted** by this capture (WmoSub peaks: resolve+lights 1.55, plan 0.54, lit-fallback 0.08, batches+doodads 14.20 ms). The stall is still worth fixing because first-load UX is bad, but it is not a renderer regression in steady state.

## Commands and exit status

| Command | Exit status | Result |
|---|---|---|
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | `0` | `0 Error(s)`, `518 Warning(s)` (all pre-existing: NU1902, CS8600/8602/8603/8604/8618/8625/0436/0652, CA2022/1416, xUnit analyzers). Build time 00:00:25.22. |
| `powershell -NoProfile -Command "(Get-Content wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs).Count"` | `0` | `4706` lines (was 4681; **+25**, under the +30 cap). |
| `git diff --stat` | `0` | 6 files changed, 100 insertions(+), 4 deletions(-). Two `imgui.ini` files were already dirty before this task and were **not** touched, staged or committed. |

UI inventory was **not** changed: no new clickable control was added. The existing "Reset region peaks" button was reused, so `Update-UiReference.ps1 -Write` / `Verify-UiReference.ps1` were not required and were not run.

## Files changed

| File | Change |
|---|---|
| [`WorldRenderFrame.cs`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Frame/WorldRenderFrame.cs:139) | 12 new auto-properties (6 current + 6 peak) for Lighting sub-probes; copied into `ToStats()`. |
| [`WorldRenderFrameStats.cs`](wow-viewer/src/core/WowViewer.Core.Runtime/World/WorldRenderFrameStats.cs:113) | 12 new `init` properties (6 current + 6 peak), following the existing `WmoSub*` pattern. `Empty` needs no change (init defaults are 0). |
| [`WorldScene.cs`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:366) | Peak resets added to existing `ResetRenderRegionPeaks()`; six allocation-free `Stopwatch.GetTimestamp()` sub-timers added inside the existing `frame.LightingMs = MeasureDurationMs(...)` lambda. **No new `WorldScene` or `ViewerApp` members.** |
| [`PerfPanelService.FrameHistory.cs`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:224) | "Inside Lighting ... frame 0 cold path" block added to the existing "Unaccounted breakdown (peaks)" node; reset-button hint updated. No new control. |

## Instrumentation design

Allocation-free: `Stopwatch.GetTimestamp()` + existing `TicksToMs(long)` only. No LINQ, closures, new collections or `Stopwatch.StartNew()` inside the Lighting lambda. Peaks persist across frames (hitches are transient); current values are overwritten each frame. This is the exact pattern already used for `WmoSub*` in the same files.

| Probe | Wraps | Perf-panel label |
|---|---|---|
| (a) `LightingSubTimeOfDay` | `AdvanceAutomaticTimeOfDay` | `Lighting time-of-day` |
| (b) `LightingSubLightService` | `_lightService.TimeOfDay = ...; _lightService.Update(camPos)` | `Lighting light-service` |
| (c) `LightingSubSkybox` | `_atmosphere.UpdateActiveSkyboxModel()` | `Lighting skybox resolve` |
| (d) `LightingSubLitEval` | `_litLoader.EvaluateLighting(...)` | `Lighting LIT evaluate` |
| (e) `LightingSubGlobalUpdate` | `RestoreGlobalViewerFogRange`, `ClearExternalLighting`, `lighting.Update`, `_skyDome.UpdateFromLighting` | `Lighting global+skydome` |
| (f) `LightingSubOverlayFog` | DBC local overlay composition, LIT fog override, `ResolveActiveFogRange`, fog outputs | `Lighting DBC/LIT+fog` |

## Criterion → evidence table

| Criterion | Evidence | Status |
|---|---|---|
| Premise correction stated | Section above; screenshot numbers quoted verbatim | Met |
| Six Lighting sub-probes, allocation-free | `WorldScene.cs:3032-3148` (timers), `TicksToMs` at `:2828`; no LINQ/closure/new collection in lambda | Met |
| Current + peak stored in frame + stats records | `WorldRenderFrame.cs:139-150`, `:320-331`; `WorldRenderFrameStats.cs:113-125` | Met |
| Rendered in "Unaccounted breakdown (peaks)" | `PerfPanelService.FrameHistory.cs:224-231` | Met |
| Reset via existing button | `WorldScene.cs:366-371`; `PerfPanelService.FrameHistory.cs:233-235` | Met |
| No new `WorldScene`/`ViewerApp` members | Only locals inside lambda + lines in existing `ResetRenderRegionPeaks()` | Met |
| `WorldScene.cs` < +30 lines | 4681 → 4706 = +25 | Met |
| No UI inventory change | No new control; existing button reused | Met |
| Build exit 0, 0 errors | Command table above | Met |
| Dirty `imgui.ini` preserved | `git status --short -- '*imgui.ini'` shows both still `M`, untouched | Met |
| Owner identified by measurement | No probe capture has been taken yet | **Not met — operator capture required** |
| Behavior fix applied | None; see justification | **Not applied (deliberate)** |

## Owner

**Not identified by measurement.** No probe capture exists yet; the instrumentation in this receipt is the prerequisite for that capture.

**Single most likely owner from code structure: `UpdateActiveSkyboxModel`** ([`SceneAtmosphere.cs:483-514`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:483)). It is the **only** Lighting sub-step with a first-frame-only cold path:

- `ResolveClientSkyboxPath` (`:516-535`) issues `_dataSource.FileExists` probes for the DBC skybox path and up to three extension candidates.
- `ResolveClientStarsFallback` (`:537-579`) is explicitly one-time (`_clientStarsProbeComplete`) and issues up to six more `FileExists` probes on frame 0.
- `_assets.PrioritizeMdxLoad` (`:510`) runs only when the resolved source path changes, i.e. on first resolution.

The other five sub-steps are ruled out as the 500 ms owner by the capture itself: (a), (e) and (f) are arithmetic/state assignments; (b) `LightService.Update` and (d) `EvaluateLighting` run every frame, so a 500 ms cost in either would show in the median/p99, which are 0.01/0.02 ms.

This is a **code-structure inference, not proof**. It must be confirmed by the probe capture below before any behavior change.

## Behavior fix: NOT applied — justification

No low-risk fix is clearly supported by code evidence:

1. `MpqDataSource.FileExists` ([`MpqDataSource.cs:548-563`](wow-viewer/src/viewer/WoWViewer/DataSources/MpqDataSource.cs:548)) already has an `_existsCache` with lock and cache-hit counters. Repeated probes after frame 0 are cache hits, so "repeated FileExists probes" is not an unbounded cost in the current code.
2. `ResolveClientStarsFallback` already has the one-time `_clientStarsProbeComplete` flag, so the six stars probes cannot recur.
3. Adding a resolved-path cache in `SceneAtmosphere` would change skybox selection semantics on data-source change (stale path) and is not justified without a measurement naming that sub-step.
4. The MPQ/CASC readers are frozen per workspace rules; touching them for a speculative cold-list fix is out of scope.
5. The 44.5 ms GC on frame 0 is a separate contributor and is already reported by the existing GC counter.

Per the task rule "apply a bounded fix only if the evidence names one; do NOT speculate", behavior is unchanged. Lighting visuals, skybox selection, LIT/DBC semantics and fog behavior are untouched.

## Exact next capture step (operator-owned)

1. Build this branch (`dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug`) and launch the viewer with the same 0.5.3 client root and settings as the reported capture.
2. Load `Azeroth.wdt`, tile `38_23` (Eastern Plaguelands), cold session (fresh process).
3. Open Utilities > Perf > Frame history > "Unaccounted breakdown (peaks)". Click **Reset region peaks** immediately before loading the tile so the peaks are clean.
4. Screenshot the "Inside Lighting ... frame 0 cold path" block together with the "Recent hitches" line for frame 0 (including its `GC ... ms` suffix).
5. Read the six `peak` values. The one near 500 ms names the owner. If `Lighting skybox resolve` dominates, the next bounded slice is a cache for the resolved skybox path with an explicit data-source-change invalidation; if `Lighting light-service` or `Lighting LIT evaluate` dominates on frame 0 only, the next slice targets that catalog's first-use load. Do not implement either until the capture names it.

No runtime, visual, FPS, GPU or real-client claim is made in this receipt. Build success is not runtime proof.
