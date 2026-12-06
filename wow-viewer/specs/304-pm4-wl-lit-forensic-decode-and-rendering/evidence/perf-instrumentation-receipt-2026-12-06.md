# Perf instrumentation receipt — WmoSubmission sub-probes + hitch counters (2026-12-06)

**Status: IMPLEMENTED, BUILD-VERIFIED. NOT RUNTIME-PROVEN.** Build success is not runtime, visual, FPS, GPU or client proof. The operator still owns the live capture on tile `39_23` that names the owner of the 121–138 ms hitch.

Implements diagnosis Proposals 1 and 3 from [`perf-hitch-diagnosis-2026-12-06.md`](perf-hitch-diagnosis-2026-12-06.md). Timing only: no rendering behavior, batching decision, light policy or tile scope was changed.

## Chosen state-storage approach

The diagnosis Proposal 1 text says "Expose as `WorldScene` properties", which would violate the hard god-class freeze ("No new members in `WorldScene`/`ViewerApp`"). **Rejected.**

Chosen instead (least invasive option endorsed by the task): **store the four sub-durations and their peaks in the existing `WorldRenderFrame` per-frame record**, carry them into `WorldRenderFrameStats` as `init` properties populated in `ToStats()`, and read them in the perf panel through the existing `_worldScene.LastRenderFrameStats` path.

- Peaks are deliberately **not** cleared by `WorldRenderFrame.Reset()` — hitches are transient and a live UI sample almost never lands on the bad frame.
- Peak reset extends the **body of the existing** `WorldScene.ResetRenderRegionPeaks()` method (no new member) and reuses the existing "Reset region peaks" button.
- No new service, state class, `WorldScene` member or `ViewerApp` member was introduced.

## Files changed

| File | Change |
|---|---|
| `wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Frame/WorldRenderFrame.cs` | +8 auto-properties (4 current + 4 peak) on the existing per-frame record; +8 assignments in `ToStats()` object initializer. `Reset()` untouched so peaks persist. |
| `wow-viewer/src/core/WowViewer.Core.Runtime/World/WorldRenderFrameStats.cs` | +8 `init` properties (4 current + 4 peak). Positional constructor and `Empty` unchanged. |
| `wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs` | +12 allocation-free `Stopwatch.GetTimestamp()` / `TicksToMs` lines inside the existing `WmoSubmission` lambda (4 starts + 8 duration/peak writes); +4 lines in the existing `ResetRenderRegionPeaks()` body. Net +17 lines (4,664 → 4,681). |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs` | +4 "WmoSub ..." rows in "Unaccounted breakdown (peaks)"; +1 hint line; +compact `litFB/batched/q/cand` suffix on both "Recent hitches" line branches with an honesty note. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/perf-instrumentation-receipt-2026-12-06.md` | This receipt. |

Pre-existing dirty `imgui.ini` and `wow-viewer/imgui.ini` were left untouched and were not staged or committed. Nothing was staged or committed.

## Commands and exit status

| Command | Exit status | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` (from `i:/parp/parp-tools`) | **0** | **0 Error(s)**, 596 Warning(s) (all pre-existing: NU1902, CS8600/8603/8618/8625/0436, CA2022/1416, xUnit analyzers). Full output artifact `cmd-1796599156779.txt`. |
| `pwsh -NoProfile -File wow-viewer/eng/ui/Update-UiReference.ps1 -Write` | **not run** | No new clickable control added — the existing "Reset region peaks" button was reused. |
| `pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1 -RepositoryRoot I:/parp/parp-tools` | **not run** | UI inventory unchanged; verification not applicable. |

## No-new-WorldScene-members confirmation

`WorldScene.cs` gained **zero** new fields, properties, methods, events or nested types. The only edits are:
1. Local `long` timestamp variables and `frame.WmoSub*` assignments inside the pre-existing `MeasureDurationMs(() => { ... })` lambda at the `WmoSubmission` stage.
2. Four `_renderFrame.WmoSub*PeakMs = 0;` statements appended to the pre-existing `ResetRenderRegionPeaks()` method body.

`ViewerApp.cs` was not touched. `WorldScene.cs` remains under the existing >2,000-line exception and grew by only 17 lines (target was <30).

## Criterion → evidence table

| Criterion | Evidence |
|---|---|
| Four allocation-free sub-timers around the specified sub-steps | `WorldScene.cs`: `wmoSubResolveStart` before the resolve/`IntersectsBounds` loop, `wmoSubPlanStart` around `PlanOpaqueWmoBatches`, `wmoSubLitFallbackStart` around the `FallbackVisibleIndices` draw loop, `wmoSubBatchesStart` around the batch + unbatched-doodad loops. Each uses only `Stopwatch.GetTimestamp()`, `TicksToMs` and `Math.Max`. No LINQ, closures, new lists or allocations added inside the measured loops. |
| Durations stored in an existing frame/stats record, not WorldScene | `WorldRenderFrame.cs` +8 properties; `WorldRenderFrameStats.cs` +8 `init` properties; `ToStats()` copies them. Read via `_worldScene.LastRenderFrameStats` in `PerfPanelService.FrameHistory.cs:216`. |
| Current + peak exposed | Each of the four sub-probes has a `...Ms` and `...PeakMs` value; peaks updated with `Math.Max` every frame and persisted across `Reset()`. |
| Rendered in "Unaccounted breakdown (peaks)" with clear labels | `PerfPanelService.FrameHistory.cs:212-220`: "WmoSub resolve+lights", "WmoSub plan batches", "WmoSub lit-fallback draws", "WmoSub batches+doodads", each `now ... peak ... ms`. |
| Peak reset alongside existing button | `PerfPanelService.FrameHistory.cs:222-224`: existing "Reset region peaks" button now also clears the four WmoSub peaks via the extended `ResetRenderRegionPeaks()`; hint line added. No new control. |
| Hitch-line counters appended | `PerfPanelService.FrameHistory.cs:250-269`: compact suffix `litFB {WmoPlacementsLitFallback} batched {WmoPlacementsBatched} q {QueryCount} cand {CandidatesTested}` from `SceneLightingFrameStats` on both hitch-line branches. |
| No rendering behavior change | Diff contains only timestamp reads, duration writes, UI text and record fields. No batching, light-policy, tile-scope or draw-call code was altered. |
| Build clean | `dotnet build wow-viewer/WowViewer.slnx -c Debug` → exit 0, 0 errors. |
| UI inventory | No new clickable control; inventory and `docs/WoWViewer/UI-REFERENCE.md` intentionally unchanged. |

## Remaining gaps (operator-owned / known limits)

- **No runtime proof.** No live capture was taken; the four peaks have not been observed. The operator must capture on `Azeroth.wdt` tile `39_23` and compare the WmoSub peaks against the recorded 137.9 ms `WmoSubmission` stage value.
- **Hitch suffix is current-frame, not per-hitch.** `WorldRenderHitch` carries no lighting stats, so the appended `litFB/batched/q/cand` values come from the live `LastRenderFrameStats.SceneLighting`. The panel states this explicitly. Adding per-hitch lighting stats would require changing the history recorder and is out of this slice's scope.
- **Final doodad batch-group loop is outside the four probes.** Per the diagnosis's specified ranges, the `foreach (wmoDoodadBatchGroups)` loop after the batch+doodad block is not covered by any of the four sub-timers; it remains part of the overall `WmoSubmissionMs` stage but not of the four named sub-probes.
- **Peak reset is shared.** The existing button clears both region peaks and WmoSub peaks together; there is no separate WmoSub-only reset.
