# Perf hitch diagnosis — 0.5.3 world rendering (2026-12-06)

**Status: DIAGNOSIS, NOT PROOF.** This document was produced by reading source and git history only. No source was edited, no build was run, no GPU/client capture was performed. Every conclusion below is a hypothesis ranked by code evidence; runtime, visual, FPS and GPU claims are explicitly out of scope and remain operator-owned (§5).

**Report under investigation:** "massive regression in the renderer, we're at >1fps on 0.5.3 world rendering." Screenshot: WoWViewer v0.7.1, `Azeroth.wdt`, tile `39_23`, Eastern Plaguelands.

---

## 1. Evidence reading

### 1.1 What the screenshot numbers actually mean

| Screenshot value | Reading |
|---|---|
| `Frames 41 median 10.80 p95 123.13 p99 686.8` | Median 10.80 ms ≈ **92.6 FPS** typical. p95 123 ms and p99 687 ms describe a heavy tail, not the steady state. |
| `Hitches over 33.3 ms: 4 of 41 frames` | 4/41 ≈ 9.8% of frames exceed the default 33.3 ms threshold ([`PerfPanelService.FrameHistory.cs:30`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:30), [`:97`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:97)). |
| `FPS 1` | An instantaneous readout sampled immediately after a 600 ms+ hitch. It is not a sustained frame rate. |

**Premise (1) CONFIRMED.** This is intermittent severe hitching on an otherwise ~92 FPS median, not sustained 1 FPS. The hitch list is the correct surface; the instantaneous FPS counter is not evidence of a regression by itself. The panel itself warns that a stationary camera cannot demonstrate movement hitching ([`PerfPanelService.FrameHistory.cs:83-89`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:83)).

### 1.2 Premise (2): weak-signal restore is OFF — CONFIRMED

- Field defaults false: [`ViewerApp.cs:292`](wow-viewer/src/viewer/WoWViewer/ViewerApp.cs:292) `private bool _terrainWeakSignalRestoreEnabled;`
- Settings reset forces false: [`ViewerSettingsService.cs:272`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Settings/ViewerSettingsService.cs:272)
- The per-camera hook early-returns when off: [`TerrainWeakSignalRestoreService.cs:265-268`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/TerrainWeakSignal/TerrainWeakSignalRestoreService.cs:265)
- It is called from the frame loop at [`ViewerApp.cs:806`](wow-viewer/src/viewer/WoWViewer/ViewerApp.cs:806), but the early return makes it a no-op in this configuration.

It is not a hitch source for this capture. (The separate UI-discoverability complaint about this control is out of scope for this slice.)

### 1.3 Premise (3): session commits touched no render code — CONFIRMED, with one nuance

`git log` shows `c2ec59d9` back through `803fa453` are PM4 research probes, the research harness, and docs/UI presets. The three named earlier commits were inspected with `git show -- <WorldScene.cs>`:

- `4fd1d5a8` (Spec 304 Phase 4E, 117 lines in `WorldScene.cs`): refactors `SceneMaintenanceMs` into explicit sub-timers plus a `>= 100 ms` log line; adds `_pm4Overlay.RenderTerrainOverlay(...)` calls inside the **Overlay** pass and the `!continuedPastTerrain` branch; gates PM4 object bounds on `pm4ObjectsEnabled`; replaces per-field disposal with `_pm4Overlay.Dispose()`. **No change to the WmoSubmission batching loop, WmoTransparentSubmission loop, or Lighting stage.**
- `a1d9a04d` (4 lines): widens the PM4 overlay gate to `_showPm4TerrainLayer`. Overlay stage only.
- `361dc45d` (v0.7.0 streaming, 84 lines): adds distance-ranked `PrioritizeWmoLoad`, relaxes MDX/WMO priority-load backlog budgets, drains ready decode packages more briskly in `ProcessDeferredAssetLoads`, and changes selection-bounds colors. Touches asset admission and Overlay, **not** the three hitch-bearing stage bodies.

Nuance: `361dc45d` can indirectly increase the number of admitted WMO/MDX models, which would raise work inside submission stages. That is a dataset/admission effect, not a code change to the submission loops, and it would surface in `DeferredAssetLoads`/`WmoVisibility` first. See §3.

### 1.4 How hitch attribution works (important caveat)

`WorldRenderFrameHistory.Snapshot` picks `DominantStage` as simply the **largest single stage timer** for that frame ([`WorldRenderFrameHistory.cs:289-312`](wow-viewer/src/core/WowViewer.Core.Runtime/World/WorldRenderFrameHistory.cs:289)); it is a label, not a causal proof. Unaccounted time is `total - sum(stages)` ([`:203-208`](wow-viewer/src/core/WowViewer.Core.Runtime/World/WorldRenderFrameHistory.cs:203)).

For the reported hitches the stage value nearly equals the frame total (e.g. `139.9 ms <- WmoSubmission (137.9)`), so unaccounted time is ~2 ms and the cost really is inside the named stage. GC pause is recorded separately ([`PerfPanelService.FrameHistory.cs:108-112`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:108)); the screenshot excerpt does not include the `GC ... ms` suffix of the hitch line ([`:249`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:249)), so GC contribution is **unknown** for these four frames.

### 1.5 Chunk counts

`Chunks: 1024 rendered, 5120 culled` comes from [`PerfPanelService.cs:47`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.cs:47), backed by `ChunksRendered`/`ChunksCulled` incremented per tile in [`TerrainRenderer.cs:804-859`](wow-viewer/src/viewer/WoWViewer/Terrain/TerrainRenderer.cs:804). 1024 = 4 tiles × 256 chunks; 5120 culled = 20 more tiles. This is a **scope indicator**, not a direct hitch cause: `Terrain` is not among the four dominant stages. It does correlate with a larger admitted WMO instance pool.

### 1.6 Evidence gap in the screenshot

The current "Submission efficiency (this frame)" node ([`PerfPanelService.FrameHistory.cs:122-175`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:122)) prints separate counters, not a single percentage. The screenshot's `58.8...` is therefore either a paraphrase or from a different build. The authoritative values to read are `WMO draw calls total/batched/group-fallback`, `WMO placements batched/lit per-placement/self-lit`, and `Scene lights kept/queries/candidates tested` at [`:138-142`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:138). Do not reason from `58.8...` alone.

---

## 2. Root-cause candidates

Seven sources were considered: (1) first-frame lazy init in Lighting; (2) first-use GPU shader/texture work in transparent WMO draws; (3) unbatched lit-fallback WMO opaque draws; (4) per-instance `IntersectsBounds` light queries; (5) `FlushPendingVisibleWmoLoads` synchronous decode; (6) GC pauses; (7) excessive tile scope / PM4 overlay regression. Distilled to the two most likely classes: **first-use warmup for frames 0–1** and **unbatched lit-fallback WMO submission for frames 33–34**.

### Rank 1 — Recurring `WmoSubmission` 121–138 ms (frames 33, 34): unbatched lit-fallback WMO draws

**Exact code path.** [`WorldScene.cs:3266-3434`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3266): per-visible-WMO loop resolving renderers and calling `_sceneLightManager.IntersectsBounds` ([`:3276-3301`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3276)), `PlanOpaqueWmoBatches` ([`:3306-3307`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3306)), **unbatched `RenderWithTransform` for every light-touched placement** ([`:3314-3326`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3314)), GPU-instanced batches ([`:3328-3375`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3328)), and per-placement doodad collection/draws ([`:3351-3393`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3351)).

**Why it fits the timing.** The comment at [`:3285-3288`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3285) states that placements reached by a local scene light fall back to individual unbatched draws. Each such draw carries full lighting uniform setup and is one draw call per placement. A scene with many local lights can convert most of the visible WMO set to unbatched draws, which is exactly the kind of steady, repeatable 120–140 ms cost seen on frames 33 and 34. The `WmoPlacementsLitFallback` counter exists for this ([`PerfPanelService.FrameHistory.cs:141`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:141)).

**Counter-evidence that would refute it.** `WmoPlacementsBatched` high and `WmoPlacementsLitFallback` low on the hitch frames; `WmoBatchDrawCallCount` close to `WmoDrawCallCount`; or the hitch persisting with local lights disabled.

**Sub-candidate 4 — `IntersectsBounds` per instance: LOW-MEDIUM.** `IntersectsBounds` delegates to `AnyAffecting` ([`SceneLightManager.cs:189-210`](wow-viewer/src/viewer/WoWViewer/Rendering/SceneLightManager.cs:189)), which uses a 64-unit XY grid ([`:35-39`](wow-viewer/src/viewer/WoWViewer/Rendering/SceneLightManager.cs:35), [`CollectCandidates` at `:225-250`](wow-viewer/src/viewer/WoWViewer/Rendering/SceneLightManager.cs:225)). Normally cheap, but a placement whose bounds span more grid cells than exist triggers a full scan of all lights ([`:236-247`](wow-viewer/src/viewer/WoWViewer/Rendering/SceneLightManager.cs:236)). With many lights × many large WMOs this becomes O(lights × placements). Refuted if `CandidatesTested` ([`PerfPanelService.FrameHistory.cs:142`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:142)) is small on hitch frames.

**Sub-candidate 5 — `FlushPendingVisibleWmoLoads` synchronous decode: REFUTED.** It sits **outside** the `WmoSubmissionMs` timer ([`WorldScene.cs:3260-3266`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3260)), and its body only sorts pending distances and calls `PrioritizeWmoLoad` ([`:1868-1895`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:1868)). CPU decoding is off-thread in `WorldAssetDecodeWorker` ([`:1904-1905`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:1904)). It cannot account for a 137.9 ms `WmoSubmission` stage value.

**Sub-candidate 6 — GC: UNKNOWN, not refutable from the screenshot.** GC pause is tracked but not shown in the excerpt ([`PerfPanelService.FrameHistory.cs:108-112`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:108), [`:249`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:249)). A ~100 ms Gen2 pause landing inside the stage would be attributed to `WmoSubmission`. Needs the `GC ... ms` suffix from a live capture.

### Rank 2 — Frame 1 `WmoTransparentSubmission` 636 ms: first-use GPU work in unbatched transparent WMO draws

**Exact code path.** [`WorldScene.cs:3640-3677`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3640): builds `transparentObjectSort` over **all** visible WMOs plus transparent MDX routes, sorts by distance ([`:3653`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3653)), then calls `renderer.RenderWithTransform(..., WmoRenderPass.Transparent, ..., _sceneLightManager)` once per WMO inside a per-object `MeasureDurationMs` ([`:3669-3677`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3669)). There is no batch path for transparent objects ([`:3703-3706`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3703)).

**Why it fits the timing.** Frame 1 is immediately after load. The WMO shader is lazily compiled/linked on first use: `_shaderRefCount++; if (_shaderProgram != 0) return;` at [`WmoRenderer.cs:1554-1557`](wow-viewer/src/viewer/WoWViewer/Rendering/WmoRenderer.cs:1554), with `CompileShader`/`CreateProgram`/`LinkProgram` at [`:1688-1694`](wow-viewer/src/viewer/WoWViewer/Rendering/WmoRenderer.cs:1688). GL calls inside `MeasureDurationMs` block on driver program linking and first-time texture upload. A cold shader/texture cache on the first transparent pass is a classic one-frame stall. The perf panel already has a driver-specific shader warning path ([`PerfPanelService.FrameHistory.cs:163-173`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:163)), so shader availability is a known variable on this machine.

**Counter-evidence that would refute it.** If the same ~600 ms recurs on every frame or on every camera move (not just first use), it is steady-state unbatched cost, not warmup. If a second session with a warm driver shader cache shows no frame-1 spike, warmup is confirmed. If `WmoTransparentSubmission` is ~0 on frame 1 in a capture with the same dataset, the screenshot reading is wrong.

### Rank 3 — Frame 0 `Lighting` 531 ms: first-load lazy init / cold path resolution

**Exact code path.** [`WorldScene.cs:3018-3119`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3018): `AdvanceAutomaticTimeOfDay`, `_lightService.Update(camPos)` ([`:3028`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3028), implemented at [`LightService.cs:258-...`](wow-viewer/src/viewer/WoWViewer/Terrain/LightService.cs:258)), `_atmosphere.UpdateActiveSkyboxModel()` ([`:3030`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3030)), `_litLoader.EvaluateLighting(...)` ([`:3033`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3033)), `lighting.Update()`, DBC/LIT composition and fog resolution.

**Why it fits the timing.** `UpdateActiveSkyboxModel` performs `_dataSource.FileExists` probes over candidate extensions and calls `PrioritizeMdxLoad` on first resolution ([`SceneAtmosphere.cs:483-514`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:483)); on a cold MPQ/CASC data source these probes can be slow. LIT/DBC catalogs are lazily loaded on first use. Frame 0 is the only frame in the list with this stage dominant, which is the signature of one-time initialization. Note this stage does no GL work, so shader compile is **not** the explanation for the 531 ms itself.

**Counter-evidence that would refute it.** A capture where frame 0 `Lighting` is <20 ms with the same map/settings, or a recurrence of ~500 ms `Lighting` mid-session (which would point to repeated catalog/path work, not first-load init).

### Rank 4 — 1024 rendered chunks: LOW

Covered in §1.5. `Terrain` is not a dominant stage in any of the four hitches. It raises the admitted WMO pool and therefore the input size to Rank 1, but is not itself a hitch source. Refuted as a direct cause if reducing tile scope leaves the `WmoSubmission` hitch unchanged.

### Rank 5 — PM4 overlay regression: LOW for these four hitches

`4fd1d5a8` added `RenderTerrainOverlay` calls, but they are inside the **Overlay** stage ([`WorldScene.cs:3761-3778`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3761), [`:4370`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:4370)), not in Lighting, WmoSubmission or WmoTransparentSubmission. If PM4 overlay is enabled it adds Overlay-stage cost, but it cannot produce a `WmoSubmission (137.9)` label. It remains worth checking as a co-factor only if unaccounted time turns out large in a fresh capture.

---

## 3. Git-history check — plain answer

**No render-code change in `4fd1d5a8`, `a1d9a04d` or `361dc45d` explains these four hitches.** The diffs touch PM4 overlay rendering, asset-load admission budgets, and selection-bounds colors. None modifies the `WmoSubmission` batching loop ([`WorldScene.cs:3266-3434`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3266)), the `WmoTransparentSubmission` loop ([`:3640-3677`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3640)), or the `Lighting` stage ([`:3018-3119`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3018)).

Relevant diff lines, quoted:

- `4fd1d5a8`: `+ _pm4Overlay.RenderTerrainOverlay(_gl, view, proj, camPos);` and `+ bool pm4ObjectsEnabled = _pm4Overlay.ShowPm4Overlay && _pm4Overlay.ShowPm4ObjectsLayer;` — Overlay stage only. The `SceneMaintenanceMs` hunk changes timing/logging, not work performed.
- `a1d9a04d`: `- if (_pm4Overlay._showPm4Overlay && _pm4Overlay._pm4TileObjects.Count > 0 && _bbRenderer != null)` → `+ if (_pm4Overlay._showPm4Overlay && (_pm4Overlay._pm4TileObjects.Count > 0 || _pm4Overlay._showPm4TerrainLayer) && _bbRenderer != null)` — Overlay gate only.
- `361dc45d`: `+ if (queued < budget || _assets.PriorityWmoLoadCount < _assetLoadPolicy.MaxPriorityLoadBacklog * 2)` and `+ if (readyPackageCount >= 8) { maxLoads = Math.Max(maxLoads, 16); maxBudgetMs = Math.Max(maxBudgetMs, 5.0); }` — admission/drain policy, not submission loops. The authoritative current code is [`WorldScene.cs:1906-1910`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:1906).

**Non-code causes that fit the evidence better:**

1. **Driver / first-run shader cache** — explains frame 1 transparent stall; the panel already guards for an unavailable instanced vertex shader ([`PerfPanelService.FrameHistory.cs:163-173`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:163)).
2. **Cold client-data / LIT / DBC cache** — explains frame 0 Lighting stall via first-time path probes ([`SceneAtmosphere.cs:516-534`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:516)).
3. **Dataset size** — 24 tiles resident, 1024 chunks rendered (§1.5) means a large WMO instance pool; with local lights enabled this drives Rank 1.
4. **Settings** — local scene lights on, PM4 overlay on, GPU instancing availability, tile-range setting ([`ViewerApp.cs:270-274`](wow-viewer/src/viewer/WoWViewer/ViewerApp.cs:270)). These change the cost without any code change.

---

## 4. Bounded fix proposals — NOT IMPLEMENTED

All three are measurement-first. No speculative optimization (forcing batching, disabling lights, shrinking tile scope) should be written until a counter names the owner.

### Proposal 1 — Sub-probe the `WmoSubmission` stage (highest value)

- **Exact location:** [`WorldScene.cs:3266-3434`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3266). Add allocation-free `Stopwatch.GetTimestamp()` sub-timers around (a) resolve + `IntersectsBounds` loop `:3276-3301`, (b) `PlanOpaqueWmoBatches` `:3306-3307`, (c) lit-fallback unbatched draws `:3314-3326`, (d) batch + doodad work `:3328-3393`. Expose as `WorldScene` properties and render them in the existing "Unaccounted breakdown (peaks)" node at [`PerfPanelService.FrameHistory.cs:190-214`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:190).
- **Expected effect:** Names which sub-step owns the 121–138 ms without changing rendering behavior. This is the single decision-relevant missing measurement.
- **Risk:** Low. Timing overhead only; must remain allocation-free to avoid becoming the churn source the panel exists to expose ([`PerfPanelService.FrameHistory.cs:25-27`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:25)).
- **Verification command:** `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug`, then operator live capture on tile `39_23`; compare sub-probe peaks against the recorded 137.9 ms.

### Proposal 2 — Mark first-use shader compile and split Lighting sub-steps

- **Exact location:** [`WmoRenderer.cs:1554-1557`](wow-viewer/src/viewer/WoWViewer/Rendering/WmoRenderer.cs:1554) (static shader init) plus the equivalent first-use path in `MdxRenderer`; and split the Lighting timer around [`WorldScene.cs:3030`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3030) (`UpdateActiveSkyboxModel`) and [`:3033`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3033) (`EvaluateLighting`). Surface a "first WMO shader compiled at frame N" marker in the perf panel.
- **Expected effect:** Confirms or refutes the warmup explanation for frames 0–1 with a timestamp rather than an inference.
- **Risk:** Low; diagnostic state only.
- **Verification command:** `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug`, then operator capture comparing cold-start and warm-start sessions on the same tile.

### Proposal 3 — Put existing WMO counters on the hitch line

- **Exact location:** [`PerfPanelService.FrameHistory.cs:249`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:249). Append `WmoLitFallback`, `WmoBatched`, `Queries` and `CandidatesTested` from the already-computed `SceneLightingFrameStats` ([`:140-142`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:140)). No new instrumentation is required.
- **Expected effect:** A single screenshot of a hitch frame answers "unbatched draws vs light queries" directly, resolving Rank 1 vs sub-candidate 4 without another code cycle.
- **Risk:** Minimal; UI text only.
- **Verification command:** `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug`, then operator screenshot of the "Recent hitches" node on tile `39_23`.

---

## 5. Operator-owned

The following cannot be established by reading code and were not performed here:

- **Live capture** on `Azeroth.wdt` tile `39_23` with the same settings, including the full hitch line with its `GC ... ms` suffix, the "Submission efficiency" counters, and the "Unaccounted breakdown (peaks)" node.
- **FPS proof** over a sustained window (≥300 frames, median/p95/p99), not a single instantaneous readout. Builds and unit tests never prove runtime, visual, FPS, audio or client behaviour.
- **Driver/GPU checks:** GPU model, driver version, driver shader-cache state, and whether GPU instancing is available on this driver ([`PerfPanelService.FrameHistory.cs:163-173`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Perf/PerfPanelService.FrameHistory.cs:163)).
- **Capture-state confirmation:** whether PM4 overlay, local scene lights, and the tile-range setting were enabled during the reported capture.
- **Decision to implement** any of §4. No source file was edited, nothing was staged or committed, and pre-existing dirty `imgui.ini` files were left untouched.

**Single most valuable next bounded step:** implement Proposal 1 (sub-probe `WmoSubmission`) and capture one hitch on tile `39_23`; it is the only measurement that separates unbatched lit-fallback draws from light-query cost, which are the two plausible owners of the recurring 121–138 ms hitch.
