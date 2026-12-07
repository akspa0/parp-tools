# Ground-effects performance regression — diagnosis and bounded fix (2026-12-07)

## Operator A/B (decisive, quoted from task)

> "it's the ground effects! I disabled it and then performance went up to 60fps. we must have broken something there!"

Context: WoWViewer v0.7.1, `Azeroth.wdt`, tile `34_24`, The Great Sea, FPS 60 with ground effects OFF.
The same tile is the weak-signal calibration area (partial erased/scaled-down chunks next to original
data); that is context, not the perf cause. This A/B supersedes earlier WMO/lighting/skybox hypotheses.

## Ranked diagnosis (code evidence, pre-fix line numbers)

### Rank 1 — Per-instance `RenderInstance` GL churn (dominant steady-state cost)

- `GroundEffectSceneService.cs:539-542` submitted one `renderer.RenderInstance(matrix, RenderPass.Opaque, fade)`
  per admitted instance. Grouping by `modelKey` was only a CPU-side dictionary; it was **not** GPU
  instancing. Spec 259 `plan.md:112` already records: "Per-instance opaque submission with fade;
  grouping is not proof of GPU instancing".
- `ModelRenderer.cs:983-1026` (`RenderInstance`) performs, per instance: `_gl.UniformMatrix4` for the
  model matrix, `UploadMdxLights`, bone-matrix upload, `RenderGeosets`, then a 10-call GL state reset
  (`PolygonMode`, `Disable(Blend)`, `BlendFunc`, `DepthMask`, `Enable(DepthTest)`, `DepthFunc`,
  `Enable(CullFace)`, `BindVertexArray`, `ActiveTexture`, `BindTexture`).
- Instance count at 120 yd / density 1.0: `GroundEffectPlacementGenerator.cs:117-118` sets
  `candidateCount = Math.Max(1, Round(nominalDensity * densityMultiplier))` with `nominalDensity`
  defaulting to 16; a tile has 16×16 = 256 chunks and multiple effect-bearing layers per chunk.
  `GroundEffectSceneService.cs:472-520` walks **all** loaded tiles plus global WMO doodads and applies
  only a 3D radius rejection (`plan.md:111`: "no distance-density thinning"). Thousands of instances
  are admitted at 120 yd, so tens of thousands of GL calls are issued per frame. This is the cost that
  persists with a stationary camera and matches a sub-1 FPS A/B.

### Rank 2 — Synchronous `GetMdx` loads on the render thread (regression mechanism)

- `GroundEffectSceneService.cs:524` called `assetManager.GetMdx(modelKey)` for every batch key every frame.
- `WorldAssetManager.cs:331-342` (`GetMdx`) calls `EnsureMdxLoaded` when the key is absent from
  `_mdxModels`; `WorldAssetManager.cs:287-305` (`EnsureMdxLoaded`) calls `LoadMdxModel`;
  `WorldAssetManager.cs:839-844` (`LoadMdxModel`) runs `PrepareMdxModelPackage` (synchronous archive
  read + CPU geometry decode) followed by `UploadMdxPackage` (GL buffer creation) **on the calling
  thread**. There is no budget on this path.
- Detail-doodad models are generated, not placed, so they are not in the normal world-scene streaming
  set. The world scene deliberately uses `TryGetQueuedMdx` → `TryGetLoadedMdx`
  (`WorldScene.cs:1640-1645`) and never calls `GetMdx` on the render path. Ground effects were the
  outlier: enabling them forced unbounded synchronous loads of dozens of uncached detail-doodad
  models, bypassing the Spec 275 off-thread worker (`WorldAssetDecodeWorker.cs:41-57`) and the
  render-thread upload budget (`WorldAssetManager.cs:692-727`, `ProcessPendingLoads`, default
  `maxLoads=2`, `maxBudgetMs=6.0`). `MaxMdxCached = 0` (`WorldAssetManager.cs:59`) means successful
  loads stay cached, so this is a burst per newly encountered model rather than a per-frame reload —
  severe on camera/tile travel, secondary to Rank 1 in steady state.

### Rank 3 — Per-frame allocations / GC pressure (moderate)

- `GroundEffectSceneService.cs:470` allocated a new `Dictionary<string, List<(Matrix4x4, float)>>`
  every frame; `GroundEffectSceneService.cs:504` allocated a new `List` per model key every frame;
  `GroundEffectSceneService.cs:486` (`FileDataIdPaths.Resolve`) and `:491` (`NormalizeKey`) may
  allocate strings. Real but secondary to the GL call volume and synchronous I/O.

### Rank 4 — `SyncState()` (negligible)

- `GroundEffectSceneService.cs:85-118` performs two reference comparisons in steady state and only
  rebuilds lookups when the data source or terrain manager identity changes. Not a per-frame cost.

## Chosen fix (all non-visual; all in `GroundEffectSceneService.cs`)

1. **Rank 1 — use the existing GPU-instancing contract.** `IGpuInstancedModelRenderer.cs:9-27`
   defines `BeginGpuInstanceBatch` / `QueueGpuInstance` / `EndGpuInstanceBatch` and
   `SupportsGpuInstancedOpaque`. `WmoDoodadController.cs:1056-1084` already uses exactly this pattern
   for doodads. `GroundEffectSceneService.Render` now casts the loaded `IModelRenderer` to that
   interface and, when `SupportsGpuInstancedOpaque` is true, queues all instances into one batch per
   model key. `ModelRenderer.cs:302-307` excludes models whose per-instance state cannot be
   represented (local MDX lights, wireframe, reduced global opacity); those models keep the exact
   previous `BeginBatch` + `RenderInstance` path. `ModelRenderer.cs:911-920` routes faded instances
   into a separate faded pass, so the 25-unit fade band is preserved. No density, distance, placement,
   fade or appearance default changed.
2. **Rank 2 — loaded-only query + async queue.** Replaced `GetMdx(modelKey)` with
   `TryGetLoadedMdx(modelKey, out renderer)` (`WorldAssetManager.cs:562-572`); on a miss, call
   `QueueMdxLoad(modelKey)` (`WorldAssetManager.cs:586-609`) so the off-thread decode worker and
   bounded `ProcessPendingLoads` upload handle it. `EnqueueOrPromote` deduplicates in-flight and queued
   keys (`WorldAssetDecodeWorker.cs:41-57`), so the per-frame call is cheap. A queued model appears on
   a later frame once uploaded; this is the same transient loading behavior the world scene already
   uses for M2/MDX. No admission rule changed.
3. **Rank 3 — persistent scratch.** `_renderBatches` dictionary and `_renderBatchListPool` lists are
   fields, cleared and reused each frame instead of reallocated.

No instance cap was added: the count itself was not changed, so no visual density trade-off is
introduced. No `WorldScene`/`ViewerApp` member added. No frozen reader, tint path, `MdxRenderer`,
`ModelRenderer`, `M2Renderer`, `WorldAssetManager` or UI inventory file touched. `imgui.ini` was not
staged or modified by this pass.

## Files changed

- `wow-viewer/src/viewer/WoWViewer/Workbench/Services/GroundEffects/GroundEffectSceneService.cs`
  (616 lines after edit; < 2,000-line ceiling).
- `wow-viewer/specs/259-ground-effects-and-wmo-detail-doodads/evidence/perf-regression-fix-2026-12-07.md`
  (this receipt).

## Commands and exit status

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` (run from `i:/parp/parp-tools`) | 0 | `0 Error(s)`, `555 Warning(s)` (pre-existing), `Time Elapsed 00:00:33.28` |
| `find /c /v "" wow-viewer/src/viewer/WoWViewer/Workbench/Services/GroundEffects/GroundEffectSceneService.cs` | 0 | `615` (file length; 616 lines including final newline) |

UI inventory was not changed, so `Verify-UiReference.ps1` was not required.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Diagnosis identifies dominant cost from code | Rank 1–4 above with `file:line` citations; Rank 1 is the persistent per-instance GL churn, Rank 2 the sync-load regression mechanism. |
| No visual/density/fade/placement change | Admission loop (`GroundEffectSceneService.cs:472-520`) unchanged; `GroundEffectDensity` and `GroundEffectDistance` defaults unchanged; GPU path guarded by `SupportsGpuInstancedOpaque` and falls back to the original per-instance path; fade routed through `QueueGpuInstance(matrix, fade)`. |
| No new `WorldScene`/`ViewerApp` members | Only `GroundEffectSceneService.cs` source changed. |
| File stays under 2,000 lines | `find /c /v ""` → 615. |
| Frozen readers / tint path untouched | No reader or Spec 259 tint file changed. |
| Compiles | `dotnet build ... -c Debug` exit 0, 0 errors. |
| Operator A/B re-test prepared | Steps below; not executed by this agent. |

## Runtime / FPS / visual proof — operator-owned

This receipt proves **source changes and compilation only**. It does **not** claim runtime, visual,
FPS, GPU or real-client proof. No GPU capture or client run was performed by this agent. The operator
owns the A/B re-test below.

## Operator re-test steps

1. Rebuild the viewer and launch v0.7.1 with `Azeroth.wdt`, tile `34_24`, The Great Sea.
2. With ground effects OFF, confirm the 60 FPS baseline still holds.
3. With ground effects ON, confirm FPS recovers from sub-1 and note the steady-state value.
4. Fly across tile boundaries so new ground-effect model types enter range; confirm there is no
   recurring multi-second stall (the sync-load burst should be gone; models should pop in within a
   few frames via the async decode worker).
5. Visually compare the 25-unit fade band and doodad placement against the pre-fix build; report any
   difference. The GPU-instancing guard excludes models with local lights/wireframe/reduced opacity,
   so those should be pixel-identical via the CPU fallback.
6. If FPS remains sub-1 with a stationary camera, the residual is the inherent per-instance cost of
   models that fail `SupportsGpuInstancedOpaque`; a separate operator-approved change (instance cap
   or renderer extension) would be required. Do not lower density/distance defaults without approval.
