# Lighting skybox cold-start fix receipt — 2026-12-07

**Status: CODE FIX APPLIED. Build verified. Runtime / visual / FPS / GPU proof is NOT claimed — the operator must re-run `profile-coldstart`.**

## Measured finding (quoted verbatim)

From [`lighting-coldstart-38_23.json`](wow-viewer/output/tmp/lighting-coldstart-38_23.json):

> `lighting_coldstart_owner [warning] Frame 0 dominant Lighting sub-step is lighting_skybox_resolve at 539.22 ms peak (539.22 ms current), above the 50.0 ms threshold. Owner id: lighting_coldstart_owner.`

Supporting numbers from the same report:

| Field | Value |
|---|---|
| Frame 0 `TotalCpuMs` | 588.242 |
| Frame 0 `Lighting.DurationMs` | 542.6275 |
| Frame 0 `LightingSubSkyboxMs` / `LightingSubSkyboxPeakMs` | 539.2231 / 539.2231 |
| Frame 0 `LightingSubLitEvalPeakMs` | 0.0002 |
| Frame 0 `LightingSubGlobalUpdatePeakMs` | 1.2241 |
| Frame 0 `LightingSubOverlayFogPeakMs` | 0.3592 |
| Frames 1–4 `LightingSubSkyboxMs` | 0.0006 / 0.0007 / 0.0005 / 0.0004 |
| `Workload.SceneInitializationMs` | 542.839 |
| `DataSourceReadRequestCount` / `CacheMissCount` / `AverageUncachedReadMs` | 115 / 113 / 24.2025 |

The skybox sub-step is **99.4% of Lighting on frame 0**; every other Lighting sub-step is negligible. Frames 1–4 are ~0.0005 ms, so the cost is entirely **first-call cold `FileExists` probing**, not a recurring per-frame cost.

## Chosen approach: (A) Pre-warm during scene construction

**One line added to the existing `InitFromAdapter` init hook** in [`WorldScene.cs`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:997):

```csharp
_atmosphere.UpdateActiveSkyboxModel();
```

This calls the *same* method the Lighting stage calls at [`WorldScene.cs:3049`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:3049), but during construction — before the first `Render()`. The cold `FileExists` probes prime `MpqDataSource._existsCache`, `_clientStarsProbeComplete` and `_activeLightSkyboxSourcePath`. On frame 0 the Lighting call then short-circuits at the unchanged-source-path check ([`SceneAtmosphere.cs:499`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:499)) and costs ~0 ms.

### Why A, not B or C — code evidence

- **B (cache resolved skybox path) is a no-op for the measured case.** `ResolveClientStarsFallback` is *already* one-time guarded by `_clientStarsProbeComplete` ([`SceneAtmosphere.cs:539`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:539)), and `PrioritizeMdxLoad` is already guarded by the source-path-change check (`:499`). `ResolveClientSkyboxPath` *is* called every frame (`:494`) and does re-probe, but in the headless profiler `_lightService` is **null** — `LoadLighting` is only called by the interactive [`WorldLoaderService.cs:483`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/WorldLoading/WorldLoaderService.cs:483), never by [`ProductionWorldSceneProfiler.CreateWorldScene`](wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/ProductionWorldSceneProfiler.cs:216). With a null source path, `ResolveClientSkyboxPath` returns immediately (`:518`) and issues **zero** `FileExists` calls. Caching it would not remove a single millisecond from frame 0. Frames 1–4 already prove the repeated probes are cache hits (~0.0005 ms).
- **C (defer `PrioritizeMdxLoad`) removes only a fraction.** In the profiler the cold work is `ResolveClientStarsFallback` (up to 6 `FileExists` probes over `Environments\Stars\Stars.*` and `World\Environments\Stars\Stars.*`, [`SceneAtmosphere.cs:537-580`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:537)) plus `PrefetchModelBytes` → `ResolveCanonicalModelPath` fallbacks ([`WorldAssetManager.cs:1339`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldAssetManager.cs:1339), [`WorldAssetPathResolver.cs:87`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldAssetPathResolver.cs:87)). `PrefetchFile` itself is an async enqueue ([`MpqDataSource.cs:672-699`](wow-viewer/src/viewer/WoWViewer/DataSources/MpqDataSource.cs:672)), and `TryResolveFromFileSet` is dictionary hits ([`WorldAssetPathResolver.cs:252`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldAssetPathResolver.cs:252)). Deferring only `PrioritizeMdxLoad` would leave the dominant stars-probe block on frame 0.
- **A removes the whole cold set** with one line, no new members, no frozen-reader changes, and no change to which model is selected, LIT/DBC semantics, fog or visual output.

### Why the cold probes are expensive

`MpqDataSource.FileExists` ([`MpqDataSource.cs:548-605`](wow-viewer/src/viewer/WoWViewer/DataSources/MpqDataSource.cs:548)) misses `_existsCache` on first use and falls through to `MpqArchiveCatalog.FileExists` ([`MpqArchiveCatalog.cs:430-449`](wow-viewer/src/core/WowViewer.Core.IO/Files/MpqArchiveCatalog.cs:430)), which loops every archive calling `FindFileInArchive` — an O(probeLimit=256) hash walk per archive ([`MpqArchiveCatalog.cs:851-885`](wow-viewer/src/core/WowViewer.Core.IO/Files/MpqArchiveCatalog.cs:851)). Many archives × ~10 cold probes is consistent with 539 ms. No frozen reader was modified.

## Files changed

| File | Change |
|---|---|
| [`WorldScene.cs`](wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs:997) | +7 lines (6-line comment + 1 call) at the end of the existing `InitFromAdapter` init hook. No new `WorldScene`/`ViewerApp` members. 4706 → 4713 lines (+7, under the +15 cap). |

No other source file changed. The two pre-existing dirty `imgui.ini` files were **not** touched, staged or committed.

## Commands and exit status

| Command | Exit status | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | `0` | `0 Error(s)`, `511 Warning(s)` (all pre-existing: NU1902, CS8600/8602/8603/8618/8625/0436, CA2022/1416, xUnit analyzers). Build time 00:00:27.76. |
| `powershell -NoProfile -Command "(Get-Content wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs).Count"` | `0` | `4713` (was 4706; +7). |
| `git status --short` | `0` | `M imgui.ini`, `M wow-viewer/imgui.ini` (pre-existing, untouched), `M wow-viewer/src/viewer/WoWViewer/Terrain/WorldScene.cs` (this fix). |

No tests were added — the fix is a single call-site move in a GL-context-bound `WorldScene` constructor, which unit tests cannot instantiate. The existing `WorldRenderDiagnosticsTests` cold-start finding tests were not modified.

## Criterion → evidence table

| Criterion | Evidence | Status |
|---|---|---|
| Measured finding quoted | Section above, verbatim from report `Findings[0]` | Met |
| Dominant sub-step identified from measurement | `LightingSubSkyboxPeakMs 539.2231` vs all other sub-steps ≤ 1.2241 | Met |
| Approach justified against B and C | Code-evidence section above; `_lightService` null in profiler, stars fallback already one-time guarded | Met |
| Cold work removed from frame 0 | Pre-warm call in `InitFromAdapter` runs before first `Render()`; frame-0 call short-circuits on unchanged source path | Met by code inspection; **runtime confirmation operator-owned** |
| No skybox-selection / LIT / DBC / fog / visual change | Same `UpdateActiveSkyboxModel()` call, same inputs, earlier invocation only; no constants, paths or branches changed | Met |
| No new `WorldScene`/`ViewerApp` members | One call in existing method; no field/property added | Met |
| `WorldScene.cs` growth < 15 lines | 4706 → 4713 = +7 | Met |
| Frozen readers untouched | Only `WorldScene.cs` modified | Met |
| Dirty `imgui.ini` preserved | `git status --short` shows both still `M`, untouched | Met |
| Build exit 0, 0 errors | Command table above | Met |
| Docs updated or explicitly not needed | No operator-visible behavior change; `docs/CLI-TOOLS.md` needs no edit | Met (no doc change) |
| Runtime / FPS / visual proof | Not claimed; operator re-run required | **Operator-owned** |

## Known trade-off (reported, not hidden)

Moving the cold probes into construction shifts ~539 ms from frame 0 into `SceneInitializationMs` (542.839 ms → expected ~1080 ms). The `scene-initialization-stall` diagnostic fires at ≥ 1000 ms ([`WorldRenderDiagnostics.cs:128`](wow-viewer/src/core/WowViewer.Core.Runtime/World/WorldRenderDiagnostics.cs:128)), so the operator re-run may show that warning in place of `lighting_coldstart_owner`. Total time-to-first-frame is unchanged; the stall now sits in the loading phase instead of the first rendered frame, which is what the task requires. If the operator wants that warning gone too, the bounded follow-up is to prime the same paths during `MpqDataSource` construction (which the profiler times *before* `initializationTimer.Start()`), not to raise the diagnostic threshold.

A second residual: in interactive mode `LoadLighting` ([`SceneAtmosphere.cs:407`](wow-viewer/src/viewer/WoWViewer/Terrain/Scene/Atmosphere/SceneAtmosphere.cs:407)) runs *after* construction and may set a DBC skybox path different from the pre-warmed stars path, so the first interactive frame after a map load can still pay a cold probe for that DBC path. This is pre-existing behavior, is not the measured headless case, and was left unchanged to keep this fix bounded.

## Operator-owned re-run (exact command)

Re-run the same cold-start profile with the same client root, WDT, tile and build label as the measured report. PowerShell 7 compatible:

```powershell
dotnet run --project wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/WowViewer.Tool.ValidationCapture.csproj -c Debug -- `
  profile-coldstart `
  --client-root "<same-client-root>" `
  --map-input "World\Maps\Azeroth\Azeroth.wdt" `
  --tile-x 38 --tile-y 23 `
  --output "wow-viewer/output/tmp/lighting-coldstart-38_23-fixed.json"
```

Success criterion for the re-run: `findings[].code == "lighting_coldstart_owner"` is absent and frame 0 `LightingSubSkyboxMs` is near zero (frames 1–4 baseline ≈ 0.0005 ms). The operator owns this capture; no GPU/client capture was run as part of this task.

**No runtime, visual, FPS, GPU or real-client claim is made in this receipt. Build success is not runtime proof.**
