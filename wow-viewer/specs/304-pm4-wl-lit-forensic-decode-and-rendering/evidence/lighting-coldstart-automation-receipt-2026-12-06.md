# Lighting cold-start capture automation receipt — 2026-12-06

**Status: AUTOMATION ONLY. No GPU/client capture was run. No runtime, visual, FPS or GPU proof is claimed.**

## What changed

The headless production WorldScene profiler now has a `profile-coldstart` command. It runs zero warmup frames by default (measured frame 0 is the cold start), measures 5 frames by default, and emits a finding that names the dominant frame-0 Lighting sub-probe when its persisted peak exceeds 50.0 ms. `profile-render` is unchanged when the new flag/path is not used.

## Commands and exit status

All commands were run from `i:/parp/parp-tools` on 2026-12-07 UTC.

| Command | Exit status | Result |
|---|---|---|
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | `0` | `0 Error(s)`, `558 Warning(s)` (all pre-existing: NU1902, CS8600/8602/8603/8604/8618/8625/0436/0652, CS0436, CA2022/1416, xUnit analyzers). Build time 00:00:13.11. |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug --no-restore && dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~WorldRenderDiagnosticsTests"` | `0` | `Passed! - Failed: 0, Passed: 7, Skipped: 0, Total: 7, Duration: 130 ms`. |
| `dotnet run --project wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/WowViewer.Tool.ValidationCapture.csproj -c Debug --no-build -- profile-coldstart --help` | `0` | Full usage printed, including defaults (`--warmup-frames 0`, `--frames 5`), owner-finding contract and the agent GPU caveat. |
| `dotnet run --project wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/WowViewer.Tool.ValidationCapture.csproj -c Debug --no-build -- profile-coldstart --client-root "<client-root>" --map-input "World\Maps\Azeroth\Azeroth.wdt" --output "wow-viewer/output/tmp/lighting-coldstart-dryrun.json" --tile-x 38 --tile-y 23 --dry-run` | `2` | Clear validation error, no crash, no GL context: `[MpqData] Loading game folder: <client-root>` / `Lighting cold-start profile dry-run failed: FileNotFoundException: WDT input was neither a local file nor an asset in the configured client.` Expected with a placeholder root; the dry-run branch returns before `HeadlessContext` construction. |
| `git status --short` | `0` | Six intended files modified; two pre-existing `imgui.ini` files still `M` and untouched. |

An initial test run failed (`Failed: 1, Passed: 6`) because the serialization fixture used sub-threshold peak values (11–16 ms) while asserting an owner finding. The fixture was corrected to a 500.23 ms peak; the rerun above is 7/7. No production code changed as a result.

## Files changed

| File | Change |
|---|---|
| [`WorldRenderDiagnostics.cs`](wow-viewer/src/core/WowViewer.Core.Runtime/World/WorldRenderDiagnostics.cs:71) | Added `ColdStartLightingDominantThresholdMs = 50.0`, optional `includeColdStartLightingFinding` on `Build`, and `BuildColdStartLightingFinding` with the six sub-probe peak/current selectors. Emits `lighting_coldstart_owner` (warning) or `lighting_coldstart_no_dominant_substep` (info). |
| [`ProductionWorldSceneProfiler.cs`](wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/ProductionWorldSceneProfiler.cs:138) | Added optional `coldStart` parameter to `Run`; passes the flag to `WorldRenderDiagnostics.Build` and switches the renderer label to `headless-production-world-scene-coldstart` only in cold-start mode. Frame capture and `WriteJsonAtomically` are unchanged. |
| [`ValidationCaptureCommand.cs`](wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/ValidationCaptureCommand.cs:29) | Added `profile-coldstart` dispatch, handler (defaults: 0 warmup, 5 measured), dry-run path, owner-finding console echo, and `ShowProductionColdStartProfileUsage`. `profile-render` handler untouched. |
| [`WorldRenderDiagnosticsTests.cs`](wow-viewer/tests/WowViewer.Core.Tests/WorldRenderDiagnosticsTests.cs:158) | Four tests: dominant owner naming, informational no-dominance case, default omission, and JSON serialization of all 12 Lighting sub-probe fields. |
| [`CLI-TOOLS.md`](wow-viewer/docs/CLI-TOOLS.md:407) | New `profile-coldstart` section with operator command template, expected JSON fields, threshold and GPU-ownership note; companion-tool table updated. |
| This receipt | New file. |

No changes to `WorldScene`, `ViewerApp`, rendering behavior, lighting visuals, or frozen MPQ/CASC readers. No staging or committing was performed.

## JSON field verification

`ProductionWorldSceneProfiler.WriteJsonAtomically` serializes with `new JsonSerializerOptions { WriteIndented = true }` — no custom converter, no naming policy. `WorldRenderFrameStats` exposes the 12 Lighting sub-probe values as public `init` properties, which System.Text.Json serializes by default. The test `Serialize_ReportIncludesAllLightingSubProbeFields` parses the serialized report and asserts all 12 fields exist under `Frames[0].Stats` with PascalCase names, and that the owner finding is present. No converter fix was needed.

Fields that name the owner in the report:

- `Findings[].Code` — `lighting_coldstart_owner` when a frame-0 Lighting sub-probe peak exceeds 50.0 ms; otherwise `lighting_coldstart_no_dominant_substep`.
- `Findings[].Severity` — `warning` for the owner case, `info` otherwise.
- `Findings[].Detail` — names the sub-step (`lighting_time_of_day`, `lighting_light_service`, `lighting_skybox_resolve`, `lighting_lit_evaluate`, `lighting_global_skydome`, `lighting_overlay_fog`) with its peak and current ms.
- `Frames[0].Stats.LightingSub<Name>PeakMs` / `LightingSub<Name>Ms` — the raw 12 values behind the finding.

## Criterion → evidence table

| Criterion | Evidence | Status |
|---|---|---|
| Cold-start command with 0 warmup and small measured count | `ValidationCaptureCommand.cs` defaults `warmupFrames = 0`, `frames = 5`; help output confirms both | Met |
| First frame stats carry all six Lighting sub-probes and peaks | `ProductionWorldSceneProfiler.cs` still adds `new WorldRenderDiagnosticFrame(frame, scene.LastRenderFrameStats)`; serialization test asserts all 12 fields | Met |
| JSON report under operator-supplied `--output` | `WriteJsonAtomically(outputPath, report)` unchanged; docs template uses a repo-relative output path | Met |
| Warning finding names dominant sub-step above documented threshold with owner id | `WorldRenderDiagnostics.cs:194-199`; `Build_ColdStartFindingNamesDominantLightingSubStep` passes | Met |
| Informational finding when no sub-step dominates | `WorldRenderDiagnostics.cs:202-205`; `Build_ColdStartFindingIsInformationalWhenNoSubStepDominates` passes | Met |
| `profile-render` behavior unchanged | `coldStart` defaults to `false`; `Build` flag defaults to `false`; renderer label unchanged; `Build_OmitsColdStartFindingByDefault` passes | Met |
| Six Lighting sub-probe fields serialize | `Serialize_ReportIncludesAllLightingSubProbeFields` passes; no converter in `WriteJsonAtomically` | Met |
| Docs with `<client-root>` placeholder and expected fields | `docs/CLI-TOOLS.md` new section | Met |
| Agent did not run GPU/client capture | Only `--help` and `--dry-run` executed; dry-run returns before `HeadlessContext` | Met |
| No new `WorldScene`/`ViewerApp` members | Neither file appears in `git status` | Met |
| Pre-existing dirty `imgui.ini` preserved | `git status --short -- imgui.ini wow-viewer/imgui.ini` shows both still `M`, untouched | Met |
| Build exit 0, 0 errors | Command table above | Met |
| Owner identified by measurement | No real capture was run; the command is ready but the dominant sub-step remains unmeasured | **Not met — operator capture required** |

## Exact operator command template

Run from `i:/parp/parp-tools` in PowerShell 7. Replace `<client-root>` with the 0.5.3 client root at runtime; never commit a machine-local path.

```powershell
dotnet run --project wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/WowViewer.Tool.ValidationCapture.csproj -c Debug -- `
  profile-coldstart `
  --client-root "<client-root>" `
  --map-input "World\Maps\Azeroth\Azeroth.wdt" `
  --tile-x 38 --tile-y 23 `
  --output "wow-viewer/output/tmp/lighting-coldstart-38_23.json"
```

`--tile-x 38 --tile-y 23` targets `Azeroth_23_38.adt`; use `--tile-x 39` for the alternate tile. Add `--dry-run` to validate inputs without opening a GL context. The operator owns this run; agents must not execute it against a real client root.

## Remaining gaps

- The actual dominant Lighting sub-step is still unmeasured. The command names it automatically once the operator runs the capture; no fix is prescribed by the finding.
- The placeholder dry-run exits `2` with a clear validation error because no client root exists in this environment. This is the documented acceptable dry-run outcome; no GL context was created.
- No runtime, visual, FPS, GPU or real-client claim is made. Build and unit-test success are not runtime proof.
