# Epic 321 T012 — direct client → output path (evidence)

**Date**: 2026-12-17
**Task**: T012 [US3] — add the direct client → output path; the plan carries the native donor
address and the C# writer reads the client MPQ + the native paint.
**Contract**: [`../contracts/direct-remix-plan.md`](../contracts/direct-remix-plan.md)
**Model note**: the preferred delegate model `deepseek/deepseek-v4.1-flash-1017` is not
configured on this harness; implementation ran on the available `tencent/hy4-flash` model.

## What changed

- New command `inspect development-direct-remix` in
  [`DevelopmentDirectRemixSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/DevelopmentDirectRemixSupport.cs),
  registered in [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs).
  It accepts only `--plan` and `--out` — there is no archive/coarse-index option.
- New strict plan contract
  [`contracts/direct-remix-plan.md`](../contracts/direct-remix-plan.md): output map, target tile,
  donor client root, build label, donor map/tile and 256 per-chunk native donor addresses or
  hole markers. Chunk vocabulary (`verdict`/`source`/`hole_reason`) is reused from Spec 319's
  stitch plan with `build` replacing the zarr `rev`.
- Fine terrain (MCVT/MCNR/MSH/MCCV/MH2O/flags/hole mask) is read from the donor ADT bytes in the
  client MPQ through `MpqArchiveCatalog`; fine paint (MCLY stack + native 64×64 MCAL) is read
  from the PAINT1 dump. Output is written through `LkAdtWriter.BuildBytePreserving` /
  `WriteBytePreserving`, plus a minimal WDT/WDL and a 257-row `manifest.parquet`.
- `DevelopmentChunkStitchSupport.cs` and all frozen readers are untouched. No viewer change.
- New `DevelopmentDirectRemixTests.cs` (9 tests) uses synthetic MPQ + synthetic PAINT1 fixtures
  only; no client root and no real archive is read.

## Verification (exact commands, real output)

### 1. Build

```
$ dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q
    247 Warning(s)
    0 Error(s)

Time Elapsed 00:00:12.04
```
Exit code 0. (Warnings are pre-existing UI-reference/analyzer warnings.)

### 2. Focused tests

```
$ dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~DirectRemix|FullyQualifiedName~AdtNativePaintDump"
Test run for I:\parp\parp-tools\wow-viewer\tests\WowViewer.Core.Tests\bin\Debug\net10.0\WowViewer.Core.Tests.dll (.NETCoreApp,Version=v10.0)
A total of 1 test files matched the specified pattern.

Passed!  - Failed:     0, Passed:    14, Skipped:     0, Total:    14, Duration: 793 ms - WowViewer.Core.Tests.dll (net10.0)
```
Exit code 0. 9 DirectRemix + 5 AdtNativePaintDump tests.

### 3. Full gate

```
$ pwsh -NoProfile -File wow-viewer/scripts/verify-all.ps1 -SkipBuild
=== 1/4 Build (skipped) ===
=== 2/4 Focused C# gates ===
Passed!  - Failed:     0, Passed:   161, Skipped:     0, Total:   161, Duration: 2 s - WowViewer.Core.Tests.dll (net10.0)
[PASS] csharp-gates - dotnet test exit 0
=== 3/4 Python pytest (v316 + v319) ===
259 passed in 47.03s
[PASS] pytest - pytest exit 0
=== 4/4 Python ruff ===
All checks passed!
[PASS] ruff - ruff exit 0

=== Summary ===
csharp-gates     PASS  dotnet test exit 0
pytest           PASS  pytest exit 0
ruff             PASS  ruff exit 0
ALL GATES PASSED
```
Exit code 0.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| New bounded command writes a valid LK ADT from a plan carrying native donor addresses | `development-direct-remix` registered in `Program.cs`; `Run_SyntheticMpqAndPaint_WritesValidAdt` asserts the ADT exists and `AdtValidateSupport.Validate` reports `Passed=1, Failed=0` |
| Fine path reads client MPQ + native paint only | `ReadDonorAdt` uses `MpqArchiveCatalog.ReadFile`; `NativePaintDump.Read` parses PAINT1; `BuildPaint` rebuilds MCLY/MCAL from the dump. `Run_SyntheticMpqAndPaint_WritesValidAdt` asserts the output chunk carries 2 layers and 4096 native alpha bytes at `0x80` |
| No coarse-index / archive read on the fine path | `FinePath_NeverReferencesACoarseIndexOrArchiveReader` asserts the source contains none of `DonorArchiveReader`, `ReadChunkSignal`, `ReadSignal`, `alpha_256`, `NativeMpqService`, `"--archive"`; `ParseArguments(["--archive", ...])` returns `unknown option --archive`. The command accepts only `--plan` and `--out`; the summary prints `coarse_index_reads = 0` |
| Per-chunk source or hole, manifest row per chunk | Strict 256-entry plan contract; `Run_HolesStayFlatAndAreRecordedInManifest` asserts hole chunks are flat with no layers; manifest row count asserted as 257 (1 tile + 256 chunks) |
| WDT/WDL synthesis | `Run_SyntheticMpqAndPaint_WritesValidAdt` asserts both files exist |
| Determinism | `Run_TwoRunsAreByteIdentical` compares ADT, WDT, WDL and manifest bytes across two runs |
| Named skip for absent donor ADT | `Run_MissingDonorAdt_IsNamedSkip` asserts exit 2 with `donor-adt-missing` |
| Viewer unchanged | No viewer file touched; operator-owned visual proof remains T014 |

## Proof gaps (operator-owned)

- T013: bounded direct path on a real client tile + `adt validate` (requires an operator-owned
  MPQ read; this slice used synthetic fixtures only).
- T014: viewer smoke of the output tile.
- No runtime, visual, FPS, audio or real-client claim is made from these gates.
