# §9.2 Receipt — Spec 305 US2 (T015–T020)

**Date:** 2026-12-05
**Scope:** Register and test candidate PM4 encodings with byte/bit traces, controls and explicit dispositions (FR-003, FR-004, SC-002).

## 1. Files changed

New owned services (`wow-viewer/src/core/WowViewer.Core.PM4/Research/`):
- `FieldHypothesisModels.cs`, `FieldTraceService.cs`, `FieldControlSampler.cs`, `HypothesisDispositionService.cs`

CLI (`wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`):
- `Pm4InvestigationCommandSupport.cs` (added `field-trace` subcommand)

Tests (`wow-viewer/tests/WowViewer.Core.Tests/`):
- `Pm4FieldHypothesisTests.cs` (3 tests)

Evidence:
- `evidence/hypothesis-register.json`, `evidence/field-observations.json`

No frozen reader or existing PM4 service was modified.

## 2. Verification commands and exit status

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/src/core/WowViewer.Core.PM4/WowViewer.Core.PM4.csproj -c Debug --nologo -v q` | 0 | Build succeeded, 0 errors |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --nologo -v q --filter "FullyQualifiedName~Pm4FieldHypothesisTests"` | 0 | 3/3 passed |
| `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-restore -- pm4-investigation field-trace --pm4 wow-viewer/test_data/development/World/Maps/development/development_14_50.pm4 --tile 14_50 --digest C67080005777DD1F --out wow-viewer/specs/305-pm4-investigation-regeneration/evidence` | 0 | H-01 256, H-02 463, H-03 16, H-04 16, H-05 16 observations |

## 3. Criterion → real-output evidence

| Criterion | Real output |
|---|---|
| FR-003 exact byte/bit ranges and owning records | [`hypothesis-register.json`](hypothesis-register.json) records H-01..H-05 with byte ranges and owning records. [`field-observations.json`](field-observations.json) carries exact offsets, e.g. `MPRR+<offset>+0x03 flags=0x..`, `MPRL+0x00=0x..`. |
| FR-003 frozen validation set and controls | Register pins `dev-2026-12-05-holdout`; `FieldControlSampler.Split` is deterministic (seed 305) and `ShuffledControl` marks every observation `IsControl` / `NegativeControl`. Test asserts reproducibility. |
| FR-004 raw vs inferred vs liquid attribution | `ObservationKind` separates `RawByte`, `Classification`, `LiquidSurface` and `InferredElevation`; H-02 liquid observations carry `Units: "yards"` and are never written as ground Z. |
| SC-002 explicit disposition | `HypothesisDispositionService` requires held-out support **and** a control; `Decoded` additionally requires held-out `InferredElevation` with units, position and absolute Z. Test covers Inconclusive → PredictiveOnly → Decoded transitions. |
| SC-002 no unsupported promotion | All five registered hypotheses remain `Registered`/`PredictiveOnly` in this slice — no elevation decode is claimed without held-out ADT-Z evidence. |

## 4. Residual / operator-owned

- No hypothesis is promoted to `Decoded` in this slice. Testing H-01..H-05 against untouched ADT elevations on held-out tiles is the next bounded step and remains open.
- MPRL/MSLK/MSCN record framing is owned by Spec 279; this trace records raw byte offsets only and makes no decode claim for those fields.
- No runtime, visual or client claim is made from this receipt.
