# Receipt — Epic 311 T025–T027: structural validity, era-specific liquid, G3 gate (US2 close)

**Date:** 2026-12-10 · **Owning spec:** Epic 311 / T025–T027 · **Type:** source + focused tests + bounded real file-level runtime proof on the 2-tile merged output.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort is not selectable in this harness (no model-pinning tool is exposed). The active fallback `tencent/hy4-flash` performed the work. Per AGENTS §2 the three tasks were treated as disjoint slices (T025 validator + gate, T026 liquid resolver, T027 G3 CLI) with file-based verification; the harness exposes no sub-agent result channel, so the slices were executed sequentially in one context rather than in parallel delegates. Recorded rather than implied to have used the requested model or parallel delegates.

## 1. Task and premise check

T021–T024 are DONE and their receipt is the baseline. The open items named in that receipt — structural gate, era-specific liquid, G3 gate — are exactly T025–T027. No premise was wrong. The `plan.md` DRAFT/scope-freeze header is treated as superseded for these three named tasks by the operator's explicit task text, as in the prior receipt.

One premise needed correction during implementation: the operator's "every MCNK has MCSE/MCMS/MCRW/MCBB/MCMT present" is implemented as **preserved relative to base** — a subchunk absent in the base must stay absent, because inventing one would itself be a silently defaulted field. The real development tiles carry `MCSE` in all 256 MCNKs and no `MCMS`/`MCRW`/`MCBB`/`MCMT`; the gate therefore checks exact presence-and-bytes parity with the base, not a fixed mandatory set. `HoleMask` is never cleared; the negative control explicitly zeroes a non-zero HoleMask and confirms the gate fails.

## 2. Files changed

| File | Change |
|---|---|
| [`AdtStructuralValidator.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/AdtStructuralValidator.cs) | NEW (347 lines) — `StructuralValidationResult` + `AdtStructuralValidator.Validate(base, output, tile)`. Compares 9 named MCNK header fields × 256 chunks (Flags with MCCV bit `0x40` masked, IndexX/Y, NLayers, AreaId, HoleMask, PosX, PosY, BaseHeight), preserved subchunk payloads (`MCSE/MCMS/MCRW/MCBB/MCMT/MCLV/MCLY/MCAL/MCSH`), `MVER/MCRF/MFBO` top-level payloads, and skybox-bearing `MODF` ShowSkybox rows + backdrop M2 `MDDF` rows. Rejects unexpected new subchunks/top-level chunks. |
| [`EraLiquidResolver.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/EraLiquidResolver.cs) | NEW (483 lines) — LQ19 parser, `DetectTargetFormat`, `Resolve` (native preserved unless formats differ), MCLQ→MH2O and MH2O→MCLQ conversion through `LiquidConverter`, canonical MH2O serializer, byte-level MH2O append with `MHDR.ofsMH2O` fix and equal-length MCLQ in-place replacement. |
| [`UnifiedMergeService.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/UnifiedMergeService.cs) | EDIT (938 → 981 lines) — `UnifiedApplyOptions.EnforceStructuralValidity` (default true), `UnifiedApplyResult.StructuralViolations`, G3s gate before each ADT write, and `ApplyLiquidStage` now reads the LQ19 candidate before the PM4 fallback. |
| [`UnifiedMergeSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/UnifiedMergeSupport.cs) | EDIT (216 → 222 lines) — `merge-unified --apply` prints `G3s VERDICT` and returns false (nonzero exit) on any structural violation. |
| [`G3VerificationSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/G3VerificationSupport.cs) | NEW (272 lines) — `verify-g3` CLI: `adt validate` 100%, two-run SHA-256 determinism, one review file per tile with all 28 fields, G3s structural check, optional JSON report. |
| [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs) | EDIT — one `case "verify-g3"` registration. |
| [`AdtStructuralValidatorTests.cs`](../../../tests/WowViewer.Core.Tests/AdtStructuralValidatorTests.cs) | NEW (350 lines) — 9 tests incl. four negative controls and an apply-level fail-closed test. |
| [`EraLiquidResolverTests.cs`](../../../tests/WowViewer.Core.Tests/EraLiquidResolverTests.cs) | NEW (225 lines) — 7 tests with a synthetic MCLQ byte-level fixture. |
| [`UnifiedMergeServiceTests.cs`](../../../tests/WowViewer.Core.Tests/UnifiedMergeServiceTests.cs) | EDIT — the two-chunk byte-preservation fixture opts out of G3s explicitly; all other tests unchanged. |

No frozen files, no `WorldScene`/`ViewerApp` members, no writer fork, no `LkAdtReader`→`LkAdtWriter` round-trip, no source file above 2,000 lines (largest new file 483; merge service 981). Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) was not touched. Nothing was staged or committed.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell).

### 3.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug
```
**Exit code: 0.** Final run: `18 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:06.16` (all warnings pre-existing: NU1902, CS86xx, CA2014, UI_REFERENCE_CHECK).

### 3.2 Focused tests
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~UnifiedMergeService|FullyQualifiedName~ThreeWayMergeEngineUnified|FullyQualifiedName~AdtStructuralValidatorTests|FullyQualifiedName~EraLiquidResolverTests"
```
**Exit code: 0.** `Passed: 36, Failed: 0, Skipped: 0, Total: 36, Duration: 301 ms`.

```
dotnet test wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --filter "FullyQualifiedName~UnifiedMergeSupportTests"
```
**Exit code: 0.** `Passed: 7, Failed: 0, Skipped: 0, Total: 7, Duration: 25 ms`.

### 3.3 G3 verification on the real 2-tile output
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll verify-g3 --run1 wow-viewer/output/exports/unified-merge-311-t021-t024/merged-final --run2 wow-viewer/output/exports/unified-merge-311-t021-t024/merged-final-run2 --base wow-viewer/test_data/original_development --reviews wow-viewer/output/exports/unified-merge-311-t021-t024/accepted --map development --out wow-viewer/output/exports/unified-merge-311-t021-t024/g3-verification.json
```
**Exit code: 0.** Real output:
```
=== G3 verification: map=development ===
[G3-validate] files=2 passed=2 FAILED=0
[G3-validate] PASS
[G3-determinism] tiles=2 mismatches=0
[G3-determinism] PASS
[G3-reviews] files=2 fieldChecks=56 mergedTiles=2 failures=0 fieldsPerTile=28
[G3-reviews] PASS
[G3s] ok tile=0_0 mcnk=256 fields=2304 subchunks=256 skyboxRows=0
[G3s] ok tile=13_28 mcnk=256 fields=2304 subchunks=256 skyboxRows=0
[G3s] tiles=2 violations=0
[G3s] PASS
G3 VERDICT: PASS (validate=True determinism=True reviews=True structural=True)
report=wow-viewer/output/exports/unified-merge-311-t021-t024/g3-verification.json
```
`fieldChecks=56` = 28 fields × 2 review files. `fields=2304` = 9 header fields × 256 MCNKs per tile. `skyboxRows=0` is honest: neither real base tile carries a ShowSkybox `MODF` row or a backdrop-classified M2 row; the skybox check is exercised by the synthetic fixture in §3.5.

### 3.4 Real apply with the new gate, and byte identity
```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/unified-merge-311-t025-t027/merged-gated --map development --proposals wow-viewer/output/exports/unified-merge-311-t021-t024/accepted --pm4 wow-viewer/test_data/original_development/World/Maps/development --minimap wow-viewer/output/exports/mccv_minimap_proof_full/World/Textures/Minimap
```
**Exit code: 0.** Real output (tail):
```
merge-unified apply: accepted=22 skipped=34 written=2 tiles=2 warnings=5
G3s VERDICT: PASS tilesChecked=2 violations=0
```
The five warnings are unchanged from the T021–T024 receipt (two no-grounded-liquid PM4 files, the deferred per-MCNK texture rewrite, and two honest magic-only `13_28.*.bin` candidates). SHA-256 of the gated output vs the pre-gate `merged-final`:
```
development_0_0.adt 7ce5b4a7f96708e87effce9c1755b3e836ee46dd2a4c09dfc8c8a0f734bee768 7ce5b4a7f96708e87effce9c1755b3e836ee46dd2a4c09dfc8c8a0f734bee768 True
development_13_28.adt 9b64feb9ea851d6349a64183ea71b43ceee7aaf67c0cb5a7fa8e5bcab1a68d6f 9b64feb9ea851d6349a64183ea71b43ceee7aaf67c0cb5a7fa8e5bcab1a68d6f True
```
The gate did not alter the accepted output bytes.

### 3.5 Negative controls

Unit-level (included in the 36/36 above): `NegativeControlDefaultedHoleMaskFails` zeroes a non-zero HoleMask on MCNK[6] and fails with `MCNK[6]: HoleMask changed`; `NegativeControlDefaultedAreaIdFails`, `NegativeControlMissingMcseFails`, `NegativeControlFrankensteinSubchunkFails` and `SkyboxWmoAndM2RowsAreCheckedAndDroppingThemFails` cover the other named fields. `ApplyFailsClosedWhenTileIsStructurallyIncomplete` writes 0 ADTs for a 200-MCNK tile.

CLI-level fail-closed control. Fixture built by [`make_g3s_cli_negative.py`](../../../output/tmp/make_g3s_cli_negative.py) (200 MCNKs instead of 256):
```
python wow-viewer/output/tmp/make_g3s_cli_negative.py
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll merge-unified --apply --terrain-manifest wow-viewer/output/exports/terrain-harvest-311-t015/terrain-harvest-manifest.json --field-manifest wow-viewer/output/exports/field-harvest-311-t016-t019-final/field-harvest-manifest.json --candidates wow-viewer/output/exports/field-harvest-311-t016-t019-final --base wow-viewer/output/tmp/g3s-cli-negative/base --out wow-viewer/output/tmp/g3s-cli-negative/out --map development --proposals wow-viewer/output/exports/unified-merge-311-t021-t024/accepted --tile 0_0
```
**Exit code: 1 (expected).** Real output (tail):
```
merge-unified apply: accepted=11 skipped=28 written=0 tiles=0 warnings=5
warning: 0_0: G3s structural gate FAILED; no ADT written
G3s VERDICT: FAIL tilesChecked=0 violations=1
G3s FAIL: 0_0: 2 G3s violation(s): 0_0: base MCNK count 200, expected 256; 0_0: output MCNK count 200, expected 256
```
No ADT was written to the output root.

### 3.6 Era-specific liquid fixture note

No real MCLQ-bearing tile exists in the bounded 2-tile merged corpus (both PM4 files have no grounded liquid, so `MH2O` was kept from base in §3.4). The T026 test therefore uses a **synthetic byte-level fixture**: an `MclqChunk` built with the production serializer (81 vertices, 64 river tile flags, 2 flow vectors) framed by the production `LiquidHarvestLane.Serialize` as `LQ19`/era 2. Conversion runs through the real `LiquidConverter.MclqToMh2o`; the test asserts the resulting MH2O parses to one river instance with `XOffset=0, Width=8, Height=8, HeightMap.Length=81`. Native-format tests assert byte identity for MH2O→MH2O and MCLQ→MCLQ with `Converted=false`.

## 4. Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| T025 G3s structural check covers flags/AreaId/NLayers/HoleMask/positions/MCSE/MCMS/MCRW/MCBB/MCMT/MFBO | `AdtStructuralValidator` 9 fields × 256 MCNKs + preserved subchunks + `MFBO`; §3.3 `fields=2304 subchunks=256` per tile | PASS — 2/2 real tiles, 0 violations |
| T025 skybox placements and WMO ShowSkybox flag intact | `CheckSkybox` MODF row scan (`0x40000`) + MMDX/MDDF backdrop classifier; synthetic test asserts 2 rows checked and detects a cleared flag | PASS — synthetic 2/2 rows; real tiles have 0 such rows (honest) |
| T025 no field silently defaulted / no Frankenstein ADT | presence-and-bytes parity with base; negative controls for defaulted HoleMask, AreaId, missing MCSE, unexpected subchunk | PASS — 4/4 negative controls fail as expected |
| T025 gate wired into `merge-unified --apply`, fails closed | §3.4 positive `G3s VERDICT: PASS`; §3.5 CLI negative exit 1, `written=0` | PASS |
| T026 preserve donor native liquid format | `EraLiquidResolver.Resolve` returns native bytes with `Converted=false` when formats match; two unit tests | PASS — 2/2 byte-identical |
| T026 convert only when target requires, via `LiquidConverter` | MCLQ→MH2O test asserts `Converted=true`, reason names `LiquidConverter.MclqToMh2o`, parsed instance is river 8×8 | PASS |
| T026 no fabricated surface | empty LQ19 candidate writes nothing; PM4 fallback unchanged with explicit warning | PASS |
| T027 `adt validate` 100% | §3.3 `[G3-validate] files=2 passed=2 FAILED=0` | PASS |
| T027 two-run SHA-256 determinism | §3.3 `[G3-determinism] tiles=2 mismatches=0`; §3.4 gated output byte-identical to pre-gate | PASS |
| T027 one review file per tile covering all fields | §3.3 `[G3-reviews] files=2 fieldChecks=56 mergedTiles=2 failures=0 fieldsPerTile=28` | PASS |
| Build + focused tests | §3.1–3.2 | PASS — exit 0; 36/36 + 7/7 |

## 5. Limitations and proof boundary

- **Builds and unit tests do not prove runtime, visual, FPS, audio or real-client behaviour.** The CLI runs in §3.3–§3.5 are file-level runtime proof only. Operator live-viewer confirmation (G5) remains owed.
- The G3 gate ran on 2 real tiles, not the full 12-tile propose set; only 2 tiles have a root base ADT in the bounded source corpus. The 12-tile apply is not claimed.
- `MCLY`/`MCAL`/`MCSH` remain preserved from base with an explicit warning; their per-MCNK rewrite is still deferred to the texture lane. The structural validator currently requires them byte-identical to base, so a future texture-lane rewrite must update that contract explicitly.
- `MCLQ` is excluded from the preserved-subchunk set because it is a liquid field owned by T026 and may legitimately convert to MH2O. MH2O→MCLQ writes only into equal-length existing MCLQ subchunks; a legacy target with no existing subchunk gets a warning and native bytes, never fabricated offsets.
- `BeforeSha256` remains `n/a` (US1 manifests carry candidate hashes, not base-field hashes); full per-field lineage is T029, out of scope.
- The requested delegate model was unavailable; see the delegation note at the top.

## 6. Output roots

- Gated merged ADTs: `wow-viewer/output/exports/unified-merge-311-t025-t027/merged-gated/World/Maps/development/`
- G3 report: `wow-viewer/output/exports/unified-merge-311-t021-t024/g3-verification.json`
- CLI negative-control fixture: `wow-viewer/output/tmp/g3s-cli-negative/`
- Inspection helpers: `wow-viewer/output/tmp/inspect_adt_structure.py`, `wow-viewer/output/tmp/diff_mcnk_headers.py`, `wow-viewer/output/tmp/make_g3s_cli_negative.py`
