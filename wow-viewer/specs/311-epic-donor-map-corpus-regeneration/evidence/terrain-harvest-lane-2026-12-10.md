# Receipt — Epic 311 T015: terrain harvest lane (US1, MVP)

**Date:** 2026-12-10 · **Owning spec:** Epic 311 / T015 · **Type:** bounded runtime proof on real approved-client, original-development and ghost ADT data.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort is unavailable in this harness; the active fallback `tencent/hy4-flash` was used for the delegated implementation slice. Recorded rather than implied to have been delegated to the requested model.

## 1. Task and premise check

T015 is the first US1 harvest lane. It must resolve a winning terrain source per selected tile and emit a development-frame 257×257 height lattice plus MCNR bytes and provenance, **without writing a merged ADT** (US2 owns the merge). The lane is read-only on the output ADT set. No premise was wrong; one input-data correction is recorded in §6: `16_40` cannot be resolved from the standard corpus base because its `16_39` anchor ADT is absent there, so the repaired base from T009 is used for that single tile.

## 2. Files changed

| File | Change |
|---|---|
| [`TerrainHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/TerrainHarvestLane.cs) | NEW (225 lines) — `TerrainHarvestSource`, `TerrainHarvestEvidence`, `TerrainHarvestCandidate`, `Harvest`, pure `BuildMcnrBytes` / `ComputeLatticeSha256`. Reuses `ApprovedClientAdtAdapter`, `MuseumPm4MapMerger.ReadDevelopmentAdtHeight257`, `DonorHeight257Sampler.SampleTile`. No writer calls. |
| [`TerrainHarvestSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/TerrainHarvestSupport.cs) | NEW (236 lines) — `harvest-terrain` CLI; writes only `.lattice.bin`, `.mcnr.bin`, `terrain-harvest-manifest.json`. |
| [`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs) | EDIT — `harvest-terrain` dispatch branch (line 124) + usage line. |
| [`TerrainHarvestLaneTests.cs`](../../../tests/WowViewer.Core.Tests/TerrainHarvestLaneTests.cs) | NEW (48 lines) — 3 client-root-free tests. |

No frozen files, no `WorldScene`/`ViewerApp` members, no source file above 2,000 lines. Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) was not touched.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell).

### 3.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug
```
**Exit code: 0.** `579 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:17.15`. (An earlier attempt hit transient DLL-copy locks from the operator-owned viewer PID 36832; the literal command above was re-run successfully with no process termination.)

### 3.2 Bounded real run — 8 tiles (standard base)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation harvest-terrain --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --ghost-dir wow-viewer/output/exports/ghost_portal_adt_311_t012 --out wow-viewer/output/exports/terrain-harvest-311-t015 --tolerance 133 --map development --tile 0_0 --tile 0_1 --tile 13_28 --tile 13_29 --tile 13_30 --tile 13_31 --tile 13_32 --tile 21_16
```
**Exit code: 0.** `tiles=8 original=2 donor=5 ghost=1 generated=0 failed=0`.

### 3.3 Bounded real run — 16_40 (repaired base)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation harvest-terrain --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/output/tmp/311-t009-base-repaired --ghost-dir wow-viewer/output/exports/ghost_portal_adt_311_t012 --out wow-viewer/output/exports/terrain-harvest-311-t015-16_40 --tolerance 133 --map development --tile 16_40
```
**Exit code: 0.** `tiles=1 original=1 donor=0 ghost=0 generated=0 failed=0`.

### 3.4 Focused tests
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~TerrainHarvestLane"
```
**Exit code: 0.** `Passed: 3, Failed: 0, Skipped: 0, Total: 3, Duration: 36 ms`.

### 3.5 Output containment
```
python -c "import os,glob; roots=['wow-viewer/output/exports/terrain-harvest-311-t015','wow-viewer/output/exports/terrain-harvest-311-t015-16_40']; [print(r,'adt=',len(glob.glob(r+'/**/*.adt',recursive=True)),'lattice=',len(glob.glob(r+'/candidates/*.lattice.bin')),'mcnr=',len(glob.glob(r+'/candidates/*.mcnr.bin')),'json=',len(glob.glob(r+'/*.json'))) for r in roots]; print('0_0 lattice bytes',os.path.getsize('wow-viewer/output/exports/terrain-harvest-311-t015/candidates/0_0.lattice.bin')); print('0_0 mcnr bytes',os.path.getsize('wow-viewer/output/exports/terrain-harvest-311-t015/candidates/0_0.mcnr.bin'))"
```
**Exit code: 0.**
```
wow-viewer/output/exports/terrain-harvest-311-t015 adt= 0 lattice= 8 mcnr= 8 json= 1
wow-viewer/output/exports/terrain-harvest-311-t015-16_40 adt= 0 lattice= 1 mcnr= 1 json= 1
0_0 lattice bytes 264196
0_0 mcnr bytes 114688
```

## 4. Criterion → evidence table

| Criterion | Evidence | Result |
|---|---|---|
| T015 lane resolves a winning terrain source per selected tile | manifest `source` per tile: 2 `OriginalDevelopment`, 5 `Donor`, 1 `GhostLowRes` (§3.2) + 1 `OriginalDevelopment` for `16_40` (§3.3) | PASS |
| Development-frame 257×257 height lattice produced | 9 `.lattice.bin` files, 264,196 bytes each = 257×257×4 float32 | PASS |
| MCNR bytes produced from the final lattice | 9 `.mcnr.bin` files, 114,688 bytes each = 256×448 | PASS |
| Per-tile provenance: source, evidence (SSD, `wdlDeltaYd`, transform, window), lattice hash | `terrain-harvest-manifest.json` per-tile `evidence` + `latticeSha256` + `mcnrSha256` (§5) | PASS |
| No merged ADT written; non-target fields untouched | 0 `.adt` files in either output root (§3.5) — candidate data only | PASS |
| Reuses existing sampler/adapter; no writer fork or round-trip | `TerrainHarvestLane.cs` calls `ApprovedClientAdtAdapter.ResolveAndSample`, `MuseumPm4MapMerger.ReadDevelopmentAdtHeight257`, `DonorHeight257Sampler.SampleTile`; no `PatchTileTerrainFromHeight257` / `LkAdtWriter` call | PASS |
| Client roots are runtime args, never source defaults | `--client-root` required; no client path in source | PASS |
| Build | `dotnet build wow-viewer/WowViewer.slnx -c Debug` exit 0, 0 errors | PASS |
| Focused tests | 3/3 | PASS |

## 5. Per-tile source, evidence and hashes

| tile | source | ssd | wdlDeltaYd | transform | window (x,y) | archive | lattice SHA-256 | MCNR SHA-256 |
|---|---|---|---|---|---|---|---|---|
| `0_0` | OriginalDevelopment | 424.453 | 6.5 | identity | (0, 16) | `<loose-original-development>` | `c541efa45931cde9aee47a3bccaf62c8e7eca94cebb533c9d412c7006a215107` | `daf52bb8ef312d07d4760a657fe1a4319c1a71343dc6b07ac73ce4e6523cfeaf` |
| `0_1` | OriginalDevelopment | 424.453 | 6.5 | identity | (0, 0) | `<loose-original-development>` | `faeff1c8802fd887f06354cbf4ab7cdfd052c94a358e267ab6727a712c03bf9a` | `0e37faa438a0638df6f615b968868e417a9dc0fd0df076b27cec03352cf814c2` |
| `13_28` | Donor | 0 | 0 | identity | (768, 241) | `...\Data\expansion.MPQ` | `0106188248501b2c2398c8b9fa5dc0584bb60cdb888be9a25109a6ec9296432d` | `f46c469978be5bc3a51b54618950759d521650d180fdc902844ce13d7fd5897f` |
| `13_29` | Donor | 0 | 0 | identity | (768, 241) | `...\Data\expansion.MPQ` | `0106188248501b2c2398c8b9fa5dc0584bb60cdb888be9a25109a6ec9296432d` | `f46c469978be5bc3a51b54618950759d521650d180fdc902844ce13d7fd5897f` |
| `13_30` | Donor | 0 | 0 | identity | (768, 241) | `...\Data\expansion.MPQ` | `0106188248501b2c2398c8b9fa5dc0584bb60cdb888be9a25109a6ec9296432d` | `f46c469978be5bc3a51b54618950759d521650d180fdc902844ce13d7fd5897f` |
| `13_31` | Donor | 0 | 0 | identity | (768, 241) | `...\Data\expansion.MPQ` | `0106188248501b2c2398c8b9fa5dc0584bb60cdb888be9a25109a6ec9296432d` | `f46c469978be5bc3a51b54618950759d521650d180fdc902844ce13d7fd5897f` |
| `13_32` | Donor | 0 | 0 | identity | (768, 241) | `...\Data\expansion.MPQ` | `0106188248501b2c2398c8b9fa5dc0584bb60cdb888be9a25109a6ec9296432d` | `f46c469978be5bc3a51b54618950759d521650d180fdc902844ce13d7fd5897f` |
| `21_16` | GhostLowRes | 0 | 0 | identity | (0, 0) | `<loose-ghost-adt>` | `259ed407692ce420a3c27c9ed3515f5ba1e756c9ac279133e8a53cf21a4d3fd0` | `fa32d95e400cb3053a8e5b0a042fe854df297197b9b58a9c1c500c9eacc556b1` |
| `16_40` | OriginalDevelopment | 0 | 0 | identity | (257, 630) | `<loose-original-development>` | `06e1d00034c6a9599960110648af68b6d7229c90b058f2b7dc563e2ad05f0271` | `f0a44ac7d41e5729b62a42327ed210edb8948bd88e995734b2790ffe377ef158` |

The five `13_2x` rows share one donor window (`Expansion01_48_15`, `expansion.MPQ`) — the ledger's bit-exact matches in that region all resolve there. `21_16` has no ledger row and is served by the ghost low-res ADT at the ghost output root. `16_40` is a self-donor row whose window anchors to tile `16_39` (the T007 anchor fix), resolved from the repaired base.

## 6. Notes / open items

- **`16_40` input-data gap, not a code defect.** Its ledger row (`windowX=257, windowY=630`) anchors to `16_39`, which is absent from `test_data/original_development`. Against that base the lane correctly throws `Self-donor ADT missing ... No stand-in donors are permitted.` (exit 1, 8 succeeded / 1 failed). The T007–T009 receipt documents that these corpus ADTs needed staged header repair; the repaired base at `wow-viewer/output/tmp/311-t009-base-repaired` resolves `16_40` cleanly. No single base root covers all 9 tiles, so the proof is split across §3.2 and §3.3.
- **`GeneratedWdlMprr` path is wired but not exercised** in this bounded set: no selected tile lacked both a ledger row and a ghost ADT. It reads a provided `--generated-dir` ADT through the same byte-level reader; wiring the live WDL+MPRL resolver inputs (`HybridTerrainHeightResolver.FromFallback`) remains a later slice.
- **No stand-in donors.** The adapter throws on a missing anchor ADT; the `16_40` failure against the standard base demonstrates this rather than silently substituting bytes.
- **Builds and unit tests do not prove runtime, visual, FPS, audio or real-client behaviour.** Operator owns live viewer confirmation. This receipt proves source resolution, candidate byte shapes, hashes and output containment only.
- Output roots: `wow-viewer/output/exports/terrain-harvest-311-t015/` and `wow-viewer/output/exports/terrain-harvest-311-t015-16_40/`.
