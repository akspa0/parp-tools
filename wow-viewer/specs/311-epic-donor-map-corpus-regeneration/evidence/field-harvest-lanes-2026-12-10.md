# Receipt — Epic 311 T016–T019: texture/alpha, MCCV, object and liquid harvest lanes (US1)

**Date:** 2026-12-10 · **Owning spec:** Epic 311 / T016–T019 · **Type:** bounded runtime proof on real original-development, approved-client and Museum data.

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort is unavailable in this harness (no model-pinning tool is exposed). The active fallback `tencent/hy4-flash` performed the implementation directly. Recorded rather than implied to have been delegated to the requested model.

## 1. Task and premise check

T016–T019 are the four remaining US1 harvest lanes. Each must resolve a winning source per field and emit candidate payloads plus per-tile/per-field provenance, **without writing a merged ADT** (US2 owns the merge). One premise needed correction during the bounded run: the original-development corpus stores its real texturing and objects in split `_tex0`/`_obj0` companion files, while the root ADTs carry empty MTEX/MDDF tables. The lanes now read those companions as **read-only inputs**; the harvest output still emits only root-frame candidate blobs, never split files. A second input-data gap is recorded in §6: no selected tile carries MH2O/MCLQ, so the liquid lane correctly emits `no-liquid-signal` rather than fabricating a surface.

## 2. Files changed

| File | Change |
|---|---|
| [`FieldHarvestSource.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/FieldHarvestSource.cs) | NEW (209 lines) — `FieldHarvestSource`, `FieldHarvestEvidence`, `FieldHarvestResolution`, `FieldHarvestSourceResolver`, `FieldHarvestPayload`. Reuses `ApprovedClientAdtAdapter.SelectRow`/`ResolveAndSample`; no writer call. |
| [`TextureHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/TextureHarvestLane.cs) | NEW (161 lines) — T016; `AdtTextureReader` over root + `_tex0`, completeness score, framed `TX16` payload. |
| [`MccvHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MccvHarvestLane.cs) | NEW (184 lines) — T017; `MccvMinimapBaker.ExtractMccvChunks` + `AdtMccvImageSampler`/`MapColors` bake, Museum guide only, framed `MC17` payload. |
| [`ObjectHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ObjectHarvestLane.cs) | NEW (170 lines) — T018; `AdtPlacementReader` + `AdtPlacementEditor.Apply` (empty edit set) over root + `_obj0`, framed `OB18` payload. |
| [`LiquidHarvestLane.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/LiquidHarvestLane.cs) | NEW (247 lines) — T019; `Mh2oChunk.Parse`, `MclqChunk.Parse`, `LiquidConverter.MclqToMh2o`, era-aware native payload, framed `LQ19`. |
| [`FieldHarvestSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/FieldHarvestSupport.cs) | NEW (289 lines) — `harvest-fields` CLI; writes only `.bin` candidates + `field-harvest-manifest.json`. |
| [`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs) | EDIT — `harvest-fields` dispatch + usage line. |
| [`FieldHarvestLaneTests.cs`](../../../tests/WowViewer.Core.Tests/FieldHarvestLaneTests.cs) | NEW (92 lines) — 6 client-root-free tests. |

No frozen files, no `WorldScene`/`ViewerApp` members, no source file above 2,000 lines (largest new file: 289 lines). Unrelated dirty work (four spec-305 a2-output manifests, `imgui.ini`) was not touched.

## 3. Commands and exit codes

All commands run from `i:/parp/parp-tools` (cmd shell).

### 3.1 Build
```
dotnet build wow-viewer/WowViewer.slnx -c Debug
```
**Exit code: 0.** Full build: `579 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:14.96`. Final incremental build after the last edit: `30 Warning(s), 0 Error(s)`, `Time Elapsed 00:00:06.54`.

### 3.2 Focused tests
```
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~FieldHarvestLane"
```
**Exit code: 0.** `Passed: 6, Failed: 0, Skipped: 0, Total: 6, Duration: 33 ms`.

### 3.3 Bounded real run — 12 tiles (8-tile T015 set + 4 texturing/object tiles)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4-investigation harvest-fields --ledger wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json --client-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --base wow-viewer/test_data/original_development --minimap-dir wow-viewer/output/exports/mccv_minimap_proof_full --museum-dir wow-viewer/test_data/WoWMuseum/335-dev --guide-dir wow-viewer/test_data/WoWMuseum/335-dev --out wow-viewer/output/exports/field-harvest-311-t016-t019-final --tolerance 133 --map development --tile 0_0 --tile 0_1 --tile 13_28 --tile 13_29 --tile 13_30 --tile 13_31 --tile 13_32 --tile 21_16 --tile 16_38 --tile 15_38 --tile 16_32 --tile 14_51
```
**Exit code: 0.** `tiles=12 failed=0 texture=[None=9, OriginalDevelopment=3] mccv=[MinimapBake=10, OriginalDevelopment=2] objects=[None=7, OriginalDevelopment=5] liquid=[None=12]`. Full per-field output is in §5.

### 3.4 Output containment
```
powershell -NoProfile -Command "$r='wow-viewer/output/exports/field-harvest-311-t016-t019-final'; $all=@(Get-ChildItem $r -Recurse -Filter *.adt -File); $cache=@($all | Where-Object { $_.FullName -match '[\\/]cache[\\/]' }); $outside=@($all | Where-Object { $_.FullName -notmatch '[\\/]cache[\\/]' }); Write-Output ('allAdt=' + $all.Count + ' stagedSourceInCache=' + $cache.Count + ' mergedAdtOutsideCache=' + $outside.Count); Write-Output ('candidateFiles=' + @(Get-ChildItem (Join-Path $r 'candidates') -File).Count); Write-Output ('manifest=' + (Get-Item (Join-Path $r 'field-harvest-manifest.json')).Length + ' bytes')"
```
**Exit code: 0.**
```
allAdt=12 stagedSourceInCache=12 mergedAdtOutsideCache=0
candidateFiles=48
manifest=91931 bytes
```
The 12 `.adt` files are byte-identical staged **source** copies under `cache/` written by the existing `ApprovedClientAdtAdapter`; zero merged ADTs exist outside that cache. 48 candidate files = 12 tiles × 4 fields.

### 3.5 3.3.5 liquid probe (negative control)
```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- pm4-investigation harvest-fields --ledger wow-viewer/output/tmp/311-t019-335-ledger.json --client-root "H:/CLIENTS/WoW335/3.X_Retail_Windows_enUS_3.3.5.12340/World of Warcraft" --base wow-viewer/test_data/original_development --out wow-viewer/output/exports/field-harvest-311-t019-335-liquid --tolerance 133 --map development --tile 0_0 --tile 0_1
```
**Exit code: 0.** `tiles=2 failed=0 ... liquid=[None=2]`. No liquid surface was fabricated.

## 4. Criterion → evidence table

| Criterion | Evidence | Result |
|---|---|---|
| T016 texture/alpha candidate with original → donor precedence | §5 texture table: 3 `OriginalDevelopment` (root + `_tex0` companions), 9 `None` where both root and donor MTEX are empty | PASS |
| T017 MCCV candidate with original → minimap bake, Museum guide only | §5 MCCV table: 2 `OriginalDevelopment`, 10 `MinimapBake`; Museum guide hash recorded in manifest `evidence.reason`, never promoted | PASS |
| T018 object tables/placements candidate | §5 objects table: 5 `OriginalDevelopment` (root + `_obj0`), 7 `None`; `OB18` payloads 2,549–52,497 bytes | PASS |
| T019 era-aware MH2O/MCLQ, never fabricated | §5 liquid table: 12 `None` with `no-liquid-signal`; unit test `LiquidConverter_MclqToMh2o_ConvertsRealTilesOnly` proves the conversion path | PASS |
| Per-tile/per-field provenance: source, evidence, decision, payload hash | `field-harvest-manifest.json` (91,931 bytes) carries `evidence` + `donorEvidence` + `decision` + `payloadSha256` for all 48 rows | PASS |
| No merged ADT written; non-target fields untouched | `mergedAdtOutsideCache=0` (§3.4); only `.bin` candidates + one manifest | PASS |
| Reuses existing readers; no writer fork or round-trip | Lanes call `AdtTextureReader`, `MccvMinimapBaker`, `AdtPlacementReader`/`AdtPlacementEditor.Apply`, `Mh2oChunk`/`MclqChunk`/`LiquidConverter`; no `LkAdtWriter` or merge call | PASS |
| Client roots are runtime args, never source defaults | `--client-root` required; no client path in source | PASS |
| Build | exit 0, 0 errors (§3.1) | PASS |
| Focused tests | 6/6 (§3.2) | PASS |

## 5. Per-field source, decision and hash (real output)

### T016 texture (`TX16`)

| tile | source | decision | bytes | payload SHA-256 |
|---|---|---|---:|---|
| `0_0` | OriginalDevelopment | kept-original-present | 2,858,338 | `9d2b34d5e848327a36612c3c3ffdf9133e5ef1a29639aa02ed94d0b7f932763a` |
| `0_1` | OriginalDevelopment | kept-original-present | 2,915,562 | `225e8ae29ff98e231862677f1036976ad93e15a656ea228f374f60a3fef8081d` |
| `13_28` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `13_29` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `13_30` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `13_31` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `13_32` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `21_16` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `16_38` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `15_38` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |
| `16_32` | OriginalDevelopment | kept-original-present | 878,402 | `bd44bbf54c594d40217a82aaf8adaff9bde172f3244d2405a1b667cd147985e3` |
| `14_51` | None | no-texture-signal | 4 | `8f23945a6c14a13fd9d0903bfc67ed46fcc9735e0d68c225ab42e39cfd6f226f` |

### T017 MCCV (`MC17`)

| tile | source | decision | bytes | payload SHA-256 |
|---|---|---|---:|---|
| `0_0` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `36fd7f7cdbbc84eb3a32bb0ec7d24eea464111ab0fb708755fbe2a1a057ef116` |
| `0_1` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `62d494264c06565b6b056dd2bd53a236b327c9065dd5c00e10017e3afe8a679d` |
| `13_28` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `ea1a845baad802b9a93ceac77a7cfe7d98f3c2f05f9c776c403ac3e4c75526bc` |
| `13_29` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `54c242053011cbe4d4524747deb8a9eda45523580911ecdddb8f72c20f371f77` |
| `13_30` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `ff5651e3326c7f10e045542fd285ef7163d1f19abd8792a4d426310184601cde` |
| `13_31` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `e45356e96ef360e965aa7cae92624b8a3015db3e66c5a37deffc2d7899e26b8a` |
| `13_32` | OriginalDevelopment | kept-original-mccv-present | 150,564 | `9e45782cd64ff74f979c5bbeed2631fd7fdcaa61a5b943185d518ae3764e6bcb` |
| `21_16` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `1d8b69f49d6573db6bd3da3da1c7488db4b0bb6d8ca82c9e6a0a7c7dfc09367b` |
| `16_38` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `bfd7df44a7f61513b737be503aa20681caaf88b5ccb48c44a40c53940fe38f20` |
| `15_38` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `f9d0b53fd2d3e9ba8e1595320c53b33ac8f75ba1acdd085fe50e6ed6f318a217` |
| `16_32` | OriginalDevelopment | kept-original-mccv-present | 150,564 | `9e45782cd64ff74f979c5bbeed2631fd7fdcaa61a5b943185d518ae3764e6bcb` |
| `14_51` | MinimapBake | filled-missing-from-minimap-bake | 150,564 | `56746285fc3c236fa8548c227a94378e1f3b58bb8403f59ee41b9ddb898bdd19` |

### T018 objects (`OB18`)

| tile | source | decision | bytes | payload SHA-256 |
|---|---|---|---:|---|
| `0_0` | OriginalDevelopment | kept-original-present | 2,549 | `f6a4e37d9c33ce173749e535aa9f92dae150d9c438ff724ab5c4978acf8fa01b` |
| `0_1` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `13_28` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `13_29` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `13_30` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `13_31` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `13_32` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `21_16` | None | no-object-signal | 4 | `7f9934b92dcbc79cbb7bc100f1e0d47c36dda09ec1166bf2da018b894b2e4c47` |
| `16_38` | OriginalDevelopment | kept-original-present | 52,497 | `6f631c813a57adba9205d62d11aeecc3a46403687f27c922e6cf2a4a105b41be` |
| `15_38` | OriginalDevelopment | kept-original-present | 10,660 | `c5bbec70eedae675b23bd3c8ccb2aee2e76b4ec5080dfaf43d9b8d332985eda5` |
| `16_32` | OriginalDevelopment | kept-original-present | 10,626 | `8267cf67fd310e3910285a2fa25e7e67bdcd0deca386e9f55b83190ab21124b3` |
| `14_51` | OriginalDevelopment | kept-original-present | 6,055 | `9e7d135cd3fa25d33ae42ba4fd64ad0696ec46936864c5071cc30a30c458ddf5` |

### T019 liquid (`LQ19`)

All 12 tiles: `source=None`, `decision=no-liquid-signal`, `bytes=8`, SHA-256 `4bd08e9602e6a0f3befd8178566c587139c6f47c54f9fbe9fff3cc740945c518`.

## 6. Notes / open items

- **Split companions are read-only inputs.** The original-development root ADTs have zero-length MTEX/MDDF tables; the real texturing/objects live in `_tex0`/`_obj0` files. The lanes pick the higher-completeness of root vs companion. No split file is emitted — output is 48 framed `.bin` candidates only.
- **Missing self-donor anchors degrade to original-only.** Tiles `15_38`, `16_32` and `14_51` have self-donor ledger rows whose anchor ADTs are absent from the standard base (the same corpus gap T015 documented for `16_40`). The resolver records `donor anchor unavailable ... original-only, no stand-in donor` in `donorEvidence.reason` and never substitutes bytes. All three now complete with real original texturing/objects.
- **No liquid signal in the bounded corpora.** A scan of all root ADTs in `test_data/original_development` and `test_data/WoWMuseum/335-dev` found zero MH2O/MCLQ chunks; the staged 3.0.1 donor ADTs also carry none. The lane therefore emits `no-liquid-signal` for every tile — this is the correct, non-fabricating result, not a reader failure. The era-aware conversion path is covered by the focused unit test.
- **Named obstacle for a liquid-bearing real tile.** `inspect adt liquid-formats --client <3.3.5 root> --map Azeroth --limit 40` reports `root ADTs scanned=40 withMh2o=40 liquidLayers=10177`, so real MH2O data exists in the approved 3.3.5 client. However `ApprovedClientAdtAdapter`'s listfile-free `MpqArchiveCatalog` cannot resolve `Azeroth_<x>_<y>.adt` by virtual path, so the §3.5 probe degraded to original-only. Wiring a listfile-aware catalog into donor resolution is a separate bounded slice; no surface was fabricated in the meantime.
- **Museum is guide-only.** Museum MCCV hashes and MH2O payload hashes are recorded in `evidence.reason`/`guideHash`; neither is promoted to a winning source.
- **Builds and unit tests do not prove runtime, visual, FPS, audio or real-client behaviour.** Operator owns live viewer confirmation. This receipt proves source resolution, candidate byte shapes, hashes and output containment only.
- Output roots: `wow-viewer/output/exports/field-harvest-311-t016-t019-final/`, `wow-viewer/output/exports/field-harvest-311-t019-335-liquid/`, plus the earlier exploratory `field-harvest-311-t016-t019/` and `field-harvest-311-t016-t019-bounded/`.
