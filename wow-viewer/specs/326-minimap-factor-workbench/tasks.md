# Tasks: Spec 326 — Minimap-to-ADT Factor Workbench (MinimapLab)

**Input**: [`spec.md`](spec.md), [`plan.md`](plan.md)

---

## Phase 1: Standalone C# Viewer-Library Project (`wow-viewer/tools/minimap-lab/`)

- [x] T001 Create project scaffold `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj` referencing `WowViewer.Core` and `WowViewer.Core.IO`, and `WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj`; register both in `wow-viewer/WowViewer.slnx`. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T002 Implement `ViewerClientSession.cs`: `MpqArchiveCatalog` boot via `ArchiveCatalogBootstrapper.Bootstrap` (root + `Data/` + locale + `patch*.mpq` + Alpha `.wdt.mpq` + internal `(listfile)`), loose-first + MPQ fallback reader, map discovery (`bootstrap.AllFiles` + `Map.dbc` via `DbClientFileReader`/`DBCD` + `Md5TranslateResolver` map directories), Alpha vs Standard WDT detection, and minimap BLP resolution. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T003 Implement `NpyWriter.cs`: minimal standards-compliant NumPy v1.0 `.npy` float32 writer (2D and 3D C-contiguous arrays). ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T004 Implement `TileFactorExtractor.cs` and `FactorExportWriter.cs`: Standard LK (`AdtTensorPackBuilder.BuildFromBytes`) + Alpha 0.5.3 (`AlphaWdtReader` + `AlphaTensorPackBuilder.Build`), cached BLP ground texture decoder, `TerrainMinimapCompositor` (`A_albedo`, `S_shade`, `I_clean`) + `TerrainMinimapLiquidCompositor`, `m_water.png`, `m_obj.png`, `.npy` arrays (`n_mcnr`, `h_mcvt`, `m_alpha`, `s_shade`), `meta.json`, and 4-panel `preview.png`. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T005 Implement `Program.cs` CLI with `probe` and `export-factors` subcommands and clean help/exit codes. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T006 Add focused xUnit tests (`NpyWriterTests.cs`, `MapDiscoveryTests.cs`, `FactorExportTests.cs`) covering `.npy` v1.0 format parity, map/tile discovery, and synthetic `TerrainTileTensorPack` factor export. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T007 Build `WowViewer.slnx` and run `WowViewer.Tool.MinimapLab.Tests`; record §9.2 receipt in `specs/326-minimap-factor-workbench/evidence/phase1-build-test-2026-12-23.md`. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T007b **[Amendment A1, 2026-12-23]** Fix two real discovery gaps in `WowViewer.Tool.MinimapLab`: (1) add `LayeredMd5Translate.cs` merging every `.txt`/`.trs` copy across all MPQs lowest-to-highest via `ReadFileCopiesLowestFirst` plus loose disk files (patch overrides base, ordered fallbacks retained, zero frozen-file edits); (2) enumerate Standard map tiles from MPQ internal `(listfile)` `*.adt` + loose `*.adt` + `md5translate`-backed `FileExists(*.adt)` + WDT `MAIN` union so hidden/unreferenced ADTs and WDT-less maps are never dropped; add unit tests and re-verify build/tests. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T007c **[Amendment A2, 2026-12-23]** Implement binary-verified WotLK `MPHD & 0x04` convex weighted terrain alpha blending (`w0 = max(0, 1 - a1 - a2 - a3)`, matching `terrain1w..4w.bls` in `3.0.1.8303` / `3.3.0.10958`) and `MCLY & 0x100` (`UseAlpha`) guard in both `WoWViewer` (`StandardTerrainAdapter`, `TerrainMeshBuilder`, `TerrainTileMeshBuilder`, `TerrainRenderer`) and `TerrainMinimapCompositor` / `WowViewer.Tool.MinimapLab`; add regression tests and rebuild both targets. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [x] T007d **[Amendment A3, 2026-12-23]** Fix Core.IO `AdtMcalDecoder` tail-row truncation of >2048-byte `0x200` RLE last layers discovered via 3.0.1 `Northrend` `31_19`/`27_19` `preview.png` inspection, wire optional `useBigAlpha` (`WDT MPHD & 0x04`) through `AdtTextureReader` / `AdtTensorPackBuilder` / `TileFactorExtractor`, add regression test, and verify clean re-export previews. ([receipt](evidence/phase1-build-test-2026-12-23.md))
- [ ] T008 **[Operator-owned]** Run `probe` and bounded `export-factors --limit 4` on local 3.3.5, 0.5.3, and 3.0.1 client roots and inspect `preview.png`. *(Partial: 2026-12-23 operator live checks confirmed 3.0.1 Northrend continent minimaps render at 59 FPS after the layered `md5translate` fix, and 3.0.1 terrain blending "looks perfect" after the `MPHD & 0x04` weighted-alpha fix.)*

## Phase 2: Greenfield CUDA Trainer + Stage 2 Synthetic Proof

- [x] T009 Create clean PyTorch CUDA trainer package under `wow-viewer/data-harvester/src/minimap_lab/` (zero imports from legacy `v50`/`v60`/`v318` trainers): atomic checkpoints, `--resume`, `--eval-only`, `--overfit-n 4`, 8-panel visual contact sheets, metrics JSONL/CSV. ([receipt](evidence/phase2-cuda-trainer-2026-12-23.md))
- [x] T010 Implement Stage 2 Intrinsic Decomposer (`I_clean → A_albedo, S_shade, N_mcnr`) with physics losses (`||A⊙S - I||`, `||S - Lambert(N, L)||`) and zero D4 directional-shading bugs. ([receipt](evidence/phase2-cuda-trainer-2026-12-23.md))
- [x] T010b **[Amendment A4, 2026-12-23]** Fix CUDA `--resume` RNG `ByteTensor` coercion, add `ModelEMA` step warmup, add deterministic ocean/whiteplate/flat tile curation in both C# (`TileCurationEvaluator.cs`, `--curate`, `--map all`, `--skip-existing`) and Python (`CurationFilter` in `dataset.py`), and verify on real `factors-301` (`64` tiles → `12` kept, `52` ocean dropped). ([receipt](evidence/phase2-cuda-trainer-2026-12-23.md))
- [ ] T011 **[Operator-owned]** Run `--overfit-n 4` CUDA smoke + bounded CUDA Stage 2 synthetic proof on exported 3.3.5 / 0.5.3 / 3.0.1 tiles and visually inspect `previews/val_epoch_*.png`.

## Phase 3: Stage 1 Canonicalizer + Stage 3A/3B Recovery (Queued)

- [ ] T012 Stage 1 (`I_real → M_obj, M_water, I_clean`) with real/synthetic domain randomization.
- [ ] T013 Stage 3A (`A_hat → MCLY/MCAL`) and Stage 3B (`N_hat + M_water [+ WDL] → MCVT` via Poisson integration + residual refiner).
