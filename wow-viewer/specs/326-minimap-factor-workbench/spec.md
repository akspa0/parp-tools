# Feature Specification — Minimap-to-ADT Factor Workbench (MinimapLab)

**Feature ID**: `326-minimap-factor-workbench`
**Created**: 2026-12-23
**Status**: Active — Phase 1 (Standalone C# viewer-library project folder)
**Operator directive**: Build a separate, clean project folder that directly uses the C# library stack `WoWViewer` uses (`WowViewer.Core` + `WowViewer.Core.IO`), supporting **3.3.5**, **0.5.3**, and **3.0.1** cleanly without depending on MPQ `(listfile)` entries, and prepare for a greenfield multi-stage CUDA training pipeline.

---

## 1. Problem Statement & Root Cause

Existing CLI harvesting tools (`WowViewer.Tool.Harvest`) failed to see maps/files in clients like 3.0.1 even though the MPQs **do** contain internal `(listfile)` entries and `WoWViewer` opens and renders the exact same client roots cleanly.

**Verified root cause in the codebase (corrected 2026-12-23):**
- `WoWViewer` ([`MpqDataSource.cs`](../../src/viewer/WoWViewer/DataSources/MpqDataSource.cs#L206)) boots archives via **`ArchiveCatalogBootstrapper.Bootstrap(catalog, [gamePath], listfilePath)`**, which calls `LoadArchives(...)` **and then calls `ExtractInternalListfiles()` + `LoadListfileEntries(internalFiles)`** to read every MPQ's internal `(listfile)` entries.
- `WowViewer.Tool.Harvest` ([`Program.cs`](../../tools/harvest/WowViewer.Tool.Harvest/Program.cs#L452)) called `catalog.LoadArchives([clientRoot])` **without** calling `ArchiveCatalogBootstrapper.Bootstrap` or `ExtractInternalListfiles()`, so it ignored the internal `(listfile)` data inside the MPQs and only saw whatever matched an external supplemental listfile!
- On top of reading the internal `(listfile)` via `ArchiveCatalogBootstrapper.Bootstrap`, `WoWViewer` also reads:
  - [`MapDiscoveryService`](../../src/viewer/WoWViewer/Terrain/MapDiscoveryService.cs): `DBFilesClient\Map.dbc` via `DbClientFileReader.TryReadTable` + `DBCD`, merged with discovered `.wdt` / `.wdt.mpq` files.
  - [`Md5TranslateResolver.TryLoad`](../../src/core/WowViewer.Core.IO/Files/Md5TranslateResolver.cs): `Textures\Minimap\md5translate.trs`/`.txt`.
  - [`WdtTileIndexReader`](../../src/core/WowViewer.Core.IO/Maps/WdtTileIndexReader.cs) / [`AlphaWdtReader`](../../src/core/WowViewer.Core.IO/Maps/AlphaWdtReader.cs): occupied tiles from WDT `MAIN` chunks.
- Note (audit finding in frozen `MpqArchiveCatalog.cs` line 1110): `ReadFileFromArchive` uses 32-bit `block.BlockOffset` instead of 64-bit `block.FileOffset` (`HighBlockOffset`), which matters if any single MPQ exceeds 4 GB. Left untouched (frozen) pending explicit operator approval if hit.
- Additionally, the recent `v318_minimap_to_height_train.py` trainer applied random 8-way D4 rotations/flips to directionally lit minimap+height pairs, flipping the sun direction relative to terrain slopes and crushing gradient learning.

## 2. Architecture Overview (Multi-Stage Convergence)

Instead of a single fragile `RGB → Height` regression or a hand-crafted heuristic to erase textures without erasing hillshade, we exploit the exact forward renderer already in `WowViewer.Core.IO`:

- **Phase 1 (this slice — C# standalone project folder `tools/minimap-lab/`):**
  Read 3.3.5, 0.5.3, and 3.0.1 clients directly via `MpqArchiveCatalog` + `Md5TranslateResolver` + `AdtTensorPackBuilder.BuildFromBytes` / `AlphaTensorPackBuilder.Build` + `TerrainMinimapCompositor` + `TerrainMinimapLiquidCompositor`, emitting clean per-tile factor packs (PNGs + standard NumPy `.npy` + `meta.json`, zero zarr/datastore bloat):
  - `i_real.png` — authored client minimap BLP from MPQ
  - `i_clean.png` — clean terrain+liquid synthetic minimap (zero objects, canonical lighting)
  - `a_albedo.png` — pure flat unlit terrain albedo (`TerrainMinimapLighting.Neutral`)
  - `s_shade.png` + `s_shade.npy` — pure whiteplate hillshade (`ComposeShadowArray`)
  - `n_mcnr.npy` — exact `(257, 257, 3)` `MCNR` normals
  - `h_mcvt.npy` — exact `(257, 257)` `MCVT` heights in yards
  - `m_alpha.npy` — exact `(256, 256, 4)` `MCAL` blend weights
  - `m_water.png` — liquid coverage + type (`UnifiedLiquidMask` / `LiquidBasicType257`)
  - `m_obj.png` — object occlusion mask (`ObjectGeometryVisibleMask257` / `ObjectPreciseMask257`)
  - `preview.png` — 4-panel visual sanity sheet (`I_real | I_clean | A_albedo | S_shade`)
- **Phase 2 (queued — Greenfield CUDA trainer in `data-harvester/src/minimap_lab/`):**
  Clean PyTorch CUDA trainer (~300 lines core, zero imports from legacy `v50`/`v60`/`v318` trainers) with atomic checkpoints (`last.pt`, `best.pt`, `epoch_NNN.pt`), `--resume`, `--eval-only`, `--overfit-n 4`, visual contact sheets every `N` epochs, and **Stage 2 Intrinsic Decomposition (`I_clean → A_albedo, S_shade, N_mcnr`)** proved on clean synthetic `I_clean` first.
- **Phase 3 (queued — Real-domain Stage 1 + Stage 3A/3B):**
  Stage 1 Canonicalizer (`I_real → M_obj, M_water, I_clean`), Stage 3A Splat/Texture (`A → MCLY/MCAL`), Stage 3B Geometry (`N + M_water [+ WDL] → MCVT`).

## 3. Phase 1 User Stories & Acceptance Criteria

### US1 — Listfile-Independent Client Probe (`minimap-lab probe`)
As an operator, I can point `minimap-lab probe --client-root <dir>` at a **3.3.5**, **0.5.3**, or **3.0.1** client root and immediately see all loadable maps, format (`Alpha053` vs `StandardLK`), occupied WDT tile counts, `md5translate.trs` entry count, and minimap hit counts — **even when MPQs have no `(listfile)`**.

- **AC-001**: Discovers maps and tiles from the union of (a) MPQ internal `(listfile)` entries (`World\Maps\<map>\*.adt` and `*.wdt` across all base + patch MPQs), (b) loose disk files under `World/Maps/<map>/`, (c) `Map.dbc` via `DbClientFileReader` + `DBCD`, (d) layered `md5translate.trs`/`.txt` entries, and (e) WDT `MAIN` (required for Alpha 0.5.3 monolithic WDTs, additive only for Standard maps). Hidden ADTs present in MPQ `(listfile)` or loose folders that are **not** referenced in WDT `MAIN` (and maps with ADTs but no WDT) MUST be discovered and reported explicitly.
- **AC-002**: Merges **all** `md5translate.txt` and `md5translate.trs` copies across all loaded MPQs from lowest priority (base) to highest priority (`patch*.mpq` via `MpqArchiveCatalog.ReadFileCopiesLowestFirst`), followed by loose disk `.txt`/`.trs` files, so delta patches add to and override base entries regardless of `.trs` vs `.txt` filename changes, while retaining lower-priority hashes as ordered fallbacks.
- **AC-003**: Reads patch MPQs (`patch*.mpq`, locale `Data/<locale>/patch-*.mpq`) through `MpqArchiveCatalog` identically to `WoWViewer`.

### US2 — Per-Tile Factor Export (`minimap-lab export-factors`)
As an operator, I can export clean per-tile factor packs for a map (or specific `--tiles x_y,...` / `--limit N`) directly from a 3.3.5, 0.5.3, or 3.0.1 client root without creating a zarr/v60 datastore.

- **AC-004**: Supports both Standard LK ADTs (`AdtTensorPackBuilder.BuildFromBytes` with `assetReader: catalog.ReadFile`) and Alpha 0.5.3 monolithic WDTs (`AlphaWdtReader.TryReadTile` + `AlphaTensorPackBuilder.Build`).
- **AC-005**: Emits `a_albedo.png`, `s_shade.png`, `s_shade.npy`, `i_clean.png`, `n_mcnr.npy`, `h_mcvt.npy`, `m_alpha.npy`, `m_water.png`, `m_obj.png`, `meta.json`, `preview.png`, and `i_real.png` (when minimap BLP resolves in MPQ/disk).
- **AC-006**: Emits valid NumPy v1.0 `.npy` float32 files readable directly by `numpy.load()` (verified by automated tests).
- **AC-007**: Zero hardcoded machine-local paths; zero modifications to frozen readers or `WorldScene`/`ViewerApp`.

## 4. Constraints

- Standalone project folder: `wow-viewer/tools/minimap-lab/`.
- Uses only `WowViewer.Core` and `WowViewer.Core.IO` (plus transitive `SereniaBLPLib`, `SixLabors.ImageSharp`, `DBCD`).
- Operator runs all real-client probes/exports against `H:\CLIENTS\...`; agent verifies with synthetic/unit tests and build gates.
