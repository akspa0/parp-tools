# Implementation Plan — Minimap-to-ADT Factor Workbench (Spec 326)

**Spec**: [`spec.md`](spec.md) · **Tasks**: [`tasks.md`](tasks.md) · **Created**: 2026-12-23

---

## 1. Folder & Project Layout (Phase 1)

Clean, self-contained folder under `wow-viewer/tools/minimap-lab/`:

```text
wow-viewer/tools/minimap-lab/
├── WowViewer.Tool.MinimapLab/
│   ├── WowViewer.Tool.MinimapLab.csproj      # References ONLY WowViewer.Core + WowViewer.Core.IO
│   ├── Program.cs                            # Clean CLI router: `probe`, `export-factors`
│   ├── ViewerClientSession.cs                # Viewer-identical MPQ/loose boot + listfile-free map/minimap discovery
│   ├── TileFactorExtractor.cs                # Standard LK (3.0.1/3.3.5) + Alpha (0.5.3) pack + BLP decode + factor synthesis
│   ├── NpyWriter.cs                          # Minimal standards-compliant NumPy v1.0 .npy writer (float32, C-order)
│   └── FactorExportWriter.cs                 # Per-tile PNG / NPY / meta.json / 4-panel preview.png writer
└── WowViewer.Tool.MinimapLab.Tests/
    ├── WowViewer.Tool.MinimapLab.Tests.csproj
    ├── NpyWriterTests.cs                     # Exact v1.0 header/magic/shape/float32 round-trip verification
    ├── MapDiscoveryTests.cs                  # Listfile-free discovery via md5translate + direct WDT lookup
    └── FactorExportTests.cs                  # Synthetic TerrainTileTensorPack → A_albedo / S_shade / I_clean / NPY / preview
```

Both projects are registered in `wow-viewer/WowViewer.slnx` under `/tools/minimap-lab/`.

## 2. Viewer-Identical Archive & Map Discovery (`ViewerClientSession.cs`)

To guarantee 3.3.5, 0.5.3, and 3.0.1 all work identically to `WoWViewer`:

1. **Archive boot (exact `MpqDataSource.cs` line 206 path):** Instantiate `MpqArchiveCatalog` and call **`ArchiveCatalogBootstrapper.Bootstrap(catalog, roots, new ArchiveCatalogBootstrapOptions(LoadCachedEntries: false, PersistListfileCache: false))`** — this calls `LoadArchives` (root, `Data/`, locale subdirs, priority-ordered `patch*.mpq`, Alpha `.wdt.mpq`/`.wdl.mpq`) **AND extracts every MPQ's internal `(listfile)` via `ExtractInternalListfiles()` + `LoadListfileEntries(...)`**! Report `bootstrap.InternalFiles.Count` and `bootstrap.KnownFiles.Count` in `probe`.
2. **Loose + MPQ helper:** Check loose disk paths under `clientRoot` and `clientRoot/Data` first, then `catalog.ReadFile(virtualPath)` (matching `MpqDataSource`).
3. **Complete map discovery (all 3 viewer sources merged):**
   - **Source A (MPQ internal `(listfile)` + scanned WDTs from `bootstrap.AllFiles`):** Every `.wdt` / `.wdt.mpq` from MPQ internal `(listfile)` entries, Alpha scanned `.wdt.mpq`, and loose `World/Maps/*/*.wdt`.
   - **Source B (`Map.dbc`):** Read `Map.dbc` via `DbClientFileReader.TryReadTable(catalog, "Map")` + `DBCD` (trying supplied `--build` or `3.3.5.12340`, `3.0.1.8303`, `0.5.3.3368`, falling back cleanly if DBD fails — never aborting!).
   - **Source C (`md5translate.trs` / `.txt`):** Call `Md5TranslateResolver.TryLoad([clientRoot], catalog.FileExists, catalog.ReadFile, out var md5Index)` and extract every unique map directory segment from `PlainToHash` keys (e.g., `northrend/map32_32.blp` → `northrend`).
4. **Verification per discovered map:** Probe `World\Maps\<dir>\<dir>.wdt` via direct MPQ hash lookup (`ReadFile`). Classify as `Alpha053` (`AlphaWdtReader.IsAlphaWdt(wdtBytes)`) or `StandardLK` (`WdtTileIndexReader.ReadOccupiedTiles`).
5. **Minimap resolution:** Resolve tile `(x, y)` via `Md5TranslateResolver` (`Textures/Minimap/<map>/mapXX_YY.blp`, `<map>/mapXX_YY.blp`, lowercase variants) + direct MPQ lookup, decoding with `SereniaBLPLib.BlpFile`.

## 3. Factor Synthesis (`TileFactorExtractor.cs`)

Given a decoded `TerrainTileTensorPack` (from `AdtTensorPackBuilder.BuildFromBytes` for 3.0.1/3.3.5 or `AlphaTensorPackBuilder.Build` for 0.5.3):

1. Decode referenced `MTEX` BLP textures from MPQ/disk via `SereniaBLPLib` (cached across tiles in memory so a whole map decodes each unique ground BLP only once!).
2. Resolve era lighting profile via `MinimapEraProfile.ResolveForBuild(buildVersion, out _)`:
   - **`A_albedo`**: `TerrainMinimapCompositor.Compose(pack, textures, new(256, TerrainMinimapLighting.Neutral, detailTexels))`
   - **`S_shade` (float32 + PNG)**: `TerrainMinimapCompositor.ComposeShadowArray(pack, shadedOptions)` (and grayscale visualization PNG)
   - **`I_clean`**: `TerrainMinimapCompositor.Compose(pack, textures, shadedOptions)` overlaid with `TerrainMinimapLiquidCompositor.Compose(terrainImg, pack, out liquidPixels, era.Liquid)`
   - **`I_real`**: authored minimap BLP decoded to 256×256 RGB PNG (when present)
   - **`M_water`**: 256×256 RGB encoding `(coverage, basicType, 0)` from `UnifiedLiquidMask` + `LiquidBasicType257`
   - **`M_obj`**: 256×256 grayscale from `ObjectGeometryVisibleMask257 ?? ObjectPreciseMask257 ?? ObjectMask257`
   - **`N_mcnr`**, **`H_mcvt`**, **`M_alpha`**: exact float32 `.npy` arrays (`(257,257,3)`, `(257,257)`, `(256,256,4)`)
   - **`preview.png`**: 1024×256 4-panel strip `[I_real | I_clean | A_albedo | S_shade]` for instant visual inspection.

## 4. Verification Plan (Phase 1)

- `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` (0 errors)
- `dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` (all tests pass)
- Cross-check `.npy` binary output with Python `numpy.load()` in a unit test or bounded command.
- Operator-owned real-client proof: run `probe` and bounded `export-factors --limit 8` on 3.3.5, 0.5.3, and 3.0.1 roots under `H:\CLIENTS\`.

---

## 5. Phase 2 Design — Greenfield CUDA Trainer & Stage 2 Intrinsic Decomposer (2026-12-23)

Built from scratch inside `wow-viewer/data-harvester/` (reusing ONLY the working `uv` + PyTorch `cu130` environment in `pyproject.toml`; **zero imports** from legacy `harvester.v50` / `v60` / `v318` / `v316` training code):

```text
wow-viewer/data-harvester/
├── src/minimap_lab/
│   ├── __init__.py
│   ├── dataset.py          # Loads C# minimap-lab export-factors folders (PNG + .npy + meta.json); deterministic hash split; NO D4 directional-shading bugs
│   ├── model.py            # IntrinsicDecompUNet (GroupNorm + SiLU encoder/decoder -> albedo [3], shade [1], normal [3 unit-vec])
│   ├── losses.py           # Decomposed L1 + grad + normal cosine + physics consistency (||A*S - I|| + ||S - Lambert(N,L)||)
│   ├── metrics.py          # Albedo PSNR/L1, Shade L1/Pearson r/high-pass r, Normal angular error (deg), Physics residual L1
│   ├── visuals.py          # 8-column labeled PNG contact sheets per validation epoch (Input | A GT/Pred | S GT/Pred | N GT/Pred | Recon A*S)
│   └── trainer.py          # Clean ~300-line CUDA trainer: bf16/fp16 AMP, EMA, atomic last/best/epoch checkpoints, --resume, --eval-only, --overfit-n
├── scripts/
│   └── minimap_lab_train.py # Thin CLI entry point (train / --resume / --eval-only / --overfit-n)
└── tests/minimap_lab/
    ├── test_dataset_and_losses.py
    └── test_trainer_checkpoint_resume.py
```
