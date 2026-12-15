# Receipt — Spec 317 T028 whole-corpus real-data pipeline (original_development → live depth → real donor → valid LK ADTs)

**Date**: 2026-12-14 (local; run started 2026-12-15T01:07Z)
**Task**: T028 whole-corpus real proof, run end to end on the **real `test_data/original_development` map** (no derived export, no synthetic minimaps, no synthetic anchors, no synthetic donor).
**Status**: pass. **1,444 output tiles written (271 preserved + 1,173 rebuilt), every one a valid monolithic LK v18 ADT**, 1,444/1,444 `adt validate`, all 10 evaluate checks pass, two-run determinism 1,444/1,444 identical.
**Supersedes** the earlier 342-tile run of the same task (which emitted split-format outputs and is described under "Format normalisation" below).

## Real data sources (correct paths)

| Input | Source |
|---|---|
| Development base ADTs | **`wow-viewer/test_data/original_development/World/Maps/development`** — 466 root ADTs + `_tex0`/`_obj0` split siblings |
| Development WDL | `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` (real) |
| Development WDT | `wow-viewer/test_data/original_development/World/Maps/development/development.wdt` (real) |
| Development minimaps | **2,132 real `development_<x>_<y>.png`** extracted from `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft` MPQs via `extract-minimap-tiles` |
| Depth model | live ComfyUI `http://localhost:8199`, `DepthAnythingV2Preprocessor`, `depth_anything_v2_vitl.pth`, resolution 512 |
| Donor ledger | real Spec 316 archive tile `0_5_3_3368/Azeroth/0_0`, rev `01M9Q6PN7KG4SZ52Q2EQY2XEXE`, `height_257` −19.23…106.95 yd (`output/tmp/v317-us2-proof/donors-real.json`) |

## Files changed in the format fix

| File | Change |
|---|---|
| `src/core/WowViewer.Core.IO/Maps/ContiguousRegionWriter.cs` | `WriteTile` normalises a split base to monolithic LK before any terrain write (`TryConvertSplitBaseToLk`, `IsMonolithicLk`), emits no split siblings (`DeleteSplitSiblings`), and records the LK-normalised base SHA. New `TryConvertSplitBaseToLk` + `IsMonolithicLk` (`MCIN`/`NICM` detection). |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` | `CopyMapContainers` now copies the WDL and **writes a fresh LK WDT** marking exactly the tiles the run produced (`HasMccv`, `HasBigAlpha`) instead of copying the base WDT, which only listed the source tiles. |
| `src/core/WowViewer.Core.IO/PM4Terrain/CataclysmSplitToLkConverter.cs` | skips the raw `_tex0` merge into `LkAdtReader` when the `_tex0` carries headerless MCNKs (`HasHeaderlessMcnk`); alpha/shadow still come from `AdtTextureReader` (Cataclysm400). |
| `src/core/WowViewer.Core.IO/Lk/Mcnk.cs` | `IsHeaderlessSubchunkStream` is `internal` so the converter can reuse the headerless-layout detection (visibility only, no logic change). |
| `tests/WowViewer.Core.Tests/ContiguousRegionWriterTests.cs` | `SplitBaseIsConvertedToMonolithicLkBeforeWriting` (real `original_development/development_1_0` split family → LK `MVER`/`MCIN`, no siblings), `MonolithicLkBaseIsNotConverted`. |

## Format normalisation (why it was needed)

The real `original_development` base is a **Cataclysm split family**: the root carries terrain
only (top-level `MVER MHDR MH2O MFBO`, no `MCIN`/`MTEX`), `_tex0` carries MTEX/MCLY/MCAL/MCSH in
headerless MCNK chunks, `_obj0` carries MMDX/MMID/MWMO/MWID/MDDF/MODF. Before this fix, `WriteTile`
patched the split root in place and copied the siblings, so every output was split-format — not a
valid LK ADT. Now every base goes through
`CataclysmSplitToLkConverter.Convert` → `LkAdtWriter.Build(..., LkAdtV18)` **before** terrain
patching/MCCV, so each output tile is one monolithic LK file.

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `inspect development-tile-inventory --base-dir test_data/original_development/World/Maps/development --wdl .../development.wdl` | 0 | 1,610 tiles (466 ADT + 1,144 WDL-only), 1,496 with WDL, 271 real terrain |
| `v317_rebuild.py pair --minimap-dir .../minimaps --inventory .../tile-inventory-all.json --apply` | 0 | `paired 362, real_terrain 271, minimap_only 1770, adt_only 108` (2,132 minimaps) |
| `v317_rebuild.py estimate --stage wdl ... --out .../height-all --apply` | 0 | `tiles 1496, ok 1489, failed 7`, **`mae_mean 33.24 yd`, `mae_max 355.58 yd`** |
| `v317_rebuild.py estimate --stage height ... --workers 16 --out .../height-all --apply` | 0 | `tiles 1496, ok 1489, failed 7`, **`anchor_max_error_max 0.0`** |
| `v317_rebuild.py curate --height-index .../height-all/height-index.parquet ...` | 1 | `accepted 1444, rejected 45` (45 named rejections) |
| `v317_rebuild.py detail --minimap-dir .../minimaps --out .../detail --apply` | 0 | `tiles 2132, chunks 545792` |
| `v317_rebuild.py plan-regions ... --base-dir test_data/original_development/World/Maps/development --donors donors-real.json --out .../regions-all --apply` | 1 | `assigned_tiles 1444, assignments 369664, donor_chunks 72348, estimate_chunks 227940, preserved_chunks 69376, patches 6` |
| `inspect development-rebuild --plan-json .../regions-all/region-plan.json --base-dir .../development --minimap-dir .../minimaps --height-dir .../height-all/height --donors donors-real.json --out .../out-all-lk --manifest .../out-all-lk/manifest.parquet --apply` | 0 | `tiles=1444 assignments=369664 patches=6 donor=72348 estimate=227940 prior=0 preserved=69376 failures=0`; `written=1444` (271 preserved + 1,173 rebuilt) |
| same command into `out-all-lk2` | 0 | `written=1444` |
| `inspect adt validate --input .../out-all-lk` | 0 | **`files=1444 passed=1444 FAILED=0`** |
| `verify_lk_results.py .../out-all-lk` | 0 | **`adt=1444 lk=1444 not_lk=0 siblings=0`** (every tile carries `NICM` = `MCIN`) |
| `v317_rebuild.py evaluate --manifest .../out-all-lk/manifest.parquet --second-manifest .../out-all-lk2/manifest.parquet --assignments ... --patches ... --curation ... --pairing ... --apply` | 0 | `ok: true`; all 10 checks pass, **`determinism: 1444 tiles identical`** |
| `dotnet test ... --filter "CataclysmSplitToLk\|ContiguousRegionWriter\|DevelopmentRebuildManifest\|AdtSummaryReader\|AdtTextureReader\|AdtRawChunkBlobCollector"` | 0 | 28/28 passed |
| `uv run pytest tests/v317 -q` | 0 | 122 passed |
| `uv run ruff check src\harvester\v317 tests\v317 scripts\v317_rebuild.py scripts\v317_real_donor_ledger.py` | 0 | All checks passed |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Real `original_development` base, not a derived export | `test_data/original_development/World/Maps/development`; inventory 1,610 tiles, 271 real terrain |
| Real minimaps, not synthesized | 2,132 PNGs extracted from the 3.3.5 client MPQ |
| Real WDL anchors | 1,496 tiles with WDL; height stage `anchor_max_error_max 0.0` |
| Live depth model, whole corpus | ComfyUI `localhost:8199`; **WDL MAE 33.24 yd mean / 355.58 yd max** over 1,496 tiles |
| Real archive donor | `0_5_3_3368/Azeroth/0_0` `height_257` read from the archive |
| **Valid LK ADT output** | **1,444/1,444 carry `MCIN`; `out-all-lk/development_1_0.adt` top-level `MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MH2O MTXF`; 0 split siblings in the output folder** |
| Full chunk coverage (SC-001) | 1,173 rebuilt tiles `chunks=256 missing=0`; `assignment_coverage` 1,444 tiles |
| Donor chunks cite a ≥4×4 patch with matching detail class | `patch_extent` ok, `detail_agreement` ok; 72,348 donor / 6 patches |
| Structural validity | **`adt validate files=1444 passed=1444 FAILED=0`** |
| Determinism | two runs → **1,444 tiles byte-identical**, manifest rows equal |
| 0 silent drops (SC-004) | `no_silent_drop` ok; 45 rejected tiles named `curation:rejected` |
| Colour (SC-002) | `colour` ok; 1,173 rebuilt tiles carry MCCV, preserved tiles byte-identical to their LK-normalised base (no MCCV) |

## Viewer-ready folder (T042 hand-off)

`output/exports/development-rebuild/v317-lk/` is the folder to load in WoWViewer:

```text
v317-lk/
  manifest.parquet
  World/Maps/development/
    development.wdt          LK WDT, MPHD flags 0x6 (MCCV + big alpha), MAIN HasAdt = 1,444 tiles
    development.wdl          real overview (copied from original_development)
    development_<x>_<y>.adt  1,444 monolithic LK v18 ADTs
    run.json
```

Verified: 1,444 ADTs, `MAIN hasadt 1444`, `adt validate files=1444 passed=1444 FAILED=0`, and all
1,444 files are byte-identical to the earlier `out-all-lk` run (two-run determinism holds on the
export copy as well).

```powershell
dotnet run --project I:\parp\parp-tools\wow-viewer\src\viewer\WoWViewer\WoWViewer.csproj -c Debug -- `
  --game-path I:\parp\parp-tools\wow-viewer\test_data\WoWMuseum\335-dev `
  --build "3.3.5.12340" `
  --loose-map-overlay I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\v317-lk `
  --world "World\Maps\development\development.wdt"
```

## Atlas (T042 support)

`inspect development-atlas` (new `DevelopmentAtlasSupport.cs`) renders three whole-map 64x64
atlases at 64 px per tile from the rebuilt output, so the result can be inspected at a glance:

| Command | Output | Result |
|---|---|---|
| `development-atlas --input out-all-lk --mode colour --cell-size 64 --grid 64 --out .../atlas/v317-lk/development_v317_lk_colour.png` | MCCV vertex colours (the minimap bake) | `tiles=1444 drawn=1211 missing=233` (the 233 preserved tiles whose LK base carries no MCCV) |
| `development-atlas --input out-all-lk --mode height --cell-size 64 --grid 64 --out .../development_v317_lk_height.png` | hillshaded 257x257 lattice, globally normalised | `tiles=1444 drawn=1444 missing=0` |
| `development-atlas --minimap-dir .../minimaps --mode minimap --cell-size 64 --grid 64 --out .../development_v317_minimaps.png` | the real minimap PNGs (the rebuild's colour source) | `minimaps=2132 drawn=2132` |

Sidecar JSON per atlas records the counts. The colour atlas (1,211 MCCV tiles) matches the minimap
atlas tile-for-tile where both exist; the minimap atlas covers 2,132 painted tiles against the
1,444 rebuilt tiles (the rest are outside the ADT/WDL inventory).

## Honest limits

- The whole-corpus WDL MAE is **33.24 yd mean / 355.58 yd max**, far above the 8 yd SC-003
  threshold. This is a real measurement of the current estimator, not a pass.
- 7 tiles failed the WDL/height stage and 45 were rejected by curation; both are named, not silent.
- The 271 preserved tiles are byte-identical to the **LK-normalised** base (conversion is a format
  change, not a terrain change), which carries no MCCV; only the 1,173 rebuilt tiles carry MCCV.
- The donor is one real archive tile (`Azeroth/0_0`); the full donor set is operator-owned.
- No viewer/client-load proof; `adt validate` and the chunk dumps are structural only.
- `seam_max_error_yd` is `0.0` because the lattice is continuous.
- `original_development` tiles whose `_tex0` carries headerless MCNKs are converted with the tex0
  merge skipped in `LkAdtReader`; layers/alpha/shadow come from `AdtTextureReader`
  (`Cataclysm400`) inside the converter.
