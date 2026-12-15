# Receipt — Spec 317 T028 whole-corpus real-data pipeline (original_development → live depth → real donor → valid LK ADTs)

**Date**: 2026-12-14/15 (local; corrected run 2026-12-15T02:31Z–06:59Z)
**Task**: T028 whole-corpus real proof, run end to end on the **real `test_data/original_development` map** (no derived export, no synthetic minimaps, no synthetic anchors, no synthetic donor).
**Status**: pass. **1,337 output tiles written (264 preserved + 1,073 rebuilt), every one a valid monolithic LK v18 ADT**, 1,337/1,337 `adt validate`, all 10 evaluate checks pass, two-run determinism 1,337/1,337 identical.
**Supersedes** the earlier 342-tile run (split-format outputs) and the 1,444-tile run (transposed minimaps, see "Minimap orientation fix").

## Real data sources (correct paths)

| Input | Source |
|---|---|
| Development base ADTs | **`wow-viewer/test_data/original_development/World/Maps/development`** — 466 root ADTs + `_tex0`/`_obj0` split siblings |
| Development WDL | `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` (real) |
| Development WDT | `wow-viewer/test_data/original_development/World/Maps/development/development.wdt` (real) |
| Development minimaps | **2,132 real `development_<x>_<y>.png`** extracted from `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft` MPQs via `extract-minimap-tiles` (corrected orientation, `output/tmp/v317-real/minimaps-fixed`) |
| Depth model | live ComfyUI `http://localhost:8199`, `DepthAnythingV2Preprocessor`, `depth_anything_v2_vitl.pth`, resolution 512 |
| Donor ledger | real Spec 316 archive tile `0_5_3_3368/Azeroth/0_0`, rev `01M9Q6PN7KG4SZ52Q2EQY2XEXE`, `height_257` −19.23…106.95 yd (`output/tmp/v317-us2-proof/donors-real.json`) |

## Files changed

| File | Change |
|---|---|
| `tools/converter/WowViewer.Tool.Converter/ExtractMinimapTilesCommand.cs` | **Minimap orientation fix**: resolves `map<x>_<y>.blp` first (same order as the ADT tile); the swapped order is a counted, warned fallback only. |
| `src/core/WowViewer.Core.IO/Maps/ContiguousRegionWriter.cs` | `WriteTile` normalises a split base to monolithic LK before any terrain write (`TryConvertSplitBaseToLk`, `IsMonolithicLk`), emits no split siblings (`DeleteSplitSiblings`), records the LK-normalised base SHA. |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` | `CopyMapContainers` copies the WDL and **writes a fresh LK WDT** marking exactly the tiles the run produced (`HasMccv`, `HasBigAlpha`). |
| `src/core/WowViewer.Core.IO/PM4Terrain/CataclysmSplitToLkConverter.cs` | skips the raw `_tex0` merge into `LkAdtReader` when the `_tex0` carries headerless MCNKs (`HasHeaderlessMcnk`); alpha/shadow still come from `AdtTextureReader` (Cataclysm400). |
| `src/core/WowViewer.Core.IO/Lk/Mcnk.cs` | `IsHeaderlessSubchunkStream` is `internal` (visibility only, no logic change). |
| `data-harvester/src/harvester/v317/comfy.py` | `ComfyClient(cache_dir=...)`: depth maps cached by (minimap bytes, checkpoint, resolution, workflow) so the WDL stage, the height stage and any re-run pay for the GPU once. |
| `data-harvester/src/harvester/v317/wdl_helper.py` | `run_wdl_stage(..., workers=)` batches depth requests (same pattern as the height stage). |
| `data-harvester/src/harvester/v317/cli.py` | `estimate` passes `cache_dir=<out>/depth-cache` and `workers` to both stages. |
| `tests/WowViewer.Core.Tests/ContiguousRegionWriterTests.cs` | `SplitBaseIsConvertedToMonolithicLkBeforeWriting`, `MonolithicLkBaseIsNotConverted`. |
| `data-harvester/tests/v317/test_comfy.py` | `test_depth_map_cache_avoids_a_second_gpu_call`. |

## Minimap orientation fix (why the previous run looked wrong)

The rebuilt tiles' MCCV showed **another tile's minimap** (operator: "we pasted the donor map
minimaps into the mccv instead of the intended TARGET tile's minimap"). Root cause:
`extract-minimap-tiles` tried `Textures/Minimap/<map>/map<y>_<x>.blp` first, i.e. the transposed
tile name, so every extracted `development_<x>_<y>.png` held the image of tile `(y, x)`.

Evidence (orientation probe, `output/tmp/probe_orient_corr.py`): real ADT terrain of tile `x_y`
correlates with client `map<x>_<y>.blp` at **rot0** (r = 0.63, 0.63, 0.62, 0.72, 0.97, 0.85 for
`0_1, 1_0, 2_0, 14_50, 14_52, 15_50`), and with the swapped name only at r ≈ 0.07–0.28. The WDL
anchors are correctly oriented (`probe_wdl_orient.py`: `wdl_same` r = 0.63–0.81 vs `wdl_swap`
−0.22…+0.16). After the fix the same probe reports `same` wins at rot0.

Re-extraction: `Extracted 2132 minimap tile(s) for map 'development' (swapped-name fallback 30)` —
the 30 fallback tiles are named on stderr (`[WARN] tile (x,y): only the swapped-order minimap name
exists; using it`).

## Format normalisation (why it was needed)

The real `original_development` base is a **Cataclysm split family**: the root carries terrain
only (top-level `MVER MHDR MH2O MFBO`, no `MCIN`/`MTEX`), `_tex0` carries MTEX/MCLY/MCAL/MCSH in
headerless MCNK chunks, `_obj0` carries MMDX/MMID/MWMO/MWID/MDDF/MODF. `WriteTile` now converts the
family through `CataclysmSplitToLkConverter.Convert` → `LkAdtWriter.Build(..., LkAdtV18)` **before**
terrain patching/MCCV, so each output tile is one monolithic LK file.

## Commands and exit status (corrected run)

| Command | Exit | Output |
|---|---|---|
| `wowviewer-converter extract-minimap-tiles --client-root <3.3.5> --map development --output-dir .../minimaps-fixed` | 0 | `Extracted 2132 minimap tile(s) for map 'development' (swapped-name fallback 30)` |
| `v317_rebuild.py pair --minimap-dir .../minimaps-fixed --inventory .../tile-inventory-all.json --out .../pairing-fixed --apply` | 0 | `paired 362, real_terrain 271, minimap_only 1770, adt_only 108` |
| `v317_rebuild.py estimate --stage wdl ... --workers 16 --out .../height-fixed --apply` | 1 | `tiles 1496, ok 1489, failed 7`, **`mae_mean 33.41 yd`, `mae_max 350.10 yd`** |
| `v317_rebuild.py estimate --stage height ... --workers 16 --out .../height-fixed --apply` | 1 | `tiles 1496, ok 1444, failed 52`, **`anchor_max_error_max 0.0`** |
| `v317_rebuild.py curate --height-index .../height-fixed/height-index.parquet ... --out .../curation-fixed --apply` | 1 | `accepted 1337, rejected 107, unavailable 0` |
| `v317_rebuild.py detail --minimap-dir .../minimaps-fixed --out .../detail-fixed --apply` | 0 | `tiles 2132, chunks 545792`, histogram `{0: 325843, 1: 75966, 2: 55783, 3: 88200}` |
| `v317_rebuild.py plan-regions ... --base-dir test_data/original_development/World/Maps/development --donors donors-real.json --out .../regions-fixed --apply` | 1 | `assigned_tiles 1337, assignments 342272, donor_chunks 64988, estimate_chunks 209700, preserved_chunks 67584, patches 6`, 107 skipped `curation:rejected` |
| `inspect development-rebuild --plan-json .../regions-fixed/region-plan.json --base-dir .../development --minimap-dir .../minimaps-fixed --height-dir .../height-fixed/height --donors donors-real.json --out output/exports/development-rebuild/v317-lk/World/Maps/development --manifest .../v317-lk/manifest.parquet --apply` | 0 | `tiles=1337 assignments=342272 patches=6 donor=64988 estimate=209700 prior=0 preserved=67584 failures=0`; `written=1337` (264 preserved + 1,073 rebuilt) |
| same command into `out-fixed2` | 0 | `written=1337` |
| `inspect adt validate --input .../v317-lk/World/Maps/development` | 0 | **`files=1337 passed=1337 FAILED=0`** |
| `check_export_folder.py .../v317-lk/World/Maps/development .../out-fixed2` | 0 | `adts 1337`, `MPHD flags 0x6`, `MAIN hasadt 1337`, `diff 0 of 1337` |
| `v317_rebuild.py evaluate --manifest .../v317-lk/manifest.parquet --second-manifest .../out-fixed2/manifest.parquet --assignments ... --patches ... --curation ... --pairing ... --apply` | 0 | `ok: true`; all 10 checks pass, **`determinism: 1337 tiles identical`** |
| `uv run pytest tests/v317 -q` | 0 | 123 passed |
| `uv run ruff check src\harvester\v317 tests\v317 scripts\v317_rebuild.py` | 0 | All checks passed |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Real `original_development` base, not a derived export | `test_data/original_development/World/Maps/development`; inventory 1,610 tiles, 271 real terrain |
| Real minimaps, correct orientation | 2,132 PNGs from the 3.3.5 client MPQ; orientation probe rot0 r = 0.63–0.97 |
| Real WDL anchors | 1,496 tiles with WDL; height stage `anchor_max_error_max 0.0` |
| Live depth model, whole corpus | ComfyUI `localhost:8199`; **WDL MAE 33.41 yd mean / 350.10 yd max** over 1,496 tiles |
| Real archive donor | `0_5_3_3368/Azeroth/0_0` `height_257` read from the archive |
| **Valid LK ADT output** | **1,337/1,337 carry `MCIN`; 0 split siblings in the output folder** |
| Full chunk coverage (SC-001) | 1,073 rebuilt tiles `chunks=256 missing=0`; `assignment_coverage` 1,337 tiles |
| Donor chunks cite a ≥4×4 patch with matching detail class | `patch_extent` ok, `detail_agreement` ok; 64,988 donor / 6 patches |
| Structural validity | **`adt validate files=1337 passed=1337 FAILED=0`** |
| Determinism | two runs → **1,337 tiles byte-identical**, manifest rows equal |
| 0 silent drops (SC-004) | `no_silent_drop` ok; 107 rejected tiles named `curation:rejected` |
| Colour (SC-002) | `colour` ok; 1,073 rebuilt tiles carry MCCV baked from the **target** tile's minimap |

## Viewer-ready folder (T042 hand-off)

`output/exports/development-rebuild/v317-lk/` is the folder to load in WoWViewer:

```text
v317-lk/
  manifest.parquet
  World/Maps/development/
    development.wdt          LK WDT, MPHD flags 0x6 (MCCV + big alpha), MAIN HasAdt = 1,337 tiles
    development.wdl          real overview (copied from original_development)
    development_<x>_<y>.adt  1,337 monolithic LK v18 ADTs
    run.json
```

```powershell
dotnet run --project I:\parp\parp-tools\wow-viewer\src\viewer\WoWViewer\WoWViewer.csproj -c Debug -- `
  --game-path I:\parp\parp-tools\wow-viewer\test_data\WoWMuseum\335-dev `
  --build "3.3.5.12340" `
  --loose-map-overlay I:\parp\parp-tools\wow-viewer\output\exports\development-rebuild\v317-lk `
  --world "World\Maps\development\development.wdt"
```

## Atlas (T042 support)

`inspect development-atlas` renders three whole-map 64x64 atlases at 64 px per tile:

| Command | Output | Result |
|---|---|---|
| `development-atlas --input .../v317-lk/World/Maps/development --mode colour ...` | MCCV vertex colours (the minimap bake) | `tiles=1337 drawn=1109 missing=228` (preserved tiles whose LK base carries no MCCV) |
| `development-atlas --input .../v317-lk/World/Maps/development --mode height ...` | hillshaded 257x257 lattice, globally normalised | `tiles=1337 drawn=1337 missing=0` |
| `development-atlas --minimap-dir .../minimaps-fixed --mode minimap ...` | the real minimap PNGs (the rebuild's colour source) | `minimaps=2132 drawn=2132` |

## Honest limits

- The whole-corpus WDL MAE is **33.41 yd mean / 350.10 yd max**, far above the 8 yd SC-003
  threshold. This is a real measurement of the current estimator, not a pass.
- 7 tiles failed the WDL stage and 45 more failed the height stage (52 total); 107 tiles were
  rejected by curation. All are named, not silent.
- The 264 preserved tiles are byte-identical to the **LK-normalised** base (conversion is a format
  change, not a terrain change), which carries no MCCV; only the 1,073 rebuilt tiles carry MCCV.
- The donor is one real archive tile (`Azeroth/0_0`); the full donor set is operator-owned.
- 30 minimap tiles resolved only through the swapped-name fallback and are warned on stderr.
- No viewer/client-load proof; `adt validate` and the chunk dumps are structural only.
- `seam_max_error_yd` is `0.0` because the lattice is continuous.
- The depth cache was added **after** this run; the run itself paid the GPU cost twice (WDL stage
  then height stage). Future runs reuse `<out>/depth-cache`.
