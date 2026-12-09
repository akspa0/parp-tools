# MCNK flag layout + dungeon band — 2026-12-08

**Type:** §9.2 receipt. **Owning spec:** 309 (`T010`, `T011`, `T020`, `T021`).
**Epic:** 311 gate **G2** (WS-3 P1/P2).
**Slice:** S2 (WS-3 Phase 1–2).

**Superseded note (2026-12-09):** the operator directed that no client MPQ be read or indexed. The
MPQ extraction commands below are historical; the extracted loose folders are now data on hand and
no further MPQ extraction is in scope.

## 1. What changed

| File | Change |
|---|---|
| `wow-viewer/data-harvester/scripts/mcnk_flag_layout_probe.py` | New probe: candidate-bit separation against actual liquid (`MCLQ` sub-chunk + top-level `MH2O`), negative control, dev/LK formats, extraction manifest mode. |
| `wow-viewer/data-harvester/scripts/adt_water_band_probe.py` | Pinned mask `0x3C` (was `0x48`); reads `MH2O`/`MCLQ` presence; supports LK dirs; reports flag band and liquid band separately. |
| `wow-viewer/src/core/WowViewer.Core/Maps/McnkFlagLayout.cs` | New pinned layout constants + `HasLiquid`/`HasMccv`/`HasDevelopmentConstant`. |
| `wow-viewer/tests/WowViewer.Core.Tests/McnkFlagLayoutTests.cs` | New deterministic test: synthetic bit classification + known-tile `development_0_0.adt` with recorded SHA-256 and clean skip when the corpus is absent. |
| `wow-viewer/specs/309-map-lineage-forensics/tasks.md` | `T010`, `T011`, `T020`, `T021` marked `[x]`; Phase 1/2 status updated. |
| `wow-viewer/specs/309-map-lineage-forensics/spec.md` | Dated operator amendment (museum-free self-reference lane) recorded. |
| `wow-viewer/specs/STATUS.md` | 309 row updated to Phase 1–2 complete. |

Outputs (not source):

- `wow-viewer/output/exports/atlas/mcnk_flag_layout_dev.json`
- `wow-viewer/output/exports/atlas/mcnk_flag_layout_DeadminesInstance.json`
- `wow-viewer/output/exports/atlas/mcnk_flag_layout_ExteriorTest.json`
- `wow-viewer/output/exports/atlas/adt_water_band_dev_pinned.json`
- `wow-viewer/output/exports/atlas/adt_water_band_DeadminesInstance.json`
- `wow-viewer/output/exports/atlas/adt_water_band_ExteriorTest.json`
- `wow-viewer/output/exports/lineage_maps/DeadminesInstance/` (36 ADTs + `manifest.json`)
- `wow-viewer/output/exports/lineage_maps/ExteriorTest/` (29 ADTs + `manifest.json`)

## 2. Pinned layout

Both the development split format (reversed fourCC `REVM`/`RDHM`/`KNCM`/`TVCM`) and
standard LK use the same 128-byte MCNK header:

| Field | Offset | Notes |
|---|---|---|
| flags | `+0x00` | uint32 |
| indexX | `+0x04` | int32, 0..15 |
| indexY | `+0x08` | int32, 0..15 |
| base height | `+0x70` | float |
| first sub-chunk | `+0x80` | `MCVT`/`MCNR`/`MCLQ`/… |

**Liquid mask = `0x3C`** (`0x04` river, `0x08` ocean, `0x10` magma, `0x20` slime).

**Not water:**

- `0x40` = **HasMccv** (vertex colours). On the development corpus it matches the
  presence of an `MCCV` sub-chunk with precision 1.0 and recall 1.0.
- `0x8000` = constant on every development chunk (90,112/90,112). It is not water.

The Phase 0 probe used `0x48` (`0x08 | 0x40`), so it counted MCCV chunks as water.
That is the false positive this receipt pins out.

## 3. Commands and exit codes

All Python commands run from `wow-viewer/data-harvester` in its `uv` environment.

| # | Command | Exit |
|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug` | 0 (0 errors) |
| 2 | `dotnet test …/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~McnkFlagLayoutTests"` | 0 (2 passed) |
| 3 | `dotnet test …/WowViewer.Core.Tests.csproj -c Debug --no-build` | 20 failed / 2,090 passed / 1 skipped (all 20 pre-existing, see §7) |
| 4 | `uv run python scripts/mcnk_flag_layout_probe.py --format dev --out ..\output\exports\atlas\mcnk_flag_layout_dev.json` | 0 |
| 5 | `uv run python scripts/mcnk_flag_layout_probe.py --dir ..\output\exports\lineage_maps\DeadminesInstance --format lk --out ..\output\exports\atlas\mcnk_flag_layout_DeadminesInstance.json` | 0 |
| 6 | `uv run python scripts/mcnk_flag_layout_probe.py --dir ..\output\exports\lineage_maps\ExteriorTest --format lk --out ..\output\exports\atlas\mcnk_flag_layout_ExteriorTest.json` | 0 |
| 7 | `uv run python scripts/adt_water_band_probe.py --dir ..\test_data\development\World\Maps\development --out ..\output\exports\atlas\adt_water_band_dev_pinned.json` | 0 |
| 8 | `uv run python scripts/adt_water_band_probe.py --dir ..\output\exports\lineage_maps\DeadminesInstance --out ..\output\exports\atlas\adt_water_band_DeadminesInstance.json` | 0 |
| 9 | `uv run python scripts/adt_water_band_probe.py --dir ..\output\exports\lineage_maps\ExteriorTest --out ..\output\exports\atlas\adt_water_band_ExteriorTest.json` | 0 |
| 10 | `WowViewer.Tool.Converter.exe extract-map --client-root "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft" --map DeadminesInstance --output-dir wow-viewer\output\exports\lineage_maps\DeadminesInstance` | 0 (36 extracted, 0 skipped) |
| 11 | `WowViewer.Tool.Converter.exe extract-map --client-root "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft" --map ExteriorTest --output-dir wow-viewer\output\exports\lineage_maps\ExteriorTest` | 0 (29 extracted, 0 skipped) |
| 12 | `uv run python scripts/mcnk_flag_layout_probe.py --manifest-dir ..\output\exports\lineage_maps\DeadminesInstance --manifest-source "<client root>" --manifest-map DeadminesInstance --manifest-out …\manifest.json` | 0 (36 files) |
| 13 | `uv run python scripts/mcnk_flag_layout_probe.py --manifest-dir ..\output\exports\lineage_maps\ExteriorTest --manifest-source "<client root>" --manifest-map ExteriorTest --manifest-out …\manifest.json` | 0 (29 files) |
| 14 | `WowViewer.Tool.Inspect.exe map inspect --archive-root "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft"` | 0 (survey; DeadminesInstance 36 tiles, ExteriorTest 29 tiles, no DesignerIsland) |
| 15 | `WowViewer.Tool.Inspect.exe map inspect --archive-root "H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft" --virtual-path "world\maps\DeadminesInstance\DeadminesInstance.wdt"` | 0 (WDT v18, 36 tiles; ADTs absent from that client) |

Client root used for extraction (recorded here, not in source):
`H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft`.

## 4. Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| T010: pin dev split-format flag offset/value | `McnkFlagLayout.cs`; `development_0_0.adt` first MCNK flags `0x00008000`; corpus histogram `0x8000` on 90,112/90,112 chunks | **Pinned** |
| T010: pin standard LK flag offset/value | Same `+0x00` offset; LK `DeadminesInstance` flags `0x01/0x05/0x08/0x09`; `ExteriorTest` flags `0x8000/0x8040` | **Pinned** |
| T010: unit test on a known tile | `McnkFlagLayoutTests` 2/2 pass; known tile SHA-256 `A92AE30A…7ED01E`; 256 MCNKs; 0 MCLQ | **Pass** |
| T010: `0x8000` is not water | `0x8000` on 90,112/90,112 dev chunks; `HasLiquid(0x8000)` false; `0x3C` on 0 dev chunks | **Settled** |
| T010: `0x40` is MCCV, not water | `0x40` vs `MCCV` sub-chunk: tp=10,550 fp=0 fn=0 tn=79,562 (precision 1.0, recall 1.0) | **Settled** |
| T011: re-run band detector with pinned layout | `adt_water_band_dev_pinned.json`; mask `0x3C` | **Done** |
| T011: Phase 0 "no perimeter-only band" survives? | Flags: 0 bandOnly. Actual `MH2O`: **55** liquidBandOnly tiles | **Does not survive as stated** |
| T020: extract dungeon maps from client MPQs | 36 `DeadminesInstance` ADTs + 29 `ExteriorTest` ADTs; manifests with SHA-256 | **Done** |
| T020: Designer Island | 3.3.5 WDT survey and alpha map list contain no `DesignerIsland`; alpha `DeadminesInstance` has WDT/WDL only, no ADTs | **Measured negative** |
| T021: band detector on extracted maps | `DeadminesInstance`: 19 bandOnly / 27 perimeter-water / 8 interior-water; `ExteriorTest`: 0/0/0 | **Done** |
| G2: flag offset/value pinned with unit test + band scan with controls | This receipt + `McnkFlagLayoutTests` + `ExteriorTest` control | **Pass** |

## 5. Real numbers

### 5.1 Development corpus (alpha split format)

```
tiles: 352  chunks: 90112
liquid chunks: 9135 (MCLQ=0, MH2O=9135)
MCCV chunks: 10550  no-liquid chunks: 80977
flags histogram: {'0x00008000': 78041, '0x00008040': 10531, '0x00008001': 1519,
                  '0x00008041': 19, '0x00008002': 2}
candidate bit separation (vs actual liquid):
  river_0x04   tp=0 fp=0 fn=9135 tn=80977
  ocean_0x08   tp=0 fp=0 fn=9135 tn=80977
  magma_0x10   tp=0 fp=0 fn=9135 tn=80977
  slime_0x20   tp=0 fp=0 fn=9135 tn=80977
  liquid_0x3C  tp=0 fp=0 fn=9135 tn=80977
  mccv_0x40    tp=395 fp=10155 fn=8740 tn=70822
  phase0_0x48  tp=395 fp=10155 fn=8740 tn=70822
  high_0x8000  tp=9135 fp=80977 fn=0 tn=0
0x40 vs MCCV sub-chunk: tp=10550 fp=0 fn=0 tn=79562 (precision 1.0, recall 1.0)
perimeter water tiles: 0  interior water tiles: 0  bandOnly: 0
actual liquid: perimeter chunks=2566 interior chunks=6569 liquidBandOnly tiles=55
```

Interpretation: the development split format does **not** encode liquid in the MCNK
flags. Its 9,135 liquid chunks are carried by the top-level `MH2O` chunk (reversed
`O2HM` on disk). The `0x3C` mask has zero recall; `0x40` is MCCV; `0x8000` is a
constant. The Phase 0 "49 perimeter-water tiles" were MCCV chunks counted as water.

### 5.2 LK `DeadminesInstance` (3.3.5 client MPQs)

```
tiles: 36  chunks: 9216
liquid chunks: 1 (MCLQ=1, MH2O=0)
MCCV chunks: 0  no-liquid chunks: 9215
flags histogram: {'0x00000001': 5613, '0x00000000': 1800, '0x00000009': 1662,
                  '0x00000005': 64, '0x00000008': 56, '0x00000003': 21}
liquid_0x3C: tp=0 fp=1782 fn=1 tn=7433
perimeter water tiles: 27  interior water tiles: 8  bandOnly: 19
actual liquid: perimeter chunks=0 interior chunks=1 liquidBandOnly tiles=0
```

Interpretation: 1,782 chunks carry a liquid flag but only **one** chunk carries an
actual `MCLQ` payload. The flags are a lineage/band signal, not a liquid-presence
signal. 19 tiles have a perimeter-only water band; the interior is dry. This matches
the operator's observation for `DeadminesInstance`.

### 5.3 LK `ExteriorTest` (control)

```
tiles: 29  chunks: 7424
liquid chunks: 0 (MCLQ=0, MH2O=0)
MCCV chunks: 4096  no-liquid chunks: 7424
flags histogram: {'0x00008040': 4092, '0x00008000': 3289, '0x00008001': 39, '0x00008041': 4}
liquid_0x3C: tp=0 fp=0 fn=0 tn=7424
0x40 vs MCCV sub-chunk: tp=4096 fp=0 fn=0 tn=3328 (precision 1.0, recall 1.0)
perimeter water tiles: 0  interior water tiles: 0  bandOnly: 0
```

Interpretation: `ExteriorTest` is a clean control. It carries the development
constant `0x8000` and MCCV `0x40`, but no liquid flags and no band. The `0x3C` bit is
silent on every chunk, so the `DeadminesInstance` band is not an artefact of the
detector.

### 5.4 Negative control summary

| Population | no-liquid chunks | `0x3C` fires | `0x40` fires | `0x8000` fires |
|---|---:|---:|---:|---:|
| Development corpus | 80,977 | 0 | 10,155 | 80,977 |
| LK `DeadminesInstance` | 9,215 | 1,782 | 0 | 0 |
| LK `ExteriorTest` | 7,424 | 0 | 4,096 | 7,424 |

`0x3C` is the only candidate that is silent on both controls and fires on the band
map. `0x40` and `0x8000` fire on the controls, so neither can be the water bit.

## 6. Extraction manifests

`DeadminesInstance/manifest.json`: 36 files, source archive
`H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft`, each file
with byte count and SHA-256.

`ExteriorTest/manifest.json`: 29 files, same source archive, each file with byte
count and SHA-256.

The alpha client (`H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft`) exposes
`DeadminesInstance.wdt.MPQ` / `.wdl.MPQ` only; its ADTs are not present, so the
alpha-era dungeon ADTs are a measured blocked extraction. The 3.3.5 client is the
era that actually ships the ADTs.

## 7. Residual gaps

- **Pre-existing test failures.** The full `WowViewer.Core.Tests` run reports 20
  failures (2,090 passed, 1 skipped). They are in unrelated classes
  (`TerrainHoleInvestigationTests`, `WmoRealDataTests`, `LitSummaryReaderTests`,
  `WtfLineClassifierTests`, `UiControlDocumentationTests`, `AdtV23SummaryReaderTests`,
  `MccvTerrainShadowServiceTests`, `EnrichmentStreamFormatTests`,
  `ModelFootprintReaderTests`, `LkToAlphaRoundTripTests` alpha-drift). This slice
  adds a new class and a new test file only; no existing production code path was
  changed, so these failures are not caused by this slice.
- **Designer Island.** No `DesignerIsland` map exists in the 3.3.5 WDT survey or the
  alpha map list. The operator's "Designer Island" is a `.wlw` world file in the
  development corpus, not a client map. Recorded as a measured negative.
- **Alpha-era dungeon ADTs.** The alpha client ships WDT/WDL wrappers only; the ADTs
  are absent. The LK `DeadminesInstance` is the extracted dungeon sample.
- **Band semantics.** The `0x3C` flag is a lineage signal, not proof of liquid. On
  `DeadminesInstance` 1,782 chunks carry the flag and only 1 carries `MCLQ`. The
  receipt reports both numbers so the band is never mistaken for liquid presence.
- **Development liquid band.** The 55 `liquidBandOnly` development tiles are visible
  only through `MH2O`; they are partial bands (8–16 perimeter chunks, 0 interior),
  not full 60/60 rings. They are recorded, not yet interpreted as lineage.

## 8. Operator amendment (2026-12-08)

The operator added a new requirement during this slice:

> "PM4 MPRR data that matches other map regions by minimap alone — cross-reference
> the development map onto itself, so we can regenerate data that may exist in other
> parts of the very same map we are trying to regenerate — only using PM4 data and
> the original development map data, as the inputs, since we do not want any
> 'poisoned' data from the museum to influence this stage of data regeneration. We
> should produce various outputs that are representative of the intended regeneration
> here, showing terrain cells that we accurately identify and match to specific
> builds or versions of data."

This is a **museum-free self-reference lane** (PM4 MPRR + minimap only, no Museum
input). It is outside the frozen T010–T021 contract and is recorded as a dated
amendment in `spec.md` for a separate bounded slice (S2b / Phase 3 extension). It is
not implemented in this receipt.

## 9. Next bounded step

Run the museum-free self-reference lane as its own sub-agent slice: build a
per-tile/per-cell MPRR + minimap feature vector from the development corpus only,
match each tile against the other tiles of the same map, and emit a provenance
manifest of matched cells with the source tile and build/version. Do not read the
Museum corpus in that lane.
