# Evidence — donor-signal inventory + ghost mesh merge plan (2026-12-10)

**Type:** read-only research evidence note. **Owning spec:** Epic 311. **No production code, no ADT writes, no status promotion, no task checkbox changes.** Only the named evidence note was written.

**Operator finding addressed:** *"I do not see much of anything transposed from maps into it, just MPRR data, and no ghost tile mesh data — why do all the work to find that data and not make use of it?"*

**Model / delegation note.** Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was unavailable in this harness; the active fallback `tencent/hy4-flash` was used. No sub-agent delegation tool was exposed in this harness, so the research ran in the primary context; this is recorded rather than implied to have been delegated.

**Tooling note (operator feedback during this task).** When a Python one-liner was proposed for the GLB count, the operator said: *"why is all this tooling in python when we have all the tooling in c# that we care about?!?"* All format/field inventory commands below therefore use the C# [`wowviewer-inspect`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs:45) CLI. PowerShell was used only to read the GLB JSON chunk and the ledger JSON, because no C# CLI in this tree reads a GLB or prints arbitrary JSON fields; no Python was used for any measurement in this note.

**Scope discipline.** Client roots are runtime inputs, never source defaults. Only approved roots (`3.3.5-12340`, `3.0.1-8303/8334/8391`, Cata beta `11927`), `test_data/original_development`, the 616 PM4 files, and existing evidence/ledgers were read. No zarr, no GPU/billed/long runs, no WoWMuseum folder read in this pass (Museum appears only as the already-documented amendment source for MCCV/texture/ghost/object, never as a height source).

---

## 1. Real command output

### 1.1 Donor ADT field inventory — approved client, direct archive read (no extraction, no writes)

Command (exit **0**), from `i:/parp/parp-tools`:

```
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- map inspect --archive-root "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --virtual-path "World\Maps\EmeraldDream\EmeraldDream_24_25.adt" --dump-tex-chunks
```

Real output (abridged to the inventory lines; the full run also listed 66 single-layer MCNKs):

```
Input: World\Maps\EmeraldDream\EmeraldDream_24_25.adt
Kind: Adt
Version: 18
ADT semantics: kind=Adt terrainChunks=256 textures=1 doodadNames=0 wmoNames=0 doodadPlacements=0 wmoPlacements=0 hasMfbo=False hasMh2o=False hasMamp=False hasMtxf=False
ADT MCNK semantics: mcnk=256 zero=0 headerLike=256 distinctIndex=256 duplicateIndex=0 areaIds=1 holes=0 liquidFlags=0 mccvFlags=0 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 mcse=0 mcseBytes=0 mccv=0 mclq=0 mcrd=0 mcrw=0 totalLayers=66 maxLayers=1 multiLayerChunks=0
ADT MCAL semantics: profile=LichKingStrict mcnkWithLayers=66 overlayLayers=0 decodedLayers=0 missingPayloadLayers=0 decodeFailures=0 compressed=0 bigAlpha=0 bigAlphaFixed=0 packed4=0
Top-level chunks: 266
Chunk counts:
  MCIN: count=1 bytes=4096
  MCNK: count=256 bytes=444448
  MDDF: count=1 bytes=0
  MHDR: count=1 bytes=64
  MMDX: count=1 bytes=0
  MMID: count=1 bytes=0
  MODF: count=1 bytes=0
  MTEX: count=1 bytes=44
  MVER: count=1 bytes=4
  MWID: count=1 bytes=0
  MWMO: count=1 bytes=0
```

Additional donor tiles, same C# command, output filtered with `findstr /C:"Input:" /C:"ADT semantics" /C:"MCNK semantics"` (each invocation exit **0**):

```
Input: World\Maps\Northrend\Northrend_15_12.adt            [3.0.1-8303]
ADT semantics: ... textures=10 doodadNames=12 wmoNames=0 doodadPlacements=66 wmoPlacements=0 hasMfbo=True hasMh2o=False ...
ADT MCNK semantics: ... liquidFlags=90 mccvFlags=256 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 ... mccv=256 ... totalLayers=748 maxLayers=4 multiLayerChunks=202
ADT MCAL semantics: profile=LichKingStrict mcnkWithLayers=237 overlayLayers=511 decodedLayers=511 missingPayloadLayers=0 decodeFailures=0 compressed=443 bigAlpha=68 ...
Top-level chunks: 267   (MDDF=2376 bytes, MMDX=924, MMID=48, MFBO=36, MTEX=530)

Input: World\Maps\Azeroth\Azeroth_24_53.adt                [3.0.1-8303]
ADT semantics: ... textures=1 ... hasMfbo=False hasMh2o=False ...
ADT MCNK semantics: ... liquidFlags=256 mccvFlags=0 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 ... mccv=0 ... totalLayers=256 maxLayers=1

Input: World\Maps\Expansion01\Expansion01_12_26.adt        [3.0.1-8303]
ADT semantics: ... textures=1 ... hasMfbo=True hasMh2o=False ...
ADT MCNK semantics: ... liquidFlags=0 mccvFlags=0 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 ... mccv=0 ... totalLayers=256 maxLayers=1

Input: World\Maps\Azeroth\Azeroth_24_53.adt                [3.3.5-12340]
ADT semantics: ... textures=1 ... hasMfbo=False hasMh2o=True ...
ADT MCNK semantics: ... mccvFlags=0 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 ... mccv=0 ... totalLayers=256 maxLayers=1

Input: World\maps\Northrend\Northrend_11_10.adt            [3.3.5-12340]
ADT semantics: ... textures=2 ... hasMfbo=True hasMh2o=True ...
ADT MCNK semantics: ... mccvFlags=256 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 ... mccv=256 ... totalLayers=461 maxLayers=2 multiLayerChunks=205

Input: World\Maps\EmeraldDream\EmeraldDream_24_25.adt      [3.3.5-12340]
ADT semantics: ... textures=1 ... hasMfbo=False hasMh2o=False ...
ADT MCNK semantics: ... mccvFlags=0 mcvt=256 mcnr=256 mcly=256 mcal=0 mcsh=0 ... mccv=0 ... totalLayers=66 maxLayers=1
```

**Inventory finding:** approved-client root ADTs carry `MCVT`, `MCNR`, `MCLY`, `MTEX`, and selectively `MCCV`, `MH2O`, `MFBO`, `MDDF`/`MMDX`/`MMID`. Across **7 sampled root ADTs, `mcsh=0` and root `mcal=0` in every case**; no `_tex0`/`_obj0` split ADTs exist in the approved-client listfile caches. Texture alpha in these roots is single-layer (`multiLayerChunks=0`) except `Northrend_15_12` (202 multi-layer chunks, 511 overlay layers, 443 compressed, 68 bigAlpha).

Target-side inventory, same C# command on `test_data/original_development` (exit **0** each):

```
development_0_0.adt      : root=present tex0=present obj0=present; hasMfbo=True hasMh2o=False; mcvt=256 mcnr=256 mcly=0 mcal=0 mcsh=0 mccv=0; top-level MCNK=256 MFBO=1 MHDR=1 MVER=4
development_0_0_tex0.adt : kind=AdtTex textures=5 hasMamp=True; mcly=256 mcal=203 mcsh=174; profile=Cataclysm400 overlayLayers=519 compressed=515 bigAlpha=4
development_0_0_obj0.adt : kind=AdtObj doodadNames=6 wmoNames=12 doodadPlacements=10 wmoPlacements=15; MDDF=360 MMDX=404 MMID=24 MODF=960 MWID=48 MWMO=701; mcrd=9 mcrw=70
```

This is the concrete reason the current map looks like "just MPRR data": the development root ADT has terrain only; textures/alpha/shadows live in `_tex0`, objects in `_obj0`, and the three-way apply path patches only MCVT/MCNR from a donor (see [`ThreeWayMergeEngine.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs:351)).

### 1.2 MH2O availability by era — C# command output

```
dotnet run ... -- adt liquid-formats --client "H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft" --map Northrend --limit 40
```
exit **0**: `root ADTs scanned=40 withMh2o=0 liquidLayers=0` / `VERDICT: no liquid layers found.`

```
dotnet run ... -- adt liquid-formats --client "H:/CLIENTS/WoW335/3.X_Retail_Windows_enUS_3.3.5.12340/World of Warcraft" --map Northrend --limit 200
```
exit **0**: `root ADTs scanned=200 withMh2o=200 liquidLayers=50259`; histogram `0 → 21` (LVF 0), `2 → 50238` (LVF 2); `VERDICT: every layer uses a vertex format in 0-3. The LiquidObject hypothesis is REFUTED for this data`.

### 1.3 Ghost GLB polygon count — measured from the file on disk

PowerShell read of the GLB header + JSON chunk (exit **0**); no Python:

```
path=wow-viewer/output/exports/pm4_glb/ghost_portals.glb
bytes=111388 magic=glTF version=2 declaredTotal=111388 totalOk=True jsonTag=JSON
meshes=1 primitives=45 indexCount=5424 triangles=1808 positions=2832
```

The receipt [`ghost-portal-reconstruction-2026-12-08.md`](../../306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md) records the **source-level** count: 44 absent tiles, **571 portal polygons**, 45 primitives (44 per-tile boundary primitives + one 59-tile marker set). The GLB fans those polygons into triangles, so 1,808 triangles is the rendered-triangle count, not a contradiction of 571 polygons. The current file is 111,388 bytes; the receipt's 111,216-byte figure is stale — the on-disk file is authoritative here.

C# cross-check of the source counts (exit **0**):

```
dotnet run ... -- pm4-investigation ghost-portal-wdl --pm4-src wow-viewer/test_data/development/World/Maps/development --wdl wow-viewer/test_data/development/World/Maps/development/development.wdl
referenced absent tiles: 59
  with portal geometry: 44
  without portal geometry: 15
  portal vs WDL within 5 yd (per-sample mean): 7/44
  portal vs WDL r >= 0.5: 11/44
  portal MIN vs WDL MIN within 5 yd: 13/44
```

### 1.4 Donor ledger — measured shape and fields

PowerShell `ConvertFrom-Json` on `wow-viewer/output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` (exit **0**):

```
bytes=3127775
pitch=16 outer=17 matcherVersion=2 donorBuild=3.0.1.8303 toleranceYd=133.0 maps=6
tiles=1496 candidates=8976
tileFields=developmentTile,windowY,windowX,ssd,meanAbsZd,wdlDeltaYd,transform,exact,donorMap,donorBuild
tileSample={"developmentTile":"0_0","windowY":16,"windowX":0,"ssd":424.453,"meanAbsZd":1.2119,"wdlDeltaYd":6.5,"transform":"identity","exact":false,"donorMap":"development","donorBuild":"original-development"}
```

**This confirms the premise:** the ledger carries a window, transform and WDL delta, but **no donor ADT bytes and no field payload**. It is a candidate generator only.

---

## 2. Signal table

Every row names a source field and a target ADT field. "Built" means a shipped CLI/API exists for that *source*; it does not mean the field is in the current proof map.

| Signal | Source (approved root / map / field) | Extraction command or API | Target ADT field | Gate / confidence evidence | Status | Risk |
|---|---|---|---|---|---|---|
| **MCVT heights** | Approved client root ADT `World\Maps\<map>\<map>_<x>_<y>.adt`, MCNK subchunk `MCVT` (145 floats/chunk). Measured on 7 tiles above. | `wowviewer-inspect map inspect --archive-root <ROOT> --virtual-path <ADT>` (inventory); `MpqArchiveCatalog`/`NativeMpqService` + [`MuseumPm4MapMerger.ReadDevelopmentAdtHeight257`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:475) → [`DonorHeight257Sampler.SampleTile`](../../../src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:96) | Development root ADT MCNK `MCVT` (145 floats, interleaved `row*17+col`, relative to MCNK base height at `+0x70`) | Ledger 1,496 chosen / 8,976 candidates, `wdlDeltaYd` gate 133 yd; self-donor wins 1,095/1,496; Expansion01 bit-exact on 401; 506 exact SSD=0; seam verifier 222/222 with `failMax\|dZ\|=0.000061` | **Built for self-donor** (`donor-mesh-transfer`, 6-tile bounded proof); **not started** for approved-client donor bytes (D2 adapter never built) | Era/format mismatch; window+transform must be applied to the full 257 lattice; base-height rebasing; no donor bytes read in apply path today |
| **MCNR normals** | Donor MCNK `MCNR` (448 bytes/chunk: 145×3 + 13) or recompute from donor MCVT | `LkAdtReader` / [`DonorHeight257Sampler.EncodeChunkNormals`](../../../src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:96) | Development root ADT MCNK `MCNR` | `MVER`/`MCNR` conflict resolved across 280/280 ADTs (3,512,320 samples): MCVT normal Z matches MCNR byte `+2`, MAE 0.0152 vs 0.8663/0.8660 controls | **Built for self-donor**; queued for client donor | Copied normals must agree with patched MCVT; recomputed normals must match client encoding |
| **MTEX / MCLY / MCAL textures + alpha** | Donor root ADT `MTEX`, MCNK `MCLY` + `MCAL`. Measured: `Northrend_15_12` MTEX 530 B/10 textures, MCLY 256, 511 overlay layers, 443 compressed, 68 bigAlpha; `EmeraldDream_24_25` MTEX 44 B/1 texture, 66 layers | `wowviewer-inspect map inspect ... --dump-tex-chunks`; [`TerrainTextureTransferService`](../../../src/viewer/WoWViewer/Terrain/Transfer/TerrainTextureTransferService.cs:33) byte-level copy | Development `_tex0.adt` `MTEX`, MCNK `MCLY`/`MCAL` (target: 5 textures, MCLY 256, MCAL 203, `Cataclysm400`, 519 overlays) | Slice H transferred Museum MTEX/MCLY/MCAL to 190/222 generated tiles; `adt validate` 688/688; MCAL decode 0 failures | **Built for Museum source** (amendment-approved); **not started** for approved-client donor source | `LichKingStrict` vs `Cataclysm400` profile; compressed/bigAlpha decode; terrain BLPs resolved from client catalog, not copied; 32 generated tiles got no overlay |
| **MCSH shadows** | Donor MCNK `MCSH` (512 B = 64×8 bits) | `LkAdtReader` / [`LkAdtWriter`](../../../src/core/WowViewer.Core.IO/Maps/LkAdtWriter.cs:362) / `TerrainTextureTransferService.CopyMsh` | Development `_tex0.adt` MCNK `MCSH` (target: 174/256 chunks) | **No donor gate:** `mcsh=0` in all 7 sampled approved-client root ADTs; no split ADTs in approved listfiles. MCSH strength 0.60 is authored, not client-exact | **Not started** | Cannot gate without a donor that actually carries MCSH; do not fabricate |
| **MH2O liquid** | Donor root ADT top-level `MH2O` (256 headers + layers) | `wowviewer-inspect adt liquid-formats --client <ROOT> --map <MAP>`; `AdtLiquidReader` | Development root ADT `MH2O` (target `development_0_0` has none) | 3.3.5 Northrend 200/200 root ADTs with MH2O, 50,259 layers, LVF 0/2 only; 3.0.1-8303 Northrend 0/40. MPRR liquid height already grounded 98.7% within 0.25 yd of MH2O | **Built for Museum MH2O fill** in `clean_development`; **not started** for donor MH2O | Era mismatch (3.0.1 has none); LVF 2 depth-only has implausible heights in 16,289/16,510 blocks — copy bytes verbatim, do not reinterpret |
| **MCCV** | Donor MCNK `MCCV` (580 B) + flag `0x40`. Measured: `Northrend_15_12` and `Northrend_11_10` 256/256; Azeroth/EmeraldDream 0 | [`MccvMinimapBaker`](../../../src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs:691) byte-level insert/overwrite | Development root ADT MCNK `MCCV` + flag `0x40` (target `development_0_0` has 0) | `adt validate` 466/466; masked non-MCCV identity 17/17; two-run SHA-256 identical 17/17; Museum MCCV byte-copy 195/222 | **Built for minimap + Museum source**; **not started** for donor MCCV | Donor vertex colours encode donor lighting/time-of-day; visual proof operator-owned |
| **MDDF / MODF objects** | Donor root ADT `MMDX`/`MMID`/`MWMO`/`MWID`/`MDDF`/`MODF`. Measured: `Northrend_15_12` 12 M2 names, 66 MDDF placements, 0 WMO | `LkAdtReader`; proposal field `object-anchor` in [`ThreeWayProposal.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayProposal.cs:51) | Development `_obj0.adt` `MDDF`/`MODF` + name tables (target: 10 MDDF, 15 MODF) | **No anchor:** v60 store 2/425 MDDF rows, 40/275 MODF rows; self-consistency median 15.24 yd, 96.0% within 100 yd; museum WDL anchor mean \|dZ\| 42.92 yd, 0/25 within 2 yd; all 17 review files carry `anchorResidualYd: null` | **Not started** (proposal deferred) | Without a sub-tile offset, placements land at wrong world coordinates |
| **MFBO** | Donor root ADT top-level `MFBO` (36 B flight bounds). Measured present on `Northrend_15_12`, `Northrend_11_10`, `Expansion01_12_26`; absent on sampled Azeroth/EmeraldDream | `wowviewer-inspect map inspect`; byte-level copy | Development root ADT `MFBO` (target `development_0_0` has it) | 36-byte verbatim copy; `MuseumPm4MapMerger` preserves MFBO and `adt validate` passes with it present | **Not started as a donor transfer** (preserved when base is copied) | Bounds must match patched terrain; copying from a terrain-different donor can leave stale flight bounds |
| **Ghost portal mesh geometry** | PM4 `MSLK`→`MSPI`→`MSPV` cross-tile links in the 616 approved PM4 files; 44/59 absent tiles, 571 polygons; GLB 45 primitives / 1,808 triangles | [`MuseumPm4MapMerger.CollectGhostSamples`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:1284); `pm4-investigation ghost-portal-wdl`; `pm4_glb_export.py --mode ghost` (diagnostic export only) | Development root ADT MCNK `MCVT`/`MCNR` for the 44 ghost tiles via [`WriteGhostTile`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:776) | 44/59 with geometry; portal minimum is ground contact, within 5 yd of WDL minimum on 13/44; neighbour-edge Coons patch; verifier precedent 222/222 pass | **Built at PM4/GLB level and in Spec 306/308 exports** (37 ghost in `clean_development`, 44 in `merged_development_pm4terrain`); **not in the three-way apply path or current proof map** — PM4 proposals are deferred | 15 anchor-only tiles; portal min far from WDL on 31/44; interior is inferred, not authored; no visual proof |
| **MPRR liquid height** (already used) | PM4 `MPRR` leaf `+0x04` quarter-yard liquid height | `mprr_liquid_height_probe.py`; `Pm4Mprr` reader | Development root ADT `MH2O` surface for tiles with liquid leaves and no MH2O | 53,359/54,065 comparisons (98.7%) within 0.25 yd of MH2O, median miss 0.049 yd | **Built** | Only the 26 tiles with liquid leaves and no MH2O remain; MPRR is not a ground-Z source (§5) |

---

## 3. Ghost mesh → ADT terrain path (44 tiles, 571 polygons)

The GLB is a **diagnostic export of portal walls plus centre markers**, not a terrain lattice. The authoritative input is the PM4 link data; the path below converts those polygons into ADT heights using the already-shipped Spec 306 method.

1. **Extract samples.** Call [`MuseumPm4MapMerger.CollectGhostSamples`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:1284) over the 616 PM4 files. For each `MSLK` 20-byte record with the `0xFFFF` target marker, read target `(x,y)` from `LinkId` low bytes; use `MspiFirstIndex`/`MspiIndexCount` as an `MSPI` window into `MSPV`; transform each vertex with `Pm4CoordinateService.Pm4LocalToAdtPlacement`; emit **one sample per polygon** = centroid XY and **minimum Z** (the wall's ground contact). Measured result: 44 tiles, 571 samples.
2. **IDW surface.** [`BuildIdwField`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:1251) builds a 257×257 field with `w = 1/(d²+1)`, cutoff `MaxIdwDistance = 2 × TileSize`, and mean-Z fallback where no sample is in range. This is the Spec 306 IDW step; it supplies the interior only.
3. **Neighbour-edge constraints.** [`BuildNeighbourField`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:844) builds a second 257×257 field: ghost row 0 = north neighbour row 256, row 256 = south row 0, col 0 = west col 256, col 256 = east col 0 (copied exactly); interior is a `u,v`-weighted Coons blend of available edges; `NaN` where no neighbour exists.
4. **Precedence and byte-level write.** [`WriteGhostTile`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs:776) chooses, per vertex: neighbour edge → tile's own `MH2O` (`liquidZ − 0.5`) → `WL*` body (`wlZ − 0.5`) → portal IDW. It rebases to each MCNK's own base height and calls `WriteTerrain`, which overwrites **only** the 145 `MCVT` floats and 448 `MCNR` bytes per chunk. All other bytes (MTEX/MCLY/MCAL/MCSH/MH2O/MFBO/MDDF/MODF/MCIN/MHDR) stay verbatim; trailing zero padding is trimmed.
5. **Writer / CLI.** Reuse `MuseumPm4MapMerger` through the existing byte-level commands (no new writer needed for a first proof):

   ```
   dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- pm4-investigation clean-development-map --museum <approved-base> --dev-adt wow-viewer/test_data/original_development/World/Maps/development --pm4-src wow-viewer/test_data/development/World/Maps/development --out <NEW OUTPUT ROOT> --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --map development
   ```

   (Full usage at [`Pm4InvestigationCommandSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4InvestigationCommandSupport.cs:899).) Museum is used only as the byte template for MCCV/texture/ghost/object per the 2026-12-09/10 amendments — **never as a height source**; the ghost terrain comes from PM4 links + neighbour edges.
6. **Across-tile joins.** Run [`stitch-tile-boundaries`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4TileBoundaryStitchSupport.cs:9) dry-run, then `--apply`, with a manifest whose `tiles[].Tile` lists the 44 ghost IDs (same shape as `development.pm4-only-coverage.json`). Policy in [`Pm4TileBoundaryStitcher`](../../../src/core/WowViewer.Core.IO/PM4Terrain/Pm4TileBoundaryStitcher.cs:20): generated-vs-authored anchors to the authored edge, generated-vs-generated averages, corners guided by up to four tiles, targets snapped to a 1e-4 yd grid for idempotence.
7. **Prove 4-neighbour joins.** Run [`verify-adt-edge-continuity`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4AdtEdgeContinuitySupport.cs:10):

   ```
   dotnet run ... -- pm4-investigation verify-adt-edge-continuity --dir <OUT>/World/Maps/development --map development --manifest <ghost-manifest.json> --tolerance 0.01
   ```

   Require `Tiles: passed=44 failed=0`, within-tile X and Y `failMax|dZ| <= 0.01`, and across-tile `failMax|dZ| <= 0.01`. The verifier ([`Pm4AdtEdgeContinuityVerifier.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtEdgeContinuityVerifier.cs:40)) reconstructs the dense 17×17 MCVT lattice and compares absolute Z on within-tile X, within-tile Y and all four across-tile boundaries; authored-corner disagreements and neighbour-less tiles are warnings, not failures. Precedent: 171/222 failed before stitching, 222/222 passed after, `failMax|dZ|=0.000061` ([`generated-adt-fixes-2026-12-09.md`](./generated-adt-fixes-2026-12-09.md:97)).
8. **File-based acceptance.** `inspect adt validate` on every output ADT; SHA-256 identity of all non-MCVT/MCNK bytes against the base; second stitch apply byte-identical; manifest records 44 rebuilt / 15 no-geometry / 0 problems. No runtime, visual or FPS claim follows from these checks — operator-owned.

---

## 4. Ranked plan — top 3 slices

Score is qualitative `impact × evidence ÷ effort` (H=3, M=2, L=1). Write scopes are disjoint: each slice owns a new core file, a new CLI support file, a new test file and a new output root; none edits another slice's files or the existing proof folder.

| Rank | Slice | Impact | Evidence | Effort | Score | Runs |
|---|---|---|---|---|---|---|
| 1 | **G — ghost portal mesh → ADT terrain (44 tiles)** | H (3) | H (3) | L (1) | **9** | First |
| 2 | **D2 — approved-client ADT adapter + donor MCVT/MCNR transfer** | H (3) | H (3) | M (2) | **4.5** | Second |
| 3 | **N — non-terrain donor fields (MTEX/MCLY/MCAL/MCCV/MH2O/MFBO)** | H (3) | M (2) | H (3) | **2** | Third |

### Slice G — ghost portal mesh → ADT terrain (runs first)

- **Deliverable:** `output/exports/ghost_portal_adt/` with 44 rebuilt ADTs + WDT + `ghost-portal-coverage.json` + verifier/validate logs.
- **Write scope:** new `src/core/WowViewer.Core.IO/PM4Terrain/GhostPortalAdtWriter.cs`, new `tools/inspect/WowViewer.Tool.Inspect/GhostPortalAdtSupport.cs`, new `tests/WowViewer.Core.Tests/GhostPortalAdtTests.cs`, new output root. Reuses `MuseumPm4MapMerger`, `Pm4TileBoundaryStitcher`, `Pm4AdtEdgeContinuityVerifier` unchanged.
- **File-based verification:** `ghost-portal-wdl` 59/44/15; GLB 45 primitives / 1,808 triangles; verifier `passed=44 failed=0` with `failMax|dZ| <= 0.01`; `adt validate` N/N; non-mesh SHA-256 identity; second stitch byte-identical.
- **Why first:** every code path already exists, so effort is lowest and evidence is strongest; it directly answers the operator's "no ghost tile mesh data" finding without waiting for the donor adapter.

### Slice D2 — approved-client ADT adapter + donor MCVT/MCNR transfer

- **Deliverable:** `inspect pm4-investigation donor-adt-transfer` CLI + `output/exports/donor-mesh-transfer-full/` with changed tiles, WDT, manifest and verifier logs.
- **Write scope:** new `src/core/WowViewer.Core.IO/PM4Terrain/ApprovedClientAdtAdapter.cs`, new `tools/inspect/WowViewer.Tool.Inspect/DonorAdtTransferSupport.cs`, new `tests/WowViewer.Core.Tests/ApprovedClientAdtAdapterTests.cs`, new output root. Does not touch ghost or non-terrain files.
- **File-based verification:** ledger 1,496/8,976 and `wdlDeltaYd <= 133`; self-donor 1,095/1,496; Expansion01 401 bit-exact; 506 exact SSD=0; `adt validate`; non-mesh SHA-256 identity; verifier pass; two-run determinism.
- **Why second:** this is the real fix for "just MPRR data" — it is the first slice that reads approved-client donor ADT bytes into the apply path — but it needs a new adapter and a donor-selection policy, so effort is higher than Slice G.

### Slice N — non-terrain donor field transfer

- **Deliverable:** `inspect pm4-investigation donor-field-transfer` CLI + `output/exports/donor-field-transfer/` with per-field manifests and validate logs.
- **Write scope:** new `src/core/WowViewer.Core.IO/PM4Terrain/DonorFieldTransfer.cs`, new `tools/inspect/WowViewer.Tool.Inspect/DonorFieldTransferSupport.cs`, new `tests/WowViewer.Core.Tests/DonorFieldTransferTests.cs`, new output root. Objects (`MDDF`/`MODF`) and MCSH are explicitly out until their gates exist.
- **File-based verification:** donor field census from `map inspect` (MTEX/MCLY/MCAL/MCCV/MH2O/MFBO counts per tile); byte-identity of copied chunks; `adt validate`; masked non-target identity; MCAL/MCCV decode checks with 0 failures.
- **Why third:** highest effort and weakest gates — no donor MCSH coverage, no object anchor, and donor MCCV tint needs operator visual proof. Doing it after D2 means the terrain is already final and field copies cannot be invalidated by a later mesh change.

---

## 5. What is NOT mergeable (with the measurement that rules each out)

| Candidate | Measurement | Ruling |
|---|---|---|
| **Donor objects without an anchor** | v60 Northrend placement arrays: **2/425** MDDF rows, **40/275** MODF rows non-zero; PM4 self-consistency median **15.24 yd**, 96.0% within 100 yd (not sub-tile); museum WDL anchor mean \|dZ\| **42.92 yd**, **0/25** tiles within 2 yd, median 266.20 yd; all 17 review files `anchorResidualYd: null` ([`object-anchor-and-wdl-gate-2026-12-08.md`](../../307-hybrid-donor-map-restoration/evidence/object-anchor-and-wdl-gate-2026-12-08.md:136)) | **Not mergeable.** No sub-tile offset can be derived, so MDDF/MODF would land at wrong world coordinates. Proposal field stays deferred. |
| **Minimap-only height** | Deterministic least-squares minimap→height model: `r = 0.2017`, mean error **104.75 yd** vs mean-height baseline **105.73 yd** (0.97 yd gain) ([`minimap-height-predictor-2026-12-08.md`](../../306-pm4-mprr-signal-completeness/evidence/minimap-height-predictor-2026-12-08.md)) | **Not mergeable as a height source.** It is a residual signal, not an absolute Z source. |
| **MPRR as ground Z** | Q18: 100,920 stretched surfaces / 352,219 vertices; ground (MCVT) median residual **42.10 yd**, within-0.1 rate **0.0009**; water (MH2O) median **18.82 yd**, rate **0.0055**; controls separate ([`phase-2v-stretched-surface-vertical-extent-2026-12-07.md`](../../279-decode-pm4-format/evidence/phase-2v-stretched-surface-vertical-extent-2026-12-07.md:85)). Per-vertex relief stepping produced the `\` artifact, so `MaxMprrRelief` was set to 0. | **Not mergeable as terrain Z.** MPRR is a classification/liquid quadtree. Its liquid height is already grounded (98.7% within 0.25 yd of MH2O), so only the 26 liquid-leaf/no-MH2O tiles are a legitimate use. |
| **Museum ADT terrain as height source** | Operator rejected the WoWMuseum 335-dev ADTs as untrusted; `rosetta-calibrate` on tile `0_0`: real ADT `0..15.2` yd vs WDL `-12..106` yd, `r = 0.0000` under every flip/transpose, no WDL tile above \|r\| = 0.0003. Museum terrain is WDL-regenerated. | **Not mergeable as height.** Museum is approved only for MCCV/texture/ghost/object sources in the 2026-12-09/10 amendments. |
| **Donor MCSH** | `mcsh=0` in all 7 sampled approved-client root ADTs; no `_tex0`/`_obj0` split ADTs in the approved listfile caches. | **Not mergeable yet.** No donor coverage, therefore no gate. Revisit only if a donor with MCSH is found and measured. |
| **3.0.1-8303 MH2O as liquid donor** | `adt liquid-formats`: 0/40 Northrend root ADTs with MH2O in 3.0.1-8303 vs 200/200 in 3.3.5-12340. | **Not mergeable from that era.** Use 3.3.5-12340 as the liquid donor, or copy MH2O bytes verbatim from a donor that actually has them. |
| **The GLB itself as an ADT source** | GLB contains 45 primitives / 1,808 triangles: portal **walls** plus 59 centre markers, not a 257×257 height lattice. | **Not mergeable directly.** It is a diagnostic view of the same PM4 polygons; the ADT path must go through `MSLK`→`MSPI`→`MSPV` samples + IDW + neighbour edges (§3). |

---

## 6. Residual gaps and proof boundaries

- No production code, ADT write, status promotion or task checkbox was changed by this note.
- Builds and unit tests are not runtime, visual, FPS, audio or real-client proof. All live-viewer confirmation remains operator-owned.
- The 15 anchor-only ghost tiles have no recoverable portal geometry; they keep base terrain.
- 11 authored-corner discontinuities and 10 neighbour-less tiles are warnings, not failures, in the edge verifier.
- Manifest `Sha256` fields for the 222 stitched ADTs are stale (documented in [`generated-adt-fixes-2026-12-09.md`](./generated-adt-fixes-2026-12-09.md:157)); no current consumer verifies them.
- Donor selection policy across the whole approved-client corpus is still unset; the ledger is a candidate generator, not a lineage claim.
- Requested delegate model was unavailable; fallback `tencent/hy4-flash` used, as recorded above.
