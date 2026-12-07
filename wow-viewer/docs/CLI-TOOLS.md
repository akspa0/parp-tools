# CLI Tools Comprehensive Reference Guide

**Toolkit**: `wow-viewer/tools/`  
**Execution Pattern**: `dotnet run --project wow-viewer/tools/<tool-dir>/<project>/<project>.csproj -c Debug -- <command> [options]`

**Release packages**: each platform release has a separate `ParpToolsWoWViewer-tools-<rid>.zip` with
all **ten** apphosts and project manifests in one shared output directory; the viewer is in its own smaller
ZIP. Common DBDs, listfiles, runtime libraries and project dependencies are included once. Run the platform
apphost from the CLI-tools archive; its `.dll`, `.deps.json`, and `.runtimeconfig.json` are beside it.
No .NET runtime is required. The CLI-tools archive includes
[`tools/README.md`](../tools/README.md) with the current tool map and examples.

> [!IMPORTANT]
> The canonical current CLI entry point is [`../tools/README.md`](../tools/README.md). Run commands from the repository root in PowerShell 7; replace `<client-root>` with your own local client directory.

---

## Table of Contents
1. [Format Inspector (`WowViewer.Tool.Inspect`)](#1-format-inspector-wowviewertoolinspect)
   - [Rosetta Calibration Corpus Generator (`rosetta-generate`)](#rosetta-calibration-corpus-generator-rosetta-generate)
   - [M2 & MDX Model Inspection](#m2--mdx-model-inspection)
   - [PM4 / PD4 Geometry & Reconciliation Tools](#pm4--pd4-geometry--reconciliation-tools)
   - [Terrain, Map & ADT Inspection (`map`, `adt`, `restore-unauthored`)](#terrain-map--adt-inspection-map-adt-restore-unauthored)
   - [WMO, BLP, DBC, Lighting, Audio & Archives](#wmo-blp-dbc-lighting-audio--archives)
   - [CASC Installs (`casc`)](#casc-installs-casc)
   - [DAT v26 Terrain (`adt-ahdr`)](#dat-v26-terrain-adt-ahdr)
2. [Format Converter (`WowViewer.Tool.Converter`)](#2-format-converter-wowviewertoolconverter)
   - [Alpha WDT → LK Format (`convert-alpha-to-lk`)](#alpha-wdt--lk-format-convert-alpha-to-lk)
   - [LK Format → Alpha WDT (`convert-lk-to-alpha`)](#lk-format--alpha-wdt-convert-lk-to-alpha)
   - [Additional Split-ADT, WMO, M2/MDX & Dataset Commands](#additional-split-adt-wmo-m2mdx--dataset-commands)
3. [Terrain Tensor Harvester (`WowViewer.Tool.Harvest`)](#3-terrain-tensor-harvester-wowviewertoolharvest)
   - [Harvesting Maps to NPZ / Zarr](#harvesting-maps-to-npz--zarr)
   - [Synthesizing Minimaps (`synthetic-minimap`)](#synthesizing-minimaps-synthetic-minimap)
   - [CASC Clients in Harvest](#casc-clients-in-harvest)
   - [Streaming Pipe to Python (`harvest-stream`)](#streaming-pipe-to-python-harvest-stream)
4. [Companion CLI Tools (`Capture`, `ValidationCapture`, `MaskValidate`, `PopulationExtractor`, `WdlRead`, `WmoMinimap`, `V22Enrich`)](#4-companion-cli-tools)
5. [Python ML Toolchain (`data-harvester`)](#5-python-ml-toolchain-data-harvester)

---

## 1. Format Inspector (`WowViewer.Tool.Inspect`)

**Project**: `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj`

### Rosetta Calibration Corpus Generator (`rosetta-generate`)
Generates synthetic, fully-labeled ADT and WDT map tiles placing every enumerable model/WMO on a museum pedestal with high-resolution antialiased MCAL/MCLY terrain labels.

```powershell
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  rosetta-generate `
  --client-root "<client-root>" `
  --output "output/rosetta_alpha" `
  --map-name "RosettaAlpha" `
  --pedestal-height 4.0 `
  --pedestal-bevel 12.5 `
  --ground-texture "tileset\ocean\westfallseafloor.blp" `
  --ink-texture "tileset\generic\black.blp"
```

#### Options Reference:
| Option | Default | Description |
|---|---|---|
| `--client-root <dir>` | *(Required)* | Root directory containing client MPQ archives or loose files |
| `--output <dir>` | *(Required)* | Output root directory where `World\Maps\<MapName>\` is created |
| `--map-name <name>` | `Development` | Map identifier for generated WDT/ADTs |
| `--format <lk\|alpha>` | *Auto-detected* | Target era: `alpha` (monolithic WDT) or `lk` (standalone ADT files) |
| `--ground-texture <path>` | *Auto-selected* | Layer 0 base terrain texture (e.g. `tileset\ocean\westfallseafloor.blp`) |
| `--ink-texture <path>` | `tileset\generic\black.blp` | Layer 1 text ink texture for MCAL antialiased labels |
| `--pedestal-height <m>` | `4.0` | Museum plinth elevation in meters above terrain floor |
| `--pedestal-bevel <m>` | `12.5` | Width of the transition bevel ramp in meters |
| `--cell-chunks <1\|2\|4\|8\|16>` | `4` | Width/height of each grid cell in ADT chunks (4 chunks = 133.3m) |
| `--label-band-chunks <n>` | `1` | Number of chunks reserved for the label band along cell bottom |
| `--no-cell-borders` | `false` | Disables vertex border outlines around cells |
| `--no-designkit-grouping` | `false` | Disables grouping assets by folder/kit |
| `--kit-depth <n>` | `0` | Coarsens kit grouping (e.g. `1` groups all `creature\*` into one kit) |
| `--max-tiles-per-map <n>` | `4096` | Max tiles allowed before splitting into `<MapName>00`, `<MapName>01` |
| `--max-assets <n>` | `0` (all) | Limit total assets placed (useful for quick smoke testing) |
| `--existing-map-dir <dir>` | `null` | Reference map directory to reserve occupied tile coordinates |
| `--pm4-dir <dir>` | `null` | Directory containing PM4 guides to copy alongside output tiles |
| `--overwrite` | `false` | Overwrites existing output folders without prompting |

---

### M2 & MDX Model Inspection

```powershell
# Inspect M2 header, bounding box, sequence count, bones, attachments
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  m2 inspect --input "Creature/Arthas/Arthas.m2"

# Inspect M2 with a specific skin profile
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  m2 inspect --input "Creature/Arthas/Arthas.m2" --profile-index 0

# Sample an animated pose at sequence 2, time 500ms and export golden JSON
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  m2 inspect --input "Creature/Murloc/Murloc.m2" `
  --sequence-index 2 --time-ms 500 --golden-output "output/murloc_pose.json"

# Inspect an Alpha-era MDX model
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  mdx inspect --input "World/Generic/Human/PassiveDoodads/Beds/Bed01.mdx"

# Export full MDX document tree (geometry, materials, bones, collision) to JSON
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  mdx export-json --input "Creature/Wolf/Wolf.mdx" --output "wolf_report.json" `
  --include-geometry --include-collision --include-hit-test
```

---

### PM4 / PD4 Geometry & Reconciliation Tools

```powershell
# Inspect PM4 chunk inventory (MSCN, MSPV, MSUR, MSHD, MSLK, MPRL, MPRR)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 inspect --input "World/Maps/Azeroth/Azeroth_32_48.pm4"

# Inspect or export a PD4 WMO navmesh file
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pd4 inspect --input "path/to/model.pd4"
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pd4 export-obj --input "path/to/model.pd4" --output "output/model_pd4.obj"

# Export geometry segments and object clusters from PM4
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 export-segments --input "World/Maps/Azeroth/Azeroth_32_48.pm4" --output "segments.json"

# Export asset reference signal corpus from seed ADT placements
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 export-asset-signals `
  --archive-root "<client-root>" `
  --seed-placements "World/Maps/Azeroth/Azeroth_32_48_obj0.adt" `
  --kind all --output "corpus.json"

# Match PM4 segments against reference asset corpus
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 match-assets `
  --input "World/Maps/Azeroth/Azeroth_32_48.pm4" `
  --asset-corpus "corpus.json" --output "match_report.json"
```

Additional `pm4` subcommands include `audit`, `audit-directory`, `linkage`, `mscn`, `mshd`, `msur-window`, `adjacency-components`, `cross-tile`, `bond-stats`, `unknowns`, `match`, `match-report`, `manifest`, `synthesize-placements`, and `build-wmo-fingerprint-db` / `match-fingerprints` / `match-surfaces`.

#### PM4 stage-1 reconstruction and generator-stage probes (Spec 279, 2026-12-07)

Read-only research probes for Titi's two-stage generation claim. Both write nothing to the client; `--wmo-dir` and `--mpq-dir` are read-only source roots.

```powershell
# Reconstruct stage-1 WMO model-space rings and compare them to PM4 rings
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 stage1-reconstruct `
  --input "wow-viewer/test_data/development/World/Maps/development" `
  --adt-dir "wow-viewer/test_data/development/World/Maps/development" `
  --wmo-dir "<client-root>" `
  --mpq-dir "<client-root>\Data" `
  --single-placement --face-rule exact --shape-audit-many

# Per-model shared-ring probe across placements of the same WMO
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 generator-stage `
  --input "wow-viewer/test_data/development/World/Maps/development" `
  --adt-dir "wow-viewer/test_data/development/World/Maps/development"
```

`stage1-reconstruct` flags: `--input`, `--adt-dir`, `--wmo-dir` (required), `--mpq-dir`, `--single-placement`, `--face-rule exact|collidable-only|current|authority`, `--no-cut` / `--cut none`, `--fit-transform`, `--shape-audit`, `--shape-audit-many`, `--max-triangles-per-group <n>` (0 = full geometry), `--output <json>`.

`generator-stage` flags: `--input`, `--adt-dir`, `--transform generator|no-half-turn|translation-only`, `--output <json>`.

Both are report/recommend-only and cannot prove runtime, visual or real-client behaviour. Receipts: [`phase-2p`](../specs/279-decode-pm4-format/evidence/phase-2p-stage1-face-rule-transform-2026-12-07.md), [`phase-2r`](../specs/279-decode-pm4-format/evidence/phase-2r-stage1-ring-set-alignment-2026-12-07.md), [`phase-2k`](../specs/279-decode-pm4-format/evidence/phase-2k-generator-stage-2026-12-07.md).

#### PM4 research harness and automatic doc-facts regeneration (Spec 279)

```powershell
# Regenerate the compact per-chunk "Measured facts" table in the research reference from §9.2 receipts
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs

# Preview the section without writing, or fail with exit 1 when the research reference is stale
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs --dry-run
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research docs --check

# The driver regenerates the same section after every successful probe run
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 research drive --dry-run --max-iterations 1
```

`pm4 research docs` flags: `--dry-run` (print the section, no write), `--check` (exit 1 if the research
reference is stale), `--manifest <path>` (defaults to the Spec 279 research manifest). With no flag it
writes the regenerated section to the research reference when it is stale. The wiki drafts are
hand-curated and are never written. `pm4 research drive` accepts `--no-docs` to skip the automatic
regeneration. See [`research-harness-README.md`](../specs/279-decode-pm4-format/evidence/research-harness-README.md) for the full command set and receipt schema.

---

### Terrain, Map & ADT Inspection (`map`, `adt`, `restore-unauthored`)

```powershell
# Inspect single ADT tile or WDT file from disk
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  map inspect --input "World/Maps/Azeroth/Azeroth_32_48.adt"

# Survey and summarize every WDT map discovered inside a client archive
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  map inspect --archive-root "<client-root>"

# UniqueId stratigraphy & cross-map chronological fork report
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  map stratigraphy --input "World/Maps/Azeroth"

# ADT liquid format & WL* convergence checks
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  adt liquid-formats --input "World/Maps/Azeroth"
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  adt liquid-convergence --input "World/Maps/Azeroth"

# Generate a blank valid ADT tile (for terrain authoring or repair)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  map generate-blank --tile-x 32 --tile-y 48 --map-name "TestMap" --format lk `
  --texture "tileset\grass\greensward.blp" --output-dir "output/blank_maps"
```

For `restore-unauthored` (PM4-backed development-map restoration), see the [Development Map Restoration guide](WoWViewer/development-map-restoration.md).

---

### WMO, BLP, DBC, Lighting, Audio & Archives

```powershell
# WMO root header, group count, materials, and bounding boxes (plus --dump-lights)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  wmo inspect --input "World/wmo/Dungeon/AZ_Subway/Subway.wmo"

# BLP dimensions, mipmaps, and compression (DXT1/DXT3/DXT5/Raw)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  blp inspect --archive-root "<client-root>" --virtual-path "tileset/ocean/westfallseafloor.blp"

# DBC dump
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  dbc dump --input "DBFilesClient/AreaTable.dbc"

# Alpha .lit file inspection & 2880-clock profile evaluation (plus `light profile` for build-scoped Light* DBCs)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  lit inspect --input "World/Maps/Kalimdor/Kalimdor.lit"
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  lit profile --input "World/Maps/Kalimdor/Kalimdor.lit" --game-time 0.0,0.25,0.5,0.75 --output "lighting_profile.json"

# Alpha 0.5.3 AreaMIDIAmbiences catalog + AreaTable.dbc join
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  audio alpha-area --archive-root "<client-root>" --build "0.5.3.3368" --limit 20

# Archive listfile cache, asset ref sweep (`assets refs|sweep`), and WTF probes (`wtf sweep|probe`)
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  archive build-listfile-cache --archive-root "<client-root>" --cache-key "3.3.5.12340"
```

### CASC Installs (`casc`)

Added in v0.5.4-alpha. Reads a local CASC install through TACTSharp. `--install` is the folder containing
`.build.info`; `--cache` is a local folder for decoded manifests and CDN downloads. `--listfile` takes
community listfile CSVs (`id;path`) and may be repeated.

```powershell
$exe = 'wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Release\net10.0\WowViewer.Tool.Inspect.exe'
$install = '<client-root>'
$listfile = "$env:LOCALAPPDATA\WoWViewer\community-listfile-withcapitals.csv"

# Products and builds in .build.info
& $exe casc products --install $install

# Read one file by FileDataID or listfile path (--cdn-fill downloads data the install lacks)
& $exe casc read --install $install --product wow_classic_beta --cache output\casc-cache --id 857684 --out output\development.wdt
& $exe casc read --install $install --product wow_classic_beta --cache output\casc-cache `
  --path 'World\Maps\Azeroth\Azeroth_31_40.adt' --listfile $listfile --out output\Azeroth_31_40.adt --cdn-fill

# Which listed paths are readable (one product per line: NotPresent/NotLocal/KeyUnavailable/Failed counts;
# two or more --product values report which product serves each path)
& $exe casc exists --install $install --product wow_classic_beta --product wow_classic_era --cache output\casc-cache `
  --paths-file paths.txt --listfile $listfile [--show-missing]

# Parse a WMO (groups via GFID, textures/doodads via FileDataIDs) or survey all WMOs (`wmo-survey`)
& $exe casc wmo --install $install --product wow_classic_beta --cache output\casc-cache --listfile $listfile `
  --path 'WORLD\WMO\AZEROTH\BUILDINGS\CHAPEL\DUSKWOODCHAPEL.WMO'
& $exe casc wmo-survey --install $install --product wow_classic_beta --cache output\casc-cache --listfile $listfile

# Build chunked M2s on the native render path (SFID skin, TXID textures)
& $exe casc m2 --install $install --product wow_classic_beta --cache output\casc-cache --listfile $listfile `
  --path 'WORLD\LORDAERON\SILVERPINE\PASSIVEDOODADS\TREES\SILVERPINETREE03.M2'

# Decode DB2 tables with WoWDBDefs for the product's own build
& $exe casc db2 --install $install --product wow_classic_beta --cache output\casc-cache `
  --defs wow-viewer\libs\wowdev\WoWDBDefs\definitions --listfile $listfile --table Map --table AreaTable

# Survey a map by WDT FileDataID: MAID tiles, MDID/MHID, MCLY/MCAL, placement flags,
# WMO parse outcomes, native M2 build outcomes, asset readability
& $exe casc map-survey --install $install --product wow_classic_beta --cache output\casc-cache --wdt-id 857684 [--cdn-fill]

# Export absolute ADT outer-vertex heights for a tile rectangle (CSV: tileX,tileY,row,col,height)
& $exe casc adt-heights --install $install --product wow_classic_beta --cache output\casc-cache `
  --wdt-id 775971 --x0 24 --x1 38 --y0 14 --y1 30 --out output\azeroth_heights.csv

# Loading benchmark: listfile load, file-list filtering, sequential vs parallel reads (with a
# byte-identity check), WMO parse, WMO texture fetch and decode
& $exe casc bench --install $install --product wow_classic_beta --cache output\casc-cache --wdt-id 857684 `
  --listfile $listfile [--threads 12] [--cdn-fill]
```


Search DB2 tables for integer values (every column, arrays element-wise; also prints the nearest row IDs):

```powershell
& $exe casc db2 --install "<client-root>" --product wow_classic_beta --cache output\cache\casc `
  --defs wow-viewer\libs\wowdev\WoWDBDefs\definitions --listfile $env:LOCALAPPDATA\WoWViewer\community-listfile-withcapitals.csv `
  --table Map --table AreaTable --find 2869
```

### DAT v26 Terrain (`adt-ahdr`)

`adt-ahdr check` was added in v0.5.4-alpha; `adt-ahdr roundtrip` and `adt-ahdr objects` were added in
v0.6.0-alpha; `adt-ahdr export-lk` converts DAT tiles to LK ADTs.

```powershell
# Decode every AHDR-family file in a folder (any names), check ACNK indices, and verify that
# ALOC-adjacent tiles share identical edge heights
& $exe adt-ahdr check --root wow-viewer\test_data\v22_adts\unknown

# Decode and re-encode every file with the experimental writer; reports byte-identical files
& $exe adt-ahdr roundtrip --root wow-viewer\test_data\v22_adts\unknown

# Resolve ACDO object placements and measure their heights against the terrain (add --list to print each)
& $exe adt-ahdr objects --root wow-viewer\test_data\v22_adts\unknown

# Export DAT v26 tiles to LK ADTs
& $exe adt-ahdr export-lk --root wow-viewer\test_data\v22_adts\unknown --out output\dat_lk_export
```

---

## 2. Format Converter (`WowViewer.Tool.Converter`)

**Project**: `wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj`

### Alpha WDT → LK Format (`convert-alpha-to-lk`)
Converts pre-release Alpha 0.5.3 monolithic WDT maps into standard modern Wrath of the Lich King (LK) ADT files, standalone WDT headers, and WDL terrain horizon files.

```powershell
dotnet run --project wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj -c Debug -- `
  convert-alpha-to-lk `
  --input "<client-root>\World\Maps\Kalimdor\Kalimdor.wdt" `
  --output "output/converted/Kalimdor_LK"
```

### LK Format → Alpha WDT (`convert-lk-to-alpha`)
Converts standard modern ADT/WDT directories into an Alpha 0.5.3 monolithic WDT container with embedded MCNK terrain, MCVT heightmaps, and MCAL alpha blending.

```powershell
dotnet run --project wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj -c Debug -- `
  convert-lk-to-alpha `
  --input "output/rosetta_lk/World/Maps/RosettaLK" `
  --output "output/converted/RosettaAlpha_Monolith.wdt"
```

### Additional Split-ADT, WMO, M2/MDX & Dataset Commands

`WowViewer.Tool.Converter` also provides:
- `convert-split-adt-to-lk` — merge Cata/MoP split ADTs (`_obj0`/`_tex0`) into monolithic LK ADTs.
- `convert-wmo-v14-to-v17` / `convert-wmo-v17-to-v14` — convert WMO monoliths (v14) ↔ split root/group WMOs (v17).
- `convert-m2-to-mdx` / `convert-mdx-to-m2` / `validate-roundtrip` — cross-era model conversion and round-trip checks.
- `extract-map`, `extract-minimap-tiles`, `detect`, `dataset-*` (`list-maps`, `scan`, `merge`, `split-pm4`, `audit`, `curate`, `build-cache`), `ml-*`, `terrain-*-patch`, and `*-v10-*` research commands.

---

## 3. Terrain Tensor Harvester (`WowViewer.Tool.Harvest`)

**Project**: `wow-viewer/tools/harvest/WowViewer.Tool.Harvest/WowViewer.Tool.Harvest.csproj`

### Harvesting Maps to NPZ / Zarr

```powershell
# Harvest single map from loose ADT folder (writes per-tile *_harvest.npz files under --output-dir)
dotnet run --project wow-viewer/tools/harvest/WowViewer.Tool.Harvest/WowViewer.Tool.Harvest.csproj -c Debug -- `
  harvest-map --input-dir "<extracted-map-dir>" --output-dir "output/tensors/Azeroth"

# Harvest map directly from MPQ client archives (uses --map and --output-dir)
dotnet run --project wow-viewer/tools/harvest/WowViewer.Tool.Harvest/WowViewer.Tool.Harvest.csproj -c Debug -- `
  harvest-map-mpq --client-root "<client-root>" `
  --map "Azeroth" --output-dir "output/tensors/Azeroth"
```

Additional `Harvest` commands: `harvest-tile`, `extract-unified`, `discover-maps`, `extract-holes`, `extract-tilesets`, `split-minimap-image`, `relief-to-map`, `dump-texture-names`, `dump-dat`, `sun-diagnostic`, `control-corpus`, `inspect-minimap-blp`, `capture-objects`, and `curate`.

### Synthesizing Minimaps (`synthetic-minimap`)
Composes paired terrain and liquid minimap images directly from raw ADT elevation, vertex colors, and alpha blend layers without requiring shipped minimap graphics.

```powershell
dotnet run --project wow-viewer/tools/harvest/WowViewer.Tool.Harvest/WowViewer.Tool.Harvest.csproj -c Debug -- `
  synthetic-minimap `
  --client-root "<client-root>" `
  --map Azeroth `
  --output-dir "output/synthetic_minimaps/Azeroth"
```

### CASC Clients in Harvest
Added in v0.6.0-alpha. Every `--client-root` command opens a CASC install when the folder (or its
parent) contains `.build.info`, and MPQ archives otherwise. FileDataID-era maps resolve their tile
files and authored minimaps through the WDT `MAID` chunk, and split `_tex0.adt` textures through
`MDID`. Tested with `synthetic-minimap` on `wow_classic_beta` 1.60.1.69876 (`development`).

| Option | Description |
|---|---|
| `--casc-product <a,b>` | Products to read, newest version first (default: all listed) |
| `--casc-listfile <csv>` | Community listfile (`id;path`). Default: `%LOCALAPPDATA%\WoWViewer\community-listfile-withcapitals.csv`, which the viewer downloads |
| `--cdn-fill` | Fetch files the install lists but has no local data for, from Blizzard's CDN for the same build |
| `--casc-cache <dir>` | CDN download cache (default `output/cache/casc`) |

```powershell
dotnet run --project wow-viewer/tools/harvest/WowViewer.Tool.Harvest/WowViewer.Tool.Harvest.csproj -c Debug -- `
  synthetic-minimap `
  --client-root "<client-root>" `
  --casc-product wow_classic_beta --cdn-fill `
  --map development `
  --output-dir "output/synthetic_minimaps/development" `
  --per-tile --whole-map --authored-reference
```

Texture slots whose `MDID` entry is 0 have no texture; the compositor substitutes a recorded RGB proxy
and logs a warning for each.

### Streaming Pipe to Python (`harvest-stream`)
Streams binary V22 tile blobs to standard output for direct consumption by Python data pipelines.

```powershell
dotnet run --project wow-viewer/tools/harvest/WowViewer.Tool.Harvest/WowViewer.Tool.Harvest.csproj -c Debug -- `
  harvest-stream --stream-profile v22 --client-root "<client-root>" --map Azeroth --limit 10 `
  > output\tmp\v22_stream.bin
```

---

## 4. Companion CLI Tools

The remaining seven CLI projects under `wow-viewer/tools/` follow the same `dotnet run --project ...` pattern:

| Project | Folder | Primary Verbs / Flags |
|---|---|---|
| `WowViewer.Tool.Capture` | `tools/capture/` | `render` — headless terrain tile rendering |
| `WowViewer.Tool.ValidationCapture` | `tools/validation-capture/` | `capture`, `capture-batch`, `profile-render`, `profile-coldstart` — production scene capture & profiling |
| `WowViewer.Tool.MaskValidate` | `tools/mask-validate/` | `<adt-path> <client-root> [output-dir] [listfile]` or `--archive <client-root> <adt-virtual-path> ...` |
| `WowViewer.Tool.PopulationExtractor` | `tools/population/` | `--sql`, `--alpha-sql`, `--dbc`, `--version`, `--output`, `--maps`, `--no-transpose-corners` |
| `WowViewer.Tool.WdlRead` | `tools/wdl-read/` | `read`, `synth` — WDL `MARE` parsing & synthetic lattice generation |
| `WowViewer.Tool.WmoMinimap` | `tools/wmo-minimap/` | `list-minimap-blps`, `probe-dbc-chain`, `extract-wmo-minimaps` |
| `WowViewer.Tool.V22Enrich` | `tools/enrich/` | `--v18-store`, `--client-root`, `--output`, `--build-key`, `[--limit]`, `[--verbose]` |

### Lighting cold-start profile (`profile-coldstart`)

`profile-coldstart` runs the production `WorldScene` with **zero warmup frames** by default, so measured frame 0 is the cold start. It writes the same `world-render-diagnostic-v1` report as `profile-render`, plus a finding that names the dominant frame-0 Lighting sub-probe when its peak exceeds 50.0 ms. `profile-render` is unchanged.

Operator-owned command (agents must use `--dry-run` only; do not run GPU/client captures):

**0.5.3 Alpha WDT works with the normal virtual path.** Alpha 0.5.3 stores every tile inside one
monolithic `.wdt`, usually inside an MPQ. `AlphaTerrainAdapter` needs a local file path, so the profiler
detects an archive-backed Alpha WDT and materialises its bytes to
`<output-dir>/alpha-wdt-materialized/<name>.wdt` for the run, deleting it afterwards. No manual
extraction is needed:

```powershell
dotnet run --project wow-viewer/tools/validation-capture/WowViewer.Tool.ValidationCapture/WowViewer.Tool.ValidationCapture.csproj -c Debug -- `
  profile-coldstart `
  --client-root "<client-root>" `
  --map-input "World\Maps\Azeroth\Azeroth.wdt" `
  --tile-x 38 --tile-y 23 `
  --output "wow-viewer/output/tmp/lighting-coldstart-38_23.json"
```

A local WDT file path also works and skips materialisation. The profiler detects the WDT family from
its bytes; standard (non-Alpha) clients use the virtual path directly.

`--tile-x 38 --tile-y 23` targets tile `38_23`; Alpha WDT skips the companion-ADT check because tiles
live inside the WDT. `--frames` defaults to 5 and `--warmup-frames` defaults to 0. `--dry-run`
validates inputs without creating a GL context. Supply an `--output` path inside the repository or an
operator-managed output root — never a desktop or drive root.

Expected JSON fields (default `System.Text.Json` naming — PascalCase, no custom converter):

- `Frames[0].Stats.LightingSubTimeOfDayMs`, `LightingSubLightServiceMs`, `LightingSubSkyboxMs`, `LightingSubLitEvalMs`, `LightingSubGlobalUpdateMs`, `LightingSubOverlayFogMs` — current frame-0 values.
- `Frames[0].Stats.LightingSubTimeOfDayPeakMs`, `LightingSubLightServicePeakMs`, `LightingSubSkyboxPeakMs`, `LightingSubLitEvalPeakMs`, `LightingSubGlobalUpdatePeakMs`, `LightingSubOverlayFogPeakMs` — persisted peaks; on frame 0 these equal the current values.
- `Findings[].Code` = `lighting_coldstart_owner` with `Severity` = `warning` when the largest frame-0 peak exceeds 50.0 ms. `Findings[].Detail` names the sub-step (`lighting_time_of_day`, `lighting_light_service`, `lighting_skybox_resolve`, `lighting_lit_evaluate`, `lighting_global_skydome`, `lighting_overlay_fog`) with its peak and current ms.
- Otherwise `Findings[].Code` = `lighting_coldstart_no_dominant_substep` with `Severity` = `info`.
- `Renderer` = `headless-production-world-scene-coldstart`, `WarmupFrameCount` = 0.

The finding names an owner for investigation only; it does not prescribe a fix. No runtime, visual, FPS or GPU proof is implied by the report.

---

## 5. Python ML Toolchain (`data-harvester`)

Located in `wow-viewer/data-harvester/`, this Python environment manages dataset generation and ML training workflows.

```powershell
cd wow-viewer/data-harvester

# Build V22 Zarr dataset from game client in a single command
uv run python scripts/build_v22_dataset.py harvest-build `
  --client-root "<client-root>" `
  --map Azeroth --limit 50 --output "../output/datasets/v22/Azeroth_sample.zarr"

# Inspect dataset summary
uv run python scripts/inspect_v22_dataset.py summary `
  --store "../output/datasets/v22/Azeroth_sample.zarr"

# Dump single tile tensor metadata to JSON
uv run python scripts/inspect_v22_dataset.py tile `
  --store "../output/datasets/v22/Azeroth_sample.zarr" --tile-index 0 --output-json "tile_0.json"
```
