# parp-tools

Preservation, conversion, reverse engineering, analysis, and 3D visualization tooling for World of Warcraft client data.

**Current Version**: `v0.7.1` (from `wow-viewer/eng/Version.props`). Client support is format- and build-specific; see the [support matrix](wow-viewer/README.md#client-era-support-matrix) and [active status/proof gates](wow-viewer/specs/STATUS.md). **Bring your own data** — no game data is shipped. [Latest release notes](wow-viewer/docs/releases/v0.7.1.md)
**Primary Project Directory**: `wow-viewer/`  
**Target Runtime**: .NET 10 (`net10.0`) & Python 3.12+ (`uv`)

> [!NOTE]
> `gillijimproject_refactor/` is a legacy read-only reference codebase. All active development, features, tools, tests, and documentation live under [`wow-viewer/`](wow-viewer/).

---

## What is parp-tools?

`parp-tools` is an end-to-end suite for exploring, reconstructing, and analyzing World of Warcraft game assets across the project's active client eras, primarily Alpha 0.5.3 through WotLK 3.3.5a, plus alpha support for modern CASC installs of **WoW: Forever**:

- **Interactive 3D World Viewer (`WoWViewer`)**: Multi-platform desktop viewer supporting streaming terrain, M2/MDX animation, lighting/fog, camera paths, modern CASC installs, experimental DAT v26 terrain, and a unified dual-dock workbench. WMO admission is fail-safe; aggressive portal occlusion remains quarantined pending correctness proof.
- **Interactive PM4 Collision & Alignment Workbench**: Real-time PM4 collision mesh overlay with surface class filtering (doodads, interior floors, angled surfaces, bases), live hull magnetization, human-in-the-loop pairing & shape teaching (Ctrl+Click to pair ADT objects to PM4 collision hulls), cross-tile taught shape recognition & automated placement propagation, and multi-format export (JSON, OBJ, LLM evidence bundles, Zarr v60).
- **Format Inspection & Analysis CLI (`WowViewer.Tool.Inspect`)**: Comprehensive tools to inspect, dump, and audit M2, MDX, BLP, WMO, ADT, WDT, LIT, and PM4 files directly from MPQ archives or disk. The canonical CLI index is [`wow-viewer/tools/README.md`](wow-viewer/tools/README.md).
- **Rosetta Calibration Corpus Generator (`rosetta-generate`)**: Generates synthetic, fully-labeled ADT/WDT maps placing every client model on an elevation-modulated pedestal with high-resolution antialiased MCAL/MCLY terrain labels for exact PM4 geometry calibration.
- **Format Conversion (`WowViewer.Tool.Converter`)**: Existing Alpha monolithic WDT ↔ LK ADT/WDT terrain conversion commands, WMO v14↔v17, and M2↔MDX conversion commands. Broader map/object converter revitalization and v65 interchange remain planning work (Specs 284–285).
- **Dataset Harvester (`data-harvester` & `WowViewer.Tool.Harvest`)**: High-throughput extraction of terrain elevation, normals, textures, alpha blending layers, liquids, and synthesized minimap shards into Zarr and NPZ tensor formats for machine learning pipelines.

---

## Project Structure

```
parp-tools/
├── wow-viewer/                     # Active .NET 10 solution and Python ML toolchain
│   ├── src/
│   │   ├── core/                   # Core shared libraries (8 projects)
│   │   │   ├── WowViewer.Core/          # Domain models, tensors, and memory layouts
│   │   │   ├── WowViewer.Core.Anim/     # Animation helpers & compatibility surfaces
│   │   │   ├── WowViewer.Core.Curation/ # Dataset and corpus curation helpers
│   │   │   ├── WowViewer.Core.Editor/   # Placement authoring, undo/redo sessions, and change tracking
│   │   │   ├── WowViewer.Core.IO/       # Pure format readers & writers (M2, WMO, ADT, WDT, BLP, WL*, MPQ, CASC)
│   │   │   ├── WowViewer.Core.PM4/      # PM4/PD4 chunk decoding, linkage, & reconciliation
│   │   │   ├── WowViewer.Core.Renderer/ # Reusable renderer primitives & headless capture support
│   │   │   └── WowViewer.Core.Runtime/  # M2 scene graph, skins, and animation runtime
│   │   ├── tools-shared/
│   │   │   └── WowViewer.Tools.Shared/  # Shared CLI pipeline & PM4 matching helpers
│   │   └── viewer/
│   │       └── WoWViewer/               # Cross-platform desktop 3D viewer (WoWViewer.csproj & WoWViewer.CrossPlatform.csproj)
│   ├── tools/                      # 10 standalone CLI tools + helper scripts
│   │   ├── capture/                     # WowViewer.Tool.Capture: headless validation & frame capture
│   │   ├── converter/                   # WowViewer.Tool.Converter: Alpha ↔ LK, WMO, M2/MDX converters
│   │   ├── enrich/                      # WowViewer.Tool.V22Enrich: V18 asset enrichment stream generator
│   │   ├── harvest/                     # WowViewer.Tool.Harvest: terrain tensor extractor & minimap composer
│   │   ├── inspect/                     # WowViewer.Tool.Inspect: multi-format analysis & rosetta generator
│   │   ├── mask-validate/               # WowViewer.Tool.MaskValidate: ADT texture/mask validation
│   │   ├── population/                  # WowViewer.Tool.PopulationExtractor: SQL spawn & gossip extractor
│   │   ├── validation-capture/          # WowViewer.Tool.ValidationCapture: visual screenshot & render profiling
│   │   ├── wdl-read/                    # WowViewer.Tool.WdlRead: WDL MARE read & synthesis
│   │   ├── wmo-minimap/                 # WowViewer.Tool.WmoMinimap: WMO minimap DBC-chain probes
│   │   └── scripts/                     # Repo-local PowerShell/Python helpers
│   ├── data-harvester/             # Python ML dataset builder and training workflows (uv)
│   ├── tests/                      # xUnit test suites (Core, Core.Anim, Core.Curation, Core.Editor, Core.PM4)
│   ├── docs/                       # Architecture notes, user guides, wowdev.wiki drafts, and reference specs
│   └── specs/                      # Feature specifications and implementation task plans
└── gillijimproject_refactor/       # Read-only legacy reference codebase
```

---

## Documentation Map

- **[WoWViewer project README](wow-viewer/README.md)**: Main active project overview.
- **[Core libraries README](wow-viewer/src/core/README.md)**: Library ownership, boundaries, and validation.
- **[Desktop viewer README](wow-viewer/src/viewer/WoWViewer/README.md)**: App launch, UI surfaces, and viewer proof boundaries.
- **[CLI tooling README](wow-viewer/tools/README.md)**: Single entry point for inspect, convert, harvest, capture, validation, WDL, minimap, and enrichment tools.
- **[Expanded CLI reference](wow-viewer/docs/CLI-TOOLS.md)**: Historical detailed command reference.
- **[Spec status router](wow-viewer/specs/STATUS.md)**: Active SpecKit lanes and next bounded actions.

---

## Quick Start

### 1. Prerequisites
- **.NET 10 SDK** (v10.0.100 or newer)
- **PowerShell 7** (`pwsh`)
- *(Optional for ML)* **Python 3.12+** with [`uv`](https://github.com/astral-sh/uv)

### 2. Building the Solution
```powershell
# Build entire solution in Debug configuration
dotnet build wow-viewer/WowViewer.slnx -c Debug

# Run all unit tests
dotnet test wow-viewer/WowViewer.slnx -c Debug
```

### 3. Launching the 3D Desktop Viewer
```powershell
# Launch viewer UI
dotnet run --project wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug

# Launch directly into a specific client root and world
dotnet run --project wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug -- `
  --game-path "<client-root>" `
  --world "World\Maps\Azeroth\Azeroth.wdt"
```

### 4. Running CLI Tools

#### Inspect Model / Map / PM4 Assets
```powershell
# Inspect an M2 or MDX model
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  m2 inspect --archive-root "<client-root>" --virtual-path "Creature\Arthas\Arthas.m2"

# Inspect PM4 chunks and connectivity
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 inspect --input "World/Maps/Azeroth/Azeroth_32_48.pm4"

# Survey all WDT maps in a client archive
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  map inspect --archive-root "<client-root>"
```

#### Generate a Rosetta Calibration Corpus
Generates synthetic, labeled calibration ADT/WDT tiles containing museum display plinths and high-resolution MCAL antialiased text labels for every model:
```powershell
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  rosetta-generate `
  --client-root "<client-root>" `
  --output "output/rosetta_alpha" `
  --map-name "RosettaAlpha" `
  --pedestal-height 4.0
```

#### Convert Between Alpha and Modern Map Formats
```powershell
# Convert Alpha 0.5.3 monolithic WDT to modern LK ADTs
dotnet run --project wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj -c Debug -- `
  convert-alpha-to-lk --input "World\Maps\Kalimdor\Kalimdor.wdt" --output "output\converted\Kalimdor_LK"

# Convert modern LK ADTs to an Alpha monolithic WDT
dotnet run --project wow-viewer/tools/converter/WowViewer.Tool.Converter/WowViewer.Tool.Converter.csproj -c Debug -- `
  convert-lk-to-alpha --input "output\converted\Development_LK" --output "output\converted\Development_Alpha.wdt"
```

---

## Client Era Support Matrix

| Client Era | Version | Current State | Key Features / Notes |
|---|---|---|---|
| **Alpha** | 0.5.3 - 0.5.5 | **Implemented with active proof gates** | Monolithic WDTs, v14 WMO monoliths, MDX/MDL models, 2880-unit world clock, Alpha audio catalog; Rosetta minimap visual proof remains operator-owned |
| **Early Beta** | 0.6.x - 0.11.x | **Supported** | Split ADT/WDT transition formats, early models, prototype map layouts |
| **Classic** | 1.x (1.12.1 tested) | **Working** | Standard ADTs with MCCV/MCLY/MCAL, v17 WMOs, 2004-era M2 structures, AreaTable routing |
| **TBC** | 2.x (2.4.3 tested) | **Working** | Embedded skin profiles, expanded WMO materials, multi-layer liquid chunks |
| **WotLK** | 3.x (3.3.5a reference) | **Working / primary reference** | Reference LK terrain format, separated M2 `.skin` files, PM4 analysis workflows, WDL terrain horizons |
| **Cataclysm** | 4.x | **Working** | Later M2/WMO layouts and split terrain formats |
| **Later legacy** | Through 5.0.1 | **5.0.1 tested; overall partial** | Format-family coverage varies across later legacy builds (`5.0.1` `.phys` & `MopAdtChunkParser`) |
| **WC3 Beta** | Pre-release WC3 | **Beta** | Loose/MPQ file browser, `BLP0` external mipmaps, and isolated `MDX` v800 preview |
| **WoW: Forever** | 1.60.1.69876 (`wow_classic_beta`, 11.2.7-based, CASC) | **Tested** | Local CASC + CDN fill + version picker; `MAID`/`MDID` terrain with up to 8 blended layers, 64-bit high-res holes, FileDataID placements, `MD21` M2 (12.x M2 path Warcraft.NET-backed), `GFID`/`MODI` WMO, DB2 via WoWDBDefs; DAT v26 terrain reader/renderer/experimental writer |

Later client terrain formats are outside the current project scope unless a future spec explicitly reopens that lane; the WoW: Forever modern-data lane was opened by Specs 237–240 on the v0.6 line.

---

## Detailed Documentation

- **[Desktop Viewer User Guide](wow-viewer/docs/WoWViewer/USERGUIDE.md)**: In-depth manual covering viewer UI, navigation controls, camera-path authoring, audio emitter diagnostics, and current workbench workflows.
- **[CLI Tooling README](wow-viewer/tools/README.md)**: Canonical single-document entry point for all `wow-viewer/tools/` command-line projects.
- **[Expanded CLI Reference](wow-viewer/docs/CLI-TOOLS.md)**: Longer command reference for `WowViewer.Tool.Inspect`, `WowViewer.Tool.Converter`, `WowViewer.Tool.Harvest`, and dataset workflows.
- **[Feature Specifications & Status](wow-viewer/specs/STATUS.md)**: Specification kit tracking active architecture specs, plans, and task lists.
- **[Memory Bank Dashboard](wow-viewer/memory-bank/activeContext.md)**: Current workstream focus, execution lanes, and progress ledger.

---

## Community & Acknowledgments

Special thanks to **Kruithne** for [wow.export](https://github.com/Kruithne/wow.export), whose tooling, format research, and community contributions have been a tremendous reference and inspiration for modern World of Warcraft asset extraction and analysis.
We also gratefully acknowledge Marlamin, schlumpf, Dovah, Pirate the Explorer, fean, implave, IS4, Mjollna, Adspartan (Noggit), Skarn (Noggit-Red), and the entire WoW Exploration & Pre-Alpha Restoration communities.

---

## License & Safety Notice

This tooling is intended strictly for historical preservation, data analysis, and format interoperability research. Do not distribute copyrighted client data or commercial game assets.
