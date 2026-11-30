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
- **Format Inspection & Analysis CLI (`wowviewer-inspect`)**: Comprehensive tools to inspect, dump, and audit M2, MDX, BLP, WMO, ADT, WDT, LIT, and PM4 files directly from MPQ archives or disk. The canonical CLI index is [`wow-viewer/tools/README.md`](wow-viewer/tools/README.md).
- **Rosetta Calibration Corpus Generator (`rosetta-generate`)**: Generates synthetic, fully-labeled ADT/WDT maps placing every client model on an elevation-modulated pedestal with high-resolution antialiased MCAL/MCLY terrain labels for exact PM4 geometry calibration.
- **Format Conversion (`wowviewer-converter`)**: Existing Alpha monolithic WDT ↔ LK ADT/WDT terrain conversion commands. Broader map/object converter revitalization and v65 interchange remain planning work (Specs 284–285).
- **Dataset Harvester (`data-harvester` & `wowviewer-harvest`)**: High-throughput extraction of terrain elevation, normals, textures, alpha blending layers, liquids, and synthesized minimap shards into Zarr and NPZ tensor formats for machine learning pipelines.

---

## Project Structure

```
parp-tools/
├── wow-viewer/                     # Active .NET 10 solution and Python ML toolchain
│   ├── src/
│   │   ├── core/                   # Core shared libraries
│   │   │   ├── WowViewer.Core/          # Domain models, tensors, and memory layouts
│   │   │   ├── WowViewer.Core.IO/       # Pure format readers & writers (M2, WMO, ADT, WDT, BLP, MPQ)
│   │   │   ├── WowViewer.Core.PM4/      # PM4 chunk decoding, linkage, & reconciliation
│   │   │   ├── WowViewer.Core.Runtime/  # M2 scene graph, skins, and animation runtime
│   │   │   └── WowViewer.Core.Editor/   # Placement authoring, undo/redo sessions, and change tracking
│   │   └── viewer/
│   │       └── WoWViewer/               # Cross-platform desktop 3D viewer (Silk.NET / OpenGL / ImGui)
│   ├── tools/                      # Standalone CLI tools
│   │   ├── inspect/                     # wowviewer-inspect: multi-format analysis & rosetta generator
│   │   ├── converter/                   # wowviewer-converter: Alpha ↔ LK map format converter
│   │   ├── harvest/                     # wowviewer-harvest: terrain tensor extractor & minimap composer
│   │   ├── capture/                     # Headless validation and golden frame capture
│   │   ├── population/                  # Multi-version SQL spawn & gossip extractor
│   │   └── validation-capture/          # Visual screenshot and regression capture
│   ├── data-harvester/             # Python ML dataset builder and training workflows (uv)
│   ├── tests/                      # xUnit test suites (Core, Editor, IO, PM4)
│   ├── docs/                       # Architecture notes, user guides, and reference specs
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
  --game-path "H:\CLIENTS\World of Warcraft 3.3.5a" `
  --world "World\Maps\Azeroth\Azeroth.wdt"
```

### 4. Running CLI Tools

#### Inspect Model / Map / PM4 Assets
```powershell
# Inspect an M2 or MDX model
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  m2 inspect --archive-root "H:\CLIENTS\World of Warcraft 3.3.5a" --virtual-path "Creature\Arthas\Arthas.m2"

# Inspect PM4 chunks and connectivity
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  pm4 inspect --input "World/Maps/Azeroth/Azeroth_32_48.pm4"

# Survey all WDT maps in a client archive
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  map inspect --archive-root "H:\CLIENTS\WoW-0.5.3.3368-Client"
```

#### Generate a Rosetta Calibration Corpus
Generates synthetic, labeled calibration ADT/WDT tiles containing museum display plinths and high-resolution MCAL antialiased text labels for every model:
```powershell
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  rosetta-generate `
  --client-root "H:\CLIENTS\WoW-0.5.3.3368-Client" `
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
| **Early Beta** | 0.6.x - 0.10.x | **Partial / research** | Split ADT/WDT transition format, chunked early models, prototype map layouts |
| **Classic** | 1.12.1 | **Implemented surfaces, proof-gated** | Standard ADTs with MCCV/MCLY/MCAL, v17 WMOs, 2004-era M2 structures, AreaTable routing |
| **TBC** | 2.4.3 | **Implemented surfaces, proof-gated** | Embedded skin profiles, expanded WMO materials, multi-layer liquid chunks |
| **WotLK** | 3.3.5a | **Primary reference era** | Reference LK terrain format, separated M2 `.skin` files, PM4 analysis workflows, WDL terrain horizons |
| **WoW: Forever** | 1.60.1.69876 (`wow_classic_beta`, 12.0-based, CASC) | **Stable (v0.6.0)** | Local CASC + CDN fill + version picker; `MAID`/`MDID` terrain with up to 8 blended layers, FileDataID placements, `MD21` M2, `GFID`/`MODI` WMO, DB2 via WoWDBDefs; DAT v26 terrain reader/renderer/experimental writer |

Later client terrain formats are outside the current project scope unless a future spec explicitly reopens that lane; the WoW: Forever modern-data lane was opened by Specs 237–240 on the v0.6 line.

---

## Detailed Documentation

- **[Desktop Viewer User Guide](wow-viewer/docs/WoWViewer/USERGUIDE.md)**: In-depth manual covering viewer UI, navigation controls, camera-path authoring, audio emitter diagnostics, and current workbench workflows.
- **[CLI Tooling README](wow-viewer/tools/README.md)**: Canonical single-document entry point for all `wow-viewer/tools/` command-line projects.
- **[Expanded CLI Reference](wow-viewer/docs/CLI-TOOLS.md)**: Longer historical command reference for `wowviewer-inspect`, `wowviewer-converter`, `wowviewer-harvest`, and dataset workflows.
- **[Feature Specifications & Status](wow-viewer/specs/STATUS.md)**: Specification kit tracking active architecture specs, plans, and task lists.
- **[Memory Bank Dashboard](wow-viewer/memory-bank/activeContext.md)**: Current workstream focus, execution lanes, and progress ledger.

---

## Community & Acknowledgments

Special thanks to **Kruithne** for [wow.export](https://github.com/Kruithne/wow.export), whose tooling, format research, and community contributions have been a tremendous reference and inspiration for modern World of Warcraft asset extraction and analysis.
We also gratefully acknowledge Marlamin, schlumpf, Dovah, Pirate the Explorer, fean, implave, IS4, Mjollna, Adspartan (Noggit), Skarn (Noggit-Red), and the entire WoW Exploration & Pre-Alpha Restoration communities.

---

## License & Safety Notice

This tooling is intended strictly for historical preservation, data analysis, and format interoperability research. Do not distribute copyrighted client data or commercial game assets.
