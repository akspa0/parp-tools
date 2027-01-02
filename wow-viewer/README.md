# WoWViewer Toolkit (`wow-viewer`)

The primary development and runtime workspace for `parp-tools`. This project provides a library-first .NET 10 architecture for parsing, inspecting, rendering, and reconciling World of Warcraft client data. **Current version: v0.7.3** (see [`eng/Version.props`](eng/Version.props) and [`docs/releases/v0.7.3.md`](docs/releases/v0.7.3.md)). Client support is format- and build-specific: legacy coverage ranges from complete to partial by era, 5.0.1 has been tested, and modern CASC has been tested on WoW: Forever `wow_classic_beta` 1.60.1.69876 (11.2.7-based). The 12.x M2 path is Warcraft.NET-backed. Current implementation and proof status: [`specs/STATUS.md`](specs/STATUS.md).

> **Bring your own data.** parp-tools ships no game data. Point it at your own client install, MPQ set, CASC install or extracted map folder.

---

## What's Included

### 1. 3D World Viewer (`src/viewer/WoWViewer`)
An interactive desktop viewer built with Silk.NET, OpenGL, and ImGui:
- **Modern CASC Clients**: File → Open CASC Install (local, or local + CDN fill), then pick the game version. Tested with WoW: Forever (`wow_classic_beta` 1.60.1.69876); this is not a claim of compatibility with every later build. Covers supported FileDataID-era maps (`MAID`, `MDID`, FileDataID placements), chunked `MD21` M2s, `GFID`/`MODI` WMOs, and DB2 tables. Terrain blends up to 8 tileset layers per chunk with 64-bit high-resolution holes.
- **Archaeology: phase maps & map layering**: the Archaeology destination's **Layers & Provenance** page composes any map over any other map, with per-layer enable, lock, ordering, and offset/rotation/mirror alignment.
- **Development-map restoration (partial, deterministic MinimapLab pipeline)**: `master-pm4` builds Titi-aligned PM4/PD4 files (`MVER 0x3010` / PD4 `0x30`, `PATHCELL_FLAGS` bit-flag MPRR leaves), `match-mprr-donors` aligns donor MPRR footprints (use `--macro-block-size 1 --no-reflections` on large donor pools), `decode-pm4-objects` recovers WMO/M2 placements with 7-DOF refinement, and `restore-development` writes deterministic monolithic LK v18 ADTs across five tiers. The legacy v0.7.3 `Inspect restore-unauthored` association-ledger workflow is superseded; operator visual/save-load proof remains owed. See the [restoration guide](docs/WoWViewer/development-map-restoration.md) and [status router](specs/STATUS.md).
- **DAT v26 Terrain (alpha)**: File → Open DAT Terrain Folder... renders the raw terrain project files that shipped in that build — heights (inches), normals, vertex colours, layers and `ACDO` objects — and **Right Action Bar > Exports > World & Terrain Geometry > DAT Conversion** writes them back ([format write-up](docs/architecture/adt-v26-format.md)).
- **Terrain Streaming**: Bounded camera-centered tile streaming with directional lookahead and WDL low-detail horizon fallback.
- **WMO Portals & Interiors**: Fail-safe group visibility and bounded portal traversal. Aggressive portal occlusion is quarantined; no portal-culling correctness or performance claim is made until its dedicated proof gate passes.
- **M2/MDX Skeletal Animation**: Multi-track sequence evaluation, bone poses, particle systems, and ribbons.
- **Dynamic Lighting & Skies**: Native Alpha 0.5.3 2,880-unit world clock, Light DBC fallback, LIT profiles, and fog.
- **Positional Audio**: OpenAL runtime with resident MCSE / MCNK positional emitters and `SoundEntries` preview. Audible behavior and era-specific client parity remain proof-gated.
- **Camera Path Authoring**: Full timeline keyframing, roll control, JSON project save/load, and native `.m2` camera export.
- **Live PM4 Alignment & Curation Workbench**: PM4 collision mesh overlay with surface-class filtering, hull magnetization, human-in-the-loop pairing and shape teaching, cross-tile propagation, and JSON/OBJ/LLM/Zarr exports. Spatial indexing and per-tile geometry caching support selection; FPS claims require a named operator capture.
- **Cartography Composition**: Multi-layer map composition with donor tiles, placement locks, rotation/mirror, Z transform, WDL edge-snap, and project save/load.
- **Map Save & New Map Creator**: A New Map creator service exists; **saving composed/merged maps to Alpha 0.5.3 WDT / LK v18 ADT is not implemented yet**.

### 2. Shared Core Libraries (`src/core`)
- **`WowViewer.Core`**: Data contracts, vertex/index buffers, terrain tensor layouts, WL\* liquid models, and coordinate transformations.
- **`WowViewer.Core.IO`**: Binary readers and writers for ADT, WDT, WDL, WL\* (`WLW`/`WLM`/`WLL`/`WLQ`), WMO (v14/v17), supported-era M2/MDX layouts, BLP, LIT, PHYS, MPQ archives, CASC installs (via TACTSharp), and DAT v26 terrain.
- **`WowViewer.Core.PM4`**: Deep PM4/PD4 chunk decoding (`MSCN`, `MSPV`, `MSUR`, `MSHD`, `MSLK`, `MPRL`, `MPRR`), geometry segment construction, and signature extractors. PM4 `MVER 0x3010` / PD4 `0x30`, `PATHCELL_FLAGS` bit semantics, `SMPathRef` (`u30+u2`), MSLK bit rules, and PD4 chunk order follow the 2027-01-01 Titi alignment ([receipt](specs/279-decode-pm4-format/evidence/titi-2027-01-01-alignment-receipt.md)).
- **`WowViewer.Core.Runtime`**: M2 animation evaluators, bone matrices, world visibility, and skin profile resolvers.
- **`WowViewer.Core.Anim`**: Animation helpers and compatibility surfaces.
- **`WowViewer.Core.Editor`**: Transactional placement manipulation, history stacks, ID allocation with high-water marks, and provenance metadata tracking.
- **`WowViewer.Core.Renderer`**: Reusable renderer primitives, headless capture support, and scene-building helpers.
- **`WowViewer.Core.Curation`**: Dataset and corpus curation helpers used by tooling lanes.

### 3. CLI Tools (`tools/`)
- **`WowViewer.Tool.Inspect` (`tools/inspect`)**: Comprehensive format inspector, PM4/PD4 segment exporter, audio analyzer, CASC/DAT probes, and Rosetta Calibration Corpus generator (`rosetta-generate`).
- **`WowViewer.Tool.Converter` (`tools/converter`)**: Bidirectional converter between Alpha monolithic WDT maps and modern LK ADT/WDT directories, plus WMO and M2/MDX conversion.
- **`WowViewer.Tool.Harvest` (`tools/harvest`)**: High-throughput extraction of terrain tensors (elevation, normals, alpha masks, WL\* liquids) into Zarr/NPZ archives and synthetic minimap images.
- **`WowViewer.Tool.Capture` (`tools/capture`) & `WowViewer.Tool.ValidationCapture` (`tools/validation-capture`)**: Automated headless camera renders and regression visual captures.
- **`WowViewer.Tool.MaskValidate`, `WowViewer.Tool.PopulationExtractor`, `WowViewer.Tool.WdlRead`, `WowViewer.Tool.WmoMinimap`, and `WowViewer.Tool.V22Enrich`**: ADT texture-mask validation, multi-version SQL population extraction, WDL read/synthesis, WMO/minimap data probes, and V18 asset enrichment.

Each of the four platform releases has a separate CLI-tools ZIP containing all ten compiled apphosts
and project manifests in one shared output directory; common libraries, DBDs and listfiles are emitted
once. The viewer ZIP stays smaller and independent. See
[`tools/README.md`](tools/README.md) for direct launch examples and the complete tool map.

## Pre-Alpha Restoration Project (PARP)

PARP — the Pre-Alpha Restoration Project — works to recover World of Warcraft's pre-2003 game world from surviving files and historical evidence. Current development-map recovery is a deterministic five-tier pipeline combining authentic split ADTs, PM4 MPRR donor matching, decoded WMO/M2 placements, WDL/MPRL terrain constraints, and minimap-derived colors; the restoration is partial, with known placement and terrain gaps. Longer-term reconstruction aims to use early-game screenshots and even minimaps printed in period magazines to recover lost geography, cross-checking those sources against surviving client and map data. See the [development-map restoration guide](docs/WoWViewer/development-map-restoration.md) for the current tooling workflow.

---

## Documentation Map

- **[Core libraries](src/core/README.md)**: Ownership boundaries for shared models, I/O, runtime, PM4, editor, renderer, and curation code.
- **[Desktop viewer](src/viewer/WoWViewer/README.md)**: App launch, UI surfaces, and viewer-specific proof gates.
- **[CLI tooling](tools/README.md)**: Canonical single-document index for all command-line projects.
- **[Desktop user guide](docs/WoWViewer/USERGUIDE.md)**: End-user controls and workflows.
- **[UI reference](docs/WoWViewer/UI-REFERENCE.md)**: Generated list of every documented control, its shortcut, and its home surface.
- **[Development map restoration guide](docs/WoWViewer/development-map-restoration.md)**: Inputs, safe restore commands, validation, and viewer overlay setup.
- **[Format research & `wowdev.wiki` drafts](docs/wowdev-wiki/README.md)**: Drafts for Alpha, ADT/v18, LIT, PM4/PD4 ([full reference](docs/research/pm4-format-reference.md)), WL\* liquids & rendering ([WL\* guide](docs/wowdev-wiki/wl-draft.md)), and DAT v26.

---

## Building and Running

### Build Solution
```powershell
# Build entire solution in Debug
dotnet build wow-viewer/WowViewer.slnx -c Debug

# Run all unit tests
dotnet test wow-viewer/WowViewer.slnx -c Debug
```

### Run 3D Desktop Viewer
```powershell
# Default launch
dotnet run --project wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug

# Direct launch into a specific client map
dotnet run --project wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Debug -- `
  --game-path "<client-root>" `
  --world "World\Maps\Kalimdor\Kalimdor.wdt"
```

### Run CLI Format Inspector
```powershell
# Inspect any M2, MDX, WMO, BLP, ADT, or PM4 file
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  m2 inspect --input "Creature/Murloc/Murloc.m2"
```

### Run Rosetta Calibration Corpus Generator
```powershell
# Generates calibration terrain with 4m pedestals and sharp 1024x1024 MCAL text labels
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug -- `
  rosetta-generate `
  --client-root "<client-root>" `
  --output "output/rosetta_053" `
  --map-name "RosettaAlpha" `
  --pedestal-height 4.0 `
  --pedestal-bevel 12.5
```

---

## Desktop Viewer UI Layout

The 3D scene is framed by compact left and right pictogram action rails (`[` and `]`; `Tab` hides all chrome) that toggle anchored, resizable `LeftDock` and `RightDock` panels without floating tool windows over the viewport:

- **Left action rail & `LeftDock`**: `Workspace` (camera, fog, lighting, skybox), `File Browser` (including `WC3 Beta` data), `Maps` (auto-opens once per client activation), `Assets`, `Texture Masks`, `Taxi`, `Capture`, `Diagnostics`, `Audio`, and `Options`.
- **Right action rail & `RightDock`**: sits cleanly below the upper-right `Minimap` (`M` toggles fullscreen) and hosts `Inspector` (`I`), `World`, `Gossip`, `PM4` (`P`), `Reconstruction`, `Exports`, and `Spawns`, plus the docked `Editor` and `Archaeology` workbenches (also reachable from `View > Workspaces`).
- **Viewport overlays & chat**: a top-middle contextual selection header displays the selected object's name and category color (shared with hover tooltips and bounding boxes); the lower-left `Chat` dock starts collapsed.
- **Bottom toolbar & status bar**: non-scrolling toolbar with per-liquid-family toggles (`Water`, `Ocean`, `Magma`, `Slime`), `Doodads`, `WMOs`, `Terrain`, `PM4`, `Tile`/`Chunk`/`Cell` grids, `Mute` (muted by default), `Layers`, and `M2/MDX` + `WMO` opacity sliders; status bar below with coordinates and FPS-hover diagnostics disclosure.

The control catalog is [`eng/ui/ui-controls.json`](eng/ui/ui-controls.json); the generated
[`UI-REFERENCE.md`](docs/WoWViewer/UI-REFERENCE.md) (208 controls, searchable via `Help > UI Reference`) is build-enforced.

See the **[Desktop Viewer User Guide](docs/WoWViewer/USERGUIDE.md)** for a full manual detailing every keybinding, destination, and workflow, and the **[UI reference](docs/WoWViewer/UI-REFERENCE.md)** for the generated list of every control.

---

## CLI Tools Overview

| Command | Tool Project | Purpose |
|---|---|---|
| `m2 inspect` | `WowViewer.Tool.Inspect` | Inspect M2/MDX bones, sequences, attachments, and bounding boxes |
| `pm4 inspect` | `WowViewer.Tool.Inspect` | Dump and audit PM4 MSCN/MSPV/MSUR geometry and linkages |
| `rosetta-generate` | `WowViewer.Tool.Inspect` | Generate synthetic museum calibration maps with MCAL text and pedestals |
| `rosetta-datastore-info` | `WowViewer.Tool.Inspect` | Inspect registered builds, maps, and deduplication statistics in Zarr datastore |
| `rosetta-datastore-diff` | `WowViewer.Tool.Inspect` | Compute cross-build asset additions, removals, format migrations, and geometry changes |
| `map inspect` | `WowViewer.Tool.Inspect` | Analyze ADT/WDT terrain chunks, layers, and bounding boxes |
| `casc products\|read\|exists\|wmo\|wmo-survey\|m2\|db2\|map-survey\|adt-heights\|bench` | `WowViewer.Tool.Inspect` | Open a local CASC install: list products, read by path or FileDataID, validate WMO/M2/DB2 decoding, survey a map or WMO set, benchmark loading |
| `adt-ahdr check\|objects\|roundtrip\|export-lk` | `WowViewer.Tool.Inspect` | Decode DAT v26 terrain files, verify seams, check `ACDO` object heights, test round-trip serialization, or export LK ADTs |
| `convert-alpha-to-lk` | `WowViewer.Tool.Converter` | Convert 0.5.3 monolithic WDT maps into modern LK ADT/WDT files |
| `convert-lk-to-alpha` | `WowViewer.Tool.Converter` | Convert modern LK ADT maps into 0.5.3 monolithic WDT containers |
| `harvest-map` | `WowViewer.Tool.Harvest` | Extract terrain height, normals, and texture layers into tensor stores |
| `synthetic-minimap`| `WowViewer.Tool.Harvest` | Compose high-fidelity minimap images directly from raw terrain data |
| `render` / `capture` / `read` / `mask-validate` / `extract` | `Capture`, `ValidationCapture`, `WdlRead`, `MaskValidate`, `PopulationExtractor`, `WmoMinimap`, `V22Enrich` | Headless tile render, scene capture/profiling, WDL synthesis, ADT mask validation, SQL spawns, WMO minimap probes, V18 enrichment |

See the **[CLI tooling README](tools/README.md)** for the canonical tool index, current command paths, safety boundaries, and examples. The older **[expanded CLI reference](docs/CLI-TOOLS.md)** remains available for deeper historical command notes.

---

## Client Era Support Matrix

Alpha 0.5.3–0.5.5 uses a distinct monolithic WDT map format; later clients use split map layouts.

| Client Era | Version | Current State | Key Implemented Features / Notes |
|---|---|---|---|
| **Alpha** | 0.5.3 - 0.5.5 | **Implemented with active proof gates** | Distinct monolithic WDT map format, v14 WMO monoliths, MDX/MDL models, 2880-unit world clock, Alpha audio catalog; Rosetta minimap visual proof remains operator-owned |
| **Early Beta** | 0.6.x - 0.11.x | **Supported** | Split ADT/WDT transition formats, early models, prototype map layouts |
| **Classic** | 1.x (1.12.1 tested) | **Working** | Standard ADTs with MCCV/MCLY/MCAL, v17 WMOs, M2 structures, AreaTable routing |
| **TBC** | 2.x (2.4.3 tested) | **Working** | Embedded skin profiles, expanded WMO materials, multi-layer liquid chunks |
| **WotLK** | 3.x (3.3.5a reference) | **Working / primary reference** | Reference LK terrain format, separated M2 `.skin` files, PM4 analysis workflows, WDL terrain horizons |
| **Cataclysm** | 4.x | **Working** | Later M2/WMO layouts and split terrain formats |
| **Later legacy** | Through 5.0.1 | **5.0.1 tested; overall partial** | Format-family coverage varies across later legacy builds |
| **Modern CASC** | WoW: Forever 1.60.1.69876 (`wow_classic_beta`) | **Tested** | `wow_classic_beta` is 11.2.7-based; `MAID`/`MDID` terrain, FileDataID placements, `MD21` M2, `GFID`/`MODI` WMO, DB2, and DAT v26 terrain project files; 12.x M2 parsing uses Warcraft.NET |

**Support summary (v0.7.3):** 0.5.3–0.11 complete; 0.12–5.x partial, with 5.0.1 tested; modern CASC tested on WoW: Forever `wow_classic_beta` 1.60.1.69876. Support remains format/build-specific rather than a blanket guarantee for an entire era.

The M2 reader path for 12.x data uses Warcraft.NET; per-format and per-build validation remains distinct from the tested 1.60.1 and 703xx+ builds.

---

## Safety and Architecture Rules

1. **Library-First Architecture**: Format readers/writers (`WowViewer.Core.IO`), domain algorithms, and edit policies live strictly in `src/core/` and contain no UI or viewer dependencies.
2. **Configuration vs Code**: Client paths are runtime configuration (`--game-path` or UI selections). Machine-local absolute paths are never hardcoded in source.
3. **Non-Destructive Storage**: Placement modifications and conversions write to designated output paths (`output/projects/...`) with source-hash verification and JSON provenance sidecars.
4. **Base Tooling Preservation**: New generators, probes, captures, and experiments layer above proven readers, writers, terrain loading, camera, and renderer paths unless a separately reviewed compatibility fix is approved.

---

## Community & Acknowledgments

Special thanks to **Kruithne** for [wow.export](https://github.com/Kruithne/wow.export), whose tooling, format research, and community contributions have been a tremendous reference and inspiration for modern World of Warcraft asset extraction and analysis.
We also gratefully acknowledge Marlamin, schlumpf, Dovah, Pirate the Explorer, fean, implave, IS4, Mjollna, Adspartan (Noggit), Skarn (Noggit-Red), and the entire WoW Exploration & Pre-Alpha Restoration communities.
