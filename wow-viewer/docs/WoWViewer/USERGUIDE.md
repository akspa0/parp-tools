# parp-tools WoWViewer Comprehensive User Guide

**Application Version**: `v0.7.1`
**Platform Support**: Windows x64, Linux x64, macOS (Apple Silicon arm64 / Intel x64)

`WoWViewer` is an interactive 3D desktop application for inspecting, analyzing, rendering, and reconciling World of Warcraft client data.

**Bring your own data.** No game data is shipped. Open your own client install, MPQ set, CASC install, WC3 Beta folder, or extracted map folder.

**Supported clients:** 0.5.3 – 0.11 **complete**; 0.12 – 5.x **partial** (5.0.1 tested); WC3 Beta **beta**; WoW: Forever 1.60.1 (`wow_classic_beta`, CASC) **tested**.

---

## Table of Contents
1. [Getting Started](#1-getting-started)
2. [Command-Line Launch Arguments](#2-command-line-launch-arguments)
3. [User Interface Overview](#3-user-interface-overview)
4. [Camera Controls and Shortcuts](#4-camera-controls-and-shortcuts)
5. [World Viewing and Streaming](#5-world-viewing-and-streaming)
6. [Camera Path Studio & Taxi Riding](#6-camera-path-studio--taxi-riding)
7. [Audio System and Positional Emitters](#7-audio-system-and-positional-emitters)
8. [Lighting, Atmosphere, Sky, and Time of Day](#8-lighting-atmosphere-sky-and-time-of-day)
9. [PM4 Inspection & Restoration Workbench](#9-pm4-inspection--restoration-workbench)
10. [Phased Terrain Dual-Map Overlay](#10-phased-terrain-dual-map-overlay)
11. [Rosetta Multi-Version Zarr Datastore & Cross-Era Loading](#11-rosetta-multi-version-zarr-datastore--cross-era-loading)
12. [Modern CASC Clients: WoW: Forever](#12-modern-casc-clients-wow-forever)
13. [DAT v26 Terrain Project Files (alpha)](#13-dat-v26-terrain-project-files-alpha)
14. [Archaeology: Phase Maps, Donor Tiles, and Map Layering](#14-archaeology-phase-maps-donor-tiles-and-map-layering)
15. [Development Map Restoration and Experimental Research](#15-development-map-restoration-and-experimental-research)
16. [Troubleshooting and FAQ](#16-troubleshooting-and-faq)

---

## 1. Getting Started

### Using Prebuilt Binaries
1. Download the self-contained archive (`ParpToolsWoWViewer-viewer-<rid>.zip`) for your platform from the [GitHub Releases Page](https://github.com/akspa0/parp-tools/releases).
2. Extract the archive into any directory. No .NET runtime installation is required.
3. Run `ParpToolsWoWViewer` (or `ParpToolsWoWViewer.exe` on Windows).

> [!NOTE]
> The in-app shared path picker works across platforms; native OS file dialogs are Windows-only. You can also launch directly into a client and map via `--game-path`, `--build`, and `--world`.

The matching `ParpToolsWoWViewer-tools-<rid>.zip` is a separate download containing all **ten** self-contained
CLI apphosts (`Inspect`, `Converter`, `Harvest`, `Capture`, `ValidationCapture`, `MaskValidate`, `PopulationExtractor`, `WdlRead`, `WmoMinimap`, and `V22Enrich`) in one shared output directory so common libraries, DBDs, and listfiles are included once. See [`tools/README.md`](../../tools/README.md).

### Running from Source
Ensure [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) and PowerShell 7 (`pwsh`) are installed:
```powershell
# Clone and build
git clone https://github.com/akspa0/parp-tools.git
cd parp-tools/wow-viewer
dotnet build WowViewer.slnx -c Debug

# Launch viewer
dotnet run --project src/viewer/WoWViewer/WoWViewer.csproj -c Debug
```

### Setting Up Client Data
1. Use **File > Open Game Folder (MPQ)...** (or **File > Open CASC Install (local)...** / **(local + CDN fill)...** for a Battle.net install) and select the client root in the path picker.
2. For a CASC install, choose the target product/build in the **Open CASC Install** dialog.
3. Upon a successful client activation, the **Maps** panel opens automatically in the left dock showing the active client's discovered maps (or an explicit empty state if the source contains zero maps).
4. Click **Load** on a map to load its default start position, or click **Spawn** (when a WDL preview is available) to choose a start tile from the transient spawn chooser.

---

## 2. Command-Line Launch Arguments

| Argument | Description | Example |
|---|---|---|
| `--game-path <path>` | Path to staged game directory, MPQ archive root, or CASC root | `--game-path "C:\YourClients\WoW"` |
| `--build <version>` | Pin the specific build version | `--build "3.3.5.12340"` |
| `--world <path>` | Virtual path or file path to WDT/ADT map | `--world "World\Maps\Azeroth\Azeroth.wdt"` |
| `--listfile <path>` | Supply an external custom listfile | `--listfile "listfile.csv"` |
| `--loose-map-overlay <dir>` | Overlay loose ADT/WDT files onto MPQ archives | `--loose-map-overlay "C:\LooseMaps"` |
| `--full-load` | Disable bounded streaming and load entire map into memory | `--full-load` |
| `--verbose` | Enable debug logging to console and log window | `--verbose` |
| `--capture-shot <name>` | Automatically take a screenshot after startup | `--capture-shot "stormwind_entrance"` |
| `--capture-with-ui` / `--capture-no-ui` | Capture startup screenshot with or without UI chrome | `--capture-no-ui` |
| `--capture-output <dir>` | Directory to save captured screenshots | `--capture-output "output/captures"` |
| `--capture-after-frames <n>` | Frame delay before triggering screenshot | `--capture-after-frames 60` |
| `--exit-after-capture` | Terminate application immediately after capture | `--exit-after-capture` |
| `--partial-load` | Restrict startup tile loading for targeted checks | `--partial-load` |
| `--validation-*` / `--probe-*` | Automated validation-capture and asset-probe flags (`StartupAutomationService`) | `--probe-asset "..."` |

---

## 3. User Interface Overview

`WoWViewer` v0.7.1 uses a scene-first dual-dock shell (`ViewerUiManager`, layout schema `v7`). The 3D viewport occupies the full window behind compact anchored icon rails; tool panels open only on demand inside resizable left and right docks rather than drifting across the scene as floating windows.

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│ File   View   Help                                           ┌────────────────┐  │
├────┬───────────┬─────────────────────────────────────────────┤    MINIMAP     ├──┤
│ L  │ LeftDock  │        ┌──────────────────────────┐         │  [~] [+] [-] M │R │
│ E  │ (opt-in,  │        │ Selected Object · Kind   │         ├───────────┬────┤I │
│ F  │ resizable)│        └──────────────────────────┘         │ RightDock │    │G │
│ T  │           │                                             │ (opt-in,  │    │H │
│    │           │                 3D VIEWPORT                 │ resizable)│    │T │
│ R  │           │                                             │           │    │  │
│ A  │           │ ┌─────────────────────────┐                 │           │    │R │
│ I  │           │ │ [Expand chat] (docked)  │                 │           │    │A │
│ L  │           │ └─────────────────────────┘                 │           │    │I │
├────┴───────────┴─────────────────────────────────────────────┴───────────┴────┴──┤
│ Water Ocean Magma Slime │ Doodads WMOs Terrain PM4 │ Tile Chunk Cell │ Mute      │
│ [Layers]   M2/MDX Opacity [────●──]   WMO Opacity [──────●]                      │
├──────────────────────────────────────────────────────────────────────────────────┤
│ Local / WoW coords · Tile · Facing                      Area · Pending · FPS 60  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### Shell regions

- **Top Menu Bar (`File`, `View`, `Help`)**:
  - **File**: shared path-picker loaders (**Open File...**, **Open Alpha WDT (loose map)...**, **Open Loose PM4 / PD4 File...**, **Open Game Folder (MPQ)...**, **Open CASC Install (local)...**, **Open CASC Install (local + CDN fill)...**, **Open DAT Terrain Folder...**, **Open Saved Game Folder**, **Attach Loose Map Folder...**, **Load Loose Map Folder Against Saved Base**), **Save Current Game Folder As Known-Good Base**, **Forget Known-Good Base**, **Settings...**, and **Quit**.
  - **View**: **Reset Camera**, **Hide UI Chrome** (`Tab`), **Left Sidebar** (`[`), **Right Sidebar** (`]`), **Workspaces** (**Viewer Workbench** `I`, **Editor Workbench**, **Archaeology Workbench**), **Texture Masks & Blending...**, **Visual Options...**, **Camera and Fog...**, **Text Size** (slider `0.85x`–`2.20x` + `100%`–`175%` presets, scaling both text and widget padding/row metrics), and three non-destructive resets that preserve the loaded client/map: **Reset Text Size Only**, **Reset Layout Only**, and **Reset Layout and Text Size**.
  - **Help**: **Keyboard Shortcuts** (`F1`), searchable **UI Reference** (all 194 documented controls), and **About**.
- **Left Action Rail (`[`) & `LeftDock`**:
  - **Workspace**: quick folder/file open, camera speed/FOV, detail-tile budget, **Fog**, **Lighting**, and **Sky** (24h time-of-day, client `World\Skybox` `.mdx`/`.m2` + `LightSkybox` DBC selector, procedural colors, stars/moon/clouds).
  - **File Browser**: browse/search active archive files, preview/extract **WC3 Beta** assets (`Open WC3 Beta data`).
  - **Maps**: active world overview, discovered maps list (`Load` / `Spawn`), and DAT map export when a DAT folder is active. Opens automatically once per successful client activation; closing it is respected until the next client load or manual click.
  - **Assets**: visual client asset catalog.
  - **Texture Masks**: per-layer terrain visibility (`L0`–`Ln`), opacity, alpha-channel overlay selection (`A1`–`An`), and burgundy MCCV underside hole detection.
  - **Taxi** & **Capture**: flight-path riding/playlists and camera-path/video capture studio.
  - **Diagnostics**: unified **Stats**, **Performance**, and **Log** tabs.
  - **Audio**: OpenAL master/music/ambience/SFX volumes, mute, 3D emitter pins, and `SoundEntries` preview.
  - **Options**: **Display** (Render Quality, Theme, Minimap — Lighting lives in **Workspace**), **Overlays** (Alpha, Shadows, MCCV, Contours, Liquid, WL, Bounding Boxes, PM4 Overlay, Color Spawns), **Texture Masks**, **Grids**, and **Objects** (wireframes, animation, 3D Cursor & **Reload cursor model**). *(Audio has its own left-rail panel; **Spawn BBs Only** lives in **Right Action Rail > World > LOD & Budget**.)*
- **Minimap (upper-right)**: independent framed square map with collapse/expand (`[~]`), zoom (`+` / `-` or scroll wheel), pan (drag), triple-click teleport, and fullscreen map (`M`).
- **Right Action Rail (`]`) & `RightDock`** (tucked below the minimap, resizable from its left splitter):
  - **Inspector** (`I`): pages *Context*, *Animations*, *Model Info*, *Scene Investigation*, *MCNK Flags*, and *World Context*.
  - **World**: pages *Objects*, *Placements*, and *LOD & Budget* (links directly to `Exports`).
  - **Gossip**: NPC creature gossip menus, quest flavor, and dialogue inspection.
  - **PM4** (`P`): unified PM4 Cockpit, Visual Shape Library, Human-in-the-Loop Pairing, and Forensics (Section 9).
  - **Reconstruction**: live map-layer stack composition.
  - **Exports**: single consolidated export hub for World/Model GLB, Terrain Alpha/Heightmap/MCCV/DAT, and PM4 OBJ/GLB/JSON/Markdown artifacts.
  - **Spawns**: SQL population streaming and map spawn browser.
  - **Editor** (below rail separator, or `View > Workspaces > Editor Workbench`): docked Editor pages (*Placement & Objects*, *Terrain Tools*, *Data I/O*, *Converters*) plus *Project Output*.
  - **Archaeology** (below rail separator, or `View > Workspaces > Archaeology Workbench`): docked Archaeology pages (*Weak Signal & Stratigraphy*, *UniqueId Timeline*, *Layers & Provenance*, *Playback & Capture*, *Cartography*).
- **Contextual Selection Header & Shared Category Colors**:
  - Selecting any world object, spawn, or PM4 structure displays a bright, readable identity bar at the top-middle of the visible scene viewport (falling back honestly to model filename, `FileDataID`, or placement ID when unnamed — never fabricated HP).
  - Hover tooltips, the selection header, and enabled bounding boxes share one deterministic category policy (`SelectionCategoryPolicy`): **Tree** (evidenced foliage paths/tokens — forest green), **WMO** (sky blue), **WMO Doodad** (warm brass), **NPC** (vibrant lime-green), **GameObject** (warm amber), **PM4 Surface** (violet/gold), **Liquid** (aqua), **Navigation** (azure), and explicit **Unknown** fallback (never guessing every M2/MDX is a tree).
- **Chat Dock (lower-left)**: starts collapsed (`Expand chat`) so the scene stays unobstructed; holds world barker/gossip logs and population controls when expanded.
- **Bottom Toolbar & Status Bar**:
  - Non-scrolling adaptive toolbar: per-liquid-family checkboxes (**Water**, **Ocean**, **Magma**, **Slime**), **Doodads**, **WMOs**, **Terrain**, **PM4**, **Tile** / **Chunk** / **Cell** grids, **Mute** (single mute control, muted by default), **Layers** (opens the left-dock Layers/Texture Masks panel), and **M2/MDX Opacity** + **WMO Opacity** sliders. For WL\* loose liquid project formats (`.wlw`/`.wlm`/`.wll`/`.wlq`) and how liquids render in `LiquidRenderer`, see [the WL\* format and rendering guide](../wowdev-wiki/wl-draft.md).
  - Status bar: local/WoW coordinates, tile, and facing on the left; area, pending loads, and **FPS** on the right. Hovering **FPS** discloses the full multi-line frame/streaming/asset diagnostics tooltip inside client bounds.

---

## 4. Camera Controls and Shortcuts

### Global Navigation & Shell Shortcuts
| Key / Input | Action |
|---|---|
| `W` / `A` / `S` / `D` | Move camera forward, left, backward, right |
| `Q` / `E` | Move camera vertically up / down |
| **Right Mouse Button + Drag** | Look around (first-person mouse look) |
| **Shift (Hold)** | Camera speed boost (`5x`) |
| **Mouse Wheel** (over viewport) | Move camera forward/backward along view ray |
| `Tab` | Show or hide all UI chrome |
| `[` | Show or hide the left action rail |
| `]` | Show or hide the right action rail |
| `I` | Toggle the **Inspector** panel in the right dock |
| `P` | Toggle the **PM4** workbench in the right dock |
| `M` | Toggle the fullscreen minimap when terrain is loaded |
| `F1` | Open the **Keyboard Shortcuts** popup |
| `Esc` | Close the topmost modal popup, close fullscreen minimap, or clear scene selection |
| **Triple-Click on Minimap** | Teleport camera to the clicked tile |

---

## 5. World Viewing and Streaming

`WoWViewer` streams terrain using a bounded camera-centered residency ring:
- **Detailed ADT Ring**: configurable or automatic detailed tile count (`Workspace` or `World > LOD & Budget`), keeping nearby tiles at full mesh/object resolution.
- **Directional Lookahead & WDL Underlay**: prioritizes forward view tiles while distant horizons render low-detail WDL terrain meshes.

---

## 6. Camera Path Studio & Taxi Riding

### Camera Path Studio
Open **Capture** on the left action rail (or **Archaeology > Playback & Capture**) and select **Camera Path**:
1. Position the camera and click **Add Current Camera Key**, move to additional viewpoints, and click **Play**.
2. Enable **Preload path before capture** / **Warm Path** to stream route tiles ahead of recording, or use **Play + Video** with `ffmpeg` configured to record smooth cinematic MP4/MKV captures.

| Key (when Capture is open) | Action |
|---|---|
| `K` / `U` / `Delete` | Insert, update, or delete camera keyframe |
| `Space` | Play / Pause camera path |
| `Left` / `Right` | Select previous / next keyframe |
| `Ctrl + Left` / `Ctrl + Right` | Retime selected keyframe |
| `Z` / `X` | Roll camera left / right |
| `Home` / `End` | Jump to start / end of path |
| `Ctrl + S` / `Ctrl + E` | Save `.json` camera path / Export native `.m2` camera |

### Taxi Riding & Playlists
Open **Taxi** on the left action rail, click **Load Taxi Paths** if needed, pick a route (or build a multi-route playlist), and click **Ride Selected Route** in **Cockpit** or **Chase** mode. Use **Detach Ride Camera** to return to free flight.

---

## 7. Audio System and Positional Emitters

Open **Audio** on the left action rail (quick mute is on the bottom toolbar and starts **muted by default**):
- **Positional Emitters**: ADT `MCSE` chunks and `MCNK` liquid sound emitters register automatically as tiles stream in.
- **Master / Category Volumes**: independent Master, Music, Ambience, and SFX controls.
- **3D Emitter Pins & `SoundEntries` Previewer**: inspect active emitters in 3D space and audition `SoundEntries.dbc` entries.

---

## 8. Lighting, Atmosphere, Sky, and Time of Day

Open **Workspace** on the left action rail:
- **Sky Controls**: toggle sky rendering, select sky source (**Auto from lighting**, **Procedural**, or **Sky model** enumerating every `.mdx`/`.m2` under `World\Skybox` alongside `LightSkybox` DBC entries), scrub or lock the 24-hour time-of-day clock, customize zenith/horizon/fog colors, and toggle stars/moon/clouds.
- **Lighting & LIT**: evaluates `.lit` profiles (Alpha 0.5.3 2,880-unit world clock) with automatic fallback to `Light.dbc` / `LightParams.dbc`.

---

## 9. PM4 Inspection & Restoration Workbench

Open **PM4** (`P`) on the right action rail to access the unified PM4 Cockpit and restoration suite:

- **Whole-Object & Cross-Tile Compound Selection**: elevation-sliced PM4 hulls are automatically assembled into unified 3D `Pm4CompoundObject` structures and stitched across adjacent 533.33-yard tile boundaries via coincident `MSCN` contour chains, `MSPV` portal vertices, and `MSLK` topological links. Clicking any triangle selects and bounds the whole structure across all spanning tiles.
- **Multi-Palette Color Coding**: switch overlay palettes in the sidebar legend, including `SemanticCategory` (`MSUR.+0x00` `GroupKey` mapping doodads `0x03`, floor tiers `0x10..0x13`, angled roofs `0x14`, terrain linkers, and connectors) which preserves surface colors on selection.
- **Quick Action Bar & Human-in-the-Loop Pairing**:
  - **Harvest Pairings from Placed Models**: scans resident and donor objects to learn verified hull-to-model rules (`<map>.pairings.json`).
  - **Visual PM4 Shape Library & Review Queue**: dual 2D footprint + elevation cards, calibrated `-X` centroid offset, 3D viewport proposal preview, and `Accept` / `Reject` / `Replace` review with persisted audit history.
  - **Apply All Rules Across Map**: non-blocking background propagation across all map tiles (including unloaded `.pm4` files) with progress bar, cancellation, donor harvest fallback, and LK v18 ADT output under `output/patched_adts/<mapName>/`.
- **Exports (`Right Action Bar > Exports`)**: export individual or multi-tile PM4 collision structures and textured/MCCV terrain as multi-node `.glb`, `.obj`, JSON ledgers, or Markdown batch summaries. Loose `.pm4`/`.pd4` files can also be opened via **File > Open Loose PM4 / PD4 File...**.

---

## 10. Phased Terrain Dual-Map Overlay

1. Load a base continent map (e.g., `Azeroth`) from **Maps** on the left action rail.
2. Open **Reconstruction** on the right action rail (or **Archaeology > Layers & Provenance**).
3. Choose a phase map from **Add phase map...**, enter a **Manual map directory**, or click **Add DAT folder...**.
4. Enable, lock, reorder, or align layers (offset, rotation, mirror, Z transform, or placed-tile/chunk masks). Use **Remove** to return to the unmodified base map.

---

## 11. Rosetta Multi-Version Zarr Datastore & Cross-Era Loading

- **Transparent Format Shifting**: `.mdx` ↔ `.mdl` ↔ `.m2` model references resolve across client eras automatically.
- **Rosetta Object Library**: open **Editor** on the right action rail → **Placement & Objects** → **Rosetta Object Library** to load, filter, and inspect Rosetta calibration manifests.

---

## 12. Modern CASC Clients: WoW: Forever

1. **File → Open CASC Install (local + CDN fill)...** (or **(local)...**) and select the Battle.net `World of Warcraft` folder containing `.build.info`.
2. Choose the product/build (tested on `1.60.1.69876 wow_classic_beta`). Local reads use cached archive handles with automatic stock fallback; CDN fill caches missing textures/models under `output/cache/casc`.
3. Select a map from the auto-opened **Maps** panel (`MAID`/`MDID` up to 8 layers, 64-bit high-res holes, `MD21` M2, `GFID`/`MODI` WMO, DB2 via WoWDBDefs).

---

## 13. DAT v26 Terrain Project Files (alpha)

1. Optionally open a CASC install first for textures, then choose **File → Open DAT Terrain Folder...** (`ALOC` tile placement, `ANRM` normals, `ACVT` vertex colors, `ACDO` objects; default height scale `÷36` inches).
2. Export loaded DAT maps or nearby standard ADT tiles as experimental DAT v26 from **Exports** on the right action rail (**World & Terrain Geometry > DAT Conversion**).

---

## 14. Archaeology: Phase Maps, Donor Tiles, and Map Layering

Open **Archaeology** on the right action rail (`View > Workspaces > Archaeology Workbench`):
- **Weak Signal & Stratigraphy** and **UniqueId Timeline**: inspect chronological UniqueId work-layers, quantiles, cross-map forks, and scrub the interactive Time Machine.
- **Layers & Provenance** and **Cartography**: compose any map over any map, pick donor tiles on the minimap-backed **Donor Tile Grid Picker** with 16×16 per-chunk masks, toggle chunks directly in 3D via **Viewport chunk edit**, and preview/accept/undo rigid **Donor group transforms**.

---

## 15. Development Map Restoration and Experimental Research

- **Restoring `development`**: follow the [Development Map Restoration guide](development-map-restoration.md) for CLI `restore-unauthored` workflows, or use the interactive **PM4** workbench (Section 9) to curate pairings and materialize patched LK 3.3.5 ADTs.
- **Terrain ML research (`data-harvester/`)**: Zarr datasets, elevation/trestle networks, and ComfyUI nodes are experimental research requiring your own client data and GPU.

---

## 16. Troubleshooting and FAQ

- **Untextured CASC terrain or models**: reopen the install with **File → Open CASC Install (local + CDN fill)...** so missing build files can be cached from CDN.
- **UI text too small/large or panels misplaced**: open **View** and click **Reset Text Size Only**, **Reset Layout Only**, or **Reset Layout and Text Size**.
- **Dense city interiors feel heavy**: lower the active detail-tile or object distance budget in **Workspace** or **World > LOD & Budget**.
- **No sound playing**: audio starts muted by default — uncheck **Mute** on the bottom toolbar and verify `soft_oal.dll` / `libopenal` is present.
