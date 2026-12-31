# Implementation Plan: Deterministic Development Restoration, Fast Titi-Faithful PM4 Mastering & Calm Hover-Tooltip Inspector

**Branch**: `330-deterministic-restoration-and-pm4-inspector` | **Date**: 2026-12-31 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/330-deterministic-restoration-and-pm4-inspector/spec.md`

## Summary

Four calm, independently verifiable phases ready to execute in a fresh chat:
1. **Phase 1 (US1 — P1):** Fix the 213 s / 121 MB `AhnQiraj_29_48.pm4` link explosion by extracting Titi's modular `MakePathing` architecture (`Pm4FloorTree`, `Pm4TileSight`, `Pm4FloorLinker`, `Pm4VertexPool`) out of `Pm4NavmeshMasterBuilder.cs`, sync Titi's 2026-12-31 PM updates (`PATHCHUNKLIQUIDS`, double-precision cover-ray normal length, whole-map `MPRL` cell lookup, `MOGP 0x80` skip), and add `--pm4-version 1.0|3.3.5` (50° vs 53° WMO floor cutoff; terrain and M2s stay at 53°).
2. **Phase 2 (US2 — P1):** Decouple Tier 2 donor matching into an albedo-invariant **Geometry Gate** (Sobel + high-pass luminance NCC + `MPRR` + macro offset consensus) and a separate **RGB Albedo Gate** so retextured clones (e.g. Winter Arathi Basin) match height and objects cleanly while baking their own minimap into MCCV.
3. **Phase 3 (US3 — P2):** Add a calm, Titi-inspired grouped-layer **Pathing Inspector** panel with inline color swatches, 3D raycast mouse-over hover tooltips, and clear feedback when opening a loose `.wdt` without a configured game client root.
4. **Phase 4 (US4 — P2):** Ensure Tier 3/4 tiles produce smooth WDL + `WL*` + `MPRL` terrain with deterministic ridgeline preservation (where `MPRR` steepness and minimap Sobel agree) and zero chunk-donor patchwork.

## Technical Context

**Language/Version**: C# / .NET 10 (`net10.0`), PowerShell 7 for operator commands

**Primary Dependencies**: `WowViewer.Core`, `WowViewer.Core.PM4` (zero `Core.IO` dependency), `WowViewer.Core.IO` (`IArchiveCatalog`, read-only `Pm4AssetGeometryReaders`), `System.Numerics`, `SixLabors.ImageSharp` (in `MinimapLab`), ImGui + `SharedUiWidgets` (in `WoWViewer`)

**Storage**: Loose files only (`.pm4`, `.pd4` as modern on-disk Stage-1 WMO cache, `.adt`, `.json`, `.png`). No MPQ/CASC writes; no new datastores.

**Testing**: xUnit (`WowViewer.Core.PM4.Tests`, `WowViewer.Tool.MinimapLab.Tests`, viewer unit tests) + `Verify-UiReference.ps1`

**Target Platform**: Windows / cross-platform .NET 10 CLI & `WoWViewer` desktop app

**Constraints**:
- Frozen readers untouched (MPQ/ADT/WMO/M2/MDX readers, `AlphaWdtWriter.cs`).
- Zero new members in `WorldScene` or `ViewerApp`; every source file ≤ ~2,000 lines.
- Titi `PM4.md` / `MakePathing.md` (`2026-12-31b` sync) is the naming and semantics authority.
- **Historical accuracy:** Known `.pd4` files are from WoW 6.0 (2014); our tooling uses `.pd4` strictly as a modern Stage-1 WMO cache container. Vanilla–2010 `development` PM4s show 6 historical WMO build fingerprints (1.0 used 50° `0.642788f`; 1.x patch+ used 53° `0.601815f`). Terrain and M2s always stay at 53°.
- Canonical corpus: `wow-viewer/test_data/original_development/World/Maps/development` (PM4 zero-padded, ADT unpadded).
- Zero hardcoded machine-local client paths in source, tests, or docs.
- Exclude `Pm4RegionObjectGrouperTests` from filtered `Core.Tests` runs (pre-existing >180 s hang).
- Note: operator may have `ParpToolsWoWViewer.exe` or `MinimapLab` Debug DLLs open; build/test `Release` or isolated test projects without killing operator processes if file-locked.

## Constitution Check

*GATE: Passed.*

- **I. Library-first**: Mastering, floor tree, sight, linker, vertex pool, and matching stay in `WowViewer.Core.PM4`. Archive/WMO/ADT helpers stay in `WowViewer.Core.IO`. UI lives strictly in `src/viewer/WoWViewer/`.
- **II. Frozen readers**: No edits to frozen readers or `AlphaWdtWriter.cs`. `MOGP 0x80` skip goes into read-only `Pm4AssetGeometryReaders.cs`.
- **III. God-class & file-size limits**: Extracting 4 modular classes drops `Pm4NavmeshMasterBuilder.cs` well under 2,000 lines (currently 1,984). Phase 3 adds cohesive new UI/picking services with zero new members in `WorldScene` or `ViewerApp`.
- **IV. C# data tooling only**: Zero Python scripts added or modified; ML training remains paused.
- **V. Evidence honesty**: Agent verifies builds, unit tests, and UI reference checks; operator owns real-client MPQ runs (`AhnQiraj` timing/size smoke, `restore-development`) and live `WoWViewer` visual acceptance.

## 1:1 Titi `MakePathing` → C# Module Map (Phase 1)

| Titi Reference (`T1ti/wowdecomp`) | C# Target (`wow-viewer/src/core/`) | Key Rules / Constants |
|---|---|---|
| `PathFloorTree.cpp` | `WowViewer.Core.PM4/Mastering/Pm4FloorTree.cs` *(new)* | 3D AABB k-d tree, `FLOOR_SEARCH_MARGIN = 1.0f`, `FIND_MAX = 4096` |
| `PathSight.cpp` | `WowViewer.Core.PM4/Mastering/Pm4TileSight.cs` *(new)* | 16-yd 2D blocker grid, model-local ray-tri test, `LINK_EYE_HEIGHT = 0.33f`, `WMO_RAY_TOLERANCE = 0.01f`, `M2_RAY_TOLERANCE = 1e-6f` |
| `PathFloorLinks.cpp` | `WowViewer.Core.PM4/Mastering/Pm4FloorLinker.cs` *(new)* | `CPathPortalCover` (`0.05f` dist, `0.01f` tol), `Shared`→`Collinear`→`Gap` (`1.0f`), wall-quad room clipping, `int` cap inside inner loop, `DropOneWayLinks()` |
| `PathVertexPool.cpp` | `WowViewer.Core.PM4/Mastering/Pm4VertexPool.cs` *(new)* | O(1) 27-cell 3D spatial hash, `VERTEX_MERGE_DISTANCE = 0.01f` |
| `PathTerrain.cpp` | `WowViewer.Core.PM4/Mastering/Pm4MprrQuadtreeBuilder.cs` | `PATHCHUNKLIQUIDS` 9×9 vertex wetness, format-2 ocean no-height, double-precision WMO cover-ray `1 / length` |
| `PathMapObj.cpp` / `PathingRules.h` | `WowViewer.Core.PM4/Mastering/Pm4NavmeshMasterBuilder.cs` + `Pm4MasteringModels.cs` | `PATH_WALKABLE_Z_1_0 = 0.642788f` (50°) vs `PATH_WALKABLE_Z = 0.601815f` (53°) for WMO floors only; whole-map `floor(coord * 0.96f)` `MPRL` lookup |
| `PathMapObj.cpp` (flags) | `WowViewer.Core.IO/PM4Terrain/Pm4AssetGeometryReaders.cs` | Skip `MOGP 0x80` unreachable WMO groups |

## Project Structure (All 4 Phases)

```text
wow-viewer/
├── specs/330-deterministic-restoration-and-pm4-inspector/
│   ├── spec.md
│   ├── plan.md
│   ├── tasks.md
│   └── checklists/requirements.md
├── src/core/WowViewer.Core.PM4/
│   ├── Mastering/
│   │   ├── Pm4FloorTree.cs             # Phase 1 (new)
│   │   ├── Pm4TileSight.cs             # Phase 1 (new)
│   │   ├── Pm4FloorLinker.cs           # Phase 1 (new)
│   │   ├── Pm4VertexPool.cs            # Phase 1 (new)
│   │   ├── Pm4MasteringModels.cs       # Phase 1 (Pm4MasteringVersion: Vanilla10 / Wrath335)
│   │   ├── Pm4MprrQuadtreeBuilder.cs   # Phase 1 (PATHCHUNKLIQUIDS + double normal length)
│   │   └── Pm4NavmeshMasterBuilder.cs  # Phase 1 (delegate to extracted classes + 50°/53° + MPRL cell)
│   └── Matching/
│       └── Pm4MprrDonorMatcher.cs      # Phase 2 (MPRR steep/cover/liquid + macro consensus)
├── src/core/WowViewer.Core.IO/PM4Terrain/
│   └── Pm4AssetGeometryReaders.cs      # Phase 1 (skip MOGP 0x80)
├── tools/minimap-lab/WowViewer.Tool.MinimapLab/
│   ├── Pm4MasterCommand.cs             # Phase 1 (--pm4-version 1.0|3.3.5)
│   ├── DevelopmentDeterministicRestoreCommand.cs  # Phase 2 (decoupled Geometry/Albedo gates) & Phase 4 (smooth + ridgeline Tier 3/4)
│   └── DevelopmentSmoothTerrainBuilder.cs         # Phase 4 (new cohesive helper if needed)
├── tools/converter/WowViewer.Tool.Converter/Pm4MasterCommand.cs   # Phase 1 (thin --pm4-version passthrough)
├── tools/inspect/WowViewer.Tool.Inspect/Pm4MasterCommandSupport.cs # Phase 1 (thin --pm4-version passthrough)
├── src/viewer/WoWViewer/
│   ├── Terrain/Pm4/UI/Pm4PathingInspectorPanel.cs      # Phase 3 (new, Titi PathingDlg.cpp layout, SharedUiWidgets)
│   ├── Terrain/Pm4/Services/Pm4HoverTooltipService.cs  # Phase 3 (new, 3D raycast + decoded Titi tooltip)
│   └── (existing standalone-WDT open flow)             # Phase 3 (missing client-root feedback prompt)
├── tests/WowViewer.Core.PM4.Tests/
│   └── Pm4FloorLinkerAndRulesTests.cs  # Phase 1 (new)
└── tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/
    ├── RetexturedDonorMatchTests.cs    # Phase 2 (new)
    └── SmoothRidgelineTerrainTests.cs  # Phase 4 (new)
```

## Sub-Agent Slicing Strategy (`AGENTS.md` §2)

In a fresh chat, decompose execution into bounded disjoint slices:
- **Slice 1A (Phase 1 Core.PM4):** `Pm4FloorTree.cs`, `Pm4TileSight.cs`, `Pm4FloorLinker.cs`, `Pm4VertexPool.cs`, `Pm4MasteringModels.cs`, `Pm4NavmeshMasterBuilder.cs`.
- **Slice 1B (Phase 1 MPRR & Core.IO):** `Pm4MprrQuadtreeBuilder.cs`, `Pm4AssetGeometryReaders.cs`, CLI `--pm4-version` passthroughs.
- **Slice 1C (Phase 1 Tests):** `Pm4FloorLinkerAndRulesTests.cs` (independent checker after 1A/1B).
- **Slice 2 (Phase 2 Matching):** `Pm4MprrDonorMatcher.cs`, `DevelopmentDeterministicRestoreCommand.cs`, `RetexturedDonorMatchTests.cs`.
- **Slice 3 (Phase 3 Viewer UI):** `Pm4PathingInspectorPanel.cs`, `Pm4HoverTooltipService.cs`, standalone-WDT prompt, `viewer-ui-surface-inventory.md` / `UI-REFERENCE.md`.
- **Slice 4 (Phase 4 Smooth Terrain):** `DevelopmentSmoothTerrainBuilder.cs`, Tier 3/4 wiring, `SmoothRidgelineTerrainTests.cs`.

## Verification Commands

```powershell
# Phase 1
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug

# Phase 2 & Phase 4
dotnet test I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Release

# Phase 3 (viewer UI)
dotnet build I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj -c Release
pwsh -File I:/parp/parp-tools/wow-viewer/scripts/Verify-UiReference.ps1

# Operator-owned Phase 1 real-client smoke (after Phase 1 lands)
# Expect AhnQiraj full mastering in seconds (not minutes) and AhnQiraj_29_48.pm4 ~1-5 MB (not 121 MB)
```

## Complexity Tracking

No constitution violations. Extracting the 4 Titi-aligned modules out of `Pm4NavmeshMasterBuilder.cs` actively resolves an existing 1,984-line file-size pressure point.
