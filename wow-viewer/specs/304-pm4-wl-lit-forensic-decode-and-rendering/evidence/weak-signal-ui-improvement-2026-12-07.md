# Receipt — Weak-signal / temporal-stratigraphy UI improvement (2026-12-07)

Scope: bounded UI + persistence slice before v0.7.2. No restoration math, factor estimation,
LIT/DBC/fog, or rendering behaviour was changed. No runtime, visual, FPS, GPU or real-client
proof is claimed here; that remains operator-owned.

## What changed

### 1. Explicit tile selection

- `TerrainTileIoService` now exposes `GetCustomTiles()` / `SetCustomTiles(...)` over its existing
  owned `_terrainCustomTilesText` field. The hand-picked set therefore lives in an owned service,
  not in `ViewerApp` or `WorldScene`, and is wired into scope evaluation through the pre-existing
  `TerrainTileScope.CustomList` path (`GetTileScopeList` → `ParseCustomTileList`).
- `TerrainWeakSignalRestoreService.GetTerrainWeakSignalRestoreScopeSummary()` now reports the real
  scope mode and affected tile count instead of the hard-coded "camera tile + 4 neighbors".
  A read-only `GetScopedTilesForExport()` accessor shares the exact scoped set with the UI and the
  exporter so they cannot disagree.
- `TerrainControlsPanelService.Sidebars.cs` gains `DrawWeakSignalTileScopeSection()`, called at the
  top of the Temporal Stratigraphy sub-tab. It shows the active mode and affected tile count, a
  compact scope Combo (all five existing modes), compact row/column inputs for `RectRange`, and for
  `Selected tiles` a list of the first 8 tiles with Add Current Tile / Remove Selected Tile /
  Clear Selected Tiles controls. The highlighted row index is held in the panel service
  (`_weakSignalSelectedTileIndex`).
- The Archaeology page 0 and the direct "Weak Signal" action-bar button both reach this same
  method, so the new header appears on every entry path.

### 2. Save Simplified Layer

- `StratigraphyService.OpenSimplifiedLayerSaveDialog()` / `ExportSimplifiedSignalLayer(...)` write
  the restored 257x257 lattice for the currently scoped tiles to
  `<output>/SimplifiedSignalLayer/<map>/`:
  - `tile_<x>_<y>.json` — `{ tileX, tileY, width: 257, height: 257, heights: [66049 floats] }`
  - `manifest.json` — `{ format: "simplified-signal-layer-v1", sourceMap, scope, tileCount,
    zRange: { min, max }, factor, autoFactor, tiles: [...] }`
  - Deterministic: tiles sorted by X then Y, no timestamp field. Source ADTs are never opened for
    write. `StratigraphyTileExporter.ExpandHeights257` / `FlattenHeights257` are reused, matching
    the existing ADT/WDT export path.
- The existing "Save Restored ADT / WDT Tiles..." button and its export path are unchanged.

### 3. Host / god-class constraints

- **No new `IViewerAppHost` member and no `ViewerApp_Host.cs` change.** The selected-tile set is
  stored in `TerrainTileIoService` (an owned service) via the existing `CustomList` scope, and the
  scope is read through existing host fields (`TerrainTileScope`, `GetTileScopeList`). No new
  `WorldScene` or `ViewerApp` member was added.
- `TerrainWeakSignalRestoreService.cs` is **1914 lines** (was 1898), still below the 2000-line cap.
  `TerrainControlsPanelService.Sidebars.cs` is 922 lines; `StratigraphyService.cs` is 352 lines.

## Files changed

| File | Change |
|---|---|
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/TerrainTileIo/TerrainTileIoService.cs` | `GetCustomTiles()` / `SetCustomTiles()` accessors over the owned custom-tile set |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/TerrainWeakSignal/TerrainWeakSignalRestoreService.cs` | real scope summary + `GetScopedTilesForExport()` accessor |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/TerrainControls/TerrainControlsPanelService.cs` | `_weakSignalSelectedTileIndex` field |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/TerrainControls/TerrainControlsPanelService.Sidebars.cs` | scope header UI, selected-tile list controls, Save Simplified Layer button |
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/Stratigraphy/StratigraphyService.cs` | simplified-layer folder picker, per-tile JSON + deterministic manifest |
| `wow-viewer/eng/ui/ui-controls.json` | 5 new control entries |
| `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` | regenerated from the registry |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/weak-signal-ui-improvement-2026-12-07.md` | this receipt |

Pre-existing dirty `imgui.ini` (root and `wow-viewer/imgui.ini`) were left untouched and unstaged.
Nothing was staged or committed.

## New control ids

| id | label | region |
|---|---|---|
| `weak-signal-tile-scope` | Weak Signal Tile Scope | Right sidebar > Archaeology > Workbench > Temporal Stratigraphy > Tile Scope |
| `weak-signal-add-current-tile` | Add Current Tile | … > Tile Scope > Selected tiles |
| `weak-signal-remove-selected-tile` | Remove Selected Tile | … > Tile Scope > Selected tiles |
| `weak-signal-clear-selected-tiles` | Clear Selected Tiles | … > Tile Scope > Selected tiles |
| `weak-signal-save-simplified-layer` | Save Simplified Layer... | … > Temporal Stratigraphy > Actions |

Dynamic per-tile rows use interpolated `##weakSignalTile{i}` labels, so the static inventory
scanner does not enumerate them; the four static controls above plus the scope Combo are registered.

## Commands and exit status

All commands run from `i:/parp/parp-tools` under `cmd.exe`.

| # | Command | Exit | Real output |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 0 | `555 Warning(s)`, `0 Error(s)`, `Time Elapsed 00:00:25.26` |
| 2 | `pwsh -NoProfile -File wow-viewer/eng/ui/Update-UiReference.ps1 -Write` | 0 | `Wrote I:\parp\parp-tools\wow-viewer\docs\WoWViewer\UI-REFERENCE.md` |
| 3 | `pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1 -RepositoryRoot I:/parp/parp-tools` | 0 | `UI_REFERENCE_CHECK inventory_rows=210 distinct_labels=199 registry_entries=206` / `UI_REFERENCE_CHECK PASSED errors=0 warnings=7` |
| 4 | `for %F in (...three source files...) do @find /c /v "" < %F` | 0 | `1914`, `922`, `352` |

Verify warnings: 7 total. Two (`100x`, `192x` factor presets) pre-date this change. Five are the new
weak-signal controls: the inventory scanner only covers UiManager/MainMenu/Chrome/Navigator/
WorkbenchPanels/three PM4 panel files, so controls in `TerrainControls/` and `Stratigraphy/` are
reported as stale by design. Warnings do not fail the check (`errors=0`).

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Active mode and affected tile count obvious at top of panel | `DrawWeakSignalTileScopeSection()` emits `Tile scope: <mode> — <n> tile(s) affected` from `GetScopedTilesForExport()`; called before the analysis summary in `DrawTemporalStratigraphySubTab()` |
| Existing scope modes kept | Combo maps all five `TerrainTileScope` values; `RectRange` inputs reuse existing host range fields |
| Explicit selected-tile list with Add / Remove / Clear | `GetCustomTiles()` / `SetCustomTiles()` + three `SharedUiWidgets.ActionButton` controls; first 8 tiles shown via `ImGui.Selectable` |
| Set stored outside ViewerApp/WorldScene | Set lives in `TerrainTileIoService._terrainCustomTilesText`; selection index in `TerrainControlsPanelService` |
| Wired into restoration scope | `TerrainWeakSignalRestoreUsesWorkbenchScope()` already includes `CustomList`; `GetTileScopeList(CustomList)` parses the same text; `SetCustomTiles` marks restore dirty |
| Save simplified layer writes restored lattice | `ExportSimplifiedSignalLayer` builds 257x257 from live tile chunks (same source as existing ADT/WDT export), flattens via `StratigraphyTileExporter.FlattenHeights257`, writes per-tile JSON |
| Manifest with tiles/map/Z/factor, deterministic | `manifest.json` fields listed above; sorted tiles; no timestamp |
| Source ADTs not overwritten | Export writes only under `<output>/SimplifiedSignalLayer/<map>/`; no `AdtTerrainWriter` call in the new path |
| Existing ADT/WDT save unchanged | `OpenStratigraphySaveDialog()` / `ExportLoadedStratigraphyTiles()` body untouched |
| UI inventory complete | 5 new ids in `ui-controls.json`; `UI-REFERENCE.md` regenerated; verify `errors=0` |
| Build clean | `0 Error(s)` |
| God-class / line caps | No host or god-class members added; restore service 1914 < 2000 |

## Residual gaps / operator-owned proof

- No runtime, visual, FPS, GPU or real-client proof. The operator must load a terrain-backed world,
  exercise the scope Combo and selected-tile buttons, and confirm the affected count and saved JSON
  in the viewer.
- The exported lattice is read from the live tile chunks, i.e. it reflects whatever restoration has
  already been applied at save time (identical to the existing ADT/WDT export source). If a restore
  is still queued asynchronously, save after it lands.
- The five new registry entries are intentionally reported as stale warnings by the static scanner
  because their source files are outside its covered roots; this is expected and non-failing.
