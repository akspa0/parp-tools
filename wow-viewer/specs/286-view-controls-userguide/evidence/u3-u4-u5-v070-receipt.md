# Receipt — Spec 286 U3/U4/U5 (Prose) & v0.7.0 UI Refactor / Release Readiness

**Date:** 2026-11-27  
**Specs covered:** Spec 286 (`T025–T031`, `T033–T039`, `T041`), Spec 283 (`T001` + shell reconciliation), Spec 292 (mode-routing & diagnostic cleanup).

---

## 1. Files Created and Modified

### Viewer UI Shell, Input & Contextual Selection (`src/viewer/WoWViewer/`)
- `Workbench/Services/Scene/SelectionCategoryPolicy.cs` *(new)* — Pure deterministic category resolver and shared palette (`Tree`, `WMO`, `WMO Doodad`, `NPC`, `GameObject`, `PM4 Surface`, `Liquid`, `Navigation`, explicit `Unknown` fallback).
- `Workbench/Services/Scene/SelectionPresentation.cs` *(new)* — Immutable selection view projection with honest asset fallback (`ModelName` → filename → `FileDataID` → `Placement #UID` → `Unnamed Asset`) and zero fake HP/progress values.
- `Workbench/Services/Scene/SelectionContextLayout.cs` *(new)* — Pure top-middle viewport header geometry and middle-ellipsis long-name fitting.
- `Workbench/Services/Scene/SelectionContextPresenter.cs` *(new)* — Owned top-middle viewport selection header presenter, respecting left/right docks, minimap clearance, and `UiRegion.SelectionHeader` scene-input capture.
- `Workbench/Services/Scene/SelectionBoundsOverlayAdapter.cs` *(new)* — Stateless adapter feeding `SelectionCategoryPolicy` into `WorldScene` enabled MDDF/MODF bounds and selected-instance accents without adding god-class members.
- `Workbench/Services/Scene/SceneHoverAndPickService.cs` — Delegated selected header and hover title/category styling to `SelectionContextPresenter`, replacing the former duplicate projected nameplate (`595 → 535` lines).
- `Terrain/WorldScene.cs` — Replaced hardcoded MDDF/MODF/selected accent colors with `SelectionBoundsOverlayAdapter` (`4,654 → 4,638` lines; zero new fields/methods).
- `Workbench/Services/UiManager/UiLayout.cs` — Added `UiRegion.SelectionHeader` and `UiRect.Right`/`Bottom`.
- `Workbench/Services/UiManager/ViewerUiManager.cs` — Fixed `ToggleRightDock` cross-destination bug (`Destination == WorkbenchTab.Viewer` guard), added `ToggleDestinationDock(WorkbenchTab)`, and added `ExpandChat()` so NPC gossip/quest chat dispatches reveal the collapsed chat dock.
- `Workbench/Services/Dialogue/DialogueSpawnPolicy.cs` *(new)*, `WorldDialogueService.cs`, `Workbench/Services/SqlSpawnStreaming/SqlSpawnStreamingService.cs`, `Workbench/Services/InspectorPayloads/InspectorPayloadsService.cs` (+ `.Host.cs`) — Restored NPC gossip, ambient barks, and quest flavor across frame-level selection updates, unified Inspector (`Dialogue & Gossip` + `Quests Offered` sections and actions), `ViewerPanel.Gossip` (`SharedUiWidgets` sections + explicit empty/loading states), and `FakeChatWindowService`, fixing canonical `.mdx`/`.m2`/`.mdl` spawn matching, Creature/GO `SpawnId` disambiguation, `$B`/`$N`/`$G` token formatting, and portable build-output `dialogue_flavor.json` path resolution (`DialogueSpawnPolicyTests`, `9/9` passing).
- `Workbench/Services/UiManager/ViewerActionBarsService.cs` — Added `Options` (`LeftDock`), `Editor` (`RightDock`), and `Archaeology` (`RightDock`) action-rail icons with distinct pictograms, removed dead pre-291 floating-window helpers.
- `Workbench/Services/MainMenu/MainMenuBarService.View.cs` — Fixed `[` / `]` sidebar shortcut labels + layout persistence and added `View > Workspaces` (`Viewer Workbench`, `Editor Workbench`, `Archaeology Workbench`).
- `Workbench/Services/MainMenu/MainMenuBarService.Content.cs` — Updated `Help > About` description for `v0.7.0`.
- `Workbench/Services/MainMenu/MainMenuBarService.ViewerKeyBindings.cs` & `ViewerKeyBindings.cs` — Updated keyboard shortcut catalog and removed retired legacy page contexts.
- `ViewerApp.cs` — Fixed `Esc` to close open modal popups (`_uiManager.CloseTopmostPopup()`), fixed `I` and `P` to toggle `Inspector` and `PM4` in `RightDock`, and made `UiOscilloscope` opt-in (`PARP_UI_OSCILLOSCOPE=1`).
- `WoWViewer.csproj` & `WoWViewer.CrossPlatform.csproj` — Updated `v0.7.0` product descriptions.

### Version, Build, CI Workflows & Tests
- `wow-viewer/eng/Version.props` — Bumped to `0.7.0` (`VersionSuffix` cleared, `InformationalVersion = 0.7.0`).
- `wow-viewer/Directory.Build.props` — Normalized POSIX forward-slash import (`eng/Version.props`) and repository URL (`https://github.com/akspa0/parp-tools`).
- `wow-viewer/WowViewer.slnx` — Registered `tools/population/WowViewer.Tool.PopulationExtractor/WowViewer.Tool.PopulationExtractor.csproj`.
- `.github/workflows/wowviewer-build.yml` — Updated CLI tool assertion `test "$tool_count" -eq 10`, added `v0.7.0-dev` branch trigger, and added `wow-viewer/eng/**` + `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` path triggers.
- `wow-viewer/eng/ui/Get-UiControlInventory.ps1`, `Update-UiReference.ps1`, `New-UiControlRegistry.ps1` — Fixed POSIX `Join-Path $PSScriptRoot '../../..'` for Linux/macOS CI.
- `wow-viewer/eng/ui/ui-controls.json` & `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` — Registered 6 new controls and updated bounds/hover descriptions (`194` controls).
- `wow-viewer/tests/WowViewer.Core.Tests/SelectionPresentationTests.cs` *(new)*, `SelectionCategoryPolicyTests.cs` *(new)*, `UiControlDocumentationTests.cs`, `WowViewer.Core.Tests.csproj`.

### Documentation, Specs & Memory Bank
- `wow-viewer/docs/releases/v0.7.0.md` *(new)*, `wow-viewer/CHANGELOG.md`, `README.md`, `wow-viewer/README.md`, `wow-viewer/src/viewer/WoWViewer/README.md`, `wow-viewer/docs/WoWViewer/README.md`, `wow-viewer/docs/WoWViewer/USERGUIDE.md`, `wow-viewer/tools/README.md`.
- `wow-viewer/specs/286-view-controls-userguide/evidence/u4-category-evidence.md` *(new)*, `tasks.md`, `wow-viewer/specs/283-v070-ui-presets-and-explore/tasks.md`, `wow-viewer/specs/STATUS.md`.
- `wow-viewer/memory-bank/activeContext.md`, `progress.md`, `systemPatterns.md`, `techContext.md`.

---

## 2. Exact Verification Commands & Exit Statuses

| Command | Exit | Output / Summary |
|---|---:|---|
| `pwsh -NoProfile -File I:/parp/parp-tools/wow-viewer/eng/ui/Update-UiReference.ps1 -Write` | `0` | Wrote `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` (`194` controls) |
| `pwsh -NoProfile -File I:/parp/parp-tools/wow-viewer/eng/ui/Verify-UiReference.ps1 -RepositoryRoot I:/parp/parp-tools` | `0` | `UI_REFERENCE_CHECK inventory_rows=205 distinct_labels=194 registry_entries=194 — PASSED errors=0 warnings=0` |
| `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --no-restore -m:1 -p:UseSharedCompilation=false -v minimal` | `0` | `0 Error(s)` (all libraries, Windows viewer, 10 CLI tools, 5 test projects) |
| `dotnet build I:/parp/parp-tools/wow-viewer/src/viewer/WoWViewer/WoWViewer.CrossPlatform.csproj -c Debug --no-restore -m:1 -p:UseSharedCompilation=false -v minimal` | `0` | `Build succeeded. 0 Error(s)` |
| `[System.Diagnostics.FileVersionInfo]::GetVersionInfo('.../ParpToolsWoWViewer.dll')` | `0` | `ProductVersion=0.7.0+<commit> FileVersion=0.7.0.0` (displays `WoWViewer v0.7.0`) |
| `dotnet test .../WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~ViewerFooterLayoutTests\|FullyQualifiedName~ViewerUiLayoutTests\|FullyQualifiedName~ViewPreferencePolicyTests\|FullyQualifiedName~MapsActivationPolicyTests\|FullyQualifiedName~SelectionPresentationTests\|FullyQualifiedName~SelectionCategoryPolicyTests\|FullyQualifiedName~UiControlDocumentationTests"` | `0` | `Passed! Failed: 0, Passed: 129, Skipped: 0, Total: 129` (`101 ms`) |
| `dotnet test .../WowViewer.Core.Editor.Tests.csproj -c Debug --no-build` | `0` | `Passed! Failed: 0, Passed: 91, Skipped: 0, Total: 91` (`54 ms`) |
| `dotnet test .../WowViewer.Core.Curation.Tests.csproj -c Debug --no-build` | `0` | `Passed! Failed: 0, Passed: 39, Skipped: 0, Total: 39` (`175 ms`) |
| `dotnet test .../WowViewer.Core.PM4.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~Pm4SpatialClusteringTests\|FullyQualifiedName~Pm4ColorCoding\|FullyQualifiedName~Pm4DoodadDuplication\|FullyQualifiedName~Pm4ShapeMatch\|FullyQualifiedName~Pm4MapWidePropagation"` | `0` | `Passed! Failed: 0, Passed: 32, Skipped: 0, Total: 32` (`48 ms`) |
| Relative markdown link check across 8 updated documentation/release files + CLI tool count (`Get-ChildItem wow-viewer/tools -Recurse -Filter '*.csproj'`) + `WowViewer.Tool.Inspect.exe --help` | `0` | `LINK_CHECK checked_docs=8 broken=0`, `TOOL_COUNT=10`, Inspector apphost smoke passed |

---

## 3. Criterion → Evidence Mapping

| Criterion | Scope / Assertion | Evidence |
|---|---|---|
| Spec 283 `FR-021` / `T001` | Viewer & assembly version `0.7.0` | `eng/Version.props` (`0.7.0`), verified on compiled `ParpToolsWoWViewer.dll` (`ProductVersion=0.7.0+<sha>`, `FileVersion=0.7.0.0`) |
| Spec 286 `FR-016` / `T025–T031` | Top-middle viewport selection identity bar, honest fallback, no fake HP, scene-input protection | `SelectionPresentation.cs`, `SelectionContextLayout.cs`, `SelectionContextPresenter.cs`, `UiRegion.SelectionHeader` registration; `SelectionPresentationTests` (`7/7` cases pass); live visual/input gate remains operator-owned (`T032`) |
| Spec 286 `FR-017/FR-018` / `T033–T039` | One deterministic category policy across header, hover, and enabled bounds; bounded tree matching; explicit Unknown fallback | `SelectionCategoryPolicy.cs`, `SelectionBoundsOverlayAdapter.cs`, [`u4-category-evidence.md`](u4-category-evidence.md); `SelectionCategoryPolicyTests` (`8/8` cases pass); live client visual comparison remains operator-owned (`T040`) |
| Spec 286 `FR-010` / `T041` | `USERGUIDE.md` updated for accepted icon rails, dual docks, View resets, auto-Maps, FPS hover, contextual selection, and `v0.7.0` | [`USERGUIDE.md`](../../../docs/WoWViewer/USERGUIDE.md) updated (`LINK_CHECK broken=0`); genuine reviewed screenshot capture/walkthrough remains operator-owned (`T043`, `T047`) |
| Spec 280 `T117/T118` & Spec 292 `AC-8` | Every visible control registered and `UI-REFERENCE.md` drift-free | `Verify-UiReference.ps1` (`194/194`, `0` errors/`0` warnings) and `UiControlDocumentationTests` (`5/5` pass) |
| Release CI readiness (`wowviewer-build.yml` + `wowviewer-release.yml`) | All 10 CLI tools accounted for, cross-platform scripts POSIX-clean, `docs/releases/v0.7.0.md` ready | `TOOL_COUNT=10`, `WowViewer.slnx` + `WoWViewer.CrossPlatform.csproj` `0` errors, [`docs/releases/v0.7.0.md`](../../../docs/releases/v0.7.0.md) (`<!-- release: full -->`) |
