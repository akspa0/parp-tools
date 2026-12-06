# Weak-signal UI discoverability receipt (2026-12-06)

**Status: IMPLEMENTED, BUILD-VERIFIED. NOT RUNTIME- OR VISUAL-PROVEN.** Build success and a passing UI-registry check do not prove the button renders, is legible, or lands on the intended page in a live viewer. The operator owns live confirmation.

Operator report addressed: *"none of the weak signal stuff is in the ui, at all... the drop-down in the ui isn't fucking obvious enough for my eyes"*. The amplifier panel already existed at Archaeology page 0 ("Weak Signal & Stratigraphy") but was reachable only through the Archaeology icon plus a page dropdown. This slice adds a direct, explicitly labelled action-bar entry point. No amplifier behavior, preset, or restore logic was changed.

## Files changed

| File | Change |
|---|---|
| `wow-viewer/src/viewer/WoWViewer/Workbench/Services/UiManager/ViewerActionBarsService.cs` | +1 line in `DrawRightBar()` (now 275 lines): `DrawActionBarIcon("Weak Signal", "ActionWeakSignal", IconKind.Diagnostics, size, "Open Archaeology page 0: Weak Signal & Stratigraphy (amplifier, restore, Z range, auto-scale, factor presets)", () => _host.UiManager.OpenDestinationPage(WorkbenchTab.Archaeology, 0), dockOpen && destination == WorkbenchTab.Archaeology && _host.ActiveBottomTabIndex == 0);` placed immediately after the existing Archaeology icon. No new `IconKind` member, no new service, no new `WorldScene`/`ViewerApp` member. |
| `wow-viewer/eng/ui/ui-controls.json` | +1 registry entry: `id: "weak-signal-rail-icon"`, `label: "Weak Signal"`, `region: "Right action bar"`, `shortcut: null`, `help: "Open Archaeology page 0: Weak Signal & Stratigraphy (amplifier, restore, Z range, auto-scale, factor presets)"`, `visible: true`. Count 200 → 201. |
| `wow-viewer/docs/WoWViewer/UI-REFERENCE.md` | Regenerated with `Update-UiReference.ps1 -Write`. Header count 200 → 201; new row under `## Right action bar`. |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/weak-signal-ui-discoverability-receipt-2026-12-06.md` | This receipt. |

Pre-existing dirty `imgui.ini` files were left untouched. Nothing was staged or committed. No PM4 research file, perf instrumentation file, coverage-gap register, research manifest, or memory-bank `activeContext.md`/`progress.md` was edited.

## Commands and exit status

All commands run from `i:/parp/parp-tools` on 2026-12-06.

| Command | Exit status | Result |
|---|---|---|
| `pwsh -NoProfile -File wow-viewer/eng/ui/Update-UiReference.ps1 -Write` | **0** | `Wrote I:\parp\parp-tools\wow-viewer\docs\WoWViewer\UI-REFERENCE.md` |
| `pwsh -NoProfile -Command "$ErrorActionPreference='Stop'; $r = Get-Content -LiteralPath wow-viewer/eng/ui/ui-controls.json -Raw \| ConvertFrom-Json; $ids = @($r.controls \| ForEach-Object { $_.id }); $dup = @($ids \| Group-Object \| Where-Object { $_.Count -gt 1 }); Write-Output ('CONTROLS=' + $ids.Count); Write-Output ('DUP_IDS=' + $dup.Count); Write-Output ('WEAK_ID_MATCHES=' + @($r.controls \| Where-Object { $_.id -eq 'weak-signal-rail-icon' }).Count); Write-Output ('WEAK_LABEL_MATCHES=' + @($r.controls \| Where-Object { $_.label -eq 'Weak Signal' }).Count)"` | **0** | `CONTROLS=201`, `DUP_IDS=0`, `WEAK_ID_MATCHES=1`, `WEAK_LABEL_MATCHES=1` — JSON parses, new id and label are unique. |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | **0** | **0 Error(s)**, 252 Warning(s) (pre-existing NU1902 / CS / CA warnings plus two pre-existing `UI_REFERENCE_CHECK` warnings for the 100x and 192x preset labels). Full output artifact `cmd-1796599580876.txt`. |
| `pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1 -RepositoryRoot I:/parp/parp-tools` | **0** | `UI_REFERENCE_CHECK inventory_rows=210 distinct_labels=199 registry_entries=201` / `UI_REFERENCE_CHECK PASSED errors=0 warnings=2`. The two warnings are the pre-existing stale preset entries (100x, 192x), unrelated to this change. |

## Criterion → evidence table

| Criterion | Evidence |
|---|---|
| Obvious, direct entry point in `DrawRightBar()` | `ViewerActionBarsService.cs:89` — one-line `DrawActionBarIcon` call with explicit label `"Weak Signal"`, placed directly after the Archaeology icon at line 88. Uses the existing `SharedUiWidgets.IconButton` helper, so the label and help string appear in the hover tooltip. |
| One click opens the amplifier page | Click action is `() => _host.UiManager.OpenDestinationPage(WorkbenchTab.Archaeology, 0)`. `ViewerUiManager.cs:259` forwards to `Navigate(destination, page)`; `Navigate` (`ViewerUiManager.cs:126-141`) sets `ActiveBottomTabIndex = 0`, sets `ShowRightSidebar = true`, opens the right dock and saves layout. Archaeology page 0 is labelled "Weak Signal & Stratigraphy" by `WorkbenchNavigator`, where `ArchaeologyPanelService.Sidebars.cs:440-447` draws the amplifier. |
| Selected state reflects the target page | `dockOpen && destination == WorkbenchTab.Archaeology && _host.ActiveBottomTabIndex == 0` — the new icon highlights only when the right dock is on Archaeology page 0, so it does not double-highlight with the general Archaeology icon. |
| Scanner-compatible source | One call per line, first argument is a single string literal, so `Get-UiControlInventory.ps1` extracts the label `Weak Signal` (confirmed by `inventory_rows=210 distinct_labels=199` and the absence of a "no registry entry" failure). |
| Registered in the UI inventory | `ui-controls.json` entry `weak-signal-rail-icon`, `visible: true`, region `Right action bar`; JSON parses, `DUP_IDS=0`, exactly one id and one label match. |
| Generated reference regenerated | `UI-REFERENCE.md:6` reads `Controls documented: **201**`; `UI-REFERENCE.md:216` contains `\| Weak Signal \| - \| Open Archaeology page 0: Weak Signal & Stratigraphy (amplifier, restore, Z range, auto-scale, factor presets) \|`. |
| Help names the exact landing page | Both the source tooltip and the registry help string name "Archaeology page 0: Weak Signal & Stratigraphy". |
| No amplifier behavior change | Diff touches only the action-bar draw call, one JSON registry entry and the generated reference. No preset, Z-range, auto-scale or restore code was modified. |
| Hard rules respected | No new `WorldScene`/`ViewerApp` member; `ViewerActionBarsService.cs` remains far below 2,000 lines; `SharedUiWidgets.IconButton` is the existing shared widget; new control registered. |
| Build clean | `dotnet build wow-viewer/WowViewer.slnx -c Debug` → exit 0, 0 errors. |
| UI check clean | `Verify-UiReference.ps1` → `PASSED errors=0 warnings=2` (both warnings pre-existing). |

## Remaining gaps (operator-owned)

- **No runtime or visual proof.** The button's on-screen legibility, tooltip text and actual click-through to Archaeology page 0 must be confirmed live by the operator in the Viewer workbench (Perf panel open).
- The action-bar icon uses the existing `IconKind.Diagnostics` signal-strength glyph; no dedicated weak-signal glyph was added. The explicit label/tooltip is the discoverability mechanism.
- The two `UI_REFERENCE_CHECK` warnings for the 100x/192x preset labels predate this change and were deliberately left alone (out of scope).
