# Operator Proof Pack — PM4 Terrain, WL* Weld Editing, and Bounded `pm4 match` Smoke (2026-12-27)

**Status: PREPARED ONLY — operator-owned, not run.** No viewer launch, `pm4 match` execution, GPU job, MPQ harvest, or real-client proof was performed while authoring this pack. Every command below is PowerShell 7 compatible (`pwsh` 7.6.11 verified on this machine) and every CLI flag was verified against C# source, not guessed.

**Scope:** closes the pending proof items in [`activeContext.md`](../../../memory-bank/activeContext.md) §Gaps ("No live visual confirmation for PM4 Terrain, WL* weld editing, v0.7.0 UI refactor, or the 320–322 viewer smoke") and the Wayfinder T0 receipt's operator gap ("bounded real-tile `pm4 match` smoke with an approved client root, and upstream 48,999/48,999 M2 / 22,849/22,889 WMO corpus counts").

**Delegation note:** this single-file bounded pack was prepared in the primary context. For delegated follow-up work, pin `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort; if that OpenRouter model is unavailable, note the fallback (active harness model `tencent/hy4.1-flash`) in the handoff.

**Canonical corpus rule (binding):** all development-map probes use `wow-viewer/test_data/original_development` only. Never use loose `development` files inside a client root (`<client>\World\Maps\development` is a derived overlay), and never use `wow-viewer/test_data/development` as probe input — that tree is derived/generated and is used below only as a loose-map overlay/WDT carrier. Client roots are runtime configuration: set `$clientRoot` to an approved root under `H:\CLIENTS`; no machine-local client path is hardcoded into source.

---

## 0. Prerequisites and on-disk existence check (verified 2026-12-27)

All paths are relative to `I:\parp\parp-tools` unless absolute. Labels: **PRESENT** = verified on disk; **OPERATOR-SUPPLIED** = absent or must be chosen/created by the operator.

| Path | Status | Notes |
|---|---|---|
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj` | PRESENT | Inspect CLI project |
| `wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj` | PRESENT | Viewer project |
| `wow-viewer/libs/wowdev/wow-listfile/listfile.txt` | PRESENT | Default listfile; passed explicitly below |
| `wow-viewer/test_data/original_development/World/Maps/development/development_32_23.pm4` | PRESENT | 578,472 bytes; T0 smoke tile |
| `wow-viewer/test_data/original_development/World/Maps/development/development_32_23_obj0.adt` | PRESENT | 98,844 bytes; T0 smoke placements |
| `wow-viewer/test_data/original_development/World/Maps/development/development_32_23.adt`, `development_32_23_tex0.adt` | PRESENT | Companion root + texture ADTs |
| `wow-viewer/test_data/original_development/World/Maps/development/development_14_50.pm4`, `development_14_50.adt` | PRESENT | PM4 Terrain relief tile → viewer tile `(50,14)` |
| `wow-viewer/test_data/original_development/World/Maps/development/development.wdt`, `development.wdl` | PRESENT | Canonical WDT/WDL |
| `wow-viewer/test_data/original_development/World/Maps/development/development_13_50.pm4` | PRESENT | Runbook smoke tile |
| `wow-viewer/test_data/original_development/World/Maps/development/development_13_50.adt` | OPERATOR-SUPPLIED (absent) | Use `wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development/development_13_50.adt` (PRESENT) as base for `restore-unauthored` |
| `wow-viewer/test_data/development/World/Maps/development/development.wdt` | PRESENT | Derived overlay WDT carrier only |
| `wow-viewer/test_data/development/World/Textures/Minimap/development_13_50.png` | PRESENT | Runbook MCCV minimap |
| `wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development/development.wdt` | PRESENT | Runbook base WDT |
| `wow-viewer/test_data/original_development/World/Maps/development/*.wl*` | PRESENT | 70 files; `Test - DB Stream 01.wlw` (135,021 B, `*QIL` v1, 375 blocks), `Test - Thermal Pond .wlw` (64,821 B, 180 blocks), `Test - Venture Co - 01.wlw` (30,261 B, 84 blocks) |
| `wow-viewer/output/exports/development-rebuild/v317-lk-museum-smooth-merged/World/Maps/development/development_42_49.adt` | PRESENT | One of 4 ADTs with `MCLQ` for the WL* ΔZ inspector; `original_development` ADTs have 0 `MH2O`/`MCLQ` |
| `wow-viewer/output/exports/development-rebuild/v317-lk-museum-smooth-merged/` | PRESENT | 1,337 ADTs; candidate loose overlay for viewer smoke |
| `wow-viewer/eng/ui/Verify-UiReference.ps1` | PRESENT | UI registry check (source-level only) |
| `wow-viewer/specs/279-decode-pm4-format/evidence/` | PRESENT | Deliverable directory |
| `wow-viewer/output/datasets/pm4_object_association_ledger.json` | OPERATOR-SUPPLIED (absent; `output/datasets` absent) | Required by runbook `restore-unauthored`; tool consumes but does not create it |
| `wow-viewer/output/tmp/pm4-match-titi-32_23.json` | OPERATOR-SUPPLIED (expected output) | Created by §1 command |
| `wow-viewer/output/tmp/development-42_52-alpha-2026-12-18/rebuild-with-42_52/` | OPERATOR-SUPPLIED (absent) | Historical Epic 321 T014 diagnostic staging; see §2.4 |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md` | OPERATOR-SUPPLIED (expected output) | Operator visual signoff target |
| `H:\CLIENTS` | PRESENT | Approved local client library; `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft` and `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft` both present with `Data\` |

**Verified CLI flag sources:**
- `pm4 match`: [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs:2839) (`RunPm4Match`), help line [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs:11278), bootstrap [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs:5701), option parser [`Program.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Program.cs:5503), output/console behaviour [`Pm4MatchSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4MatchSupport.cs:192).
- Viewer startup: [`StartupAutomationService.cs`](../../../src/viewer/WoWViewer/Workbench/Services/StartupAutomation/StartupAutomationService.cs:222).
- WL* editor controls: [`WlOverlayWorkbench.cs`](../../../src/viewer/WoWViewer/Workbench/Services/Liquid/WlOverlayWorkbench.cs:33), [`WlEditService.cs`](../../../src/core/WowViewer.Core.Editor/Liquids/WlEditService.cs:94).
- PM4 Terrain controls: [`Pm4WorkbenchSidebarService.cs`](../../../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4WorkbenchSidebarService.cs:61), [`WorkbenchPanelsService.cs`](../../../src/viewer/WoWViewer/Workbench/Services/WorkbenchPanels/WorkbenchPanelsService.cs:85), [`Pm4TerrainOverlayRenderer.cs`](../../../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayRenderer.cs:59).

---

## 1. Bounded real-tile `pm4 match` smoke (Wayfinder T0)

### 1.1 Verified flags and semantics

From `RunPm4Match` (`Program.cs:2839–2927`) and the help line (`Program.cs:11278`):

```text
pm4 match --input <file.pm4> --archive-root <game|data dir> [--placements <tile_obj0.adt>]
          [--listfile <listfile.txt>] [--max-matches <n>] [--search-range <units>]
          [--output <report.json>] [--object-output-dir <directory>]
```

- `--input` / `-i` (required), `--archive-root` / `-r` (required; WMO/M2 assets are read from game archives), `--placements` / `-p` (alias `--adt-obj` / `-a`; optional only when the `_obj0.adt` companion can be derived from the PM4 filename — passed explicitly here).
- `--listfile` / `-l`, `--cache-key` / `-k`, `--cache-dir` (bootstrap options). `--listfile` is passed explicitly to avoid machine-dependent discovery. **Avoid short `-d`**: `RunPm4Match` binds `-d` to `--object-output-dir` while `TryBuildArchiveBootstrapOptions` binds `-d` to `--cache-dir`; use long names only.
- `--max-matches` / `-n` (default `8`, positive integer), `--search-range` / `-s` (default `128f`, positive number).
- `--output` / `-o` writes JSON and **returns before printing the console report** (`if (wroteArtifact) return;` at `Program.cs:2923`). Therefore the pack runs two invocations: one with `--output` for the machine-readable artifact, one without for the human-readable report (`PM4 object candidate search: matched=...`, `WMO: placements=... assetResolved=...`, `M2: placements=... assetResolved=...` from `Pm4MatchSupport.Print`).
- `GetOption` (`Program.cs:5503`) requires `--flag value` (space-separated), not `--flag=value`.
- `pm4 match` is a **nearby-candidate search within `--search-range` units**, not exact PM4-to-placement identity; `MPRR` is not on the matching path (see `Pm4MatchSupport.Run` notes, `Pm4MatchSupport.cs:153–161`).

### 1.2 Exact PowerShell 7 commands

Run from `I:\parp\parp-tools` in PowerShell 7. Set `$clientRoot` to the approved client root (the example below is the approved 3.3.5.12340 library root; 3.0.1.8303 is an alternative approved root — record the exact root and build fingerprint in the receipt).

```powershell
$Repo = 'I:\parp\parp-tools'
$InspectProject = Join-Path $Repo 'wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj'
$CorpusMapDir = Join-Path $Repo 'wow-viewer/test_data/original_development/World/Maps/development'
$Pm4Input = Join-Path $CorpusMapDir 'development_32_23.pm4'
$Placements = Join-Path $CorpusMapDir 'development_32_23_obj0.adt'
$Listfile = Join-Path $Repo 'wow-viewer/libs/wowdev/wow-listfile/listfile.txt'
$MatchJson = Join-Path $Repo 'wow-viewer/output/tmp/pm4-match-titi-32_23.json'

# Set to the approved client root; never hardcode client paths into source.
$clientRoot = 'H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft'

$Required = @($InspectProject, $Pm4Input, $Placements, $Listfile, $clientRoot, (Join-Path $clientRoot 'Data'))
$Missing = @($Required | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($Missing.Count -gt 0) { throw "Missing required inputs:`n$($Missing -join "`n")" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $MatchJson) | Out-Null

# Pass 1: machine-readable JSON artifact.
dotnet run --project $InspectProject -c Debug -- `
  pm4 match `
  --input $Pm4Input `
  --placements $Placements `
  --archive-root $clientRoot `
  --listfile $Listfile `
  --max-matches 8 `
  --search-range 128 `
  --output $MatchJson
if ($LASTEXITCODE -ne 0) { throw "pm4 match (JSON) failed with exit code $LASTEXITCODE" }

$Match = Get-Content -LiteralPath $MatchJson -Raw | ConvertFrom-Json
[pscustomobject]@{
  Tile = "$($Match.TileX)_$($Match.TileY)"
  Pm4ObjectCount = $Match.Pm4ObjectCount
  WmoPlacementCount = $Match.WmoPlacementCount
  M2PlacementCount = $Match.M2PlacementCount
  WmoAssetResolved = @($Match.WmoPlacements | Where-Object AssetResolved).Count
  M2AssetResolved = @($Match.M2Placements | Where-Object AssetResolved).Count
  Pm4ObjectsWithCandidates = @($Match.Pm4ObjectMatches | Where-Object NearbyCandidateCount -gt 0).Count
  ArchiveRoot = $Match.ArchiveRoot
} | Format-List

# Pass 2: human-readable console report (omitting --output triggers Pm4MatchSupport.Print).
dotnet run --project $InspectProject -c Debug -- `
  pm4 match `
  --input $Pm4Input `
  --placements $Placements `
  --archive-root $clientRoot `
  --listfile $Listfile `
  --max-matches 8 `
  --search-range 128
if ($LASTEXITCODE -ne 0) { throw "pm4 match (console report) failed with exit code $LASTEXITCODE" }
```

**Expected evidence:** exit code `0` on both passes; JSON `Tile = 32_23`, non-zero `Pm4ObjectCount`, `WmoPlacementCount`, `M2PlacementCount`; `WmoAssetResolved > 0` and/or `M2AssetResolved > 0` (proves real MPQ asset reads through `ArchiveVirtualFileReader` and `Pm4TitiPlacementAdapter` on the wired matching path); console `PM4 object candidate search: matched=<n>/<Pm4ObjectCount> withinRange=128.0` plus `WMO:` / `M2:` lines. If `assetResolved=0` on both buckets, the client root/build does not contain the referenced models — record the exact root/build and retry with the other approved root before claiming a pass. Optional `--object-output-dir <dir>` emits per-object JSON artifacts (`tile_32_23_manifest.json` + one file per PM4 object) but is not required for the bounded smoke.

---

## 2. Exact viewer click-through steps

### 2.0 Launch and shell smoke (v0.7.0 UI refactor + 320–322 base)

Verified viewer flags from `StartupAutomationService.cs:222–297`: `--game-path`, `--build`, `--listfile`, `--loose-map-overlay`, `--world`, `--capture-shot`, `--capture-output`, `--capture-after-frames`, `--capture-with-ui`, `--capture-no-ui`, `--exit-after-capture`, `--verbose`, `--full-load`, `--partial-load`.

```powershell
$Repo = 'I:\parp\parp-tools'
$ViewerProject = Join-Path $Repo 'wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj'
$clientRoot = 'H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft'
$OverlayRoot = Join-Path $Repo 'wow-viewer/output/exports/development-rebuild/v317-lk-museum-smooth-merged'
$WorldPath = 'World\Maps\development\development.wdt'
$CaptureDir = Join-Path $Repo 'wow-viewer/output/tmp/operator-proof-2026-12-27'

$Required = @($ViewerProject, $clientRoot, (Join-Path $clientRoot 'Data'), $OverlayRoot, (Join-Path $OverlayRoot $WorldPath))
$Missing = @($Required | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($Missing.Count -gt 0) { throw "Missing required inputs:`n$($Missing -join "`n")" }
New-Item -ItemType Directory -Force -Path $CaptureDir | Out-Null

dotnet run --project $ViewerProject -c Debug -- `
  --game-path $clientRoot `
  --build "3.3.5.12340" `
  --loose-map-overlay $OverlayRoot `
  --world $WorldPath `
  --verbose
```

Shell checks (v0.7.0 scene-first dual-dock shell, [`USERGUIDE.md`](../../../docs/WoWViewer/USERGUIDE.md) §3):
1. 3D viewport fills the window behind compact anchored icon rails; top menu `File / View / Help`; bottom toolbar (`Water / Ocean / Magma / Slime`, `Doodads`, `WMOs`, `Terrain`, `PM4`, `Tile / Chunk / Cell`, `Mute`, `Layers`, opacity sliders); status bar shows local/WoW coords, tile, facing, area, pending, FPS.
2. `[` toggles left action rail; `]` toggles right action rail; `I` toggles Inspector; `P` toggles PM4 workbench; `M` toggles fullscreen minimap; `Tab` hides/shows UI chrome; `F1` opens Keyboard Shortcuts; `Help > UI Reference` opens the searchable control list.
3. `View > Workspaces` switches Viewer / Editor / Archaeology; `View > Reset Layout Only`, `Reset Text Size Only`, `Reset Layout and Text Size` preserve the loaded client/map.
4. Optional screenshot evidence (verified flags): add `` `--capture-shot "v070-shell" `--capture-output $CaptureDir `--capture-after-frames 60 `--capture-with-ui `` to the launch command; add `--exit-after-capture` only for an automated single-shot capture (not for interactive click-through).

### 2.1 PM4 Terrain visual confirmation (Spec 304 T073, Phase 4E)

**Specific tile:** `development_14_50.pm4` → **viewer tile `(50,14)`** (PM4 filenames are `development_<y>_<x>.pm4`; viewer coordinates are `(x,y)`). Headless receipt [`phase4e-independent-terrain-receipt.md`](../../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-independent-terrain-receipt.md) measured 37,120 vertices / 65,536 triangles / 262,144 classification samples and Z spanning −66.47 to 4.50 yd on this tile.

Stage a minimal canonical-corpus overlay (no client-root loose files) and launch:

```powershell
$Repo = 'I:\parp\parp-tools'
$ViewerProject = Join-Path $Repo 'wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj'
$CorpusMapDir = Join-Path $Repo 'wow-viewer/test_data/original_development/World/Maps/development'
$StageRoot = Join-Path $Repo 'wow-viewer/output/tmp/operator-proof-2026-12-27/pm4-terrain-stage'
$StageMapDir = Join-Path $StageRoot 'World/Maps/development'
$clientRoot = 'H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft'

$StageInputs = @(
  (Join-Path $CorpusMapDir 'development.wdt'),
  (Join-Path $CorpusMapDir 'development.wdl'),
  (Join-Path $CorpusMapDir 'development_14_50.pm4'),
  (Join-Path $CorpusMapDir 'development_14_50.adt'),
  $ViewerProject,
  $clientRoot
)
$Missing = @($StageInputs | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($Missing.Count -gt 0) { throw "Missing required inputs:`n$($Missing -join "`n")" }
New-Item -ItemType Directory -Force -Path $StageMapDir | Out-Null
Copy-Item -LiteralPath (Join-Path $CorpusMapDir 'development.wdt') -Destination $StageMapDir -Force
Copy-Item -LiteralPath (Join-Path $CorpusMapDir 'development.wdl') -Destination $StageMapDir -Force
Copy-Item -LiteralPath (Join-Path $CorpusMapDir 'development_14_50.pm4') -Destination $StageMapDir -Force
Copy-Item -LiteralPath (Join-Path $CorpusMapDir 'development_14_50.adt') -Destination $StageMapDir -Force

dotnet run --project $ViewerProject -c Debug -- `
  --game-path $clientRoot `
  --build "3.3.5.12340" `
  --loose-map-overlay $StageRoot `
  --world "World\Maps\development\development.wdt" `
  --verbose
```

Click-through:
1. Navigate to viewer tile `(50,14)` (status bar tile readout; minimap triple-click teleport or `W/A/S/D` + `Q/E` + right-mouse look).
2. Press `P` (or right action rail > **PM4**) to open the PM4 workbench. Enable master **PM4 Overlay** (bottom toolbar `PM4` or `PM4 Overlay` checkbox in `Display & Geometry Layers`). Under **PM4 Layers > Display & Geometry Layers**, enable **PM4 Terrain**; turn **off** **PM4 Objects**, **PM4 Bounds**, and **PM4 Object Z Bounds** (debug bounds).
3. **Expected visual outcome:** an MPRR-classified terrain surface following the ADT relief of `development_14_50.adt` is visible in the 3D viewport even with PM4 Objects and debug bounds off (the Phase 4E fix moved the terrain draw outside the debug-bounds gate). No PM4 object hulls or bounding boxes appear.
4. Toggle **PM4 X-Ray** (`Display & Geometry Layers`): with X-Ray off the surface is depth-tested against terrain with a small polygon offset; with X-Ray on it draws on top (visible through terrain). Move the camera several tiles away and back: the 3×3 camera window reloads and the overlay returns.
5. Re-enable **PM4 Objects**; toggle **PM4 Terrain** and **PM4 Objects** in isolation, then turn master **PM4 Overlay** off — both layers must be gated by the master toggle. Repeat the hitch route with PM4 Objects enabled and with PM4 Terrain alone; record visual result and frame timing (status-bar FPS hover tooltip / Diagnostics > Performance) in [`final-receipt.md`](../../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md).

### 2.2 WL* weld editing (Spec 304 T042, Phase 3)

**Specific file:** `wow-viewer/test_data/original_development/World/Maps/development/Test - DB Stream 01.wlw` (PRESENT; 135,021 bytes, `*QIL` v1, 375 blocks). Companion ADT for the ΔZ inspector: `wow-viewer/output/exports/development-rebuild/v317-lk-museum-smooth-merged/World/Maps/development/development_42_49.adt` (PRESENT; contains `MCLQ` — note `original_development` root ADTs contain 0 `MH2O`/`MCLQ`, so a baked-liquid ADT from the merged export or an approved client dataset is required for the ΔZ readout).

Launch the viewer as in §2.0 (or §2.1 overlay), then:
1. Press `I` (Inspector) → **Scene Investigation** → **WL\* Overlay & Weld Editor** ([`WlOverlayWorkbench.cs`](../../../src/viewer/WoWViewer/Workbench/Services/Liquid/WlOverlayWorkbench.cs:33)).
2. **WL\* Source:** paste the full path to `Test - DB Stream 01.wlw`, click **Load**. Expected status: `Loaded 375 block(s) from Test - DB Stream 01.wlw`; readouts `Format WLW v1`, `Blocks 375`, `Liquid StillWater` (or the resolved family).
3. **Display & Coordinates:** default `WoW world aligned` (`(MapOrigin - v.Y, MapOrigin - v.X, v.Z)`). Cycle **Display mode** through `Raw project planes` → `Skirt dimmed` → `Clipped above terrain`; expect non-destructive geometry change (skirts lifted to terrain, fully submerged triangles dropped) and status `Display mode: ... (reload WL bodies to rebuild geometry)`. Confirm liquid basins align with baked `MH2O`/`MCLQ` heights (open-water `WL* Z ≈ MH2O Z` within `< 0.01` yd per [`wl-draft.md`](../../../docs/wowdev-wiki/wl-draft.md) §4.2). If the host terrain height sampler is unavailable, skirt modes fall back to raw project planes — record that honestly rather than claiming a pass.
4. **Blocks & Weld Seams:** select two adjacent blocks sharing an axial edge (slots `12..15` = S/E/N/W per `Exp W1`). Use the **Weld seams** count and seam lines (`#block slot -> #neighbor sub @ (x,y,z)`) to identify a welded pair.
5. **Weld / Unweld & Height:**
   - Click **Weld selected** → expect `Welded <N> edge pair(s)` with `N ≥ 1` and an increased weld-seam count (reciprocal `Data[0..63]` links written, shared edge vertices snapped).
   - Click **Unweld selected** → expect `Cleared <N> weld link(s)` and seam count drops.
   - Click **Undo** → `Undid last edit.`; **Redo** → `Redid last edit.`
   - Set **Target Z** to current block Z + `1.00`, keep **Propagate across welded links** checked, click **Apply Z to first selected block** → `Updated Z on <N> block(s)` with `N ≥ 2` when welded; **Undo** restores the original Z.
6. **ADT MH2O / MCLQ Height Delta** (collapsed by default): paste the companion ADT path above, click **Read** → `Read <N> liquid chunk(s) from development_42_49.adt`, `ADT liquid chunks`, `ADT mean liquid Z`, and `WL* - ADT ΔZ` readouts.
7. **Save path:** set to a copy under `wow-viewer/output/tmp/operator-proof-2026-12-27/Test - DB Stream 01.wlw` (never overwrite the source corpus), click **Save** → `Saved WL* document to ...`; reload the saved copy and confirm block count and edited Z persist (`WlFileWriter` binary round-trip). Record the visual and interactive verdict in [`final-receipt.md`](../../304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md) (T042).

### 2.3 320–322 viewer smoke items still lacking live confirmation

| Item | Exact viewer check | Evidence destination |
|---|---|---|
| **Epic 320 T013** (archive layer consolidation) | Launch with `--game-path $clientRoot --build "3.3.5.12340" --world "World\Maps\Azeroth\Azeroth.wdt"` (or 3.0.1.8303 `Northrend`); confirm terrain, textures, WMO/M2, minimap and DBC-driven UI render identically to the pre-consolidation baseline (T011 byte-equality 1/1 already passed on 3.0.1.8303). | `wow-viewer/specs/320-epic-archive-layer-consolidation/evidence/viewer-smoke.md` |
| **Epic 321 T014** (native client signal path) | Historical diagnostic-control smoke on `wow-viewer/output/tmp/development-42_52-alpha-2026-12-18/rebuild-with-42_52/` (**absent — operator-supplied/regenerate**): load as `--loose-map-overlay`, check placement, textures, object bounds, and transition to the authored neighbor. Note the 2026-12-18 correction: Museum covers all 159 rebuild-uncovered slots, so **no donor-replacement target exists**; this is a diagnostic control only. | `wow-viewer/specs/321-epic-native-client-signal-path/evidence/viewer-smoke.md` |
| **Epic 322 T014** (ADT writer consolidation) | Load the byte-preserving writer outputs (T012 byte-equality 6/6, T013 `adt validate` 1,225/1,225 on `original_development`) via `--loose-map-overlay` on a staged root containing `development.wdt` + validated ADTs; confirm identical rendering to the base tiles. | `wow-viewer/specs/322-epic-adt-writer-consolidation/evidence/viewer-smoke.md` |

### 2.4 Optional runbook `restore-unauthored` smoke (v0.7.3, if ledger supplied)

The runbook [`development-map-restoration.md`](../../../docs/WoWViewer/development-map-restoration.md) requires `wow-viewer/output/datasets/pm4_object_association_ledger.json` (**absent — operator-supplied**). If supplied, the exact single-tile smoke is:

```powershell
$Repo = (Get-Location).Path
$InspectProject = Join-Path $Repo 'wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj'
$MuseumRoot = Join-Path $Repo 'wow-viewer/test_data/WoWMuseum/335-dev'
$BaseMapDir = Join-Path $MuseumRoot 'World/Maps/development'
$Pm4MapDir = Join-Path $Repo 'wow-viewer/test_data/original_development/World/Maps/development'
$MinimapDir = Join-Path $Repo 'wow-viewer/test_data/development/World/Textures/Minimap'
$LedgerPath = Join-Path $Repo 'wow-viewer/output/datasets/pm4_object_association_ledger.json'
$RequiredPaths = @($InspectProject, (Join-Path $BaseMapDir 'development.wdt'), (Join-Path $BaseMapDir 'development_13_50.adt'), (Join-Path $Pm4MapDir 'development_13_50.pm4'), (Join-Path $MinimapDir 'development_13_50.png'), $LedgerPath)
$Missing = @($RequiredPaths | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($Missing.Count -gt 0) { throw "Missing required inputs:`n$($Missing -join "`n")" }
$RunRoot = Join-Path $Repo ("wow-viewer/output/development-restoration/runs/" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$SmokeRoot = Join-Path $RunRoot 'smoke'
$SmokeMapDir = Join-Path $SmokeRoot 'World/Maps/development'
$SmokeSummary = Join-Path $SmokeRoot 'restoration_summary.json'

dotnet run --project $InspectProject -c Debug -- `
  restore-unauthored `
  --base $BaseMapDir `
  --pm4 $Pm4MapDir `
  --minimap $MinimapDir `
  --ledger $LedgerPath `
  --output $SmokeMapDir `
  --tiles "13_50" `
  --json $SmokeSummary
if ($LASTEXITCODE -ne 0) { throw "restore-unauthored failed with exit code $LASTEXITCODE" }
$SmokeResult = Get-Content -LiteralPath $SmokeSummary -Raw | ConvertFrom-Json
if ($SmokeResult.RoundTripFailed -ne 0 -or $SmokeResult.RoundTripPassed -ne 1) { throw "Smoke tile did not pass its round-trip check." }
```

Then launch with `--game-path $MuseumRoot --build "3.3.5.12340" --loose-map-overlay $SmokeRoot --world "World\Maps\development\development.wdt"` and inspect tile `(50,13)` for the restored Tauren settlement placements. **Never set `--output` to an input directory.**

---

## 3. Criterion → evidence table (§9.2 mapping)

| Pending proof / criterion | Exact command or visual check producing §9.2 evidence | Required evidence artifact | Status |
|---|---|---|---|
| Wayfinder T0 — bounded real-tile `pm4 match` smoke on wired `Pm4TitiPlacementAdapter` | §1.2 two-pass `pm4 match` on `development_32_23.pm4` + `development_32_23_obj0.adt` with approved `$clientRoot`; exit `0`, JSON counts, `assetResolved > 0`, console `matched=<n>/<Pm4ObjectCount>` | `wow-viewer/output/tmp/pm4-match-titi-32_23.json` + console transcript + exact client root/build fingerprint in a dated receipt under `specs/325-development-map-terrain-lane/evidence/` | **OPERATOR-OWNED, NOT RUN** |
| Wayfinder T0 — upstream corpus counts **48,999/48,999** tilted M2 corners and **22,849/22,889** WMO vertices | **Not reproducible from this repository alone** — requires Titi's PM4 generator and the upstream model files; no command in this pack produces these counts | Operator-supplied upstream generator output + model corpus; record delta vs local 6,174/6,174 bit-exact unit sweep | **OPERATOR-OWNED, NOT RUN (external assets required)** |
| Spec 304 T073 — PM4 Terrain live visual + frame timing | §2.1 click-through at viewer tile `(50,14)` with `PM4 Terrain` on, `PM4 Objects`/`PM4 Bounds`/`PM4 Object Z Bounds` off, `PM4 X-Ray` toggle, away-and-back travel, isolated layer toggles, master toggle off, hitch route timing | `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md` (screenshots + frame timing) | **OPERATOR-OWNED, NOT RUN** |
| Spec 304 T042 — WL* weld editing live visual | §2.2 click-through on `Test - DB Stream 01.wlw`: Load (375 blocks), display modes, Weld/Unweld/Undo/Redo, propagated Z edit, ADT ΔZ read, save-to-copy + reload | `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/final-receipt.md` (status strings + screenshots + saved copy hash) | **OPERATOR-OWNED, NOT RUN** |
| v0.7.0 UI refactor (Spec 283 / USERGUIDE §3) | §2.0 shell checks: dual-dock scene-first layout, `[`/`]`/`I`/`P`/`M`/`Tab`/`F1`, `View > Workspaces`, layout/text-size resets; `pwsh -NoProfile -File wow-viewer/eng/ui/Verify-UiReference.ps1` is source-level only | Operator screenshot + verdict in `specs/283-v070-ui-presets-and-explore/evidence/` | **OPERATOR-OWNED, NOT RUN** |
| Epic 320 T013 — archive layer viewer smoke | §2.3 row 1: real MPQ map load and visual parity check | `specs/320-epic-archive-layer-consolidation/evidence/viewer-smoke.md` | **OPERATOR-OWNED, NOT RUN** |
| Epic 321 T014 — native client signal path viewer smoke | §2.3 row 2: staged `42_52` diagnostic overlay (absent; operator-supplied) | `specs/321-epic-native-client-signal-path/evidence/viewer-smoke.md` | **OPERATOR-OWNED, NOT RUN** |
| Epic 322 T014 — ADT writer viewer smoke | §2.3 row 3: byte-preserving outputs loaded as loose overlay | `specs/322-epic-adt-writer-consolidation/evidence/viewer-smoke.md` | **OPERATOR-OWNED, NOT RUN** |
| v0.7.3 `restore-unauthored` smoke (conditional) | §2.4 single-tile `13_50` run; requires operator-supplied `pm4_object_association_ledger.json` | `restoration_summary.json` (`RoundTripPassed=1`, `RoundTripFailed=0`) + viewer screenshot | **OPERATOR-OWNED, NOT RUN (ledger absent)** |

**Proof boundary:** compilation, unit tests, source inspection, and this command pack establish **no** runtime, visual, FPS, audio, GPU, or real-client behaviour. Every row above stays unchecked until the operator executes the exact command/click-through and records real output (files changed, exact commands + exit status, criterion→evidence with real output) per AGENTS.md §9.2. No viewer, `pm4 match`, GPU job, MPQ harvest, or real-client proof was run in preparing this pack; no code, spec, memory bank, or `STATUS.md` outside this single deliverable file was edited.
