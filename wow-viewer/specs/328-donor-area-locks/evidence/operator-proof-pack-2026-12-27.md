# Spec 328 Operator Proof Pack — 2026-12-27

**Status**: prepared, **operator-owned, not run**. This pack contains exact PowerShell 7 commands and a viewer click-through for the four pending §9.2 proof gaps recorded in [`implementation-receipt-2026-12-25.md`](wow-viewer/specs/328-donor-area-locks/evidence/implementation-receipt-2026-12-25.md:40). No viewer launch, `build-map`, full-map build, or release push was executed while producing this pack.

**Authority checked**: [`quickstart.md`](wow-viewer/specs/328-donor-area-locks/quickstart.md:1), [`spec.md`](wow-viewer/specs/328-donor-area-locks/spec.md:1), [`AMENDMENT-2026-12-26.md`](wow-viewer/specs/328-donor-area-locks/AMENDMENT-2026-12-26.md:1), [`tasks.md`](wow-viewer/specs/328-donor-area-locks/tasks.md:1), [`contracts/donor-lock-manifest.md`](wow-viewer/specs/328-donor-area-locks/contracts/donor-lock-manifest.md:1), [`wow-viewer/AGENTS.md`](wow-viewer/AGENTS.md:1), [`Program.cs`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:561), [`MapBuilderCommand.cs`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs:720), [`DonorLockApplicationService.cs`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/DonorLockApplicationService.cs:345), [`CartographyDonorLockExportService.cs`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs:93), [`ArchaeologyPanelService.PhaseLayers.cs`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:919), [`CartographyProjectStore.cs`](wow-viewer/src/viewer/WoWViewer/Terrain/CartographyProjectStore.cs:10).

**Delegation note**: default delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort was not available in this session; this bounded single-file documentation task ran on fallback `tencent/hy4.1-flash` in the primary context (no long-horizon implementation or research delegated).

---

## 0. Shared PowerShell 7 setup and prerequisite audit

Run this block once in a **PowerShell 7 (`pwsh`)** session before Steps 1–4. `$clientRoot` is runtime configuration — set it to your approved local client library; it is never hardcoded into source. `build-map` has **no `--client-root` flag** ([`Program.cs:561`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:561)); donor client roots are read at runtime from the donor match manifest's `ClientRoot` fields ([`DonorLockApplicationService.cs:778`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/DonorLockApplicationService.cs:778)). `$clientRoot` / `$client053` / `$client335` below are used to verify that the approved roots referenced by the existing donor manifest are present on this machine, and to open the client in the viewer.

```powershell
$repoRoot       = 'I:\parp\parp-tools'
Set-Location -LiteralPath $repoRoot

# Approved client library root (runtime config; change if your approved root differs)
$clientRoot     = 'H:\CLIENTS'
$client053      = Join-Path $clientRoot 'Vanilla\0.x\0_5_3_3368\World of Warcraft'
$client335      = Join-Path $clientRoot 'WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft'

$viewerProj     = Join-Path $repoRoot 'wow-viewer\src\viewer\WoWViewer\WoWViewer.csproj'
$minimapLabProj = Join-Path $repoRoot 'wow-viewer\tools\minimap-lab\WowViewer.Tool.MinimapLab\WowViewer.Tool.MinimapLab.csproj'

$predDir        = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-pred-stage3c-v2b-clean'
$guideMapDir    = Join-Path $repoRoot 'wow-viewer\test_data\original_development\World\Maps\development'
$minimapDir     = Join-Path $repoRoot 'wow-viewer\test_data\original_development\World\Textures\Minimap'
$donorManifest  = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-donors-guarded.json'
$pm4Placements  = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-pm4-placements.json'

# Viewer exe-relative output (Debug net10.0-windows build)
$viewerOutput   = Join-Path $repoRoot 'wow-viewer\src\viewer\WoWViewer\bin\Debug\net10.0-windows\output'
$layerProject   = Join-Path $viewerOutput 'projects\cartography\development.layers.json'
$lockManifest   = Join-Path $viewerOutput 'development.donor-locks.json'

$proofDir       = Join-Path $repoRoot 'wow-viewer\specs\328-donor-area-locks\evidence'
$runA           = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\spec328-lock-proof-runA-2026-12-27'
$runB           = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\spec328-lock-proof-runB-2026-12-27'
$guideReportA   = Join-Path $runA 'guide-report.json'
$guideReportB   = Join-Path $runB 'guide-report.json'
$logA           = Join-Path $proofDir 'build-map-lock-proof-runA-2026-12-27.log'
$logB           = Join-Path $proofDir 'build-map-lock-proof-runB-2026-12-27.log'
```

Preflight existence check (read-only):

```powershell
$required = [ordered]@{
    'approved client root'    = $clientRoot
    'Alpha 0.5.3 client root' = $client053
    'LK 3.3.5 client root'    = $client335
    'viewer project'          = $viewerProj
    'MinimapLab project'      = $minimapLabProj
    'pred-dir'                = $predDir
    'pred tile folder'        = Join-Path $predDir 'development'
    'authentic guide map dir' = $guideMapDir
    'authentic minimap dir'   = $minimapDir
    'donor match manifest'    = $donorManifest
    'PM4 placements manifest' = $pm4Placements
    'saved layer project'     = $layerProject
    'exported lock manifest'  = $lockManifest
}
foreach ($entry in $required.GetEnumerator()) {
    $state = if (Test-Path -LiteralPath $entry.Value) { 'PRESENT' } else { 'MISSING' }
    '{0,-26} {1,-7} {2}' -f $entry.Key, $state, $entry.Value
}
```

### Prerequisite audit (verified 2026-12-27, read-only)

| Placeholder / path | Status | Notes |
|---|---|---|
| `$clientRoot` = `H:\CLIENTS` | **PRESENT** | Approved local library; runtime config only. |
| `$client053` = `H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft` | **PRESENT** | Referenced by `dev-donors-guarded.json` `ClientRoot` entries. |
| `$client335` = `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft` | **PRESENT** | Referenced by `dev-donors-guarded.json` `ClientRoot` entries. |
| `$viewerProj` = `wow-viewer/src/viewer/WoWViewer/WoWViewer.csproj` | **PRESENT** | Launch source for Step 1. |
| `$minimapLabProj` = `wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj` | **PRESENT** | CLI project for Steps 2–3. |
| `$predDir` = `wow-viewer/output/minimap-lab/dev-pred-stage3c-v2b-clean` | **PRESENT** | 1,890 `development\XX_YY` factor folders (each with `h_mcvt_pred.npy`, `n_mcnr_pred.npy`, `a_albedo_pred.png`, `meta.json`, WDL inner/outer `.npy`); `stage3c_infer_summary.json` at root. |
| `$guideMapDir` = `wow-viewer/test_data/original_development/World/Maps/development` | **PRESENT** | Canonical authentic corpus: 1,225 `.adt`, 616 `.pm4`, `development.wdl`. |
| `$minimapDir` = `wow-viewer/test_data/original_development/World/Textures/Minimap` | **PRESENT** | Authentic minimaps. |
| `$donorManifest` = `wow-viewer/output/minimap-lab/dev-donors-guarded.json` | **PRESENT** | v2 donor match manifest (`TargetTileCount: 1531`, `DonorPoolCount: 8368`), used by prior `dev-map-guarded-v2` build. |
| `$pm4Placements` = `wow-viewer/output/minimap-lab/dev-pm4-placements.json` | **PRESENT** | 546 PM4 placement entries. |
| `$layerProject` = `wow-viewer/src/viewer/WoWViewer/bin/Debug/net10.0-windows/output/projects/cartography/development.layers.json` | **PRESENT** | Saved Cartography project, **0 `"Locked": true` placements** — operator must author locks. |
| `$lockManifest` = `wow-viewer/src/viewer/WoWViewer/bin/Debug/net10.0-windows/output/development.donor-locks.json` | **PRESENT but EMPTY** | `schema_version: 1`, `map_name: "development"`, `locks: []` — operator must produce a non-empty manifest in Step 1. (`Azeroth.donor-locks.json` is also present with `locks: []`.) |
| `$runA`, `$runB`, `$logA`, `$logB`, `$guideReportA`, `$guideReportB` | **OPERATOR-SUPPLIED (to be produced)** | Output roots and logs for the two runs; all under `wow-viewer/output/` and this spec's `evidence/` directory. |

**Bounding note**: `build-map` has no `--tiles` subset flag ([`Program.cs:561`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:561)–[`596`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:596)). The run is bounded by (a) the fixed existing factor pred-dir and authentic guide dir, (b) a small operator-authored lock set (1–3 locked placements), and (c) optionally the real `--pred-tiles-only` flag ([`Program.cs:576`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:576)) to skip guide-only tiles if a smaller output is wanted. Do not add `--tiles` to `build-map`; it is only parsed by `export-factors`.

---

## 1. Viewer click-through: `Export Locked Donors` and visual acceptance

**Where the button lives** (verified in code):
- Open the **Archaeology** workbench (action bar `Archaeology`) → page **`Cartography`** → **`Layer Stack`** section (open by default) → **`Layer project`** row. The three buttons on that row are `Save project`, `Load project`, **`Export Locked Donors`** ([`ArchaeologyPanelService.PhaseLayers.cs:919`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:919)–[`970`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:970)). The same stack is also reachable from the **Reconstruction** panel (`DrawMapLayersContent`, [`WorkbenchPanelsService.cs:116`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/WorkbenchPanels/WorkbenchPanelsService.cs:116)).
- Tooltip on hover: `Exports locked, included placements from enabled layers of the saved layer project as a versioned donor lock manifest (v1) under the viewer output folder.`

**Quickstart vs code discrepancies (code is authority)**:
- [`quickstart.md:7`](wow-viewer/specs/328-donor-area-locks/quickstart.md:7) says `Save Layers`; the actual button label is **`Save project`** ([`ArchaeologyPanelService.PhaseLayers.cs:920`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:920)).
- [`quickstart.md:8`](wow-viewer/specs/328-donor-area-locks/quickstart.md:8) says "choose the output path"; the button opens **no file dialog**. It writes deterministically to `<viewer exe dir>\output\<sanitized map name>.donor-locks.json` via `DefaultOutputPath` ([`CartographyDonorLockExportService.cs:26`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs:26)–[`30`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs:30), [`109`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs:109)). For the `development` map in the Debug `net10.0-windows` build, that is `$lockManifest`.

**Exact click-through**:

1. Launch the viewer (operator-owned; not run in this pack):
   ```powershell
   dotnet run --project $viewerProj -c Debug
   ```
   Open the approved client via **File > Open Game Folder (MPQ)...** using `$client053` (or the approved root matching the donor layer you intend to lock), and load the `development` map. If using the existing saved stack, it auto-loads on map load ([`CartographyProjectStore.cs:6`](wow-viewer/src/viewer/WoWViewer/Terrain/CartographyProjectStore.cs:6)).
2. In **Archaeology > Cartography > Layer Stack**, add a donor map layer (**Add Phase Map** section) or select an existing enabled layer. Use the fullscreen minimap **Donor Tile Placer** (shortcut `T`, [`MinimapAndStatusService.MinimapAndStatus.cs:711`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/MinimapStatus/MinimapAndStatusService.MinimapAndStatus.cs:711)) or **Donor Tile Grid Picker** ([`ArchaeologyPanelService.PhaseLayers.cs:987`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:987)) to place an earlier-version donor tile (or chunk-masked region) identified from the minimap onto a development target tile.
3. Under **Placed tiles** for that layer ([`ArchaeologyPanelService.PhaseLayers.cs:340`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:340)–[`384`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/ArchaeologyPanelService.PhaseLayers.cs:384)):
   - keep **`Include target YY_XX`** checked (`Included == true`),
   - check **`Lock`** (`Locked == true`; marked `L` on the minimap),
   - set the layer's **channel checkboxes** explicitly (10-bit `PhaseDataChannel` mask; `1023 = All` per [`AMENDMENT-2026-12-26.md:7`](wow-viewer/specs/328-donor-area-locks/AMENDMENT-2026-12-26.md:7) and [`contracts/donor-lock-manifest.md:39`](wow-viewer/specs/328-donor-area-locks/contracts/donor-lock-manifest.md:39)),
   - optionally set `Per-tile settings` Z offset / Z scale and chunk mask.
   - Author **1–3 locked placements** for the bounded proof; at least one should exclude the object channel so `suppressedObjects` can be observed.
4. Click **`Save project`**. Expected inline status: `Layer project saved for 'development'. It reloads automatically on launch.` This writes `$layerProject` (`<viewer exe dir>\output\projects\cartography\development.layers.json`). **What to save**: keep this `.layers.json` project file as the authoring source of truth.
5. Click **`Export Locked Donors`** (same `Layer project` row). Expected inline status (exact strings from [`CartographyDonorLockExportService.cs:112`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs:112)–[`115`](wow-viewer/src/viewer/WoWViewer/Workbench/Services/Archaeology/CartographyDonorLockExportService.cs:115)):
   - Success: `Exported N locked donor placement(s): <viewer exe dir>\output\development.donor-locks.json` where `N` equals your locked+included placement count on enabled layers.
   - Empty lock set (proof **not** satisfied): `Exported an empty lock set (0 locked donor placements): ...`
   - Missing saved project: `No saved layer project for 'development'. Save the layer project before exporting locked donors.`
   - No map loaded: `No map is loaded; cannot export locked donors.`
   - Exception: `Locked donor export failed: <message>`
   **Where the manifest lands**: `$lockManifest` (no dialog). Copy both `$layerProject` and `$lockManifest` into `$proofDir` with dated names for the receipt:
   ```powershell
   Copy-Item -LiteralPath $layerProject -Destination (Join-Path $proofDir 'development.layers.operator-2026-12-27.json')
   Copy-Item -LiteralPath $lockManifest  -Destination (Join-Path $proofDir 'development.donor-locks.operator-2026-12-27.json')
   ```
6. Inspect the exported manifest (read-only):
   ```powershell
   $manifest = Get-Content -LiteralPath $lockManifest -Raw | ConvertFrom-Json
   'schema_version=' + $manifest.schema_version + ' map_name=' + $manifest.map_name + ' locks=' + $manifest.locks.Count
   $manifest.locks | Select-Object layer_index,layer_name,donor_tile_x,donor_tile_y,target_tile_x,target_tile_y,channels,chunk_mask_hex,z_offset,z_scale | Format-Table -AutoSize
   ```
   Require `schema_version = 1`, `map_name = "development"`, `locks.Count > 0`, and every entry carrying donor/target coordinates, `channels`, `chunk_mask_hex`, Z offset/scale and transform fields per [`contracts/donor-lock-manifest.md:9`](wow-viewer/specs/328-donor-area-locks/contracts/donor-lock-manifest.md:9).
7. **Visual acceptance of locked areas** (after Step 2 produces `$runA`): load the built loose map folder `<runA>\World\Maps\development` in the viewer (or overlay it) and inspect each locked target tile and its boundary:
   - Locked channels show the **chosen donor's** terrain height, texture layers/alpha, MCCV vertex color, liquid, and (if the object channel is selected) donor placements — not the automatic matcher's pick.
   - **No liquid floats above local terrain** in or adjacent to locked areas; water surfaces conform to ground (FR-007 / SC-004).
   - **No blank, partial, or mismatched chunks**: every textured chunk has layers, alpha, and vertex color from one coherent source (FR-008–FR-010 / SC-003).
   - Unlocked tiles/chunks remain on the automatic pipeline; lock boundary seam is coherent.
   - Re-open the built output after a rebuild and confirm locked areas are unchanged (FR-013 / SC-005).
   - Save screenshots under `$proofDir` (operator-owned visual evidence; builds and unit tests never prove visual behaviour).

---

## 2. Bounded real-corpus `build-map --donor-lock-manifest` (PowerShell 7)

All flags below are verified in [`Program.cs:561`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:561)–[`596`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:596) and match [`quickstart.md:12`](wow-viewer/specs/328-donor-area-locks/quickstart.md:12)–[`19`](wow-viewer/specs/328-donor-area-locks/quickstart.md:19). `--guide-report` is an additional real flag ([`Program.cs:582`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:582), [`MapBuilderCommand.cs:747`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs:747)) that writes the JSON counter summary used in the criterion→evidence table.

```powershell
dotnet run --project $minimapLabProj -c Debug -- `
  build-map --pred-dir $predDir --map development --out $runA `
  --guide-map-dir $guideMapDir `
  --donor-manifest $donorManifest `
  --donor-lock-manifest $lockManifest `
  --pm4-placements $pm4Placements `
  --guide-report $guideReportA 2>&1 | Tee-Object -FilePath $logA
if ($LASTEXITCODE -ne 0) { throw "build-map run A failed with exit code $LASTEXITCODE" }
```

Optional smaller bounding (real flag, not in quickstart): append `` `--pred-tiles-only `` to the `--pm4-placements $pm4Placements` line to skip guide-only tiles ([`Program.cs:576`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:576)). If used, apply the **same** flag to both run A and run B in Step 3.

Expected log lines (exact format strings from [`DonorLockApplicationService.cs:346`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/DonorLockApplicationService.cs:346), [`MapBuilderCommand.cs:738`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs:738)–[`745`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs:745)):

```text
Lock transfer: applied=<N>, conflicted=<N>, unfulfilled=<N>, suppressedObjects=<N>, liqRejected=<N>, dropouts=<N>
Object transfer: tier1=<N>, tier1Propagated=<N>, tier2=<N>, tier3=<N>, mddf=<N>, modf=<N>, skippedMirrored=<N>, suppressedTier1Conflict=<N>, suppressedLockedArea=<N>
Surface transfer: tier1Tex=<N>, tier1Liq=<N>, tier2Whole=<N>, tier2Patch=<N>, texChunks=<N>, liqChunks=<N>, skippedZeroTex=<N>, liqRejected=<N>, dropouts=<N>
Map built: tiles=<N>, mccv=<N>, minimapHoleChunks=<N>, maxMccvSeamDiff=<F>, height=[<min>, <max>], wdt=<path>, wdl=<path>
```

Acceptance for this run:
- `Lock transfer: applied=` equals the exported `locks.Count` (SC-002: 100% of valid locked placements applied, 0 silently ignored); `unfulfilled=0` and `conflicted=0` for a non-overlapping lock set; `suppressedObjects > 0` when a lock excludes the object channel over an area with automatic object candidates.
- `Surface transfer: ... dropouts=0` (FR-010 / SC-003); `liqRejected` may be positive (floating donor liquid rejected by the terrain-conformance gate, FR-007 / SC-004).
- `Object transfer: ... suppressedLockedArea=` matches `Lock transfer: suppressedObjects=`.
- `$guideReportA` contains `lock_transfer` (`applied_locks`, `conflicted_locks`, `unfulfilled_locks`, `suppressed_locked_area_objects`, `rejected_floating_liquid_chunks`, `texture_mccv_dropouts`, `diagnostics[].code`) and `surface_transfer` (`rejected_floating_liquid_chunks`, `texture_mccv_dropouts`) per [`MapBuilderCommand.cs:791`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs:791)–[`809`](wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/MapBuilderCommand.cs:809).

Inspect the JSON counters:

```powershell
$reportA = Get-Content -LiteralPath $guideReportA -Raw | ConvertFrom-Json
'lock_transfer: ' + ($reportA.lock_transfer | ConvertTo-Json -Compress)
'surface_transfer: ' + ($reportA.surface_transfer | ConvertTo-Json -Compress)
```

---

## 3. Two-run tile SHA-256 comparison (PowerShell 7)

Run B uses **identical inputs** into a separate output root `$runB` (never reuse `$runA`):

```powershell
dotnet run --project $minimapLabProj -c Debug -- `
  build-map --pred-dir $predDir --map development --out $runB `
  --guide-map-dir $guideMapDir `
  --donor-manifest $donorManifest `
  --donor-lock-manifest $lockManifest `
  --pm4-placements $pm4Placements `
  --guide-report $guideReportB 2>&1 | Tee-Object -FilePath $logB
if ($LASTEXITCODE -ne 0) { throw "build-map run B failed with exit code $LASTEXITCODE" }
```

Compare every generated ADT tile by SHA-256 (names normalized so `$runA` vs `$runB` path prefixes do not create false differences), plus WDT/WDL, and persist the hash tables under `$proofDir`:

```powershell
$mapA = Join-Path $runA 'World\Maps\development'
$mapB = Join-Path $runB 'World\Maps\development'
$adtA = Get-ChildItem -LiteralPath $mapA -File -Filter 'development_*.adt' | Sort-Object Name
$adtB = Get-ChildItem -LiteralPath $mapB -File -Filter 'development_*.adt' | Sort-Object Name
'run A ADT tiles: ' + $adtA.Count
'run B ADT tiles: ' + $adtB.Count

$hashA = $adtA | ForEach-Object { [pscustomobject]@{ Name = $_.Name; Hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash } }
$hashB = $adtB | ForEach-Object { [pscustomobject]@{ Name = $_.Name; Hash = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash } }
$hashA | Export-Csv -LiteralPath (Join-Path $proofDir 'runA-tile-sha256-2026-12-27.csv') -NoTypeInformation
$hashB | Export-Csv -LiteralPath (Join-Path $proofDir 'runB-tile-sha256-2026-12-27.csv') -NoTypeInformation

$diff = Compare-Object -ReferenceObject $hashA -DifferenceObject $hashB -Property Name,Hash
if ($adtA.Count -ne $adtB.Count -or $diff) {
    'DETERMINISM FAILED'
    $diff | Format-Table -AutoSize
} else {
    'DETERMINISM PASSED: ' + $adtA.Count + ' ADT tiles byte-identical (SHA-256)'
}

foreach ($name in @('development.wdt', 'development.wdl')) {
    $pa = Join-Path $mapA $name
    $pb = Join-Path $mapB $name
    if ((Test-Path -LiteralPath $pa) -and (Test-Path -LiteralPath $pb)) {
        $ha = (Get-FileHash -LiteralPath $pa -Algorithm SHA256).Hash
        $hb = (Get-FileHash -LiteralPath $pb -Algorithm SHA256).Hash
        '{0,-20} {1}' -f $name, $(if ($ha -eq $hb) { 'MATCH' } else { 'MISMATCH' })
    }
}
```

Also confirm the two runs report identical counters:

```powershell
$reportB = Get-Content -LiteralPath $guideReportB -Raw | ConvertFrom-Json
'lock_transfer identical: ' + (($reportA.lock_transfer | ConvertTo-Json -Compress) -eq ($reportB.lock_transfer | ConvertTo-Json -Compress))
'surface_transfer identical: ' + (($reportA.surface_transfer | ConvertTo-Json -Compress) -eq ($reportB.surface_transfer | ConvertTo-Json -Compress))
```

Expected log lines in **both** `$logA` and `$logB` (identical counter values):
- `Lock transfer: applied=<N>, conflicted=<N>, unfulfilled=<N>, suppressedObjects=<N>, liqRejected=<N>, dropouts=<N>`
- `Surface transfer: tier1Tex=<N>, tier1Liq=<N>, tier2Whole=<N>, tier2Patch=<N>, texChunks=<N>, liqChunks=<N>, skippedZeroTex=<N>, liqRejected=<N>, dropouts=<N>`

Expected result: `DETERMINISM PASSED`, `development.wdt MATCH`, `development.wdl MATCH`, `lock_transfer identical: True`, `surface_transfer identical: True` (FR-013 / SC-005).

---

## 4. Criterion → evidence table

**Proof boundary**: every row below is **operator-owned, not run** by the agent. Build + focused unit tests in [`implementation-receipt-2026-12-25.md`](wow-viewer/specs/328-donor-area-locks/evidence/implementation-receipt-2026-12-25.md:8) and [`tasks.md`](wow-viewer/specs/328-donor-area-locks/tasks.md:81) cover code-level behaviour only; they do **not** prove viewer click-through, real-corpus assembly, visual acceptance, liquid conformance, or byte-identical real-data rebuilds.

| Criterion / proof gap | Exact command or visual check producing evidence | Pass condition |
|---|---|---|
| **FR-001** UI export of locked placements (layer order, donor/target, channels, chunk mask, Z/transform) | Step 1.4–1.6: `Save project` → `Export Locked Donors` → manifest inspection block; saved `$layerProject` + `$lockManifest` copies in `$proofDir` | Inline status `Exported N locked donor placement(s): ...` with `N > 0`; manifest `schema_version: 1` and every locked+included placement carries required fields in `(layer_index, list order)` ascending |
| **FR-002** human-readable, versioned, reloadable manifest without viewer state / machine-local paths | Step 1.6 manifest inspection + Step 2 `--donor-lock-manifest $lockManifest` | UTF-8 JSON v1 loads with exit 0; no viewer runtime state required; no hardcoded client root in the manifest |
| **FR-003** lock manifest optional and authoritative for selected channels only | Step 2 command; `$logA` `Lock transfer:` line; `$guideReportA.lock_transfer`; Step 1.7 visual check of locked vs unlocked tiles | `applied=` equals exported lock count; locked channels come from chosen donor; unlocked tiles/chunks unchanged from automatic pipeline |
| **FR-004** resolve named donor tile incl. split `_tex0`/`_obj0` and Alpha WDT | Step 2 command with `$donorManifest` + `$client053`/`$client335` verified in §0; `$logA` `Lock transfer:` and `$guideReportA.lock_transfer.diagnostics` | `unfulfilled=0` for resolvable locked donors; no `unresolved_donor` diagnostic for valid locks |
| **FR-005** deterministic conflict resolution with named reasons | Step 2 `$guideReportA.lock_transfer` (`conflicted_locks`, `diagnostics[].code`); contract precedence `(layer_index, list order)` ascending | `conflicted=0` for non-overlapping lock set; any intentional overlap reports `superseded_by_index` with named reason, never silent discard |
| **FR-006** named unfulfilled diagnostic + continue on unresolvable donor/target | Step 2 `$logA` `Lock transfer: ... unfulfilled=<N>` and `$guideReportA.lock_transfer.diagnostics[].code` | Named codes (`invalid_coordinate`, `invalid_chunk_mask_hex`, `empty_chunk_mask`, `no_op_lock`, `invalid_channels`, `unresolved_donor`, `superseded_by_index`) appear for bad entries; build still exits 0 and writes remaining tiles |
| **SC-001** uninterrupted place → lock → save → export → assemble workflow | Step 1.1–1.7 + Step 2 command | No manual JSON editing between viewer export and `build-map`; one exported `$lockManifest` feeds both runs |
| **SC-002** 100% valid locked placements applied, 0 silently ignored | Step 1.6 `locks.Count` vs Step 2 `$logA` `Lock transfer: applied=<N>, conflicted=<N>, unfulfilled=<N>` | `applied = locks.Count`, `unfulfilled = 0`, `conflicted = 0` (for non-overlapping set) |
| **Proof gap 1** live viewer click-through + visual acceptance of locked areas | Step 1.1–1.7 (inline status, manifest inspection, visual inspection of `<runA>\World\Maps\development` and screenshots in `$proofDir`) | Exact inline status strings; locked channels match chosen donor; no floating liquid, no blank/partial chunks; screenshots saved |
| **Proof gap 2** bounded real-corpus `build-map --donor-lock-manifest` | Step 2 command + `$logA` + `$guideReportA` | Exit 0; `Lock transfer:` and `Surface transfer:` lines present; `dropouts=0`; `liqRejected` counted; `$guideReportA` counters recorded |
| **Proof gap 3** two-run tile SHA-256 comparison on real data | Step 3 run B command + hash comparison block + `$proofDir/runA-tile-sha256-2026-12-27.csv`, `runB-tile-sha256-2026-12-27.csv` | `DETERMINISM PASSED`, equal ADT counts, every SHA-256 identical, WDT/WDL `MATCH`, identical `lock_transfer` and `surface_transfer` counters (also FR-013 / SC-005) |
| **Proof gap 4** liquid conformance / zero texture+MCCV dropout on built output | Step 2 `$logA` `Surface transfer: ... liqRejected=<N>, dropouts=<N>` + `$guideReportA.surface_transfer` + Step 1.7 visual check | `dropouts=0`; `liqRejected` counts rejected floating donor liquid; 0 water surfaces float above local target ground beyond tolerance; 0 textured chunks missing alpha/MCCV (also FR-007–FR-010, FR-012, SC-003, SC-004) |

**Residual risk stated once**: the liquid tolerance constant (`8/3 = 2.6666667 yd`) is inherited from Spec 327's empirical buried-`WL*` measurement rather than re-measured on a new donor-liquid control ([`implementation-receipt-2026-12-25.md:43`](wow-viewer/specs/328-donor-area-locks/evidence/implementation-receipt-2026-12-25.md:43)); Step 1.7 visual acceptance is the operator check that closes it for this lock set.
