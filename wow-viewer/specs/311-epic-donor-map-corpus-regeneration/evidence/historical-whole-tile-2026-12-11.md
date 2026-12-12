# Historical whole-tile diagnostic · superseded

The following describes the old inventory run only. Its /8 assumption and per-tile selections must not be used to transfer terrain.
# Donor corpus 43D323C3 · What reached disk on 2026-12-11

**The run ended at matching. It wrote zero target ADTs.** The [run directory](../../../output/donor-corpus-301-8303-adt/) contains inventory.json, 49 parts, ledger.json and run.lock. The [atlas](../../../output/exports/atlas/donor_provenance_atlas.json) points to donor-restored-v3, an earlier run.

Inventory fingerprint in both JSON files and the supplied console line
`43D323C3EEA38C89F5B3B3E0B00D17B48DB1FA929EF7CF424182E2D4A34A44CC`.
This hashes the serialized inventory rows. It cannot certify output ADT bytes.

## 1 · Harvest completed

```mermaid
flowchart TD
    A["3.0.1.8303 MPQs, Map.dbc and listfiles"] --> B["102 directories × 4096 root ADT probes"]
    B --> C["53 directories without terrain ADTs"]
    B --> D["49 terrain maps · 4745 root ADTs"]
    D --> E["Validate MCVT and decode chunk heights"]
    E --> F["4745 derived grids · 289 outer heights each"]
    F --> G["inventory.json · 0 failures"]
    F --> H["Compare with native donor WDL at same tile"]
    I["4745 native donor grids"] --> H
    H --> J["3904 differ · 841 agree"]
    J --> G
```

[Launcher](../../../scripts/Build-AllClientDonors.ps1) · [Discovery](../../../src/core/WowViewer.Core.IO/Maps/DonorTileInventory.cs) · [Derivation and comparison](../../../src/core/WowViewer.Core.IO/Maps/ClientDonorCorpus.cs#L80).
A difference means at least one rounded outer height differs. The native donor WDL is a diagnostic.

## 2 · Matching completed

```mermaid
flowchart TD
    A["Derived donor grids, grouped by map"] --> B["Average shared borders and enumerate contiguous 17×17 windows"]
    C["test_data/development/World/Maps/development/development.wdl"] --> D["1496 target grids · divide heights by 8"]
    D --> E["Try 8 rotations and reflections"]
    B --> F["Sum squared differences across 289 samples"]
    E --> F
    F --> G["Best window per map per target · 49 × 1496 = 73304"]
    G --> H["Compare the 49 map scores per target"]
    H --> I["1015 single best maps · all approximate"]
    H --> J["481 tied best scores · 403 exact and 78 approximate"]
    J --> K["Alphabetical map choice · retain tied names"]
    I --> L["ledger.json · 1496 selected rows"]
    K --> L
    L --> M["Run ends here"]
```

[Matcher](../../../src/core/WowViewer.Core.IO/Maps/DonorTileMatcher.cs) · [Selection and ties](../../../src/core/WowViewer.Core.IO/Maps/ClientDonorCorpus.cs#L135).
A single best map does not establish that only one window inside that map matched. The target file SHA-256 matches ledger metadata
`1161BC93895C63813D3AFD91A8DC750205DCA4A16AD079F2C486F64286E70B1B`.
The divisor of eight is the matcher's convention. These counts do not independently validate its physical calibration.

### Replayed comparison for development 41_33

The stored target outer values span 0–25, giving 0–3.125 after scaling.
I reran the C# matcher against the saved inventory grids for the two best maps. Both results reproduce the ledger.

| Donor map | Window X,Y | Transform | Sum of squared differences | Maximum absolute difference |
|---|---|---|---:|---:|
| Expansion01 | 761,282 | rot270 | 39.71875 | 2.125 yd |
| ExteriorTest | 511,498 | mirrorH | 125.21875 | 3.125 yd |

The winning window begins nine cells across and ten down in Expansion01_47_17. It crosses into 48_17, 47_18 and 48_18. This is a comparison of a low-resolution surface. No full-resolution terrain was copied by this step.

For contrast, 0_3 scored zero on 23 maps. AhnQiraj won alphabetically. There are **zero exact winners unique across maps**.

## 3 · Separate terrain writer, not invoked by the launcher

The counts below come from read-only checks of the saved ledger and the current development_base_with_objects base. They are possible inputs to a future transfer.

```mermaid
flowchart TD
    A["Separate donor-adt-transfer command"] --> B["1496 ledger winners pass 133 yd threshold · max 97 yd"]
    C["development_base_with_objects · 2252 base ADTs"] --> D{"Base terrain check"}
    B --> D
    D --> E["1178 protected by AdtHasRealZ"]
    D --> F["317 existing base files pass · 31 single best maps and 286 ties"]
    D --> G["49_60 missing base · cannot apply"]
    F --> H["Reopen donor MPQs and sample 257×257 heights using inverse transform"]
    H --> I["Stage donor ADT and record provenance"]
    I --> J["Propose MCVT heights and MCNR normals"]
    J --> K{"Accepted terrain review?"}
    K -->|Pending| L["No target ADT written"]
    K -->|Accepted| M["Patch a copy of the base ADT · regenerate normals for changed chunks"]
    M --> N["World/Maps/development/development_X_Y.adt and transfer manifest"]
    N --> O["Verify changed MCVT and MCNR against original base"]
```

[Transfer command](../../../tools/inspect/WowViewer.Tool.Inspect/DonorAdtTransferSupport.cs#L142) · [Sampling](../../../src/core/WowViewer.Core.IO/PM4Terrain/ApprovedClientAdtAdapter.cs#L195) · [Review and apply](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs#L325) · [Chunk write](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs#L548).

- The base protection test checks whether any chunk's relative height range exceeds 0.01. A missing base can reach staging before proposal skips it.
- The transfer reads the selected rows. It does not reject cross-map ties. Bulk acceptance would include ambiguous picks. Review metadata also uses the first staged donor's map for the batch. Check per-tile provenance against the ledger.
- The writer patches existing chunks when a height differs by more than 0.0001. Its file count can include unchanged copies. A manifest hash alone does not prove changed terrain. This path does not transfer textures, liquids or object placements.
- The base WDL has 2252 tiles. Of 1495 coordinates shared with the matching WDL, 942 have identical raw outer grids. For 41_33 the base WDL is all zero. Transfer copies the base WDL and WDT verbatim when present. It does not regenerate the overview from the new ADTs.

## Reproduce the read-only checks from the repository root

The following uses the built Debug C# readers and matcher. It reads saved artifacts only.

```powershell
Set-Location wow-viewer
$ErrorActionPreference='Stop'
$d=(Resolve-Path tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0).Path
[void][Reflection.Assembly]::LoadFrom("$d/WowViewer.Core.dll")
[void][Reflection.Assembly]::LoadFrom("$d/WowViewer.Core.IO.dll")
$dir='output/donor-corpus-301-8303-adt'
$l=Get-Content -Raw "$dir/ledger.json" | ConvertFrom-Json -AsHashtable
$i=Get-Content -Raw "$dir/inventory.json" | ConvertFrom-Json -AsHashtable
$wdl=(Resolve-Path test_data/development/World/Maps/development/development.wdl).Path
$target=[WowViewer.Core.IO.Maps.WdlSummaryReader]::Read($wdl)
$ties=@{}; foreach($r in $l.ties){$ties[$r.developmentTile]=$r.maps.Count}
$base=(Resolve-Path output/development_base_with_objects/World/Maps/development).Path
$rows=foreach($r in $l.tiles){
$p=Join-Path $base "development_$($r.developmentTile).adt"
$state=if(!(Test-Path -LiteralPath $p)){'missing'}elseif([WowViewer.Core.IO.PM4Terrain.UnifiedMergeService]::AdtHasRealZ([IO.File]::ReadAllBytes($p))){'protected'}else{'eligible'}
[pscustomobject]@{state=$state;tie=$ties.ContainsKey($r.developmentTile);exact=$r.exact;tile=$r.developmentTile;map=$r.donorMap;ssd=$r.ssd;delta=$r.wdlDeltaYd}
}

$rows | Group-Object state,tie,exact | Format-Table Count,Name
(Get-FileHash $wdl).Hash
$i.metadata | Select-Object fingerprint,found,indexed,derived,nativeCompared,nativeDifferent
$t=$target.Tiles | Where-Object {$_.TileX -eq 41 -and $_.TileY -eq 33}
foreach($map in 'Expansion01','ExteriorTest'){
$donors=[Collections.Generic.List[WowViewer.Core.IO.Maps.WdlHeightTile]]::new()
foreach($tile in $i.tiles){
if($tile.map -eq $map){$donors.Add([WowViewer.Core.IO.Maps.WdlHeightTile]::new($tile.x,$tile.y,[short[]]$tile.outerHeights,[short[]]::new(256)))}}
[WowViewer.Core.IO.Maps.DonorTileMatcher]::Match($map,'3.0.1.8303',$donors,[WowViewer.Core.Maps.WdlTileSummary[]]@($t)) | ConvertTo-Json -Compress
}

```


