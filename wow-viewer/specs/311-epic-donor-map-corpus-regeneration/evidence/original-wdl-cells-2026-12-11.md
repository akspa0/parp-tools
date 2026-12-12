# Spec 311 T014a · Original WDL cell replay receipt · 2026-12-11

[Diagrams and evidence](donor-pipelines-2026-12-11.md). Operator inventory
`43D323C3EEA38C89F5B3B3E0B00D17B48DB1FA929EF7CF424182E2D4A34A44CC`.
Used the existing inventory and native MPQ reads for matching and mesh resolution.
No second harvest, viewer or production apply. DeepSeek was unavailable. Independent
checks and bounded implementation used the inherited Codex model.

## Source changes under wow-viewer

- Core.IO/Maps · ClientDonorCorpus.cs, OriginalWdlDonors.cs, OriginalWdlTerrain.cs,
  DonorGhostInspection.cs, WdlCellMatcher.cs, OriginalDonorReview.cs and WdlCellTransfer.cs.
- Inspect · Program.cs, DonorCorpusCommand.cs. Scripts · Build-AllClientDonors.ps1 and Build-OriginalWdlDonors.ps1.
- Core.Tests · ClientDonorCorpusTests.cs, WdlCellMatcherTests.cs and OriginalWdlTerrainTests.cs.
- Spec 311 spec, plan, tasks, this evidence, all-client-tiles, donor-pipelines and historical-whole-tile.
  STATUS, activeContext and progress updated.

| Criterion | Observed result |
|---|---|
| Compile and focused tests | Release Inspect exit 0 with 68 warnings and 0 errors. Debug filtered tests exit 0, 43 passed, 0 failed, 0 skipped. |
| WDL source and order | Original index 1496 tiles. Low-res 1437 + 59 written before 4745/4745 native donor grid lookups. |
| Real mesh transfer | Both replay commands exit 0. Main verified 15896 MCNK meshes, 782 ADTs changed, 1815 conflicts. Ghost verified 935 meshes, 43 ADTs changed, 98 conflicts. |
| Non-aligned crossing | Direct source check exit 0. 32_31 (15,0) and 33_31 (0,0) to 36_20 (8,0) and (9,0) both match 145, changed 145. |
| Structural check | All five validate exits 0. Main low and preview 1437 each, ghost low and preview 59 each, retained portal 44. |
| Reproduction | Exit 0, identical SHA-256 3051 files. |
| Acceptance | Pending. Exact cell agreement cannot prove historical origin. The portal manifest retains a warning about 43 versus 44. |

## Commands from repository root

```powershell
dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Release --no-restore | Select-String 'error |Warning\(s\)|Error\(s\)'
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-restore --filter "FullyQualifiedName~WdlCell|FullyQualifiedName~OriginalWdl|FullyQualifiedName~DonorTile|FullyQualifiedName~ClientDonorCorpus|FullyQualifiedName~ApprovedClientAdtAdapter"
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Release/net10.0/WowViewer.Tool.Inspect.dll original-wdl-donors --original-root wow-viewer/test_data/original_development --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json --ghost-root wow-viewer/output/exports/ghost_portal_adt_311_t012 --out wow-viewer/output/exports/original-wdl-donors
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Release/net10.0/WowViewer.Tool.Inspect.dll original-wdl-donors --original-root wow-viewer/test_data/original_development --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json --ghost-root wow-viewer/output/exports/ghost_portal_adt_311_t012 --out wow-viewer/output/tmp/original-wdl-donors-repro
$ErrorActionPreference='Stop'
$a=(Resolve-Path wow-viewer/output/exports/original-wdl-donors).Path
$b=(Resolve-Path wow-viewer/output/tmp/original-wdl-donors-repro).Path
$files=Get-ChildItem -LiteralPath $a -Recurse -File
if($files.Count -ne @(Get-ChildItem -LiteralPath $b -Recurse -File).Count){throw 'count mismatch'}
foreach($f in $files){
$q=Join-Path $b ([IO.Path]::GetRelativePath($a,$f.FullName))
if((Get-FileHash -LiteralPath $f.FullName).Hash -ne (Get-FileHash -LiteralPath $q).Hash){throw "mismatch $q"}
}
"identical SHA-256 $($files.Count) files"
```

Run each following block from the repository root.

```powershell
Set-Location wow-viewer
$d='output/exports/original-wdl-donors'
foreach($lane in 'main','main/donor-preview','ghost-wdl','ghost-wdl/donor-preview','ghost-inspection'){
$path="$d/$lane/World/Maps/development"
dotnet tools/inspect/WowViewer.Tool.Inspect/bin/Release/net10.0/WowViewer.Tool.Inspect.dll adt validate --input $path 2>&1 | Select-Object -Last 2
"$lane exit=$LASTEXITCODE"
}
```

```powershell
Set-Location wow-viewer
$ErrorActionPreference='Stop'
$d=(Resolve-Path tools/inspect/WowViewer.Tool.Inspect/bin/Release/net10.0).Path
[void][Reflection.Assembly]::LoadFrom("$d/WowViewer.Core.dll")
[void][Reflection.Assembly]::LoadFrom("$d/WowViewer.Core.IO.dll")
$d=(Resolve-Path output/exports/original-wdl-donors).Path
$meta=(Get-Content -Raw output/donor-corpus-301-8303-adt/inventory.json | ConvertFrom-Json -AsHashtable).metadata
$c=[WowViewer.Core.IO.Files.MpqArchiveCatalog]::new()
$c.LoadArchives([string[]]@($meta.root))
try {
$base=[WowViewer.Core.IO.Maps.LkAdtReader]::Read([IO.File]::ReadAllBytes("$d/main/World/Maps/development/development_36_20.adt"),$null,$null,36,20)
$out=[WowViewer.Core.IO.Maps.LkAdtReader]::Read([IO.File]::ReadAllBytes("$d/main/donor-preview/World/Maps/development/development_36_20.adt"),$null,$null,36,20)
foreach($x in 8,9){
$tx=if($x -eq 8){32}else{33}
$cx=if($x -eq 8){15}else{0}
$donor=[WowViewer.Core.IO.Maps.LkAdtReader]::Read($c.ReadFile("World\Maps\PVPZone01\PVPZone01_$($tx)_31.adt"),$null,$null,$tx,31)
$changed=0;$exact=0
for($j=0;$j -lt 145;$j++){
$z=$out.Chunks[$x].BaseHeight+$out.Chunks[$x].Heights[$j]
if([Math]::Abs($z-($donor.Chunks[$cx].BaseHeight+$donor.Chunks[$cx].Heights[$j])) -le 0.0001){$exact++}
if([Math]::Abs($z-($base.Chunks[$x].BaseHeight+$base.Chunks[$x].Heights[$j])) -gt 0.0001){$changed++}
}
"source $($tx)_31 ($cx,0) -> 36_20 ($x,0) match $exact changed $changed"
}
} finally { $c.Dispose() }
```
