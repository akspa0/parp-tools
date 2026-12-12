> **Superseded by the [original WDL cell replay](donor-pipelines-2026-12-11.md).**
> The operator inventory remains valid. The old whole-tile ledger, /8 scaling and transfer commands below are historical only. Build-AllClientDonors now creates an inventory and invokes the cell replay.
# T014 · Every donor-client map and tile · 2026-12-11

The old cell-ledger-301-8303-allmaps.json searched five client maps plus loose self.
All 286 external rows of donor-restored-v3 selected Expansion01_48_15.adt.
Another 32 rows used self. The cached 3.0.1-8303 listfile names 4,745 root ADTs
in 49 directories, including 1,248 paths in 44 omitted directories. Those are
historical diagnostics. The live MPQ inventory remains operator-owned.

## Operator run from the repository root

```powershell
pwsh -File wow-viewer/scripts/Build-AllClientDonors.ps1
```

The wrapper gets the single 3.0.1.8303 root from the existing cache. Inspect unions
Map.dbc directories, internal listfiles and cached names, then probes 4,096 paths
per directory. No map, tile count or WDL filter is supported. Loose self is excluded.
A directory absent from all three name sources cannot be discovered by MPQ hash lookup.
Split companions are not independent terrain tiles.

Inspect writes under wow-viewer/output/donor-corpus-301-8303-adt. Check inventory.json
metadata for root, build, fingerprint, maps (including zero counts), found, indexed,
derived counts and failures. Each tile records the archive, path, SHA-256 and signal.
Reconcile any missing cache paths or unreadable samples before continuing. Require found = indexed = derived and zero failures. Each tile stores its 289
ADT-derived outerHeights. nativeMaxDeltaYd records the largest absolute difference
from the native WDL outer grid and is null if unavailable. nativeCompared and
nativeDifferent count comparisons and nonzero deltas. The matcher uses the ADT grid.
A successful inventory does not validate all ADT subchunks or guarantee a good match.

Re-run the same command after interruption. Inventory is reread and matching resumes
from compatible per-map parts. A published ledger is protected against overwrite.
Use -OutputDirectory with a fresh path for a second run. ledger.json contains one
candidate per terrain map per target and one overall winner per target. An atlas
shows selected transfers and cannot establish corpus coverage.

Review ledger.json ties before transfer. The deterministic alphabetical tie-break still selects a row. Flat grids give no unique provenance. For pending proposals after a successful harvest, run from the repository root.

```powershell
$dir = 'wow-viewer/output/donor-corpus-301-8303-adt'
$ledger = "$dir/ledger.json"
$client = (Get-Content -Raw $ledger | ConvertFrom-Json -AsHashtable).clientRoot
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Release --no-build -- `
    pm4-investigation donor-adt-transfer --ledger $ledger --client-root $client `
    --base wow-viewer/output/development_base_with_objects --out "$dir/proposals" --tolerance 133
```

## Source and synthetic receipt

Changed Maps/{ClientDonorCorpus,DonorTileInventory,DonorTileMatcher}.cs in Core.IO,
Inspect Program.cs and DonorCorpusCommand.cs, scripts/Build-AllClientDonors.ps1,
Core.Tests/{ClientDonorCorpusTests,DonorTileInventoryTests,DonorTileMatcherTests,MpqArchiveCatalogTests}.cs,
Spec 311 spec/plan/tasks and this receipt, STATUS and memory-bank dashboards.
Delegated discovery, inventory, matching and independent tests used the inherited
Codex model because the requested DeepSeek route was unavailable.

```powershell
dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-restore
dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-restore --filter "FullyQualifiedName~DonorTile|FullyQualifiedName~ClientDonorCorpus|FullyQualifiedName~ApprovedClientAdtAdapter"
Set-Location wow-viewer
pwsh -NoProfile -File scripts/Build-AllClientDonors.ps1 -WhatIf
dotnet tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll donor-corpus --top 1
```

| Criterion | Observed result |
|---|---|
| Inspect compiles | Exit 0, 12 warnings, 0 errors on final incremental build |
| Discovery, D4, offsets, transfer consumer, missing and corrupt ADT | Exit 0, 22 passed, 0 failed, 0 skipped. Synthetic MPQ winner Hidden_63_63 without WDL, two candidate maps and one empty map. Both error cases withheld ledger.json. |
| Wrapper resolves configured client | Exit 0, WhatIf printed 3.0.1.8303 root and donor-corpus-301-8303 output |
| Subset invocation rejected | Exit 1 and donor-corpus usage |
| Real coverage and regenerated atlas | Pending operator harvest and review. T014 stays open. |

## Zero-derived correction · 2026-12-11

The first operator inventory in output/donor-corpus-301-8303 recorded 4,745 WDL
signals across 49 terrain maps, 0 derived and 0 failures. Its fingerprint was
05C70C076300A8CA9EF328F54D1F476130F23664ABD5DA3A5C2D3739AB07F219.
The old ledger held 73,304 candidates. All 401 development tiles with all-zero
outer grids selected AhnQiraj exactly and tied across 23 maps. The two other exact
targets also tied. These results predate the corrected derivation.

Changed ClientDonorCorpus.cs, ClientDonorCorpusTests.cs, Build-AllClientDonors.ps1,
Spec 311 spec/plan/tasks and this receipt, activeContext and progress. The build,
test and WhatIf commands above each exited 0 on rerun. Build had 68 warnings and
0 errors. Focused tests passed 25/25 including conflicting ADT 7 vs WDL 50
(candidate delta 7, native difference 43), missing MCVT offset despite WDL,
agreement, and cross-map ties. WhatIf resolved the fresh -adt output directory.

Read-only cached sample check from repository root, exit 0. Expansion01_48_15
returned 289 samples in [0,0], Azeroth_26_50 in [-520,-430], Azeroth_26_51 in
[-524,-425]. Full corrected harvest remains operator-owned.

```powershell
Set-Location wow-viewer
$ErrorActionPreference='Stop'
$d=(Resolve-Path tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0).Path
[void][Reflection.Assembly]::LoadFrom("$d/WowViewer.Core.dll")
[void][Reflection.Assembly]::LoadFrom("$d/WowViewer.Core.IO.dll")
$method=[WowViewer.Core.IO.Maps.ClientDonorCorpus].GetMethod("Derive",[Reflection.BindingFlags]"NonPublic,Static")
foreach($name in @("Expansion01_48_15","Azeroth_26_50","Azeroth_26_51")){
$p=(Resolve-Path "output/tmp/donor-adt-cache/3-0-1-8303_$name.adt").Path
$m=$name.Split('_')
$tile=$method.Invoke($null,@([IO.File]::ReadAllBytes($p),$p,[int]$m[1],[int]$m[2]))
$r=$tile.OuterHeights | Measure-Object -Minimum -Maximum
"$name samples=$($r.Count) min=$($r.Minimum) max=$($r.Maximum)"
}
```

## Operator result 43D323C3 · 2026-12-11

[Harvest, matching and writing diagrams](donor-pipelines-2026-12-11.md) supersede the pending rerun note. All 4,745 ADTs derived. Matching complete. No target ADT transfer in this run.

