#requires -Version 7
[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$OutputDirectory = "$PSScriptRoot/../output/donor-corpus-301-8303-cells",
    [string]$Cache = "$PSScriptRoot/../output/tmp/slice-a-listfile-cache/3.0.1-8303.json"
)
$ErrorActionPreference = 'Stop'
$project = "$PSScriptRoot/../tools/inspect/WowViewer.Tool.Inspect"
$wdl = (Resolve-Path "$PSScriptRoot/../test_data/original_development/World/Maps/development/development.wdl").Path
$source = Get-Content -Raw -LiteralPath $Cache | ConvertFrom-Json -AsHashtable
if ($source.CacheKey -ne '3.0.1-8303' -or $source.ArchiveRoots.Count -ne 1) {
    throw 'Expected the single-root donor cache for 3.0.1.8303.'
}
$client = $source.ArchiveRoots[0]
if (!$PSCmdlet.ShouldProcess($client, "Read every donor map and tile into $OutputDirectory")) { return }
dotnet run --project $project -c Release -- donor-corpus --client-root $client --build 3.0.1.8303 `
    --development-wdl $wdl --out $OutputDirectory --listfile-cache $Cache
if ($LASTEXITCODE -ne 0) { throw "Donor corpus failed with exit $LASTEXITCODE. Check $OutputDirectory/inventory.json." }
& "$PSScriptRoot/Build-OriginalWdlDonors.ps1" -Inventory "$OutputDirectory/inventory.json" -OutputDirectory "$OutputDirectory/replay"
