#requires -Version 7
[CmdletBinding()]
param(
    [string]$OutputDirectory = "$PSScriptRoot/../output/exports/original-wdl-donors-$(Get-Date -Format yyyyMMdd-HHmmss)",
    [string]$Inventory = "$PSScriptRoot/../output/donor-corpus-301-8303-adt/inventory.json"
)
$ErrorActionPreference = 'Stop'
dotnet run --project "$PSScriptRoot/../tools/inspect/WowViewer.Tool.Inspect" -c Release -- original-wdl-donors `
    --original-root "$PSScriptRoot/../test_data/original_development" --inventory $Inventory `
    --ghost-root "$PSScriptRoot/../output/exports/ghost_portal_adt_311_t012" --out $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw "Original WDL donor replay failed (exit $LASTEXITCODE)." }
