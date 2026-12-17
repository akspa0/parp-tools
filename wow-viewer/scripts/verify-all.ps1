# Automated verification gate for the data-harvesting cleanup epics (320-323).
# PowerShell 7. Run from any cwd; paths resolve from this script's location.
#
# Runs the gates the agent owns: solution build, focused C# guard/contract tests,
# Python pytest (v316 + v319) and ruff. Does NOT run operator-owned client MPQ reads
# or viewer smoke (see run-operator-runs.ps1).
#
# Usage:
#   pwsh -File wow-viewer/scripts/verify-all.ps1
#   pwsh -File wow-viewer/scripts/verify-all.ps1 -SkipBuild
#   pwsh -File wow-viewer/scripts/verify-all.ps1 -SkipPython
param(
    [switch]$SkipBuild,
    [switch]$SkipCSharp,
    [switch]$SkipPython
)

$ErrorActionPreference = 'Stop'

$scriptsDir = $PSScriptRoot
$wowViewer  = Split-Path -Parent $scriptsDir
$repoRoot   = Split-Path -Parent $wowViewer
$solution   = Join-Path $wowViewer 'WowViewer.slnx'
$coreTests  = Join-Path $wowViewer 'tests\WowViewer.Core.Tests\WowViewer.Core.Tests.csproj'
$harvester  = Join-Path $wowViewer 'data-harvester'

# Focused C# gates: the guard/contract/byte-equality tests that need no client root.
$csharpFilter = @(
    'FullyQualifiedName~Archive'
    'FullyQualifiedName~AdtNativePaintDump'
    'FullyQualifiedName~AdtWriterByteEquality'
    'FullyQualifiedName~AdtWriterAdapter'
    'FullyQualifiedName~DonorArchiveContract'
    'FullyQualifiedName~MpqReaderConsolidation'
    'FullyQualifiedName~DevelopmentChunkStitch'
) -join '|'

$results = [System.Collections.Generic.List[object]]::new()

function Add-Result {
    param([string]$Name, [bool]$Passed, [string]$Detail)
    $results.Add([pscustomobject]@{ Name = $Name; Passed = $Passed; Detail = $Detail })
    $status = if ($Passed) { 'PASS' } else { 'FAIL' }
    Write-Host ("[{0}] {1} - {2}" -f $status, $Name, $Detail)
}

# 1. Solution build
if (-not $SkipBuild) {
    Write-Host '=== 1/4 Build ==='
    dotnet build $solution -c Debug --nologo -v q
    $code = $LASTEXITCODE
    Add-Result -Name 'build' -Passed ($code -eq 0) -Detail "dotnet build exit $code"
} else {
    Write-Host '=== 1/4 Build (skipped) ==='
}

# 2. Focused C# gates
if (-not $SkipCSharp) {
    Write-Host '=== 2/4 Focused C# gates ==='
    dotnet test $coreTests -c Debug --no-build --nologo --filter $csharpFilter
    $code = $LASTEXITCODE
    Add-Result -Name 'csharp-gates' -Passed ($code -eq 0) -Detail "dotnet test exit $code"
} else {
    Write-Host '=== 2/4 Focused C# gates (skipped) ==='
}

# 3. Python pytest (v316 + v319)
if (-not $SkipPython) {
    Write-Host '=== 3/4 Python pytest (v316 + v319) ==='
    Push-Location $harvester
    try {
        uv run pytest tests/v316 tests/v319 -q
        $code = $LASTEXITCODE
        Add-Result -Name 'pytest' -Passed ($code -eq 0) -Detail "pytest exit $code"
    } finally { Pop-Location }

    # 4. Python ruff
    Write-Host '=== 4/4 Python ruff ==='
    Push-Location $harvester
    try {
        uv run ruff check `
            src/harvester/v316 src/harvester/v319 `
            tests/v316 tests/v319 `
            scripts/v316_dataset.py `
            scripts/v319_paint_region_match.py `
            scripts/v319_paint_region_contact.py
        $code = $LASTEXITCODE
        Add-Result -Name 'ruff' -Passed ($code -eq 0) -Detail "ruff exit $code"
    } finally { Pop-Location }
} else {
    Write-Host '=== 3/4 Python pytest (skipped) ==='
    Write-Host '=== 4/4 Python ruff (skipped) ==='
}

# Summary
Write-Host ''
Write-Host '=== Summary ==='
$failed = @($results | Where-Object { -not $_.Passed })
foreach ($r in $results) {
    $status = if ($r.Passed) { 'PASS' } else { 'FAIL' }
    Write-Host ("{0,-16} {1}  {2}" -f $r.Name, $status, $r.Detail)
}
if ($failed.Count -gt 0) {
    Write-Host ("FAILED: {0} gate(s)" -f $failed.Count)
    exit 1
}
Write-Host 'ALL GATES PASSED'
exit 0
