# Operator-owned runs for the data-harvesting cleanup epics (320-323).
# PowerShell 7. Run from any cwd; paths resolve from this script's location.
#
# These are the runs the agent must NOT perform itself: client MPQ reads and the
# bounded D316 -> zarr end-to-end run. The script writes the raw output of each
# step into the owning spec's evidence/ file so the agent can record the receipts.
#
# Viewer smoke (Epic 320 T013, 321 T014, 322 T014) stays a human verdict and is
# NOT run by this script.
#
# Usage:
#   pwsh -File wow-viewer/scripts/run-operator-runs.ps1
#   pwsh -File wow-viewer/scripts/run-operator-runs.ps1 -SkipBuild
#   pwsh -File wow-viewer/scripts/run-operator-runs.ps1 -Only 321T004,323T006
param(
    [switch]$SkipBuild,
    [string[]]$Only = @()
)

$ErrorActionPreference = 'Stop'

# Accept both `-Only 321T005,321T011` (array) and `-Only "321T005,321T011"` (one string).
$Only = @($Only | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$scriptsDir = $PSScriptRoot
$wowViewer  = Split-Path -Parent $scriptsDir
$repoRoot   = Split-Path -Parent $wowViewer
$toolDll    = Join-Path $wowViewer 'tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll'
$harvester  = Join-Path $wowViewer 'data-harvester'
$archive    = Join-Path $wowViewer 'output\zarr\donor-archive'
$tmpV319    = Join-Path $wowViewer 'output\tmp\v319'
$tmpDonor   = Join-Path $wowViewer 'output\tmp\donor316'
$devAdtDir  = Join-Path $wowViewer 'test_data\original_development\World\Maps\development'

# Approved client roots (runtime inputs; never hardcoded in source).
$client301  = 'H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft'
$client053  = 'H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft'

$maps053 = 'Azeroth,Blackfathom,Collin,DeadminesInstance,GnomeragonInstance,Kalidar,Kalimdor,Monastery,PVPZone01,PVPZone02,RazorfenDowns,RazorfenKraulInstance,Shadowfang,StormwindJail,StormwindPrison,SunkenTemple,test,Uldaman,UnderMine,WailingCaverns'

$results = [System.Collections.Generic.List[object]]::new()

function Should-Run {
    param([string]$Id)
    if ($Only.Count -eq 0) { return $true }
    return ($Only -contains $Id)
}

function Write-Evidence {
    param([string]$Path, [string]$Title, [string]$StepId, [int]$ExitCode, [string]$Output)
    $dir = Split-Path -Parent $Path
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    $body = @(
        "# $Title"
        ''
        "- **Run (UTC):** $stamp"
        "- **Exit code:** $ExitCode"
        "- **Command:** `wow-viewer/scripts/run-operator-runs.ps1` step ``$StepId``"
        ''
        '## Output'
        ''
        '```text'
        $Output
        '```'
        ''
    ) -join "`n"
    Set-Content -Path $Path -Value $body -Encoding utf8
}

function Invoke-Step {
    param(
        [string]$Id,
        [string]$Name,
        [string]$EvidencePath,
        [string]$Title,
        [scriptblock]$Action
    )
    if (-not (Should-Run $Id)) {
        Write-Host "[SKIP] $Id $Name"
        return
    }
    Write-Host "=== $Id $Name ==="
    $output = & $Action 2>&1 | Out-String
    $code = $LASTEXITCODE
    Write-Host $output
    Write-Evidence -Path $EvidencePath -Title $Title -StepId $Id -ExitCode $code -Output $output
    $results.Add([pscustomobject]@{ Id = $Id; Name = $Name; ExitCode = $code })
    if ($code -ne 0) {
        Write-Host "[FAIL] $Id $Name (exit $code)"
    } else {
        Write-Host "[PASS] $Id $Name"
    }
}

# 0. Build the tool once
if (-not $SkipBuild) {
    Write-Host '=== Build tool ==='
    dotnet build (Join-Path $wowViewer 'WowViewer.slnx') -c Debug --nologo -v q
    if ($LASTEXITCODE -ne 0) { throw 'solution build failed' }
}

New-Item -ItemType Directory -Force -Path $tmpV319, $tmpDonor | Out-Null

# 1. Epic 321 T004 — 3.0.1 Northrend native paint dump (736 tiles)
Invoke-Step -Id '321T004' -Name 'Epic 321 T004 — 3.0.1 Northrend native paint dump' `
    -EvidencePath (Join-Path $wowViewer 'specs\321-epic-native-client-signal-path\evidence\dump-301-northrend.md') `
    -Title 'Epic 321 T004 — 3.0.1 Northrend native paint dump' `
    -Action {
        & dotnet $toolDll adt native-paint-dump `
            --client $client301 --map Northrend `
            --output-dir (Join-Path $tmpV319 'donor-301-native-northrend')
    }

# 2. Epic 321 T005 — 0.5.3 all maps native paint dump (1,214 tiles)
Invoke-Step -Id '321T005' -Name 'Epic 321 T005 — 0.5.3 all maps native paint dump' `
    -EvidencePath (Join-Path $wowViewer 'specs\321-epic-native-client-signal-path\evidence\dump-053.md') `
    -Title 'Epic 321 T005 — 0.5.3 all maps native paint dump' `
    -Action {
        & dotnet $toolDll adt native-paint-dump `
            --client $client053 --map $maps053 `
            --output-dir (Join-Path $tmpV319 'donor-053-native')
    }

# 3. Epic 321 T011 — native-vs-native matcher re-run (after T004 + T005)
Invoke-Step -Id '321T011' -Name 'Epic 321 T011 — native-vs-native matcher re-run' `
    -EvidencePath (Join-Path $wowViewer 'specs\321-epic-native-client-signal-path\evidence\native-match.md') `
    -Title 'Epic 321 T011 — native-vs-native matcher re-run' `
    -Action {
        # Regenerate the dev native paint dump from the local development ADTs
        # (the earlier output/tmp/v319/dev-native-paint was removed by the disk cleanup).
        $devPaint = Join-Path $tmpV319 'dev-native-paint'
        & dotnet $toolDll adt native-paint-dump `
            --input-dir $devAdtDir --output-dir $devPaint
        if ($LASTEXITCODE -ne 0) { return }

        $native = Join-Path $tmpV319 'donor-native-all'
        New-Item -ItemType Directory -Force -Path $native | Out-Null
        Copy-Item (Join-Path $tmpV319 'donor-301-native-northrend\*_paint.bin') $native -Force -ErrorAction SilentlyContinue
        Copy-Item (Join-Path $tmpV319 'donor-053-native\*_paint.bin') $native -Force -ErrorAction SilentlyContinue

        Push-Location $harvester
        try {
            uv run python scripts/v319_paint_region_match.py `
                --dev-paint-dir $devPaint `
                --archive $archive `
                --builds 3_0_1_8303,0_5_3_3368 `
                --maps Northrend,Azeroth,Kalimdor,Kalidar,PVPZone01,PVPZone02,Shadowfang,DeadminesInstance,RazorfenKraulInstance `
                --donor-paint-dir $native `
                --out (Join-Path $tmpV319 'paint-region-ledger-native')
            if ($LASTEXITCODE -ne 0) { return }

            uv run python scripts/v319_paint_region_contact.py `
                --ledger (Join-Path $tmpV319 'paint-region-ledger-native\paint-region-ledger.parquet') `
                --dev-paint-dir $devPaint `
                --archive $archive `
                --donor-paint-dir $native `
                --out (Join-Path $tmpV319 'paint-region-contact-native.png') `
                --top 12
        } finally { Pop-Location }
    }

# 4. Epic 323 T006 — bounded D316 -> zarr end-to-end run (one tile)
Invoke-Step -Id '323T006' -Name 'Epic 323 T006 — bounded D316 -> zarr end-to-end run' `
    -EvidencePath (Join-Path $wowViewer 'specs\323-epic-harvest-path-consolidation\evidence\single-path.md') `
    -Title 'Epic 323 T006 — bounded D316 -> zarr end-to-end run' `
    -Action {
        $frames = Join-Path $tmpDonor 'export-3_0_1_8303-40_16.d316'
        & dotnet $toolDll donor-archive-export `
            --client-root $client301 --build-id 3_0_1_8303 `
            --maps Northrend --tiles 40_16 --out-frames $frames
        if ($LASTEXITCODE -ne 0) { return }

        Push-Location $harvester
        try {
            $buildOut = uv run python scripts/v316_dataset.py build `
                --archive $archive --build-id 3_0_1_8303 --frames $frames --apply
            if ($LASTEXITCODE -ne 0) { return }
            $buildOut
            $rev = ($buildOut | ConvertFrom-Json).rev_id
            if (-not $rev) { Write-Error 'build did not return a rev_id'; return }

            uv run python scripts/v316_dataset.py finalize `
                --archive $archive --build-id 3_0_1_8303 --rev-id $rev --apply
            if ($LASTEXITCODE -ne 0) { return }

            uv run python scripts/v316_dataset.py verify `
                --archive $archive --rev-id $rev
        } finally { Pop-Location }
    }

# 5. Epic 322 T013 — adt validate on the bounded real development ADT set
#    (the byte-equality outputs are byte-identical to these inputs).
Invoke-Step -Id '322T013' -Name 'Epic 322 T013 — adt validate on the bounded real development ADT set' `
    -EvidencePath (Join-Path $wowViewer 'specs\322-epic-adt-writer-consolidation\evidence\validate.md') `
    -Title 'Epic 322 T013 — adt validate on the bounded real development ADT set' `
    -Action {
        & dotnet $toolDll adt validate --input $devAdtDir
    }

# Summary
Write-Host ''
Write-Host '=== Summary ==='
foreach ($r in $results) {
    $status = if ($r.ExitCode -eq 0) { 'PASS' } else { 'FAIL' }
    Write-Host ("{0,-10} {1}  {2}" -f $r.Id, $status, $r.Name)
}
if ($results.Count -eq 0) {
    Write-Host 'NO STEPS RAN — check the -Only ids (valid: 321T004, 321T005, 321T011, 323T006, 322T013)'
    exit 1
}
$failed = @($results | Where-Object { $_.ExitCode -ne 0 })
if ($failed.Count -gt 0) {
    Write-Host ("FAILED: {0} step(s)" -f $failed.Count)
    exit 1
}
Write-Host 'ALL OPERATOR RUNS PASSED'
exit 0
