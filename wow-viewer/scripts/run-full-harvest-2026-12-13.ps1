# Spec 316 — full seven-revision harvest (OPERATOR-OWNED)
# PowerShell 7. Run from any cwd; all paths are absolute.
$ErrorActionPreference = 'Stop'

$tool      = "I:\parp\parp-tools\wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.dll"
$archive   = "I:\parp\parp-tools\wow-viewer\output\zarr\donor-archive"
$tmp       = "I:\parp\parp-tools\wow-viewer\output\tmp\donor316"
$harvester = "I:\parp\parp-tools\wow-viewer\data-harvester"

New-Item -ItemType Directory -Force -Path $tmp | Out-Null

# 0. Build the tool
dotnet build I:\parp\parp-tools\wow-viewer\WowViewer.slnx -c Debug
if ($LASTEXITCODE -ne 0) { throw "solution build failed" }

# 1. Seven revisions. Confirm the 2.0.1 and 4.0.1 roots before running —
#    they are the closest available clients, not exact registry builds.
$builds = @(
  @{ Id = "0_5_3_3368";   Root = "H:\CLIENTS\Vanilla\0.x\0_5_3_3368\World of Warcraft\Data";                    Source = "mpq"  },
  @{ Id = "2_0_0_5610";   Root = "H:\CLIENTS\TBC\2.X_Pre-Release_Windows_enUS_2.0.0.5610\World of Warcraft";    Source = "auto" },
  @{ Id = "3_0_1_8303";   Root = "H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft";  Source = "auto" },
  @{ Id = "3_0_1_8334";   Root = "H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8334\World of Warcraft";  Source = "auto" },
  @{ Id = "3_0_1_8391";   Root = "H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8391\World of Warcraft";  Source = "auto" },
  @{ Id = "3_3_5";        Root = "H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft";     Source = "mpq"  },
  @{ Id = "4_0_1_11927";  Root = "H:\CLIENTS\World of Warcraft Cata beta 11927";                                Source = "auto" }
)

Push-Location $harvester
try {
  foreach ($b in $builds) {
    $frames = Join-Path $tmp "export-$($b.Id).d316"
    Write-Host "=== $($b.Id) ==="

    dotnet $tool donor-archive-export `
      --client-root $b.Root --build-id $b.Id --maps all --kinds all `
      --source $b.Source --workers 8 --out-frames $frames `
      --out-summary (Join-Path $tmp "export-$($b.Id).json")
    if ($LASTEXITCODE -ne 0) { throw "export failed: $($b.Id)" }

    $build = uv run python scripts/v316_dataset.py build `
      --archive $archive --build-id $b.Id --frames $frames --apply | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw "build failed: $($b.Id)" }

    uv run python scripts/v316_dataset.py finalize `
      --archive $archive --build-id $b.Id --rev-id $build.rev_id --apply
    if ($LASTEXITCODE -ne 0) { throw "finalize failed: $($b.Id)" }

    uv run python scripts/v316_dataset.py verify `
      --archive $archive --rev-id $build.rev_id --no-source-reads
    if ($LASTEXITCODE -ne 0) { throw "verify failed: $($b.Id)" }

    uv run python scripts/v316_dataset.py coverage `
      --archive $archive --rev-id $build.rev_id `
      --out (Join-Path $tmp "coverage-$($b.Id).json")
    if ($LASTEXITCODE -ne 0) { throw "coverage failed: $($b.Id)" }

    Write-Host "DONE $($b.Id) rev=$($build.rev_id)"
  }
}
finally { Pop-Location }

# 2. Full verification sweep
Push-Location $harvester
try {
  uv run python scripts/v316_dataset.py verify --archive $archive --full `
    --json (Join-Path $tmp "verify-full.json")
}
finally { Pop-Location }
