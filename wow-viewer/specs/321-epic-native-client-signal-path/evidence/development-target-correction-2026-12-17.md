# Development restoration target correction (2026-12-17)

Start from `test_data/original_development/World/Maps/development`. Fill evidenced gaps in
`development` from the original game data and preserve the authored data around each patch.
3.0.1.8303 Northrend supplies read-only donor ADTs. PAINT1 represents the decoded paint for matching.
Follow the [source policy for the development map](../../318-wdl-refiner-v7/evidence/source-policy-correction-2026-12-16.md).

## Why 736 Northrend tiles were written

Spec 319 originally described a separate pre-alpha remix. Epic 321 reused that output name for a
single-tile direct-read test (`b1a76662`), then expanded it to 736 tiles (`00a598a2`).
`output/tmp/v319/make-northrend-plan.py` enumerated the donor PAINT1 files, used the donor
tile and chunk coordinates as destinations, and selected `northrend_prealpha` as the map name.
Neither the original development map nor the matcher ledger entered that plan. The command read
MPQs and wrote a separate output tree. `e0205004` recorded the export in the memory bank.
[One-tile receipt](direct-path-real.md) · [Full-map receipt](full-map.md)

`AdtNativePaintDumpSupport.DumpOne` saves decoded 4,096-byte masks alongside the original MCLY
flags and offsets. `DevelopmentDirectRemixSupport.BuildPaint` writes those expanded masks at the
original offsets under the original flags. The retained `0x200` bit tells the reader to decode
MCAL bytes as RLE. Original offsets can also be less than 4,096 bytes apart, which lets expanded
layers overwrite one another. The writer runs the structural validator against its own new ADT.
The reported 736 structural passes and matching hashes across runs measured structure and repeatability.
[Dump code](../../../tools/inspect/WowViewer.Tool.Inspect/AdtNativePaintDumpSupport.cs#L368) ·
[Writer](../../../tools/inspect/WowViewer.Tool.Inspect/DevelopmentDirectRemixSupport.cs#L557) ·
[Decoder](../../../src/core/WowViewer.Core.IO/Maps/AdtMcalDecoder.cs#L118)

## Checks on saved files

| Check | Result |
|---|---|
| Decode `northrend-direct-2` tile `40_16` with C# `AdtTextureReader` (`Cataclysm400`, the profile used for the donor dump) and compare to `NativePaintDump.Read` | 256 chunks, 284 overlays, 150 decoded masks differ. All 150 are marked compressed. Chunk `0_9` layer 1 kept flags `0x300` at offset 0 and decoded to 4,096 zero bytes. Exit 0 for the comparison. |
| `adt validate` on the two sampled direct-export ADTs `40_16` and `29_24` | `files=2 passed=2 FAILED=0`, exit 0. Both native-paint readbacks have different SHA-256 hashes from their donor dumps. |
| Read the base WDT using C# `WdtTileIndexReader.ReadOccupiedTiles` and inspect the map directory | `original_WDT_indexed=True original_ADTs=0 original_WDT_slots=1496` for development `34_44`. Exit 0. |
| Apply C# `LkAdtWriter.BuildBytePreserving(bytes, 34, 44)` to the earlier raw byte copy of Northrend `27_25` and read the saved control with `LkAdtReader.Read` | SHA-256 `D48E6BA1BE1A475937323C33FCC97BA4DE791166ED6F128AEF030B167FF307EE` equals the saved relocated export. `reference_chunks=256 wrong_positions=0 mddf=744 modf=15`. Exit 0. |
| `adt native-paint-dump` and `adt validate` for that relocated byte-copy control | Both PAINT1 hashes are `D5B181DCBE91AC60C7E2AE50171D247B393454187FA5C78321BE59C8737D54C0`. `files=1 passed=1 FAILED=0`. Both commands exited 0. |
| Parse the operator command with PowerShell's parser and load its JSON with C# `DevelopmentChunkStitchSupport.LoadPlan` | `syntax_errors=0 map=development tiles=1 target=34_44 mode=byte-copy donor=3_0_1_8303/Northrend/27_25`. Exit 0. |

The validation inputs were copies of the saved ADTs. The paint readback used the existing C# tool.
The files were given their donor stems in scratch so PAINT1 headers contained the same coordinates.
The 736 donor PAINT1 files and the second direct export are present. The first direct export path
in the original receipt is absent. The audit used the saved files, and no client or viewer run
was needed.

Development `34_44` is an evidenced missing whole tile. Its donor `27_25` passed the minimap match
at correlation 0.969 and the WDL shape cross-check near zero MAE. The latest native paint ledger
instead found six regions with candidates, all from 0.5.3, and the five painted pre-alpha development
tiles still lack a distinctive donor. Partial patches require a development-base writer and an
evidenced selected footprint. [Minimap and WDL cross-check](../../318-wdl-refiner-v7/evidence/t061-donor-tile-transfer-2026-12-16.md) ·
[Whole-tile provenance](../../319-northrend-prealpha-remix/evidence/assembly-bounded-2026-12-16.md) ·
[Native matcher limits](native-match.md)

## T013 operator command

Run from the repository root in PowerShell 7 with the built Debug inspect tool. The plan uses
the existing stitch contract. Its `coverage` values indicate that the decision came from a
whole-tile match. `byte-copy` uses the original MPQ ADT and relocates all 256 MCNK headers.

```powershell
$inspect = 'wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll'
$client301 = Read-Host 'Path to the 3.0.1.8303 game directory'
$work = 'wow-viewer/output/tmp/development-34_44-301'
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
$plan = Join-Path $work 'stitch-plan.json'
$stage = Join-Path $work 'staged'
@'
{
  "spec": "319-northrend-prealpha-remix",
  "map_name": "development",
  "donor_builds": ["3_0_1_8303"],
  "consensus_gate": 0.6,
  "conflict_policy": "score-then-coherence",
  "tiles": [
    {
      "tile_x": 34,
      "tile_y": 44,
      "mode": "byte-copy",
      "donor": { "rev": "3_0_1_8303", "map": "Northrend", "tile_x": 27, "tile_y": 25 },
      "coverage": { "sourced": 0, "holes": 256 }
    }
  ]
}
'@ | Set-Content -LiteralPath $plan -Encoding utf8NoBOM
dotnet $inspect development-chunk-stitch --plan $plan --client-root $client301 --out $stage
if ($LASTEXITCODE -ne 0) { throw 'The staged tile write failed.' }

$targetAdt = Join-Path $stage 'World/Maps/development/development_34_44.adt'
dotnet $inspect adt validate --input $targetAdt
if ($LASTEXITCODE -ne 0) { throw 'The staged ADT failed structural validation.' }
Get-FileHash -Algorithm SHA256 -LiteralPath $targetAdt

$bin = Split-Path -Parent (Resolve-Path -LiteralPath $inspect).Path
$null = [Reflection.Assembly]::LoadFrom((Join-Path $bin 'WowViewer.Core.dll'))
$null = [Reflection.Assembly]::LoadFrom((Join-Path $bin 'WowViewer.Core.IO.dll'))
$adt = [WowViewer.Core.IO.Maps.LkAdtReader]::Read(
    [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $targetAdt).Path), $null, $null, 34, 44)
$tileSize = 1600.0 / 3
$offTarget = @($adt.Chunks | Where-Object {
    [Math]::Abs($_.PosX - ((32 - 44 - $_.IndexY / 16.0) * $tileSize)) -gt 0.01 -or
    [Math]::Abs($_.PosY - ((32 - 34 - $_.IndexX / 16.0) * $tileSize)) -gt 0.01
})
"mcnk=$($adt.Chunks.Count) off_target=$($offTarget.Count)"
if ($adt.Chunks.Count -ne 256 -or $offTarget.Count) { throw 'The MCNK positions do not match development 34_44.' }

$paintInput = Join-Path $work 'Northrend_27_25.adt'
$paintOutput = Join-Path $work 'Northrend_27_25_paint.bin'
$donorPaint = 'wow-viewer/output/tmp/v319/donor-301-native-northrend/Northrend_27_25_paint.bin'
Copy-Item -LiteralPath $targetAdt -Destination $paintInput -ErrorAction Stop
dotnet $inspect adt native-paint-dump --input $paintInput --output $paintOutput
if ($LASTEXITCODE -ne 0) { throw 'Paint readback failed.' }
$paintHashes = Get-FileHash -Algorithm SHA256 -LiteralPath $donorPaint,$paintOutput -ErrorAction Stop
$paintHashes
if ($paintHashes[0].Hash -ne $paintHashes[1].Hash) { throw 'The staged paint differs from the donor.' }
```

Record `tiles_written=1`, the ADT hash and target coordinates, `passed=1 FAILED=0`, and the
paint comparison. The staged WDT/WDL describe only this one tile. Integration into a copy of
`original_development` uses the original development WDT/WDL. The byte-copy stage changes terrain
positions and carries the donor's 744 MDDF and 15 MODF placements at their original positions.
Relocate placements and applicable bounds in the development coordinate frame and verify asset
resolution in the operator viewer before accepting the tile. Both T013 and T014 are open.

The configured OpenRouter DeepSeek model was unavailable in this harness. The two read-only
checks used the inherited Codex model.
