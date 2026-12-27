# Authoritative Loose-Corpus Factor Export — 2026-12-27

Fix for the operator correction that `export-factors --client-root <3.3.5> --map development` resolved the 6,065 loose derived files under `<client>\World\Maps\development` instead of the authentic corpus.

## Code changes

- [`AuthoritativeLooseMapSource.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/AuthoritativeLooseMapSource.cs) — strict source overrides: ADT/WDT reads ONLY from `--map-dir`, minimaps ONLY from `--minimap-dir`, ground BLP textures ONLY from `IArchiveCatalog` (MPQ). No fallback to client-root loose files; path traversal rejected.
- [`TileFactorExtractor.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/TileFactorExtractor.cs) — optional `TileFactorSourceOverrides` for map files, minimap images, and ground textures; default behavior unchanged.
- [`Program.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs) — `export-factors --map-dir <loose-maps> [--minimap-dir <loose-minimaps>]` binds the authoritative source and enumerates tiles from `--map-dir` (non-empty root ADTs), never from client-root discovery.
- [`AuthoritativeLooseMapSourceTests.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/AuthoritativeLooseMapSourceTests.cs) — verifies authoritative reads, rejection of missing/foreign/traversal paths, and MPQ-only texture reads.

## Verification

| Command | Exit | Real output |
|---|---:|---|
| `dotnet build wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -c Debug` | 0 | `0 Error(s)` |
| `dotnet test wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab.Tests/WowViewer.Tool.MinimapLab.Tests.csproj -c Debug` | 0 | `Passed! - Failed: 0, Passed: 200, Skipped: 0, Total: 200` |
| Bounded 2-tile authoritative probe (`--map-dir .../original_development/World/Maps/development --minimap-dir .../original_development/World/Textures/Minimap --tiles 16_33,17_30`) | 0 | `Authoritative export: map=development mapsDir=...original_development... minimapsDir=...original_development... tiles=2 (MPQ textures only)` / `Done: authoritative exported 2 tile(s), unreadable_skipped=0, curated_out=0, cached ground BLPs=5.` |

Full 292-tile authoritative export completed: `authoritative exported 292 tile(s), unreadable_skipped=0, curated_out=0, cached ground BLPs=90`. `discover_tiles(..., 'real')` finds 292/292; true BLP-composite `a_albedo.png` differs from the derived `i_real / s_shade` proxy by **MAE 81.03 mean / 63.80 median** (0–255) across all 292 tiles (`16_33`: 158.66, `17_30`: 51.74); `s_shade.npy` differs by 0.3023 / 0.3918 on those two tiles. The proxy used for `stage2-development-v1` was a major confound.

Curation note: C# `TileCurationEvaluator`'s default `max_untextured_chunk_fraction = 0.25` rejects 238 real `original_development` tiles as `whiteplate` (e.g. `16_33` has 90 textured chunks and `albedo_white_fraction = 0`), so the trainer must use `--no-curate` to keep all 292 tiles.

## Corrected operator commands (PowerShell 7, from `I:\parp\parp-tools`)

```powershell
$client = 'H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft'
$root   = 'I:\parp\parp-tools\wow-viewer'
$tiles  = (Get-ChildItem -LiteralPath "$root\output\minimap-lab\factors-development\development" -Directory |
           Sort-Object Name | ForEach-Object { $_.Name }) -join ','

# 1. Authoritative factor export: ADTs/minimaps ONLY from original_development, BLPs ONLY from MPQs
dotnet run --project "$root\tools\minimap-lab\WowViewer.Tool.MinimapLab\WowViewer.Tool.MinimapLab.csproj" -c Debug -- `
  export-factors --client-root $client --map development `
  --map-dir "$root\test_data\original_development\World\Maps\development" `
  --minimap-dir "$root\test_data\original_development\World\Textures\Minimap" `
  --tiles $tiles --out "$root\output\minimap-lab\factors-development-blp"

# 2. Fine-tune from the current best checkpoint (operator-owned GPU job)
#    --no-curate: C# TileCurationEvaluator's 0.25 untextured-chunk threshold rejects 238 real
#    original_development tiles as "whiteplate" (e.g. 16_33 has 90 textured chunks, albedo_white_fraction=0).
cd "$root\data-harvester"
uv run python scripts/minimap_lab_train.py `
  --data-root ..\output\minimap-lab\factors-development-blp `
  --input-mode real --sun-mode real_matched --no-curate `
  --init-from ..\output\minimap-lab\runs\stage2-development-v1\best.pt `
  --out ..\output\minimap-lab\runs\stage2-development-v2 `
  --epochs 60 --val-fraction 0.2 --device cuda

# 3. Independent held-out shade + end-to-end height checks
uv run python -u scripts/v325_stage2_ceiling.py `
  --checkpoint ..\output\minimap-lab\runs\stage2-development-v2\best.pt `
  --out-json ..\output\tmp\v325-stage2-development-v2.json
uv run python -u scripts/v325_end_to_end_height.py `
  --checkpoint ..\output\minimap-lab\runs\stage2-development-v2\best.pt `
  --out-json ..\output\tmp\v325-end-to-end-development-v2.json
```

## Training stall diagnosis (2026-12-27) — external VRAM contention

The v2 run stalled at epoch 29/60 (`ValLoss 0.6890`, `ShR 0.539`, `AlbPSNR 35.45` flat since epoch 25; epoch time rose 7.7s → 13.3 → 35.7 → 44.3s). `nvidia-smi` showed **15,657 / 16,376 MiB VRAM used (95.6%)** at 39% GPU util, with other workloads holding VRAM (operator confirmed: "we're using up the vram elsewhere on more important things"). Not a trainer bug; no process was killed and no code change was made.

`last.pt` is at epoch 29. When VRAM is free, resume without losing optimizer/scheduler/RNG state:

```powershell
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python scripts/minimap_lab_train.py `
  --data-root ..\output\minimap-lab\factors-development-blp `
  --input-mode real --sun-mode real_matched --no-curate `
  --init-from ..\output\minimap-lab\runs\stage2-development-v1\best.pt `
  --out ..\output\minimap-lab\runs\stage2-development-v2 `
  --epochs 60 --val-fraction 0.2 --device cuda --resume auto
```

Add `--batch-size 4` if the GPU must share VRAM with smaller workloads.

Proof boundary: build + 200 unit tests + bounded 2-tile authoritative probe + full 292-tile export. GPU training remains operator-owned.
