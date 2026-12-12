# Quickstart: 315 — Donor Brush / Prefab Terrain Matcher

Replay the acceptance harness and the matching sweep from the corpora already on disk.
PowerShell 7, from the repository root. Build first:

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
```

## P0 — known mirror pair (Stonetalon ↔ Wetlands/Grim Batol, S1)

```powershell
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  brush-match `
    --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json `
    --original-root wow-viewer/test_data/original_development `
    --out wow-viewer/output/exports/donor-brush-matcher-p0 `
    --transform flipx
```

Expected: the Stonetalon target cells match Wetlands/Grim Batol donor cells under `flipx` with
≤1 yd WDL-anchor MAE; `transform-histogram.json` is dominated by `flipx` for that region.
(The exact region filter lands with the P0 task; until then the sweep covers the corpus and the
histogram is read region-by-region.)

## P1 — full-corpus transform- and Z-scale-aware sweep (S2)

```powershell
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  brush-match `
    --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json `
    --original-root wow-viewer/test_data/original_development `
    --out wow-viewer/output/exports/donor-brush-matcher-p1
```

Comparator: T014a baseline of 17,711 unique main cell matches; S2 requires a measured increase
with per-transform counts in the console summary.

## Gates after any transfer (P5)

```powershell
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  adt validate --input <output-dir>
dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- `
  adt mcvt-dump --input <output-dir>
```

`mcvt-dump` must show zero `wildSpans(>200yd)` caused by inner-zero signatures and zero
`nonFinite`. Visual proof stays operator-owned (G5).

## Status

Commands are contracts, not yet implemented — see [`tasks.md`](tasks.md) for the ordered build
order. P0–P2 need no Spec 313 dependency; `--from-datastore` activates with 313's C# reader.
