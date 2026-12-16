# Quickstart: Pre-Alpha Northrend Remix Map

**Feature**: `319-northrend-prealpha-remix` | **Date**: 2026-12-16

All commands run from `wow-viewer/data-harvester/` (Python) or `wow-viewer/` (dotnet) unless
stated. Client roots are runtime inputs (e.g. the staged 3.0.1 builds); never hardcode them.

## 0. Mosaic (landed)

```powershell
cd wow-viewer\data-harvester
uv run python scripts/v319_dev_minimap_mosaic.py --scale 1 --out-dir ..\output\tmp\v319
uv run python scripts/v319_dev_minimap_mosaic.py --scale 8 --out-dir ..\output\tmp\v319\overview
```

Outputs: `development-mosaic.png` (full), `development-mosaic-states.png`
(green = real terrain, amber = blank-with-minimap, dark = missing).

## 1. Chunk ledger (US1)

```powershell
uv run python scripts/v319_chunk_ledger.py `
  --archive ..\output\zarr\donor-archive `
  --dev-signals ..\output\zarr\donor-archive\revisions\01M9QRGXMW9T126DWCSXC910ZB\signals\development_nonweighted `
  --out ..\output\tmp\v319\chunk-ledger.parquet `
  --seeds ..\output\tmp\v319\seeds.json
```

> **Corrected 2026-12-16 (T001–T006 smoke)**: the dev signals live under the 3.0.1 revisions
> (`01M9QRGXMW9T126DWCSXC910ZB` = 8303, `01M9RAY7X5AE9RRR8CTEP8HMWA` = 8334) — `01M9Q6PN…` is the
> 0.5.3 revision. **Known gap**: the zarr currently holds only 9 blank `development_nonweighted`
> tiles; meaningful ledger coverage requires harvesting the full development map's signals into
> the zarr first (see tasks.md T004a).

Emits per-chunk ledger rows (channels `mcvt`/`alpha`/`mcnr`) with scores and named rejections.
`--seeds` carries the mosaic's hand-labeled regions and the Spec 318 verified regions as priors.

## 2. Stitch plan (US2a)

```powershell
uv run python scripts/v319_stitch_plan.py `
  --ledger ..\output\tmp\v319\chunk-ledger.parquet `
  --consensus-gate 0.6 --conflict-policy score-then-coherence `
  --out ..\output\tmp\v319\stitch-plan.json
```

Emits the stitch plan: per placed tile, `byte-copy` (whole-tile fast path) or `chunk-stitch`
(256 chunk entries, each a source or `hole`), plus the coverage report.

## 3. Stitch + assemble (US2b/c, C#)

```powershell
dotnet build wow-viewer\tools\inspect\WowViewer.Tool.Inspect\WowViewer.Tool.Inspect.csproj -c Debug
wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe `
  development-chunk-stitch `
  --client-root '<3.0.1 root 1>','<3.0.1 root 2>','<3.0.1 root 3>' `
  --plan ..\output\tmp\v319\stitch-plan.json `
  --out ..\output\exports\northrend-prealpha
```

Writes the ADTs (byte-copy fast path or per-chunk composition), synthesizes
`northrend_prealpha.wdt`/`.wdl`, exports minimaps, writes `manifest.parquet`.

## 4. Validate + determinism

```powershell
wow-viewer\tools\inspect\WowViewer.Tool.Inspect\bin\Debug\net10.0\WowViewer.Tool.Inspect.exe `
  adt validate --input-dir ..\output\exports\northrend-prealpha
# two-run determinism: repeat step 3 into a second dir, compare SHA-256
```

## 5. Viewer verdict (operator-owned)

Load `output/exports/northrend-prealpha` in the viewer; record the verdict in the spec's
`evidence/` directory. Objects render only where the viewing client resolves the donor's
3.0.1-era WMO/M2 paths (see research.md R6).
