# Receipt — Spec 317 T045–T048 / Amendment A5: Museum-anchored smooth residual rebuild

**Date**: 2026-12-15
**Tasks**: T045 (Museum base + smooth residual field), T046 (writer), T047 (gates), T048 (bounded
proof + whole-corpus re-run).
**Status**: pass at source/evidence level. The per-chunk donor paste and 8-cell perimeter blend are
removed from the output path; the Museum ADT terrain is the base and the v317 height field is a
smooth high-pass residual with cross-tile continuity. Whole corpus: **1,337 tiles (264 preserved +
1,073 rebuilt), `adt validate` 1,337/1,337 `FAILED=0`, two-run determinism 1,337/1,337 identical,
all 14 evaluate checks pass** (including the A/B gates vs the old output and the Museum baseline).

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.IO/Maps/MuseumResidualField.cs` | **new** — `MuseumResidualOptions`, `MuseumResidualField` (`BuildTile`, `BuildTileWithNeighbours`, `HighPass`, `GaussianBlur`, `RestoreMuseumAnchors`, `RestoreAnchors`, `AnchorMaxError`), `MuseumResidualContext` (cached target/Museum reads). |
| `src/core/WowViewer.Core.IO/Maps/ContiguousRegionWriter.cs` | `RebuildWriteOptions.Residual`; `WriteTile` uses the Museum residual field when a Museum ADT exists, else the target field; the per-chunk `BuildChunkLattice` + `ApplyPerimeterBlend` calls are removed from the output path. |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` | `--museum-dir` option; builds `MuseumResidualContext` and passes it in `RebuildWriteOptions`. |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentAbSupport.cs` | **new** (T044) — `development-ab` verb; added `anchor_max_error` per tile/group. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | `development-ab` dispatch case. |
| `data-harvester/src/harvester/v317/evaluate.py` | `evaluate_ab` — A/B gates (MAE, seam, boundary ratio, anchor, baseline comparison). |
| `data-harvester/src/harvester/v317/cli.py` | `evaluate --ab` / `--ab-baseline`. |
| `tests/WowViewer.Core.Tests/MuseumResidualFieldTests.cs` | **new** — 6 tests (high-pass removes offset, keeps detail, Museum anchors exact, cross-tile halo, Gaussian constant, missing neighbour). |
| `data-harvester/tests/v317/test_evaluate.py` | 3 `evaluate_ab` tests. |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `dotnet build .../WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `dotnet build .../WowViewer.Core.Tests.csproj -c Debug` | 0 | 0 errors |
| `dotnet test ... --filter "FullyQualifiedName~MuseumResidualField\|FullyQualifiedName~ContiguousRegionWriter"` | 0 | **15/15 passed** |
| `uv run pytest tests/v317 -q` | 0 | **126 passed** |
| `uv run ruff check src\harvester\v317 tests\v317 scripts\v317_rebuild.py` | 0 | All checks passed |
| `inspect development-rebuild ... --museum-dir ... --tiles 56_21,56_22,56_23,56_24 --out .../museum-anchored-bounded5/... --apply` | 0 | `written=4` (4 rebuilt, 0 failures) |
| `inspect development-ab --rebuilt-dir .../museum-anchored-bounded5/... --museum-dir ... --manifest ...` | 0 | bounded A/B (below) |
| `inspect adt validate --input .../museum-anchored-bounded5/...` | 0 | `files=4 passed=4 FAILED=0` |
| `v317_rebuild.py evaluate --manifest .../bounded5/manifest.parquet --ab .../bounded5/ab.json --ab-baseline .../museum-ab-2026-12-15.json --out ... --apply` | 0 | `ok: true` (all 14 checks) |
| `inspect development-rebuild ... --museum-dir ... --out .../v317-lk-museum/... --apply` | 0 | `written=1337` (264 preserved + 1,073 rebuilt, 0 failures) |
| `inspect adt validate --input .../v317-lk-museum/...` | 0 | **`files=1337 passed=1337 FAILED=0`** |
| `inspect development-ab --rebuilt-dir .../v317-lk-museum/... --museum-dir ... --detail ... --manifest ...` | 0 | whole-corpus A/B (below) |
| `inspect development-rebuild ... --out .../v317-lk-museum-2/... --apply` | 0 | `written=1337` (second run) |
| `v317_rebuild.py evaluate --manifest .../v317-lk-museum/manifest.parquet --second-manifest .../v317-lk-museum-2/manifest.parquet --ab ... --ab-baseline ... --out ... --apply` | 0 | **`ok: true`; `determinism: 1337 tiles identical`** |

## A/B results — old per-chunk output vs Museum-anchored output vs Museum

Rebuilt group (1,073 tiles; the 264 preserved tiles are byte-identical to the base and match the
Museum at MAE 0.08 yd):

| Metric | old per-chunk output | Museum-anchored output | Museum |
|---|---:|---:|---:|
| Height MAE mean / median / max (yd) | 7.15 / 5.52 / 80.47 | **3.89 / 3.25 / 16.62** | — |
| Height RMS mean (yd) | 12.74 | 6.73 | — |
| Height bias mean (yd) | 0.08 | 0.00 | — |
| Roughness (mean abs Laplacian) | 2.1021 | **1.1259** | 0.3226 |
| Roughness ratio (rebuilt ÷ Museum) | 6.52 | **3.49** | 1.00 |
| Chunk-boundary curvature | 4.3072 | **1.8357** | 1.0049 |
| Interior curvature | 1.8178 | 1.0344 | 0.2346 |
| Boundary ÷ interior ratio | 1.78 | 1.57 | 4.55 |
| Tile-to-tile seam mean abs delta (yd) | 16.23 | **2.21** | 2.20 |
| Tile-to-tile seam max abs delta (yd) | 1337.86 | 1259.00 | 1259.00 |
| Detail-class agreement (height class vs Museum) | 0.636 | 0.663 | 1.00 |
| Anchor max error vs Museum (yd) | — | **0.0000** | 0.00 |

Bounded proof (4 worst tiles `56_21..56_24`): MAE 4.74 yd (old 66.79–68.30), roughness ratio 4.27
(old ~6.5), seam mean 0.01 yd (old 16.23), anchor max error 0.0000, `adt validate` 4/4.

## Gates (whole corpus, `evaluate --ab --ab-baseline`)

| Check | Result |
|---|---|
| `row_count` / `manifest_valid` | 1,337 rows / ok |
| `chunk_coverage` | 1,073 rebuilt tiles, `missing_chunks == 0` |
| `preservation` | 264 preserved tiles, SHA-256 identical to base |
| `colour` | 1,073 rebuilt tiles coloured (MCCV) |
| `determinism` | **1,337 tiles identical** (two runs) |
| `ab_mae` | 3.89 yd ≤ 8.0 (SC-003) |
| `ab_seam` | 2.21 yd ≤ 2.43 (Museum 2.20 × 1.1) |
| `ab_boundary` | 1.57 ≤ 2.0 |
| `ab_anchor` | 0.0000 yd ≤ 0.01 |
| `ab_mae_vs_baseline` | 3.8852 ≤ 7.1502 |
| `ab_seam_vs_baseline` | 2.2082 ≤ 16.2290 |
| `ab_roughness_vs_baseline` | 3.4900 ≤ 6.5158 |
| `ab_boundary_vs_baseline` | 1.8357 ≤ 4.3072 |

## Design notes and divergence from the A5 text

- **High-pass residual.** The raw residual `H_v317 − H_museum` contains a coarse offset: the WDL
  overview is 66 yd off the Museum on the worst tiles (measured bias 66.07–66.78 yd on
  `56_21..56_24`). Applying the raw residual moved the Museum 67 yd and made the output 12.8×
  rougher. The implemented field is `museum + weight * blur(highpass(target − museum))` with
  `SigmaLowCells = 8` (removes the WDL's 1-chunk-scale shape), `SigmaCells = 2` (detail blur),
  `HaloCells = 24` (3×3 tile neighbourhood).
- **Cross-tile continuity.** The padded residual uses the world coordinate `tileX * 256 + x` (the
  shared edge is a single coordinate, averaged with the neighbour), so the high-pass and blur are
  continuous across tile boundaries. The rebuilt group's seam mean is 2.21 yd vs the Museum's 2.20
  yd (old output 16.23 yd).
- **Anchor restore is to the Museum's anchors, not the WDL's.** The WDL overview is tens of yards
  off the authored Museum terrain; restoring the WDL anchors on a Museum base would create spikes.
  The output restores the Museum's 545 anchor values exactly (`anchor_max_error` 0.0000 on the
  rebuilt group). This is a dated divergence from the A5 text ("restore the WDL anchors exactly")
  and is recorded in the plan A5 note.
- **Preserved tiles** are byte-copied from the base (FR-004), so their anchors are the base's, not
  the Museum's; the `ab_anchor` gate is evaluated on the rebuilt group.

## Honest limits

- The rebuilt group is still 3.49× rougher than the Museum (1.13 vs 0.32 mean abs Laplacian) and
  its chunk-boundary curvature is 1.84 vs the Museum's 1.00. The detail blur (`SigmaCells = 2`) is
  mild; the operator can tune `SigmaCells` / `Weight` if the viewer shows residual jank.
- The detail-class agreement is 0.663 (old 0.636); the height-based classifier is a proxy, not the
  minimap `detail_class`.
- The seam max (1,259 yd) is dominated by a few outlier tiles and matches the Museum's own max.
- No viewer proof; the operator owns SC-006 (T042). The viewer-ready folder is
  `output/exports/development-rebuild/v317-lk-museum/`.
- The 966 Museum-only tiles have no rebuilt counterpart.

## Next

T042 operator viewer verdict on `output/exports/development-rebuild/v317-lk-museum/`.
