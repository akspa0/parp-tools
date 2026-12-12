# Ghost/PM4 donor ADT spike-terrain fix · 2026-12-12

Operator report: every donor-written tile in
`output/exports/original-wdl-donors/ghost-inspection/World/Maps/development/` renders as vertical
spikes / inverse terrain patches instead of a solid mesh. Reproduced and root-caused; fix verified by
regeneration and a unit test.

## Root cause

The ghost producer chain (`GhostPortalAdtWriter` → `MuseumPm4MapMerger.Merge` → `WriteGhostTile`)
lost the inner MCVT layer:

1. [`BuildCoarseField`](../../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs) writes
   only same-parity dense cells (MCVT vertices exist only at even/even outer and odd/odd inner
   positions); mixed-parity cells kept the array default `0`.
2. `EdgeOf` sampled the neighbour edge arrays at **all** 257 indices, so mixed-parity edge samples
   read as the real value `0`, not "unknown".
3. The Coons interior blend at an odd/odd cell averages four edge samples — all mixed-parity zeros —
   so `neighbourField[odd, odd] == 0` exactly.
4. `WriteGhostTile` samples inner-layer MCVT vertices at odd/odd cells and wrote `0 − baseHeight`,
   putting every inner vertex at absolute Z 0 while outer vertices kept real heights (~200–300 yd).
   Each quad then has two corners at real height and two at 0 → the spike curtain.

History note: the T012-era code (commit `c3b4df63`) additionally used a block-order `McvtToDense`
(81 outer + 64 inner) instead of the on-disk row-interleaved order; the current HEAD mapping is
interleaved-correct, but the zero-leak above is live in HEAD and reproduces byte-identically.

## Evidence (before → after, tile 31_20)

| Metric (`adt mcvt-dump`) | before | after |
|---|---|---|
| chunks with >200 yd rel span | 250/256 | 0/256 |
| inner-row absolute Z | all 0.00 | 206.34…210.06 (smooth) |
| tile abs min | 0.000 | 147.491 |

New diagnostic command: `inspect adt mcvt-dump --input <file.adt|dir> [--first <n>]`
([`AdtMcvtDumpSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/AdtMcvtDumpSupport.cs)) —
per-chunk base height, MCVT rel/abs min/max/span, non-finite count, and an interleaved 9/8 row dump
of chunk (0,0). This is the tool that localized the defect; keep it for every donor-write review.

## Fix

- `MuseumPm4MapMerger.BuildCoarseField(adt, mcin, nanUnwritten = false)`: optional NaN init for
  unwritten cells (default preserves the MPRR refinement path, which treats 0 as a real value).
- `EdgeOf` now builds its edge arrays from the NaN-initialised field and calls the new
  `FillMixedParityEdgeSamples`, which replaces each odd-index edge sample with the average of its
  even-index neighbours (NaN-safe). Missing neighbours stay NaN, so `WriteGhostTile` falls through to
  the MH2O/WL*/IDW anchors instead of writing 0.
- `BuildNeighbourField` made `internal` for the regression test;
  `WowViewer.Core.IO.csproj` gained `InternalsVisibleTo WowViewer.Core.Tests`.

## Validation

- `inspect pm4-investigation ghost-portal-adt --pm4-src test_data/development/... --base
  test_data/WoWMuseum/335-dev/... --out output/exports/ghost_portal_adt_mcvt-fix-check2 --wdl
  test_data/original_development/...` → 44 rebuilt / 0 problem tiles (exit 0; the pre-existing
  "43 rebuilt vs 44 expected" producer warning is unchanged and separate).
- `adt mcvt-dump` over the fresh output: no rebuilt tile shows the inner-zero signature.
- `dotnet test --filter FullyQualifiedName~GhostCoonsMixedParity` → 2/2 passed
  ([`GhostCoonsMixedParityTests.cs`](../../../tests/WowViewer.Core.Tests/GhostCoonsMixedParityTests.cs);
  asserts odd/odd cells use interpolated edge values, uncovered edges stay NaN).
- Focused suites `GhostPortal|TransplantTerrainOnly|DonorMeshTransfer|CleanDevelopmentMap` → 14/14.
- Full-solution build blocked only by the running viewer process locking DLL copies (PID 59920);
  all projects compiled.

## Operator-owned follow-ups

1. Re-run `scripts/Build-OriginalWdlDonors.ps1` (or the ghost producer + `DonorGhostInspection`
   export) to regenerate `original-wdl-donors/ghost-inspection` from the fixed writer, then re-proof
   in the viewer (G5). The old folders are stale output, not a code state.
2. Viewer visual proof of the regenerated tiles.
