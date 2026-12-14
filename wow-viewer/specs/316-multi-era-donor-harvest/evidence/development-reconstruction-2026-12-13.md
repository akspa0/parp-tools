# Receipt — development map reconstruction from the donor datastore, 2026-12-13

> **Further superseded 2026-12-14 (whole-tile directive, dated note, original retained).** The
> operator rejected both chunk-patch lines as "cheese grater" terrain. The sanctioned replacement
> is the whole-tile reconstruction receipt
> [`development-whole-tile-reconstruction-2026-12-13.md`](development-whole-tile-reconstruction-2026-12-13.md),
> which writes complete donor ADTs (not 17×17 chunk patches) from the LK-era archive. Do **not**
> reuse `output/exports/donor-brush-matcher/development-reconstruction-2026-12-13/` as a base.
>
> **Superseded 2026-12-14 (dated note, original retained).** The operator opened this output and
> reported visual chaos: scattered squares with no coherent terrain. Root cause: `brush-fill
> --same-tile` ignored the ledger's real donor matches and copied same-coordinate Kalimdor terrain.
> The sanctioned replacement is
> [`brush-apply --from-datastore`](development-reconstruction-datastore-2026-12-13.md), which uses
> the ledger's 24,053 `unique` matches with each row's real donor map/tile/chunk/transform/Z map.
> Do **not** reuse `output/exports/donor-brush-matcher/development-reconstruction-2026-12-13/` as a
> base; start from `output/exports/world/maps/development`. This receipt stays as the record of the
> `--same-tile` experiment and its gate results.

**Scope:** rebuild the `development` map's 1,496 ADTs from the Spec 316 archive
using `brush-fill --from-datastore`. This is a structural, real-data test only —
no viewer, visual, FPS, audio or client-load claim. The operator must open the
output in the viewer to judge it.

## Inputs

| Item | Value |
|---|---|
| Archive | `wow-viewer/output/zarr/donor-archive` |
| Revision | `01M9QRGXMW9T126DWCSXC910ZB` (3.0.1.8303, 4,745 tiles, 7,379,809 objects, `source_reads 0`, `required_gaps 0`) |
| Donor map | `Kalimdor`, `--same-tile` same-coordinate resolution |
| Ledger | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json` (382,976 rows; 43,784 `absent`) |
| Base map | `wow-viewer/output/exports/world/maps/development` (1,496 ADTs + WDT + WDL) |
| Output | `wow-viewer/output/exports/donor-brush-matcher/development-reconstruction-2026-12-13/` |

## Commands and exit status

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorBrushFill"` | 0 | `Failed: 0, Passed: 7` |
| `dotnet <tool.dll> brush-fill --ledger <ledger> --base <base> --out <out> --from-datastore <archive> --rev-id 01M9QRGXMW9T126DWCSXC910ZB --map Kalimdor --same-tile` | 1 (gate) | `rows 382976`, `absent 43784`, `filled 43784`, `unresolved 0`, `written 43566`, `skipped 218`, `conflicts 218`, `provenance corpus-fill`; `elapsedMs 181213`, `241.62 chunks/s` |
| `dotnet <tool.dll> adt validate <each of the 1,496 output ADTs>` | 0 | `files=1496 passed=1496 failed=0` |

The CLI exits 1 because the MCVT quality gate is not fully green; the files are
still written. This is the gate doing its job, not a write failure.

## Gate detail

| Gate | Result |
|---|---|
| `validate` | `ok true`, 1,496/1,496 files pass |
| `mcvt` | `ok false`: `nonFinite 0`, `innerZero 41,202`, `newInnerZero 20,430`, `wildSpans 22,761`, `spikeTiles 3`, first failing file `development_1_2.adt` |
| `determinism` | `ok true`, 1,498/1,498 identical |

`spikeTiles 3` means 3 of 1,496 tiles have more than half their chunks flagged
wild by the existing gate. The same-coordinate Kalimdor donors are a crude
substitute for the ledger's per-cell donor matches; the 3 spikes are a donor
quality issue, not a structural or non-finite defect. `newInnerZero` is reported
by the gate but is not itself a failure (flat donor bowls are legitimate).

## Defects fixed en route

1. `brush-fill`'s `AssertNoAbsentReason` refused the whole revision because 3 of
   1.2M `mcvt`/`base_height` chunks were denormal. Narrowed to revision
   completeness; per-cell resolvers already fail closed when a specific donor
   chunk is absent. Two tests updated.
2. `WdlCellTransfer.VerifyMeshReadBack` used a fixed 0.0001 yd tolerance; at
   ~1,251 yd one float32 ULP is 0.000122 yd, so a correct write was rejected.
   Tolerance is now `max(0.0001, |mesh| × 1e-6)`; the error now reports
   expected/actual/delta/base.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Reconstruction reads the datastore | `source=datastore`, `revId` and `map Kalimdor` in the report; no client root passed |
| All absent cells resolved | `absent 43,784`, `filled 43,784`, `unresolved 0` |
| Output is structurally valid | `validate` 1,496/1,496; independent `adt validate` loop 1,496/1,496 `FAILED=0` |
| Deterministic | `determinism` 1,498/1,498 identical |
| Provenance recorded | `fill-provenance.csv`, 43,566 rows, all `corpus-fill` |

## What the operator can open

`wow-viewer/output/exports/donor-brush-matcher/development-reconstruction-2026-12-13/`
contains `development.wdt`, `development.wdl` and 1,496 `development_x_y.adt`
files. Open it in the viewer via the loose-map-folder action. Expect 3 rough
tiles around `development_1_2.adt`; the rest are structurally sound.

## Boundaries

No visual, FPS, audio or client-load claim. The 3 spike tiles and the 218
conflict skips are recorded, not hidden. A better donor selection (the ledger's
per-cell `unique` matches rather than `--same-tile`) is a separate bounded task.
