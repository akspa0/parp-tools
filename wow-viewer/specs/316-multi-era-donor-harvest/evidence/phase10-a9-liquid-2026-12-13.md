# Receipt — Spec 316 A9 liquid lane (2026-12-13)

**Date**: 2026-12-13 · **Scope**: `liquid_present`, `liquid_height`, `liquid_type_256` are
emitted per chunk and consumed by the transfer.

## 1. Files changed

| file | purpose |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs` | `liquid_*` kinds in `LkDefaultKinds`; `BuildLiquidCells` flattens MH2O/MCLQ layers into the 9×9 grid; per-chunk emission |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | reads the three liquid signals; `BuildLiquid` rebuilds `AdtLiquidChunk`; summary reports `liquid` |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `dotnet build WowViewer.slnx -c Debug` | 0 | `0 Error(s)` |
| `dotnet test ... --filter "FullyQualifiedName~LkAdt\|FullyQualifiedName~DonorArchiveReader"` | 0 | `29/29 passed` |
| `uv run pytest tests/v316 -q` | 0 | `108 passed in 54.43s` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| Liquid cells emitted | `BuildLiquidCells` fills 81 cells from each `AdtLiquidLayer` rect; absent cells `present=0`, `height=NaN`, `type=0` |
| Transfer rebuilds liquid | `BuildLiquid` returns null when no cell is present; otherwise one full-chunk `AdtLiquidLayer` (`HeightDepth`, 9×9 heights) |
| No regression | solution build 0 errors; `LkAdt` + `DonorArchiveReader` 29/29; Python 108/108 |

## 4. Open (not claimed)

- **Real-archive CLI parity** is operator-owned. The liquid lane is exercised at the
  encoder/reader level; a real donor tile byte-match is not claimed.
- **Multi-layer liquid** is flattened to one full-chunk layer; per-layer rects and
  fishable/deep masks are not preserved yet.
- **`liquid_instances`** (the ragged per-instance table) remains unwritten.

## 5. Verdict

A9 is landed at source/evidence level. A rebuilt tile now carries terrain + MCCV + MCLY/MCAL +
MTEX + MMDX/MWMO + MDDF/MODF + liquid.
