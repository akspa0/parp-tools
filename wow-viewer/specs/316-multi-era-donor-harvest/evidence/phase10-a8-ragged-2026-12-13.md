# Receipt — Spec 316 A8 ragged lanes (2026-12-13)

**Date**: 2026-12-13 · **Scope**: `mddf`, `modf`, `mmdx`, `mwmo`, `mtex_texture_paths` are now
stored and consumed. A rebuilt tile carries MTEX names, model names and placements.

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/contracts.py` | `_ragged_supported`; `mddf`/`modf`/`mmdx`/`mwmo`/`mtex_texture_paths` supported; ragged presence shapes |
| `data-harvester/src/harvester/v316/verify.py` | ragged structural check (`row_count`/`row_bytes`/rows); bytes plausibility skip; `verify_archive` reads the per-tile `.bin` |
| `data-harvester/src/harvester/v316/store.py` | `_write_ragged_payload` writes `signals/<map>/<kind>/tiles/<tile_y>_<tile_x>.bin` + presence |
| `data-harvester/tests/v316/test_ragged.py` | round-trip: mddf/modf/mtex files, header, `verify_archive` ok |
| `data-harvester/tests/v316/test_contracts.py` | supported-kind test updated for ragged placements |
| `data-harvester/tests/v316/test_verify.py` | unsupported-kind test uses `liquid_instances` |
| `src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs` | `DonorRaggedPayload` + `ReadRagged` |
| `tests/WowViewer.Core.Tests/DonorArchiveReaderTests.cs` | `ReadRagged_ParsesHeaderAndRows` |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs` | emits `mtex_texture_paths`, `mmdx`, `mwmo`, `mddf`, `modf`; `WriteRagged`; MDDF/MODF serializers |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveTransferSupport.cs` | reads ragged lanes; parses MTEX/MMDX/MWMO/MDDF/MODF; sets `LkAdtData` names + placements |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `108 passed in 56.93s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` | 0 | `All checks passed!` |
| `dotnet build WowViewer.slnx -c Debug` | 0 | `0 Error(s)` |
| `dotnet test ... --filter "FullyQualifiedName~DonorArchiveReader"` | 0 | `4/4 passed` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| Ragged payload contract | `test_ragged_frames_round_trip`: `mddf` file header `(2, 36)`, rows byte-identical; `mtex` rows byte-identical |
| A2 gate accepts ragged | `verify_archive` returns `ok=True`, `source_reads=0` |
| C# reader | `ReadRagged_ParsesHeaderAndRows`: row count/bytes/rows, missing tile returns null |
| Transfer carries placements | `DonorArchiveTransferSupport` parses MDDF/MODF rows into `LkMddfEntry`/`LkModfEntry` and MTEX/MMDX/MWMO into names; summary reports `placements`, `texture_names`, `mddf`, `modf` |
| Export emits ragged | `LkDefaultKinds` includes the five kinds; `WriteRagged` writes the header + rows |

## 4. Open (not claimed)

- **Real-archive CLI parity** is operator-owned (T015/T016). The transfer is unit-tested at the
  reader/encoder level; a real donor tile byte-match is not claimed.
- **`liquid_instances` and `pm4_*`** remain registered ragged kinds with no writer.
- **`mmid`/`mwid`** are derived by `LkAdtWriter` from the name lists; they are not stored.

## 5. Verdict

A8 is landed at source/evidence level. The archive now carries the placement and name lanes,
and the transfer rebuilds a tile with terrain + MCCV + MCLY/MCAL + MTEX + MMDX/MWMO + MDDF/MODF.
