# Receipt — Spec 316 Phase 9 (T038–T040) final audit

**Date**: 2026-12-13 · **Scope**: documentation sync, operator runbook, final audit.
**No operator-owned run was executed.**

## 1. Files changed

| file | purpose |
|---|---|
| `wow-viewer/docs/donor-archive-runbook.md` | PowerShell 7 runbook for harvest, verify, fetch, correlate, embed, replay, coverage, completeness, DBC/texture/minimap/control, zero-source-read proof |
| `wow-viewer/specs/316-multi-era-donor-harvest/tasks.md` | T038–T040 marked complete; T035/T036 recorded open with dated notes |
| `wow-viewer/specs/STATUS.md`, `memory-bank/activeContext.md`, `memory-bank/progress.md` | phase status and receipts |
| `src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs` | C# plain-file Zarr v3 reader (T035 prerequisite) |
| `tools/inspect/WowViewer.Tool.Inspect/DonorArchiveCompleteTileSupport.cs` | `donor-archive-complete-tile` command |
| `tests/WowViewer.Core.Tests/DonorArchiveReaderTests.cs` | 3 reader tests |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `97 passed in 32.07s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py scripts/v316_finetune_embedding.py` | 0 | `All checks passed!` |
| `dotnet build .../WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded.` |
| `dotnet build WowViewer.slnx -c Debug` | 0 | `Build succeeded.` |
| `dotnet test ... --filter "FullyQualifiedName~DonorArchiveAddress"` | 0 | `14/14 passed` |
| `dotnet test ... --filter "FullyQualifiedName~DonorArchiveReader"` | 0 | `3/3 passed` |
| `dotnet ... donor-archive-complete-tile --archive ... --map MapA --tile 12_28` | 0 | `{"complete":false,"missing_groups":["mccv","textures","placements"],...}` |
| C# `tensorstore` search (`*.cs`) | — | `0 results` (FR09: no C# TensorStore binding) |
| tasks audit | — | `done=36 open=4 receipt_links=36` |

## 3. FR / amendment traceability

| requirement | landed tasks | receipt |
|---|---|---|
| FR01 / FR01a direct addressing | T002, T006, T008, T012, T026 | phase1-2, phase3, phase6 |
| FR01b cross-map correlation | T018–T021 | phase4 |
| FR02 lossless raw custody | T028 registry; blob storage open | phase7 (gap recorded) |
| FR03 accounting / absent-with-reason | T011, T014, T032 | phase3, phase7 |
| FR04 embedding suggestions | T022, T023 | phase5 |
| FR05 zero-source-read verification | T009, T026 | phase1-2, phase6 |
| FR06 revisions / resume | T006, T013 | phase1-2, phase3 |
| FR07 complete signal corpus | T028, T032 | phase7 |
| FR08 DBC names | T030 | phase7 |
| FR09 Python-owned TensorStore | T004, T012, T026 | phase1-2, phase3, phase6 |
| FR10 stream seam | T012, T026 | phase3, phase6 |
| A1 texture-PNG lane | T031 | phase7 |
| A2 verified data only | T007, T014, T037 | phase1-2, phase3, phase8 |
| A3 synthesized minimaps + control | T033, T034 | phase7 |

## 4. Open tasks (not marked complete)

- **T015** bounded real 0.5.3 run — operator-owned.
- **T016** full seven-revision harvest — operator-owned.
- **T035** whole-tile transfer carries MCCV + MCLY/MCAL + MDDF/MODF — the C# plain-file
  Zarr v3 reader is landed (`DonorArchiveReader.cs`, 3/3 tests) and the completeness command
  consumes it; the transfer command wiring remains.
- **T036** PM4/MPRR terrain-recovery lane as donor source — archive wiring and per-tile
  provenance not implemented.

## 5. Residual gaps (recorded, never zero-filled)

- Raw custody blobs (`raw_adt`/`raw_wdl`/`raw_wdt`/`raw_chunk`) are emitted by the exporter
  but the store marks them `structural.kind` absent until blob storage lands.
- Ragged kinds (`mddf`, `modf`, `liquid_instances`, `mtex_texture_paths`, `pm4_*`) are
  registered but not written; the mask math is ready for them.
- DB2 (Cataclysm+) DBC tables are recorded missing; the C# `DbcTableLoader` is the authority.
- BLP→PNG decode is C#/operator; the Python lane stores decoded PNGs and measures alpha.
- Real-client ADT parity, Spec 315 gates and every G5 proof are operator-owned.

## 6. Verdict

The agent-buildable Spec 316 surface is landed and receipted: Phase 1+2, Phase 3 US1,
Phase 4 US2, Phase 5 US2b, Phase 6 US3, Phase 7 US4, and the Phase 8 completeness audit.
The remaining work is operator-owned runs (T015/T016/T024), the C# archive reader +
transfer/PM4 wiring (T035/T036), and real-client proof.
