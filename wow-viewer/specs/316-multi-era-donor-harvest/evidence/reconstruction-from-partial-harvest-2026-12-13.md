# Receipt — reconstruction from the partial full-corpus harvest, 2026-12-13

**Scope:** the full seven-revision harvest was stopped by the operator during
the final build. Reconstruction was attempted with the revisions that had
already completed. This is a structural, real-data test only — no viewer,
visual, FPS, audio or client-load claim.

## Harvest state at the stop

`revisions.parquet` shows five `complete` revisions:

| Build id | rev_id | Tiles | Objects written | Verify |
|---|---|---|---|---|
| `3_3_5` (bounded T054 slice) | `01M9Q0BSYRZZEDFR3TRGDYAH49` | 1 | 1,553 | 1,553/1,553, `source_reads 0` |
| `0_5_3_3368` | `01M9Q6PN7KG4SZ52Q2EQY2XEXE` | 1,872 | 1,473,885 | 1,473,885/1,473,885, `source_reads 0` |
| `2_0_0_5610` | `01M9QB94A5KQXXBPPZTKZ3Q5M1` | 3,384 | 5,262,134 | 5,262,134/5,262,134, `source_reads 0` |
| `3_0_1_8303` | `01M9QRGXMW9T126DWCSXC910ZB` | 4,745 | 7,379,809 | 7,379,809/7,379,809, `source_reads 0` |
| `3_0_1_8334` | `01M9RAY7X5AE9RRR8CTEP8HMWA` | 4,745 | build complete; verify was still running when stopped | — |

Every completed revision's coverage reported `required_gaps 0`. The three
unharvested builds are `3_0_1_8391`, full `3_3_5` and `4_0_1_11927`. A leftover
`verify` subprocess from the stopped run was terminated before reconstruction.

## Reconstruction run

Target: 16 real Kalimdor tiles from revision `01M9QRGXMW9T126DWCSXC910ZB`
(3.0.1.8303), selected from the catalog's present `mcvt` rows.

| Command | Exit | Result |
|---|---|---|
| `dotnet <tool.dll> donor-archive-transfer --archive .../donor-archive --rev-id 01M9QRGXMW9T126DWCSXC910ZB --map Kalimdor --tiles 0_0,0_1,0_2,1_0,1_1,1_2,2_0,2_1,2_2,19_12,19_13,19_14,19_15,19_16,20_12,20_13 --out-dir .../output/reconstruction-2026-12-13` | 0 | `tiles_attempted 16`, `tiles_succeeded 16`, `tiles_failed 0`, `total_bytes 5,768,466`, `elapsed_ms 9,153` → 1.748 tiles/s, 0.601 MB/s; every tile `validation.valid true` |
| PowerShell loop `dotnet <tool.dll> adt validate <each of 16 files>` | 0 | `files=16 passed=16 failed=0` |

One tile (`Kalimdor_1_1`) carried real content: 1,142,010 bytes, MCAL, 83 MDDF
and 2 MODF placements, 30 model names and 2 world-model names. The other 15
were 308 KB terrain-only tiles — expected for the selected edge/ocean tiles.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Enough data was gathered to reconstruct | 5 complete revisions, 14,117,381 objects across the four verified full builds; 16/16 real tiles rebuilt |
| Reconstruction reads the datastore, not source clients | `terrain_source "archive"` on every tile; no client root passed to the transfer |
| Output is structurally valid | Batch `validation.valid true` on all 16; independent `adt validate` 16/16 `FAILED=0` |
| Throughput measured | 1.748 tiles/s, 0.601 MB/s for the 16-tile batch (single run, not a benchmark claim) |

## Boundaries

- The interrupted build (`3_0_1_8334`) had completed its build step but its
  `verify` was still running; it is marked `complete` in the registry but was
  not used as a reconstruction source here.
- No alpha→LK conversion; no visual, FPS, audio or client-load claim.
- The remaining three builds and the full verification sweep are still
  operator-owned; commands are in
  [`run-full-harvest-2026-12-13.ps1`](../../../../scripts/run-full-harvest-2026-12-13.ps1).
