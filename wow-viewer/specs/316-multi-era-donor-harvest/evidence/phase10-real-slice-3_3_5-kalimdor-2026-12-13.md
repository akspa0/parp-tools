# Spec 316 — bounded real 3.3.5 Kalimdor slice (operator-authorized)

**Date:** 2026-12-13 · **Scope:** 2 real tiles (`Kalimdor_0_0`, `Kalimdor_1_0`) from a real
3.3.5 client, end to end: export → build → finalize → verify → transfer → A2 gate.
**Status:** complete at source/evidence level. Operator authorized this bounded run.

## Client and source mode

- Client root: `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft`.
- The client has a loose `World\Maps` containing only `development` and `parp2026`, so the
  exporter's auto mode would never see the retail maps. Added `--source auto|loose|mpq`;
  this run used `--source mpq`.
- **Azeroth ADTs are not present in this client's MPQs** (the listfile cache has
  `Kalimdor_0_0.adt` but no `Azeroth_0_0.adt`). Kalimdor was used, per the operator's
  "test on azeroth or kalimdor".

## Commands and results

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `donor-archive-export --client-root <3.3.5> --build-id 3_3_5 --maps Kalimdor --tiles 0_0,1_0 --kinds all --source mpq --workers 4 --out-frames …/export-3_3_5.d316` | 0 | `tiles=2`, `frames=3614`; `mcvt 512`, `base_height 512`, `mcnr 512`, `mcsh 512`, `liquid_* 512`, `mcly_texture_ids 2`, `alpha_256 2`, `mtex_texture_paths 2`, `mddf 2`, `modf 2`, `wdl_* 2`, `raw_adt 2` |
| 2 | `v316_dataset.py build --archive …/archive --build-id 3_3_5 --frames …/export-3_3_5.d316 --apply` | 0 | `objects_written=3096`, `objects_failed=0`, `absent_recorded=518`; unavailable only `alpha_256` (`mcal_missing`), `mcsh` (`mcsh_size_504`), `raw_*` (`unsupported_kind`) |
| 3 | `v316_dataset.py finalize --rev-id 01M9PPAM7A80Y19HZ35G1S06BT --apply` | 0 | `state=complete`, `objects_written=3096`, `objects_failed=0` |
| 4 | `v316_dataset.py verify --rev-id 01M9PPAM7A80Y19HZ35G1S06BT --no-source-reads` | 0 | `{"checked":3096,"failures":[],"ok":true,"source_reads":0}` |
| 5 | `donor-archive-transfer --archive …/archive --rev-id 01M9PPAM7A80Y19HZ35G1S06BT --map Kalimdor --tile 0_0 --out …/Kalimdor_0_0.adt` | 0 | `terrain_source=archive`, `bytes=421324`, `chunks=256`, `mcly_layers=true`, `liquid=true`, `texture_names=true`, `validation.valid=true` |
| 6 | `adt validate …/Kalimdor_0_0.adt` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 odd=0 mcnk=256`; top-level `MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MH2O MTXF` |
| 7 | `donor-archive-export --client-root …/gate-root --build-id 3_3_5 --maps Kalimdor --tiles 0_0 --kinds all --source loose --out-frames …/gate-frames.d316` | 0 | `frames=1806`; `mcvt/base_height/mcnr/mcsh/liquid_* 256` each |
| 8 | `v316_dataset.py build --archive …/gate-archive --build-id 3_3_5 --frames …/gate-frames.d316 --apply` | 0 | `objects_written=1546`, `objects_failed=0`, `absent_recorded=260`; unavailable only `alpha_256` (`mcal_missing`), `mcsh` (`mcsh_missing`), `raw_adt` (`unsupported_kind`), `wdl_*` (`wdl_tile_missing`) |
| 9 | `v316_dataset.py finalize --rev-id 01M9PPG1MR7HQK6QWEREEKEW3X --apply` | 0 | `state=complete`, `objects_written=1546`, `objects_failed=0` |
| 10 | `v316_dataset.py verify --rev-id 01M9PPG1MR7HQK6QWEREEKEW3X --no-source-reads` | 0 | `{"checked":1546,"failures":[],"ok":true,"source_reads":0}` |
| 11 | `uv run python ../output/tmp/t036-real/audit_real.py` | 0 | `chunks=256 mismatches=0`; terrain `abs Z [-515.187, -512.350] span=2.837 yd`; `REAL-SLICE AUDIT PASSED` |
| 12 | `uv run pytest tests/v316 -q` | 0 | `114 passed in 66.72s` |
| 13 | `dotnet test … --filter "FullyQualifiedName~DonorArchiveReader"` | 0 | `Passed! Failed: 0, Passed: 6` |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Real 3.3.5 data exports through the frozen readers | #1: 3614 frames from `Kalimdor_0_0`/`Kalimdor_1_0`, including `raw_adt` |
| Real archive ingests with the A2 gate | #2: 3096 written, 0 failed; every unavailable signal named |
| Archive verifies with zero source reads | #4: `ok:true`, `source_reads:0` |
| A real tile rebuilds from the archive | #5: 421,324-byte ADT, 256 chunks, MCLY + liquid + texture names |
| Rebuilt tile is structurally valid | #6: `passed=1 FAILED=0`, `mcnk=256`, MH2O/MTXF present |
| Rebuilt tile passes the A2 gate | #7–#10: 1546 written, 0 failed, 260 absent-with-reason, `verify --no-source-reads` `ok:true` |
| Rebuilt terrain is the archive's terrain | #11: 256 chunks, 0 mismatches, non-flat span 2.837 yd |
| No regression | #12 `114 passed`, #13 `6 passed` |

## Defects found and fixed by the real run

1. **Loose `World\Maps` shadowed the MPQs.** Added `--source auto|loose|mpq` to
   `donor-archive-export`; `mpq` forces the archive path even when a loose map folder exists.
2. **Map-level raw frames were rejected.** `raw_wdt`/`raw_wdl` carry `tile_x = tile_y = -1`;
   `validate_header` now allows that for raw map-level blobs.
3. **Unsupported kinds failed the whole ingest.** `raw_*` is registered but not yet written;
   `store.write_frame` now records it absent with `unsupported_kind` instead of raising.
4. **The A2 position check used the tile origin for every chunk.** A real MCNK's
   `posX`/`posY` are the chunk's own position: `origin − row/col × 33.333`. Fixed in
   `verify.py` and in `donor-archive-transfer` (which had written the tile origin for every
   chunk). Measured on the real ADT: chunk `(ix=1, iy=0)` has `posY = 17033.332`.

## Honest limits

- Two tiles only; this is a bounded slice, not the full harvest.
- `mcsh` is recorded absent on the real Kalimdor ADT with `mcsh_size_504`: the reader's
  `sizeMcsh − 8` yields 504 bytes, not the expected 512. **Operator directive
  (2026-12-13): MCSH is not a signal we use; it is now dropped from the default harvest
  entirely.** No follow-up is needed.
- `Kalimdor_0_0` carries no MCCV, no MCAL and no MDDF/MODF placements, so those lanes are
  not exercised by this tile. The A8/A9 receipts cover the carrying code; a textured tile
  with placements is still needed for a full-lane gate proof.
- No live viewer proof: this receipt proves structure, provenance, gate compliance and
  terrain identity, not rendered appearance.
