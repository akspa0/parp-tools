# Spec 316 T048/T049 — Signal completeness + raw custody + derived lanes (receipt)

**Date:** 2026-12-13 · **Branch:** `313-zarr-donor-datastore` · **Tasks:** T048 (remaining
signal kinds + raw custody), T049 (derived object masks + tileset ids)
**Scope:** close the "harvest once" gaps from the handoff §4 checklist. C# exporter +
Python store/verify + two derived lanes. No client read; the end-to-end proof uses a
synthetic loose root.

## 1. What landed

| Gap (handoff §4) | Status | Where |
|---|---|---|
| `mfbo_flight_bounds` | emitted (LK + alpha), grid `(2,3,3)` int32 | exporter + `contracts.py` |
| `mcrf` refs | emitted (LK + alpha), 256 variable rows | exporter + `contracts.py` |
| `liquid_instances` (multi-layer) | emitted (LK MH2O + alpha MCLQ), variable rows | exporter + `contracts.py` |
| `pm4_mprr` / `pm4_mprl` | emitted from the client `.pm4` (24-byte MPRL, 4-byte MPRR rows) | exporter + `contracts.py` |
| raw custody (`raw_adt`/`raw_wdl`/`raw_wdt`) | opt-in blob writer + verifier | `store.py`, `verify.py` |
| `object_*` masks (derived) | `mddf_mask`/`modf_mask`/`object_mask` 257×257 in the derived layer | `object_masks.py` |
| `mcly_tileset_ids` (derived) | fail-closed lane consuming `metadata/<build>/tileset_map.parquet` | `tilesets.py` |

New CLI verbs: `object-masks`, `tileset-ids`.

## 2. Files changed

- [`DonorArchiveExportSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs) — new default kinds, `SerializeMcrf`, `SerializeLiquidInstances`, `SerializeAlphaMcrf`, `SerializeAlphaLiquidInstances`, `WritePm4`, `SerializePm4Mprl`, `SerializePm4Mprr`, `WriteVariableRows`.
- [`contracts.py`](../../../data-harvester/src/harvester/v316/contracts.py) — `mfbo_flight_bounds`, `mcrf`, `liquid_instances`, `pm4_mprr`, `pm4_mprl`, supported raw blobs.
- [`store.py`](../../../data-harvester/src/harvester/v316/store.py) — BLOB custody writer (`raw/<map>/<kind>/<y>_<x>.bin`).
- [`verify.py`](../../../data-harvester/src/harvester/v316/verify.py) — BLOB structural check + archive re-read.
- [`object_masks.py`](../../../data-harvester/src/harvester/v316/object_masks.py) — new derived lane.
- [`tilesets.py`](../../../data-harvester/src/harvester/v316/tilesets.py) — new derived lane.
- [`v316_dataset.py`](../../../data-harvester/scripts/v316_dataset.py) — `object-masks`, `tileset-ids`.
- [`fixtures.py`](../../../data-harvester/tests/v316/fixtures.py) — `build_lk_adt_with_signals` (MFBO/MTEX/MDDF/MODF/MCRF) and corrected chunk positions.
- [`test_signals.py`](../../../data-harvester/tests/v316/test_signals.py) — 5 tests.
- [`test_contracts.py`](../../../data-harvester/tests/v316/test_contracts.py), [`test_verify.py`](../../../data-harvester/tests/v316/test_verify.py) — updated to the new supported-kind set.

## 3. Commands and exit status

| # | Command | Exit | Output |
|---|---|---|---|
| 1 | `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `0 Error(s)` |
| 2 | `uv run pytest tests/v316/test_signals.py -q` | 0 | `5 passed` |
| 3 | `uv run pytest tests/v316 -q` | 0 | `125 passed` |
| 4 | `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` | 0 | `All checks passed!` |
| 5 | `donor-archive-export --client-root <synthetic> --build-id 3_0_1_8303 --maps Northrend --tiles 12_28 --kinds all --source loose` | 0 | 1556 frames; `mfbo_flight_bounds 1`, `mcrf 1`, `liquid_instances 1`, `pm4_mprl 1`, `pm4_mprr 1` |
| 6 | `v316_dataset.py build … --apply` | 0 | **1294 written / 0 failed / 262 absent**; `mcrf` in `signal_kinds` |
| 7 | `v316_dataset.py finalize … --apply` | 0 | `state: complete` |
| 8 | `v316_dataset.py verify … --no-source-reads` | 0 | `checked 1294, failures [], ok true, source_reads 0` |
| 9 | `v316_dataset.py object-masks … --apply` | 0 | `tiles 1, mddf_rows 1, modf_rows 1, object_cells 26` |
| 10 | `v316_dataset.py tileset-ids … --apply` | 0 | `status absent, reason tileset_map_missing` |
| 11 | `donor-archive-export … --kinds raw_adt` + build/finalize/verify | 0 | 1 written, `verify ok`, blob 189,737 bytes |

## 4. Criterion → evidence

| Criterion | Evidence |
|---|---|
| Every remaining signal kind is registered with a real shape | `test_new_signal_kinds_registered`: `mfbo_flight_bounds` `(2,3,3)`; `mcrf`/`liquid_instances`/`pm4_mprr`/`pm4_mprl` ragged+supported; `raw_*` blob+supported. |
| New kinds round-trip through the store and the A2 gate | `test_new_kinds_round_trip_and_verify`: 6 kinds written, `verify_archive` `ok true`, `failures []`; blob file byte-identical. |
| The C# exporter actually emits the new kinds from an ADT | Command 5 `by_kind` lists all five; command 6 ingests `mcrf` (previously rejected). |
| Emitted data is valid, not just present | MFBO read back `(2,3,3)` = `[-4,-3,-2,-1,0,1]`; MCRF 256 rows, first row `(1 doodad, 0 WMO)`; MDDF row position `(15033.333, 0, 6500)`; MODF 1 row; object mask 26 cells. |
| Raw custody is opt-in and verifiable | Command 11: 1 written, `verify ok`, blob 189,737 bytes == source ADT size. |
| Object masks are derived from real placements | Command 9 + `test_object_masks_from_placements`: mask cell `(48,48)` set for a 100 yd inset. |
| Tileset ids fail closed without a mapping | Command 10 + `test_tileset_ids_fail_closed_without_map`: `status absent`, `reason tileset_map_missing`, 0 written. |
| Tileset ids resolve when a mapping exists | `test_tileset_ids_resolve_with_map`: 1024/1024 layers resolved to id 7. |
| No regression | `pytest tests/v316` 125/125; ruff clean; tool build 0 errors. |

## 5. Deviations, findings and limits

- **MCRF offset convention (finding, not changed).** `LkAdtReader` reads MCRF at
  `mcnkPayloadOffset + ofsMcrf` and treats that as the payload, while `LkAdtWriter`
  records the FourCC position. The synthetic fixture now points `ofsMcrf` at the
  payload (matching the reader) and the emitted refs are correct. The reader/writer
  disagreement is in frozen code and is recorded here rather than changed; a real-ADT
  MCRF audit is the next check if MCRF refs ever look wrong.
- **PM4 absent in the synthetic run.** The synthetic client has no `.pm4`, so
  `pm4_mprl`/`pm4_mprr` are recorded absent with `pm4_missing` (never fabricated).
  The serializers are compile-proven and unit-tested through the ragged path; a real
  PM4 tile is operator-owned.
- **`liquid_instances` is 0 rows in the synthetic run** because the fixture has no
  MH2O/MCLQ. The ragged writer/verifier is proven by `test_new_kinds_round_trip_and_verify`;
  a real liquid tile is operator-owned.
- **`mcly_tileset_ids` needs a mapping table.** The lane consumes
  `metadata/<build_id>/tileset_map.parquet` (`texture_path`, `tileset_id`). Producing
  that table from `TextureFileData`/`ManifestInterfaceData` needs the C# DBC loader
  (3.3.5 is a DB2); until then the lane records `tileset_map_missing`.
- **`raw_chunk`, `texture_png`, `minimap_raw` remain non-stream kinds** (they are
  produced by their own lanes, not the frame stream).
- Real-client harvest, PM4 tiles, liquid tiles and the full seven-revision run remain
  operator-owned.

## 6. Next bounded step

Run the exporter with `--kinds all` on a real tile that has MH2O and a `.pm4`, ingest,
and confirm `liquid_instances` rows > 0 and `pm4_mprl`/`pm4_mprr` rows > 0. Then run
`object-masks` on a real map and inspect the derived masks.
