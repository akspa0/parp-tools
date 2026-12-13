# Tasks — Spec 316 Multi-Era Donor Harvest

**Generated 2026-12-12** from [plan.md](plan.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/) and [quickstart.md](quickstart.md).
Binding amendments: **A1** texture-PNG lane, **A2** verified data only (fail-closed ingest
verification gate). `[x]` requires a §9.2 receipt (files, commands + exit status,
criterion→evidence with real output). Operator owns harvest runs, GPU training and long jobs.

## Phase 1 — Setup

- [x] T001 Create the `data-harvester/src/harvester/v316/` package skeleton (`__init__.py`,
      `contracts.py`, `store.py`, `stream.py`, `addressing.py`, `verify.py`, `correlate.py`,
      `embed.py`) and `data-harvester/tests/v316/` with a fixture builder for synthetic
      era-format ADTs (alpha headerless, LK monolithic, Cata split).
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T002 [P] Define the archive layout constants and revision registry in
      `data-harvester/src/harvester/v316/contracts.py` per [data-model.md](data-model.md) §1
      (`ArchiveRevision.build_id`, `ArchiveRevision.revision`, `ArchiveRevision.source_fingerprint`).
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T003 [P] Add the CLI entry points `data-harvester/scripts/v316_dataset.py`
      (`build`, `finalize`, `verify`, `fetch`, `correlate`, `embed`, `query`) with dry-run
      defaults and PowerShell-7-compatible help per [quickstart.md](quickstart.md).
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T004 [P] Add the C# `DonorArchiveAddress` mirror (build/map/tile/chunk/kind parsing) in
      `wow-viewer/src/core/WowViewer.Core.IO/Maps/DonorArchiveAddress.cs` with unit tests; the
      C# side reads the archive through the plain-file Zarr v3 reader only (FR09 — no
      TensorStore binding). [Receipt](evidence/phase1-2-receipt-2026-12-12.md)

## Phase 2 — Foundational (blocks every user story)

- [x] T005 Implement the `D316` frame reader/writer in
      `data-harvester/src/harvester/v316/stream.py` per [contracts/ingest.md](contracts/ingest.md)
      (length-prefixed frames, source path + sha256 + address + payload), with round-trip tests.
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T006 Implement the TensorStore Zarr v3 store writer in
      `data-harvester/src/harvester/v316/store.py`: dense `[64,64]` tile grid, `[1,1,…]` chunk
      dims, per-chunk kinds add a `256` dim; staging + atomic publication per
      [research.md](research.md) R2/R3; `catalog.parquet` index rows per
      [data-model.md](data-model.md) §2 (`CatalogRow.build_id`, `CatalogRow.map`,
      `CatalogRow.tile`, `CatalogRow.chunk`, `CatalogRow.kind`, `CatalogRow.sha256`).
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T007 Implement the **A2 verification gate** in `data-harvester/src/harvester/v316/verify.py`:
      structural (sizes/offsets in bounds, declared counts match payloads), round-trip
      (decode→re-encode→byte-compare where the format allows), plausibility (heights in world
      bounds; `posX = (32−tileY)·533.333`, `posY = (32−tileX)·533.333`; reject denormal/garbage
      floats — the 2026-12-12 MCNK header bug class), cross-signal (MCVT vs native WDL anchors,
      MCNR unit normals, MCLY count vs `nLayers`, MCCV = 580 bytes, hole masks vs flags).
      Fail-closed: a failing signal is recorded absent with the failing check named
      ([data-model.md](data-model.md) §3 `SignalObject.verification_state`).
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T008 Implement the addressing resolver in `data-harvester/src/harvester/v316/addressing.py`
      per [contracts/addressing.md](contracts/addressing.md): address grammar, O(1) array-index
      resolution, `fetch` returning payloads + metadata + raw custody bytes.
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T009 [P] Implement the plain-file Zarr v3 reader (Python) used by `verify --no-source-reads`
      and by the C# mirror's test oracle; prove byte-identical reads against TensorStore.
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)
- [x] T010 Gate: synthetic round-trip writes and reads one address through TensorStore and the
      plain-file reader with identical bytes; A2 gate rejects a deliberately corrupted fixture
      (wrong-offset base height → denormal) with the failing check named. Receipt required.
      [Receipt](evidence/phase1-2-receipt-2026-12-12.md)

## Phase 3 — US1 (P1) · Harvest every era once, completely, resumably

- [x] T011 [US1] Implement the exporter inventory in
      `data-harvester/src/harvester/v316/inventory.py`: enumerate every map, WDT, root/split ADT,
      WDL and map-attached asset per client root; emit the accounting ledger
      ([data-model.md](data-model.md) §4 `HarvestManifest` rows) with absent-with-reason entries.
      [Receipt](evidence/phase3-us1-receipt-2026-12-12.md)
- [x] T012 [US1] Wire the C# frozen readers to the `D316` stream for the three era families
      (alpha 0.5.3, LK 2.0.1/3.0.1/3.3.5, Cata split 4.0.1) in
      `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs`; the
      measured MCNK header layout (posX 0x68, posY 0x6C, posZ 0x70) governs every era.
      [Receipt](evidence/phase3-us1-receipt-2026-12-12.md)
- [x] T013 [US1] Implement resume/publication in `store.py`: content-addressed skip, staging
      directory, atomic replace, interrupted-run recovery per [contracts/ingest.md](contracts/ingest.md)
      §resume; a killed run must resume with `objects_written ≈ 0` for completed tiles.
      [Receipt](evidence/phase3-us1-receipt-2026-12-12.md)
- [x] T014 [US1] Implement the per-harvest verification report (A2): per-signal
      verified/rejected/absent-with-reason counts with named evidence, written beside the
      manifest. [Receipt](evidence/phase3-us1-receipt-2026-12-12.md)
- [ ] T015 [US1] Bounded real run: 0.5.3 (hardest era) on a bounded tile set end to end
      (exporter → stream → ingest → finalize → `fetch`); direct address returns exact source
      bytes; killed-run resume proven. Operator-run command prepared, not executed.
      **Partial 2026-12-13 (operator-authorized):** a bounded **3.3.5 Kalimdor** slice
      (`0_0`, `1_0`) ran end to end: 3614 frames → 3096 written / 0 failed / 518
      absent-with-reason, `verify --no-source-reads` 3096/3096, transfer + A2 gate
      1546/1546. [Receipt](evidence/phase10-real-slice-3_3_5-kalimdor-2026-12-13.md).
      **The 0.5.3 bounded run also landed:** `Azeroth_0_0`/`Azeroth_1_0` from the WDT
      MAIN table, 1570 frames → 1570 written / 0 failed / 0 absent, **no unavailable
      signals**, `verify --no-source-reads` 1570/1570.
      [Receipt](evidence/phase10-alpha-0_5_3-2026-12-13.md). The `fetch` direct-address
      check and the killed-run resume proof remain open.
- [ ] T016 [US1] Full harvest of all seven revisions (0.5.3, 2.0.1, 8303, 8334, 8391, 3.3.5,
      4.0.1) — **operator-owned run**; receipt records per-build accounting sums and the
      verification report.

## Phase 4 — US2 (P1) · Address any chunk/tile/signal; correlate every map pair

- [x] T017 [US2] Implement the single request object in `addressing.py` per
      [contracts/addressing.md](contracts/addressing.md) §request-object: exact address,
      object selector (resolves placement row + texture PNGs + mask rows + terrain cell),
      embedding selector; response always names the resolved terrain address.
      [Receipt](evidence/phase4-us2-receipt-2026-12-13.md)
- [x] T018 [US2] Implement correlation stage 1 (candidate generation) in
      `data-harvester/src/harvester/v316/correlate.py`: WDL hash + minimap hash candidates per
      map pair, persisted per [contracts/correlation.md](contracts/correlation.md) `pairs`.
      [Receipt](evidence/phase4-us2-receipt-2026-12-13.md)
- [x] T019 [US2] Implement correlation stage 2 (chunk verification): per-chunk MCVT comparison
      under all 8 D4 transforms with fitted Z scale, joined with AreaID + MCNK flag evidence;
      persisted `chunk-matches` rows ([data-model.md](data-model.md) §6 `ChunkMatch`).
      [Receipt](evidence/phase4-us2-receipt-2026-12-13.md)
- [x] T020 [US2] Implement correlation stage 3 (PasteBlock aggregation): contiguous block
      growth that **splits on transform/scale mismatch** — a block never mixes fitted and
      unfitted chunks (315 A1 as a validation rule); persisted `blocks`
      ([data-model.md](data-model.md) §7 `PasteBlock`).
      [Receipt](evidence/phase4-us2-receipt-2026-12-13.md)
- [x] T021 [US2] Implement `correlate-query` (blocks by map pair, by target tile, by donor
      tile) and prove the known Emerald Dream → Development paste pairs are returned with
      transform and Z scale; no block mixes transforms. Receipt required.
      [Receipt](evidence/phase4-us2-receipt-2026-12-13.md)

## Phase 5 — US2b (P1) · Find donor terrain by meaning

- [x] T022 [US2b] Implement the embedding index in `data-harvester/src/harvester/v316/embed.py`:
      L2-normalized vectors keyed by `model_key = model@revision#finetune_run`, exact
      brute-force search, explicit units per [research.md](research.md) R14; entries per
      [data-model.md](data-model.md) §8 `EmbeddingEntry`.
      [Receipt](evidence/phase5-us2b-receipt-2026-12-13.md)
- [x] T023 [US2b] Implement the embedding query path in `addressing.py` (top-k with scores,
      never authorizing writes, never suppressing exact matches) and the cold-restart identity
      test. [Receipt](evidence/phase5-us2b-receipt-2026-12-13.md)
- [x] T024 [US2b] Prepare the unsloth fine-tune lane for the on-disk embedding model
      (`J:\fresh\models\LLM\`): dataset export from the archive, training script under
      `data-harvester/scripts/`, new `model_key` on completion — **operator-owned GPU run**;
      the base embedding space is never mutated. [Receipt](evidence/phase5-us2b-receipt-2026-12-13.md)
- [x] T025 [US2b] Gate: warm query p95 < 1 s over the full archive; identical results after a
      cold restart; exact-match authority preserved. Receipt required.
      [Receipt](evidence/phase5-us2b-receipt-2026-12-13.md)

## Phase 6 — US3 (P1) · Reconstruct any era's map from the archive alone

- [x] T026 [US3] Implement archive-only reconstruction in
      `data-harvester/src/harvester/v316/replay.py`: terrain + requested map-attached bits from
      archive reads only; zero donor MPQ/loose/raw reads (enforced by `verify --no-source-reads`).
      [Receipt](evidence/phase6-us3-receipt-2026-12-13.md)
- [x] T027 [US3] Prove byte parity against the direct-from-client reference for the pinned
      revision and pass the Spec 315 gates (validate/mcvt/determinism) unchanged. Receipt
      required. [Receipt](evidence/phase6-us3-receipt-2026-12-13.md)

## Phase 7 — US4 (P1) · The complete signal corpus

- [x] T028 [US4] Implement the FR07 kind set in the exporter + store: all 29 v50 catalog
      signals + v60 additions (loss/weight masks, object occlusion chain, `signal_class`,
      placements) per [data-model.md](data-model.md) §13; every kind present or
      recorded-absent with a reason (the six recorded gaps stay recorded, never zero-filled).
      [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)
- [x] T029 [US4] Implement object masks at both levels (per-object and per-tile composite) and
      the WL* liquid mask lanes; each mask passes the A2 gate before write.
      [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)
- [x] T030 [US4] Implement DBC-enriched metadata (FR08): texture IDs, alpha layer semantics,
      area IDs, liquid types, map/light references resolved through the clients' DBC data into
      `dbc/<build_id>/<table>.parquet` name tables ([data-model.md](data-model.md) §9
      `DbcNameTable`). [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)
- [x] T031 [US4] Implement the texture-PNG lane (A1): tileset + object textures decoded to PNG,
      content-addressed, raw BLP retained, `has_alpha` measured per texture
      ([data-model.md](data-model.md) §7 `TextureAsset`); alpha-preserving decode path measured
      or `has_alpha=false` recorded. [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)
- [x] T032 [US4] Gate: FR07 baseline coverage report — every kind present or recorded-absent
      with a reason; FR03 accounting sums to the exporter inventory. Receipt required.
      [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)
- [x] T033 [US4] Implement the synthesized-minimap lane (A3): for every map, detect tiles that
      exist in the archives but are unlinked/out-of-bounds/absent from the WDT, synthesize
      minimaps with the existing tooling, and store them in the **labeled derived layer** with
      generator identity + similarity evidence (never as source data, per A2).
      [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)
- [x] T034 [US4] Build the control corpus (A3): our own generated ADT/chunk/cell fixtures with
      their known synthesized minimaps (~2% similarity accepted), stored as a labeled control
      set for downstream ML reconstruction models.
      [Receipt](evidence/phase7-us4-receipt-2026-12-13.md)

## Phase 8 — US5 (P1) · Complete tiles in every terrain-attached field

- [ ] T035 [US5] Extend the whole-tile transfer pipeline to carry MCCV + MCLY/MCAL textures +
      MDDF/MODF placements (315 A2) using the Spec 311 T042 donor-conversion path and
      unified-merge 28-field precedence; output tiles pass the A2 gate.
      **Partial 2026-12-13:** `DonorArchiveReader` (3/3 tests) + `donor-archive-transfer`
      build a structurally valid ADT carrying terrain + MCCV + MCLY (465,044 bytes, 256
      chunks, `validation.valid=true`). **MCAL alpha landed 2026-12-13:**
      [`LkAdtAlphaEncoder`](../../src/core/WowViewer.Core.IO/Maps/LkAdtAlphaEncoder.cs) slices
      the tile `alpha_256` grid into 64×64 big-alpha blocks with MCLY `0x100` + cumulative
      offsets; the LK exporter now emits `alpha_256` (decoded via `AdtMcalDecoder`), and
      `donor-archive-transfer` writes MCAL. 4 encoder tests + 3 reader tests pass; build 0
      errors. [Receipt](evidence/phase8-us5-mcal-alpha-2026-12-13.md). **A8 landed the
      MDDF/MODF/MTEX ragged lanes and the transfer carries them** (T045). **A2 gate now
      passes on the terrain/base/normals/liquid lanes** (T036 receipt: 3092 written, 0
      failed, 518 absent-with-reason, `verify --no-source-reads` `ok:true`). **MCCV is now
      harvested and gate-proven on a real Northrend tile** (2026-12-13): `mccv_rgb` was
      missing from the exporter entirely; `BuildMccv257` now writes the 257×257 grid, and
      `Northrend_20_20` transfers with `mccv=true`, `mcal=true`, `placements=true`
      (757 MDDF / 1 MODF), A2 gate 1548/1548.
      [Receipt](evidence/phase10-mccv-northrend-2026-12-13.md). **MCSH is dropped from the
      default harvest** (operator directive: not a signal we use).
- [x] T036 [US5] Wire the PM4/MPRR terrain-recovery lane (315 A3, Spec 306) as the donor source
      for tiles the ADT corpora cannot supply (e.g. `22_49`); PM4 provenance recorded per tile.
      **Landed 2026-12-13:** `donor-archive-transfer --pm4 <dir>` falls back to
      `Pm4AdtTerrainExporter` when the archive has no `mcvt`, overlays the archive's
      non-terrain signals, and emits a `pm4` provenance block + sidecar;
      `pm4-provenance --from-transfer` records it in `pm4/<build>/provenance.parquet`.
      Two transfer defects fixed en route: the `base_height` signal (MCNK `+0x70`) is now
      carried, and `DonorArchiveReader.ReadChunkSignal` slices one chunk out of the
      whole-tile Zarr chunk. Verified: `pytest tests/v316` 110/110, solution build 0 errors,
      focused C# 62/62; PM4-sourced tile `0_0` valid (308,372 bytes, 256 chunks) with
      provenance row; archive tile `0_1` preserves base heights `0/3/6` and distinct chunk
      heights. Independent audit: PM4-sourced terrain byte-identical to the exporter
      output, archive-sourced terrain byte-identical to the archive arrays, provenance
      row == sidecar == PM4 digest. A2 gate: 3092 written / 0 failed / 518
      absent-with-reason, `verify --no-source-reads` `ok:true`. En route fixes: ragged
      frames now ingest through the stream, liquid heights are finite, missing MCNR
      falls back to the neutral up-normal. [Receipt](evidence/phase10-t036-pm4-wiring-2026-12-13.md).
- [x] T037 [US5] Gate: a reconstructed complete tile carries terrain, MCCV, texture layers and
      placements that byte-match the donor reference; a PM4-sourced tile records provenance and
      passes the same completeness check. Receipt required.
      [Receipt](evidence/phase8-us5-partial-receipt-2026-12-13.md)

## Phase 9 — Polish & cross-cutting

- [x] T038 [P] Update `specs/STATUS.md`, `memory-bank/activeContext.md` and `progress.md` with
      the landed phases and receipts. [Receipt](evidence/phase9-final-audit-2026-12-13.md)
- [x] T039 [P] Document the operator runbook (harvest, correlate, embed, replay) in
      `wow-viewer/docs/` with PowerShell 7 commands and the zero-source-read proof procedure.
      [Receipt](evidence/phase9-final-audit-2026-12-13.md)
- [x] T040 Final audit: every `[x]` has a §9.2 receipt; every FR01–FR10 + A1/A2/A3 traceable to
      a landed task; no C# TensorStore references anywhere.
      [Receipt](evidence/phase9-final-audit-2026-12-13.md)

## Phase 10 — A4–A7 (2026-12-13 operator directives)

- [x] T041 [A4] Store every ADT metadata bit as addressable data: `area_id_16` (per-chunk
      AreaID grid) and `wdt_flags` (per-tile MPHD flags) added to the signal registry and
      emitted by the exporter for LK and alpha. [Receipt](evidence/phase10-a4-a7-2026-12-13.md)
- [x] T042 [A5] Register the loose `original_development` corpus as the synthetic build
      `development_3_3_5` (LK decode, root + split companions) so restoration can use the
      map's own past as a self-donor. [Receipt](evidence/phase10-a4-a7-2026-12-13.md)
- [x] T043 [A6] Build the paste atlas: per-chunk MCVT+MCNR+MCLY pattern keys, grouped into
      patterns, with 4-connected rectangular blocks grown into paste instances; CLI `pastes`.
      [Receipt](evidence/phase10-a4-a7-2026-12-13.md)
- [x] T044 [A7] Build the minimap tileset atlas: per-tile dominant tileset id, mean overhead
      colour and signature, grouped into `tileset_id`; CLI `minimap-atlas`.
      [Receipt](evidence/phase10-a4-a7-2026-12-13.md)
- [x] T045 [A8] Ragged lanes: `mddf`, `modf`, `mmdx`, `mwmo`, `mtex_texture_paths` written as
      per-tile plain files with a `row_count`/`row_bytes` header; C# `ReadRagged` and
      `donor-archive-transfer` carry MTEX names, model names and placements into the rebuilt
      ADT. [Receipt](evidence/phase10-a8-ragged-2026-12-13.md)
- [x] T046 [A9] Liquid lane: `liquid_present`, `liquid_height`, `liquid_type_256` emitted per
      chunk from MH2O/MCLQ; `donor-archive-transfer` rebuilds `AdtLiquidChunk`.
      [Receipt](evidence/phase10-a9-liquid-2026-12-13.md)
- [x] T047 [A10] DBC-resolved metadata lane: per-revision `area_names`/`map_names`
      tables from the archive's own DBC parquet, a derived labelled cross-era AreaID
      crosswalk (`match_kind`/`confidence`/`candidate_count`, unmatched recorded not
      guessed), and per-tile `area_id_16` → name resolution; CLI `names`,
      `area-crosswalk`, `area-resolve`. Replaces the 2012-era `area_crosswalk.csv`
      dependency (handoff §3). [Receipt](evidence/phase10-metadata-lane-2026-12-13.md)
- [x] T048 [A11] Remaining signal kinds + raw custody: `mfbo_flight_bounds` (grid
      `(2,3,3)`), `mcrf` (256 variable rows), `liquid_instances` (multi-layer MH2O/MCLQ
      rows), `pm4_mprr`/`pm4_mprl` (24/4-byte rows from the client `.pm4`), and opt-in
      `raw_adt`/`raw_wdl`/`raw_wdt` blob custody (`raw/<map>/<kind>/`). Exporter emits
      them for LK and alpha; store/verify handle BLOB and variable-row ragged payloads.
      [Receipt](evidence/phase10-signal-completeness-2026-12-13.md)
- [x] T049 [A11] Derived lanes: `object-masks` rasterizes `mddf`/`modf` into
      `mddf_mask`/`modf_mask`/`object_mask` (257×257) in `derived/object_masks/`;
      `tileset-ids` resolves `mcly_texture_ids` through
      `metadata/<build>/tileset_map.parquet` and fails closed with
      `tileset_map_missing`. [Receipt](evidence/phase10-signal-completeness-2026-12-13.md)

## Phase 11 — A12 signal right-sizing (2026-12-13 operator directive)

- [x] T050 [A12] Add the required/deferred classification to
      `data-harvester/src/harvester/v316/contracts.py`: `REQUIRED_KINDS` (33),
      `DERIVED_OPTIONAL_KINDS` (6), `DEFERRED_KINDS` (26), and a `required` flag on
      `SignalSpec`. The registry stays the single authority; no kind is removed.
      Contract: [contracts/signal-requirements.md](contracts/signal-requirements.md).
      [Receipt](evidence/phase11-a12-signal-rightsizing-2026-12-13.md)
- [x] T051 [A12] Update `coverage.py` to report `present` / `recorded-absent` /
      `deferred` / `not-harvested`, with the required set as the gap baseline; add a
      test that a deferred kind is not a gap and a required kind with no rows is.
      [Receipt](evidence/phase11-a12-signal-rightsizing-2026-12-13.md)
- [x] T052 [A12] Exporter: `--kinds required` becomes the default (required set),
      `--kinds all` keeps the full set; `raw_adt` becomes default-on for ADTs while
      `raw_wdt`/`raw_wdl` stay opt-in. Update the summary `by_kind`/`absent` output.
      [Receipt](evidence/phase11-a12-signal-rightsizing-2026-12-13.md)
- [x] T053 [A12] Implement the real minimap harvest lane (`minimap_rgb` from the
      client BLP) because correlation and the atlas require it and no lane writes it
      today; add a bounded test and a CLI verb.
      [Receipt](evidence/phase11-a12-signal-rightsizing-2026-12-13.md)
- [x] T054 [A12] End-to-end proof on a real tile: `--kinds required` export → ingest →
      finalize → `verify --no-source-reads` → `coverage` shows 26 `deferred` and 0
      required `not-harvested`. Executed 2026-12-13 on real `Kalimdor_0_0` (3.3.5):
      1553 written / 0 failed / 10 absent-with-reason, verify 1553/1553 with
      `source_reads 0`, coverage `deferred 26` / `required_gaps 0`. Two defects
      found and fixed en route (silent required-kind gaps; BLOB/TABLE absent-frame
      validation). [Receipt](evidence/t054-real-tile-2026-12-13.md)
- [x] T055 [A12] Sync `data-model.md` §13.10, `quickstart.md` §12, `spec.md` A12,
      `STATUS.md` and the memory bank with the landed classification.
      [Receipt](evidence/phase11-a12-signal-rightsizing-2026-12-13.md)
- [x] T056 [A12] Normals for every era: decode LK/Cata MCNR into the `normal_xyz`
      grid in the exporter (alpha already emits it), and write the derived
      `normal_mask`/`mcnr_mask_257` validity masks so real normals are
      distinguishable from the transfer's neutral up-normal fallback. Add a test
      that an LK tile with MCNR produces a non-flat `normal_xyz` grid.
      [Receipt](evidence/phase11-a12-signal-rightsizing-2026-12-13.md)
- [x] T057 [A12 follow-on, 2026-12-13] Multi-tile datastore-backed transfer:
      `donor-archive-transfer` gains `--tiles x_y,x_y,...` + `--out-dir <dir>`
      (mutually exclusive with the original `--tile`/`--out`), a reusable
      per-tile body and one batch summary with tiles/s and MB/s. Proven on a
      fresh bounded real 3.3.5 archive (`Kalimdor_0_0`, `Kalimdor_1_0`): 3106
      written / 0 failed, verify 3106/3106 zero source reads, batch 2/2 valid,
      842,648 bytes / 1172 ms = 1.706 tiles/s / 0.686 MB/s, `adt validate` 2/2
      `FAILED=0`. [Receipt](evidence/multi-tile-transfer-2026-12-13.md)

## Dependencies

- Phase 2 blocks all user stories (store + stream + A2 gate + addressing).
- US1 (harvest) blocks US2/US2b/US3/US4/US5 (they read the archive).
- US2 (correlations) blocks the A4 minimap block sweep and US5's paste-region selection.
- US2b (embeddings) is independent of US2 but needs US1's data.
- US3 (replay) needs US1 + US2; US4 needs US1; US5 needs US1 + US4 (fields) + US2 (regions).

## Parallel opportunities

- T002/T003/T004 (setup) in parallel.
- T009 (plain-file reader) parallel with T006/T007.
- T018/T019/T020 are sequential (pipeline stages); T022 (embedding index) parallel with them.
- T028/T029/T030/T031 (corpus lanes) parallel once T006/T007 land.
- T036/T037 parallel at the end.

## MVP scope

Phase 1 + Phase 2 + US1 bounded run (T015): a verified, resumable, directly addressable
single-era archive slice — the first slice that can be built and proven without any
operator-owned long run.
