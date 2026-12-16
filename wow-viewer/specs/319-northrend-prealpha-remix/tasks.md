# Tasks: Pre-Alpha Northrend Remix Map

**Feature**: `319-northrend-prealpha-remix` | **Plan**: [plan.md](plan.md) | **Spec**: [spec.md](spec.md)

## Phase 0: Already landed (recorded for provenance)

- [x] T000 [US0] Mosaic reconstruction: `scripts/v319_dev_minimap_mosaic.py` renders the 2,132-tile development minimap mosaic (`output/tmp/v319/development-mosaic.png` + state-coloured variant + 2048² overview); hand-drawn pre-alpha Northrend zone annotations discovered ("Dragonblight", "Lake /Intergrasp", "VCham", "Nothing"). Landed 2026-12-16.

## Phase 1: Setup

- [x] T001 Create `wow-viewer/data-harvester/src/harvester/v319/` package with `__init__.py` and module stubs (`chunkledger.py`, `stitch.py`, `mosaic.py`) per [plan.md](plan.md) Project Structure. **Landed 2026-12-16** (sub-agent slice).
- [x] T002 Create `wow-viewer/data-harvester/tests/v319/` with `test_chunkledger.py` and `test_stitch.py` stubs per [plan.md](plan.md). **Landed 2026-12-16**: 18 tests passing.
- [x] T003 Record the human-verified seeds file `output/tmp/v319/seeds.json` schema (mosaic hand-label regions + Spec 318 verified regions) in `contracts/seeds.md`; cite [research.md](research.md) R5. **Landed 2026-12-16.**
- [x] T003a **NEW (blocking gap found by the T001–T006 smoke; operator directive 2026-12-16: do NOT harvest dev terrain into zarr — only ~52 functional tiles)**: give the ledger a dev source that reads the ADT dumps directly. (a) New C# `adt chunk-dump --input-dir --output-dir` writing per root ADT a compact binary of per-chunk base height + 145 MCVT relative heights (256×146 float32, chunkY*16+chunkX order); (b) `chunkledger.py` gains `--dev-chunkdump-dir` + `--dev-alpha-dir` (alpha-dump `.bin`s) as the dev source instead of `--dev-signals`; (c) smoke over the real-terrain dev tiles expecting non-degenerate signatures and scored rows. **Landed 2026-12-16.** `AdtChunkDumpSupport.cs` + `chunk-dump` dispatch: dev base dump written=466 skipped=0; alpha-dump written=57 skipped=276. `chunkledger.py`: `load_dev_chunkdump`/`load_dev_alpha`/`read_dev_tile_dumps`/`dev_dump_tiles`, dump-rule degeneracy (all-zero MCVT **and** base==0; flat-at-elevation chunks stay scoreable), alpha lookup matches the `_tex0` dump stems. Tests 25 passed, ruff clean. Smoke over 8 real-terrain tiles (0_0,0_1,1_0,2_0,15_34,15_35,16_32,16_33; 6,144 rows): mcvt vs default `pastes` atlas — 574 scored (all exact), 304 degenerate, 1,170 below_gate; alpha vs `pastes-alpha` atlas — 243 scored (all exact), 915 degenerate, 1,133 below_gate; mcnr 2,048 `absent_signal:mcnr` (dumps carry no normals). Non-degenerate mcvt signatures confirmed; the two era atlases each cover their own channel (default merged atlas is mcvt-only legacy, `pastes-alpha` is alpha-only).

## Phase 2: Foundational (blocking prerequisites)

- [x] T004 Implement dev-side chunk signature extraction in `harvester/v319/chunkledger.py`: read each development tile's per-chunk `mcvt` (145-vertex sample), `alpha_256` (16×16×4 quantised), and `mcnr` signals from the Spec 316 zarr, mirroring `harvester/v316/pastes.py` `_chunk_arrays_from_dense` / `chunk_alpha_signature`; cite [data-model.md](data-model.md) `ChunkLedgerRow.channel`. **Landed 2026-12-16** (mcvt quantised-×100 sha256 matching the atlas formula; mcnr over canonical 435-byte normals, pad bytes excluded; alpha full-digest extension).
- [x] T005 Implement the atlas query wrapper in `harvester/v319/chunkledger.py`: exact-hash prefilter against the cross-era paste atlases, then score the shortlist per channel; cite [data-model.md](data-model.md) `ChunkLedgerRow.score`, `ChunkLedgerRow.exact`. **Landed 2026-12-16** (schema-tolerant `load_atlas` incl. the legacy mcvt-only merged atlas; cross-channel + seeds shortlists; deterministic cap+ordering).
- [x] T006 Implement named rejections in `harvester/v319/chunkledger.py` (`absent_signal:*`, `degenerate`, `below_gate`); a row is scored or rejected, never both/neither; cite [data-model.md](data-model.md) `ChunkLedgerRow.rejected_reason`. **Landed 2026-12-16** (`LedgerRow.validate()` enforces the invariant; degeneracy checks regression-tested — a `ptp==0`-only normal check would have scored all 2,048 mcnr rows of the blank dev tiles as meaningless exact hits).
- [x] T006a Wire `scripts/v319_chunk_ledger.py` CLI (`--archive --dev-signals --out --seeds --min-score` + bounded-run helpers `--tiles/--limit/--atlas/--shortlist-cap`) per [quickstart.md](quickstart.md) §1. **Landed 2026-12-16**; smoke over 8 dev tiles: 6,144 rows = 6,131 `degenerate` + 13 `below_gate` + 0 scored (correct given the sparse blank dev zarr signals — see T003a).

## Phase 3: User Story 1 — Identify the pre-alpha Northrend material (P1)

**Goal**: a per-chunk ledger covering every development chunk with scores, verdicts and named rejections.
**Independent Test**: run the ledger over a bounded tile set; every chunk has a verdict or a named rejection; spot-check rows against the mosaic.

- [x] T007 [US1] Wire `scripts/v319_chunk_ledger.py` CLI (`--archive`, `--dev-signals`, `--out`, `--seeds`, `--min-score`) per [quickstart.md](quickstart.md) §1; seeds weight the shortlist per [research.md](research.md) R5. **Landed 2026-12-16** (T006a CLI + `--tiles-file`, `--alpha-atlas`, `--consensus-gate`, `--verdicts-out`).
- [x] T008 [US1] Implement region-consistency flags in `harvester/v319/chunkledger.py`: neighbouring chunks mapping to non-neighbouring donor chunks are flagged `inconsistent_region`; cite [data-model.md](data-model.md) `ChunkVerdict.verdict`. **Landed 2026-12-16** (`flag_region_consistency`: same-channel scored 4-neighbours within the tile and across tile borders when the neighbour tile is in the run; consistent = same (rev, map) + Manhattan-adjacent donor chunk; flag, not rejection).
- [x] T009 [US1] Implement the `ChunkVerdict` aggregation view (sourced / contested / hole with `consensus_ratio`) in `harvester/v319/chunkledger.py`; cite [data-model.md](data-model.md) `ChunkVerdict.consensus_ratio`. **Landed 2026-12-16** (`aggregate_verdicts` + `write_verdicts` → `chunk-verdicts.parquet`; deterministic tie-break on total score then donor address; gate default 0.6).
- [x] T010 [US1] Add `tests/v319/test_chunkledger.py`: signature extraction round-trip, rejection reasons, verdict aggregation, region-consistency flag on a synthetic fixture. **Landed 2026-12-16**: 38 tests passing (agreement→sourced, disagreement→contested, no-candidate→hole, ratio bounds, within-tile + cross-tile + cross-map/cross-rev consistency flags, merged-atlas union).
- [x] T011 [US1] Bounded real run: ledger over the mosaic-seeded Northrend region tiles; write `evidence/chunk-ledger-bounded-<date>.md` with coverage table and contact sheet. **Landed 2026-12-16** — [receipt](evidence/chunk-ledger-bounded-2026-12-16.md): full run over all 271 real-terrain dev tiles (dump source, `pastes` + `pastes-alpha` merged atlas, no seeds — file absent); verdict state map `output/tmp/v319/chunk-verdict-map.png`.

## Phase 4: User Story 2 — Assemble the remix map (P2)

**Goal**: stitch matched chunks into complete tiles and emit the `northrend_prealpha` map folder.
**Independent Test**: assemble a bounded tile set; `adt validate` passes with `missing_chunks == 0`; two runs are byte-identical.

- [x] T012 [US2] Implement the consensus/conflict policy in `harvester/v319/stitch.py` (`score-then-coherence` v1): channel agreement → sourced; disagreement → policy resolution; no candidate → hole; cite [data-model.md](data-model.md) `ChunkVerdict.conflict_policy`. **Landed 2026-12-16** (`resolve_chunk`: agreement at gate → sourced; contested → higher total score wins unless ≥2 of 4 neighbours' winners share a donor map with a candidate; no rows → `no_candidate`, rejected-only rows → `below_gate`).
- [x] T013 [US2] Implement the stitch-plan writer in `harvester/v319/stitch.py` per [contracts/stitch-plan.md](contracts/stitch-plan.md): per tile `byte-copy` fast path when one donor covers 100% of chunks, else `chunk-stitch` with 256 ordered chunk entries; cite [data-model.md](data-model.md) `StitchPlan.tiles[].mode`. **Landed 2026-12-16** (`build_stitch_plan` + `write_plan` sorted-keys JSON; verified whole-tile transfers become byte-copy donors; zero-coverage tiles skipped; `StitchPlan.validate()` enforces the contract).
- [x] T014 [US2] Implement coverage tracking + coverage report in `harvester/v319/stitch.py`; cite [data-model.md](data-model.md) `StitchPlan.tiles[].coverage`. **Landed 2026-12-16** (`_coverage_report`: mode split, sourced/hole totals, donor-map spread, skipped tiles).
- [x] T015 [US2] Wire `scripts/v319_stitch_plan.py` CLI (`--ledger`, `--consensus-gate`, `--conflict-policy`, `--out`) per [quickstart.md](quickstart.md) §2. **Landed 2026-12-16** (also `--verdicts`, `--tiles`/`--tiles-file`, `--verified-transfers`, `--verified-rev`, `--map-name`).
- [x] T016 [US2] Add `tests/v319/test_stitch.py`: plan contract validation (256 entries, source-or-hole), consensus resolution, hole marking, determinism of plan output. **Landed 2026-12-16**: 63 tests in `tests/v319` pass; ruff clean.
- [x] T017 [US2] Implement C# `DevelopmentChunkStitchSupport.cs` + dispatch `development-chunk-stitch` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`: validate the plan contract, write ADTs via the LK lattice writer (byte-copy fast path; per-chunk composition with `FeatherNeighbourRing` semantics otherwise), per [research.md](research.md) R3. **Landed 2026-12-16** (strict plan validation; MPQ byte-copy; per-chunk zarr composition Z-anchored to the dev chunk-dump base, flat holes, local `FeatherNeighbourRing` mirror; `dotnet build` 0 errors).
- [x] T018 [US2] Implement WDT/WDL synthesis for `northrend_prealpha` in the C# verb per [research.md](research.md) R4 (minimal LK WDT tile bitmap; WDL sampled from assembled terrain anchors). **Landed 2026-12-16** (`LkWdtWriter` over placed tiles with MCCV/big-alpha flags read back from the written ADTs; `WdlWriter.ExtractTileHeightsFromLk` per placed tile).
- [x] T019 [US2] Implement minimap export + `manifest.parquet` (per-tile and per-chunk provenance rows; every chunk names source or hole marker) per [data-model.md](data-model.md) `RemixManifest`. **Landed 2026-12-16** (`RemixStitchManifest.cs`: 34 tile + 8,704 chunk rows, every chunk names its donor; **minimap export deferred** — not in the operator's T019 scope).
- [x] T020 [US2] Add `DevelopmentChunkStitchTests.cs`: plan-contract rejection, 256-chunk coverage, byte-copy fast path identity, determinism. **Landed 2026-12-16**: 15/15 focused tests pass.
- [x] T021 [US2] Bounded real run: assemble the seeded region set; `adt validate` all placed tiles `FAILED=0`; two-run SHA-256 determinism; write `evidence/assembly-bounded-<date>.md`. **Landed 2026-12-16** — [receipt](evidence/assembly-bounded-2026-12-16.md): 34 tiles (all byte-copy), `adt validate` 34/34 `FAILED=0`, two-run SHA-256 identical (37 files), manifest 8,738 rows.

## Phase 5: User Story 3 — Remix review loop (P3)

**Goal**: gate changes → ledger diffs → re-assembly, with operator verdicts recorded.
**Independent Test**: sweep the consensus gate, diff the ledgers, re-assemble; both runs' artifacts preserved.

- [ ] T022 [US3] Implement ledger diff in `harvester/v319/stitch.py` (`--diff a.parquet b.parquet`): added/removed/changed verdicts with reasons.
- [ ] T023 [US3] Wire the iteration loop into `scripts/v319_stitch_plan.py` (`--gate-sweep list` producing one plan per gate) per [quickstart.md](quickstart.md) §5.
- [ ] T024 [US3] Record the operator verdict template in `evidence/` (accepted / rejected per tile or region) and wire it as seeds for the next pass.

## Phase 6: Polish & Cross-Cutting Concerns

- [ ] T025 Run `uv run pytest tests/v319 -q`, `uv run ruff check src/harvester/v319 tests/v319 scripts/v319_*`, focused `dotnet test` and `dotnet build` of `WowViewer.Tool.Inspect`; record exit codes in a spec evidence file.
- [ ] T026 Whole-region assembly run over the full seeded set; `adt validate`; two-run determinism; viewer-loadable folder check; write the assembly receipt.
- [ ] T027 Update `wow-viewer/specs/STATUS.md`, `wow-viewer/memory-bank/activeContext.md` and `wow-viewer/memory-bank/progress.md` with the landed tasks and the operator-owned next step.

## Phase 7: Amendment A2 — alpha-mask-guided swath matcher (first slice)

**Goal**: replace per-chunk exact-hash placement with contiguous multi-chunk swaths discovered from
the alpha masks, queried against the Spec 318 alpha paste atlas at one constant offset, gated by
minimap crop correlation. Discovery + ledger + contact sheet only; no writer changes.

- [x] T028 [A2] Implement `harvester/v319/swaths.py`: `load_dev_alpha_grid`, `alpha_key_grid`
  (reuses `v316.pastes.chunk_alpha_signature`), `discover_swaths` (4-connected equal-key blocks,
  documented `key_alias` near-key tolerance), `query_swath` (constant-offset donor-block match,
  rarity-weighted deterministic ranking), `minimap_crop_corr` + dev/donor minimap loaders.
  **Landed 2026-12-16.**
- [x] T029 [A2] Wire `scripts/v319_swath_match.py` CLI (`--dev-alpha-dir --atlas-dir --minimap-dir
  --donor-root --out --min-chunks --min-corr --tiles` + `--top --archive --limit`) writing
  `swath-ledger.parquet` + `swath-summary.json`. **Landed 2026-12-16.**
- [x] T030 [A2] Wire `scripts/v319_swath_contact.py` four-panel contact sheet (dev alpha / donor
  alpha / dev minimap / donor minimap) for the top N ledger rows. **Landed 2026-12-16.**
- [x] T031 [A2] Add `tests/v319/test_swaths.py`: alpha round-trip + signature reuse, synthetic
  block discovery, synthetic atlas query, synthetic minimap crop corr, no-single-chunk invariant.
  **Landed 2026-12-16**: 71 tests in `tests/v319` pass; ruff clean.
- [x] T032 [A2] Bounded real run over all 57 dev alpha tiles; write
  [receipt](evidence/swath-discovery-2026-12-16.md): 28 swaths, 10 with atlas candidates, 63 rows,
  6 passing the minimap gate; top donor maps Azeroth (5) / Northrend (1); contact sheet
  `output/tmp/v319/swath-contact.png`. **Landed 2026-12-16.**

## Phase 8: Amendment A3 — native-resolution MCAL/MCLY swath matching

**Goal**: replace A2's 16×16 quantised single-key matcher with the operator's exact unit — native
64×64 MCAL per chunk + full MCLY layer stack, contiguous blocks at constant offset, no minimap
gate. No resizing, no quantisation, no single hash, no zarr primary signal, no writer change.

- [x] T033 [A3] Implement C# `AdtNativePaintDumpSupport.cs` + `adt native-paint-dump` dispatch:
  deterministic `PAINT1` binary (6-byte magic + int32 tileX/tileY/chunkCount=256; 256 chunks in
  `chunkY*16+chunkX` order; per chunk int32 layerCount then per layer int32 textureId/flags/
  alphaMapOffset/effectId + 4096 raw uint8 alpha bytes). Directory mode prefers the `_tex0`
  companion and skips `_tex0`/`_obj0` siblings; bounded `--client/--map/--tiles` mode reads donor
  ADTs from client MPQs via `MpqArchiveCatalog`. **Landed 2026-12-16**: build 0 errors; dev dump
  `written=466 skipped=0`; independent parse confirmed 256 chunks and 4096-byte native alpha.
- [x] T034 [A3] Implement `harvester/v319/native_swaths.py`: strict PAINT1 parser, lossless
  `chunk_paint_signature` (ordered `(texture_id, flags, alpha bytes)` per layer), `alpha_mae`/
  `texture_agreement`/`paint_score`, 4-connected seed-anchored `discover_native_swaths` (exact by
  default, documented tolerance), `build_donor_paint_index`, `query_native_swath` with
  constant-offset verification and deterministic ranking. No minimap/zarr/water gate.
  **Landed 2026-12-16.**
- [x] T035 [A3] Wire `scripts/v319_native_swath_match.py` (`--dev-paint-dir --donor-paint-dir
  --out --min-chunks --min-score --alpha-mae-tolerance --top --limit --tiles`) writing
  `native-swath-ledger.parquet` + `native-swath-summary.json` with `signal_source` provenance on
  every row; empty donor dir → exit 2, no silent zarr fallback. **Landed 2026-12-16.**
- [x] T036 [A3] Wire `scripts/v319_native_swath_contact.py`: per-layer native 64×64 dev-vs-donor
  alpha pairs with texture-ID, score, offset and uniform-alpha labels. **Landed 2026-12-16.**
- [x] T037 [A3] Add `tests/v319/test_native_swaths.py`: binary round-trip, no-resizing invariant,
  layer-stack equality/scoring, swath discovery, constant-offset query, water-tile no-minimap case,
  malformed-binary rejection. **Landed 2026-12-16**: 78 tests in `tests/v319` pass; ruff clean.
- [x] T038 [A3] Bounded real run over all 466 dev native dumps vs 29 native 3.0.1.8303 Northrend
  donor dumps; write [receipt](evidence/native-swath-discovery-2026-12-16.md): 16 swaths, 24
  byte-exact candidates (score 1.0, MAE 0), top donor `Northrend_40_16` (24 rows), contact sheet
  `output/tmp/v319/native-swath-contact.png`. Honest limit: all candidates are one uniform generic
  paint signature, not fractal brush patterns. **Landed 2026-12-16.**

## Phase 9: Amendment A5 — canvas-based alpha brush pattern matching

**Goal**: replace A2–A4's identical-chunk grouping (which only found uniform blankets) with
native-resolution assembled alpha canvases matched by shape at a constant chunk offset. Uniform
layers excluded; no resizing, no minimap gate, no texture-ID comparison. No writer change.

- [x] T039 [A5] Implement `harvester/v319/canvas_swaths.py`: `assemble_layer_canvas` (h×w chunks
  → (h*64)×(w*64) canvas, row-interleaved, missing layers → 64×64 zeros, no resize),
  `canvas_is_informative` (uniform rejected, graded fraction ≥ threshold), `canvas_signature`
  (verbatim), `canvas_mae`, `canvas_mask_iou`, `canvas_phash`, `discover_canvas_windows`
  (stride-1 sliding window with graded-count prefix-sum prefilter), `build_donor_canvas_index`
  (exact + perceptual buckets), `query_canvas_window` (constant offset, MAE score, mass/IoU
  shape gates). Reuses `native_swaths.py` parser/types unmodified. **Landed 2026-12-16.**
- [x] T040 [A5] Wire `scripts/v319_canvas_swath_match.py` (`--dev-paint-dir --donor-paint-dir
  --out --window --stride --max-mae --min-informative --max-mass-delta --min-mask-iou --top
  --limit`) writing `canvas-swath-ledger.parquet` + `canvas-swath-summary.json` with
  `signal_source` provenance. **Landed 2026-12-16.**
- [x] T041 [A5] Wire `scripts/v319_canvas_swath_contact.py`: dev-vs-donor 256×256 assembled
  canvases with per-canvas 99th-percentile contrast stretch (faint MCAL alpha is otherwise
  invisible), score/offset/graded labels, `--min-informative` selection floor. **Landed 2026-12-16.**
- [x] T042 [A5] Add `tests/v319/test_canvas_swaths.py`: 4×4→256×256 no-resize assembly, uniform
  vs graded filter, synthetic brush spanning chunks, constant-offset query, A4 uniform-blanket
  regression, sparse-MAE false-positive gate regression. **Landed 2026-12-16**: 85 tests in
  `tests/v319` pass; ruff clean.
- [x] T043 [A5] Bounded real run over all 466 dev native dumps vs 20 wide 3.0.1 Northrend donor
  dumps; write [receipt](evidence/canvas-swath-discovery-2026-12-16.md): 315,016 windows scanned,
  9,752 informative, 11 candidates after shape gates, top donors `Northrend_36_28` /
  `Northrend_44_32` (3 each), contact sheet `output/tmp/v319/canvas-swath-contact.png` visually
  confirmed to show aligned brush shapes (not blankets). **Landed 2026-12-16.**

## Dependencies

1. Setup (T001–T003) → Foundational (T004–T006) → US1 (T007–T011) → US2 (T012–T021) → US3 (T022–T024) → Polish (T025–T027).
2. US2 consumes US1's ledger; US3 consumes US1+US2 outputs; the byte-copy fast path (T017) can be exercised as soon as T013's plan exists.
3. Operator-owned: viewer verdicts (T021/T026 review), client roots; the agent prepares exact commands.
4. No training, no depth regeneration, no GPU at any task.

## Parallel Execution Examples

- US1: T004/T005/T006 touch distinct functions in `chunkledger.py` and can proceed in sequence-free review after T001.
- US2: T012/T013/T014 (`stitch.py`) are independent after the ledger exists; T017/T018/T019 (C#) are independent of each other once the contract is frozen.
- US3: T022/T023/T024 are independent after US2.

## Implementation Strategy

MVP = US1 bounded ledger + US2 byte-copy fast path assembly of the seeded Northrend region (the mosaic's hand-labeled tiles + the Spec 318 verified regions). Then per-chunk stitching for mixed-coverage tiles, then the iteration loop. Every phase ends with a receipt; no runtime/visual claim without the operator's viewer verdict.
