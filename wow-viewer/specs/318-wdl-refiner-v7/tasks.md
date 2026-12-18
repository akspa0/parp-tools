# Tasks: WDL-to-ADT Height Refiner (v7 successor)

**Feature**: `318-wdl-refiner-v7` | **Plan**: [plan.md](plan.md) | **Spec**: [spec.md](spec.md)

## Phase 1: Setup

- [x] T001 Create `wow-viewer/data-harvester/src/harvester/v318/` package with `__init__.py` and module stubs (`corpus.py`, `model.py`, `dataset.py`, `loss.py`, `infer.py`, `evaluate.py`) per [plan.md](plan.md) Project Structure.
- [x] T002 Create `wow-viewer/data-harvester/tests/v318/` with `test_corpus.py`, `test_model.py`, `test_infer.py` and `wow-viewer/tests/WowViewer.Core.Tests/DevelopmentRefinerApplyTests.cs` per [plan.md](plan.md).
- [x] T003 Create `wow-viewer/data-harvester/scripts/v318_build_corpus.py`, `v318_train.py`, `v318_infer.py`, `v318_evaluate.py` per [quickstart.md](quickstart.md).

## Phase 2: Foundational (blocking prerequisites)

- [x] T004 Implement `TrainingSample` and `WdlLattice` validation in `wow-viewer/data-harvester/src/harvester/v318/corpus.py` citing `data-model.md` `TrainingSample.tile_id`, `TrainingSample.source_digest`, `TrainingSample.wdl_outer_17`, `TrainingSample.wdl_inner_16`, `TrainingSample.target_height_257`, `TrainingSample.rejection_reason`.
- [x] T005 Implement `DepthPrior` attach-by-hash and `absent` state in `wow-viewer/data-harvester/src/harvester/v318/corpus.py` citing `data-model.md` `DepthPrior` and `TrainingSample.depth_status`; no depth regeneration, per [research.md](research.md) R1.
- [x] T006 Implement `ModelIdentity` record and `HeightField` validation (finite, world bounds, anchors exact, Laplacian bound) in `wow-viewer/data-harvester/src/harvester/v318/model.py` citing `data-model.md` `ModelIdentity` and `HeightField`.
- [x] T007 Implement `DonorPatch` and `TextureLayer` records in `wow-viewer/src/core/WowViewer.Core.IO/Maps/DevelopmentRefinerApplySupport.cs` (new) citing `data-model.md` `DonorPatch` and `TextureLayer`.

## Phase 3: User Story 1 — Clean paired corpus (Priority: P1)

**Goal**: Build a paired training corpus from the donor archive with clean signals and optional depth prior.
**Independent Test**: Build the corpus for a bounded tile set; every sample has the required signals, a source identity and a named rejection reason when dropped.

- [x] T008 [P] [US1] Implement the donor-archive signal reader in `wow-viewer/data-harvester/src/harvester/v318/corpus.py` for `height_257`, `normal_xyz`, `minimap_rgb`, `wdl_outer_17`, `wdl_inner_16`, `alpha_256`, `mcly_texture_ids`, `mddf`/`modf`, `mccv_rgb`, `liquid_*` per [contracts/corpus-sample.md](contracts/corpus-sample.md).
- [x] T009 [P] [US1] Implement the corpus manifest writer in `wow-viewer/data-harvester/src/harvester/v318/corpus.py` with `depth_status` and `rejection_reason` per [contracts/corpus-sample.md](contracts/corpus-sample.md).
- [x] T010 [US1] Wire `v318_build_corpus.py` CLI (`--archive`, `--out`, `--depth-dir`, `--apply`) per [quickstart.md](quickstart.md) §1.
- [x] T011 [US1] Add `test_corpus.py` tests for a complete sample, an absent depth prior and a named rejection reason in `wow-viewer/data-harvester/tests/v318/test_corpus.py`.

## Phase 4: User Story 2 — WDL→ADT refiner model (Priority: P1)

**Goal**: Train a v7-lineage model at native resolution that predicts the height field (or a residual on the WDL fan) from clean signals.
**Independent Test**: Train on a bounded corpus; the predicted height field is finite, anchors are exact, and the Laplacian spike gate passes.

- [x] T012 [P] [US2] Implement the v7-lineage U-Net in `wow-viewer/data-harvester/src/harvester/v318/model.py` with input channels (WDL lattice, minimap, normal, optional depth, masks) and 257×257 residual output per [research.md](research.md) R2/R4/R5.
- [x] T013 [P] [US2] Implement the loss (height L1 + gradient + edge + anchor + Laplacian spike gate) in `wow-viewer/data-harvester/src/harvester/v318/loss.py` per [research.md](research.md) R9.
- [x] T014 [US2] Implement the dataset/loader with named rejection reasons in `wow-viewer/data-harvester/src/harvester/v318/dataset.py` citing `data-model.md` `TrainingSample.rejection_reason`.
- [x] T015 [US2] Wire `v318_train.py` CLI (`--corpus`, `--out`, `--epochs`, `--batch-size`) per [quickstart.md](quickstart.md) §2; training is operator-owned, the script only prepares and runs when the operator invokes it.
- [x] T016 [US2] Add `test_model.py` tests for output shape, finite values, anchor preservation and Laplacian bound in `wow-viewer/data-harvester/tests/v318/test_model.py`.

## Phase 5: User Story 3 — Inference and integration (Priority: P2)

**Goal**: Run the model on development tiles and make the predicted height field the terrain in the rebuild.
**Independent Test**: Run inference on a bounded tile set, rebuild, and confirm the output terrain matches the predicted field (not the Museum) and passes `adt validate`.

- [x] T017 [P] [US3] Implement batch inference in `wow-viewer/data-harvester/src/harvester/v318/infer.py` writing the NPZ contract per [contracts/model-output.md](contracts/model-output.md).
- [x] T018 [P] [US3] Wire `v318_infer.py` CLI (`--model`, `--height-index`, `--out`, `--apply`) per [quickstart.md](quickstart.md) §3.
- [x] T019 [US3] Implement `development-refiner-apply` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs` so the predicted height field is the terrain (Museum never used as base), all 256 chunks written, MCCV baked, per [contracts/rebuild-integration.md](contracts/rebuild-integration.md) and [research.md](research.md) R6.
- [x] T020 [US3] Register the `development-refiner-apply` dispatch case in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs`.
- [x] T021 [US3] Add `DevelopmentRefinerApplyTests.cs` tests for predicted-field-as-terrain, 256-chunk coverage and determinism in `wow-viewer/tests/WowViewer.Core.Tests/DevelopmentRefinerApplyTests.cs`.
- [x] T022 [US3] Add `test_infer.py` tests for NPZ shape, model identity and depth status in `wow-viewer/data-harvester/tests/v318/test_infer.py`.

## Phase 6: User Story 4 — Donor tiles and textures (Priority: P2)

**Goal**: Apply donor height and donor MCLY/MCAL/MTEX to donor chunks where the plan says donor.
**Independent Test**: Rebuild a bounded tile set with donor assignments; donor chunks carry donor height and donor textures, and missing textures are recorded.

- [x] T023 [P] [US4] Implement the donor-texture manifest reader in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRefinerApplySupport.cs` citing `data-model.md` `TextureLayer.texture_paths`, `TextureLayer.layer_flags`, `TextureLayer.alpha_map`, `TextureLayer.source_digest`.
- [x] T024 [US4] Apply donor height and donor MCLY/MCAL/MTEX to donor chunks in `DevelopmentRefinerApplySupport.cs` citing `data-model.md` `DonorPatch.chunk_rect`, `DonorPatch.donor_tile_id`, `DonorPatch.height_source`, `DonorPatch.texture_source`, `DonorPatch.transform`, `DonorPatch.z_fit`; record missing textures with a named reason per [research.md](research.md) R7.
- [x] T025 [US4] Add a `DevelopmentRefinerApplyTests.cs` test that a donor chunk carries the donor texture set and a missing texture is recorded, not fabricated.

## Phase 7: User Story 5 — Evaluation gates (Priority: P3)

**Goal**: Evaluate the predicted height field against the Museum and WDL anchors with the full gate set.
**Independent Test**: Run the evaluation on a bounded tile set; the report contains MAE, roughness, seam, detail agreement, anchor error, spike Laplacian and visual gate.

- [x] T026 [P] [US5] Implement `EvaluationReport` rows and group summaries in `wow-viewer/data-harvester/src/harvester/v318/evaluate.py` citing `data-model.md` `EvaluationReport`.
- [x] T027 [US5] Wire `v318_evaluate.py` CLI (`--height-dir`, `--rebuilt-dir`, `--museum-dir`, `--out`, `--apply`) per [quickstart.md](quickstart.md) §5.
- [x] T028 [US5] Add a `test_evaluate.py` test in `wow-viewer/data-harvester/tests/v318/` for the gate report on a synthetic pair.

## Phase 8: Polish & Cross-Cutting Concerns

- [x] T029 Run `uv run pytest tests/v318 -q`, `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_*`, focused `dotnet test` and `dotnet build` of `WowViewer.Tool.Inspect`; record exit codes in a spec evidence file.
- [x] T030 Run a bounded real proof (no GPU, no depth regeneration): corpus → inference → rebuild → `adt validate` → evaluation; write `wow-viewer/specs/318-wdl-refiner-v7/evidence/bounded-proof.md` with the gate table and the operator-owned viewer verdict.
- [x] T031 Update `wow-viewer/specs/STATUS.md`, `wow-viewer/memory-bank/activeContext.md` and `wow-viewer/memory-bank/progress.md` with the landed tasks and the operator-owned next step.

## Phase 9: Deterministic inversion — Phase A real lighting provenance (2026-12-16)

- [x] T032 Write the lighting-provenance note mapping `ShadingMatchedTimeOfDayHours` → azimuth/elevation via `TerrainSolarDirection`, citing the Spec 111 contract and `MinimapShadingMatch.cs`; record the 0.5.3.3368 build gate and the `SweepSolarAzimuth` path for 3.3.5 tiles. Evidence: `evidence/lighting-provenance-note-2026-12-16.md`.
- [x] T033 Add C# `inspect adt lighting-match --input <adt> --minimap <png> --out <json>` (`AdtLightingMatchSupport.cs` + dispatch) calling `MinimapShadingMatch.Evaluate` and `SweepSolarAzimuth`; tool build 0 errors; run on `development_1_1.adt` + minimap.
- [x] T034 Add `harvester.v318.lighting.load_lighting_match(json)` + `tests/v318/test_lighting.py` (3 tests).
- [x] T035 Wire `--lighting-json` into `v318_invert.py` (overrides `--infer-lighting`); run on tile 1_1 with the real JSON and record photo MAE + Laplacian vs the coarse-grid run. Evidence: `evidence/lighting-provenance-wired-2026-12-16.md`.

## Phase 10: Deterministic inversion — Phase B bounded proof (2026-12-16)

- [x] T036 Dump MCCV + lighting JSON for 8 development tiles with authored MCCV (`1_1, 3_0, 3_3, 60_1, 62_3, 62_4, 62_5, 63_5`) and the Museum height lattices. Evidence: `output/tmp/v318/phaseB/`.
- [x] T037 Run `v318_invert.py` on the 8 tiles with real lighting + MCCV; write `evidence/deterministic-bounded-2026-12-16.md` with per-tile photo MAE, height MAE vs Museum, Laplacian, converged. Gate: mean height MAE 1.24 yd (pass), mean Laplacian 2.57 vs Museum 0.20 (fail) → Phase C.

## Phase 11: Deterministic inversion — Phase C learned refiner scope (2026-12-16)

- [x] T038 Amend `spec.md` with the measured Phase B failure and the bounded-residual refiner scope (Amendment A1).
- [x] T039 Extend the `v318` corpus builder to store `clean_light_variant` and lighting params per sample (`--lighting-dir`); `pytest tests/v318` 21/21, ruff clean. Evidence: `evidence/phase-c-corpus-and-training-2026-12-16.md`. **Superseded by T041–T043 (fresh route).**
- [ ] T040 Operator-owned: build the clean-signal corpus and retrain the 30M ONNX model (quickstart §1/§2). The agent does not run training. **Superseded by T043.**

## Phase 12: Fresh route — existing zarr data audit + corpus/input fixes (2026-12-16)

- [x] T041 Audit the existing zarr data: 0.5.3 is the only paired supervision (1,758 tiles with minimap + height + normals + WDL; no MCCV); 3.0.1 has height + normals but no minimap/height_257; 3.0.1 `development_nonweighted` is 9 blank tiles. Evidence: `evidence/fresh-route-2026-12-16.md`.
- [x] T042 Fix the corpus builder to reject blank tiles with all-zero minimaps via the `present_minimap_rgb`/`present_height_257` flags (`absent_signal:*`); fix the model input to drop the normal channels (`IN_CHANNELS` 11 → 8) so training and inference are consistent. `pytest tests/v318` 22/22, ruff clean; real-archive check 9 written / 10 absent-minimap / 1 missing-height.
- [x] T043 Record the corrected source policy: the development map is the **target** (it does not exist in any game build); `original_development` is the base on hand; the zarr archive (game data) fills the gaps; `335-dev` and the Museum are **not** sources. Evidence: `evidence/source-policy-correction-2026-12-16.md`; `fresh-route-2026-12-16.md` amended.
- [ ] T044 Operator-owned: build the 0.5.3 paired corpus and retrain the 30M ONNX universal converter (minimap + WDL → height), applied to the development map's minimaps + WDL (`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`); the agent does not run training. **Superseded by T045–T050 (deterministic donor-tile / paste route).**

## Phase 13: Deterministic donor-tile / paste route (2026-12-16)

- [x] T045 Deep audit of the deterministic donor-tile tooling: Spec 314 `wdl_normal_refiner.py` (0.855 yd Alpha / 1.618 yd Wrath), Spec 314 `wdl_mesh_refiner.py` donor residual transfer (3.36 yd), Spec 315 `DevelopmentSwathReconstructSupport.cs` whole-tile swath paste, `harvester/v316/pastes.py` paste atlas. Evidence: `evidence/deterministic-donor-audit-2026-12-16.md`; ADR: `docs/architecture/adr-318-deterministic-donor-2026-12-16.md`.
- [x] T046 Record the operator reframing and grill decisions in ADR 318: WDL is unreliable (low-res index only); terrain is made of swaths/"pastes"; rosetta paste atlas; donor residual transfer for the 1,144 blanks; normal refiner for the 271 real-terrain tiles (fill only missing chunks; `stored_frame=renderer`); swath paste as the donor matcher; flat-WDL blanks use the donor's full height anchored to the target's flat WDL value; unmatched flat-minimap blanks stay flat, no-donor-cleared-gate blanks use the best donor; paste atlas per-revision first (0.5.3, 3.0.1) then cross-era merge; query = WDL prefilter + minimap high-res match; block size 2.
- [x] T047 Adapt `harvester/v316/pastes.py` to read `height_257`/`normal_xyz` and sample the 145 chunk vertices (`_chunk_arrays_from_dense`), add `--out` for per-revision atlases; `pytest tests/v316/test_pastes.py` 4/4, ruff clean.
- [x] T048 Build the 0.5.3 Azeroth paste atlas: 685 tiles, 1,620 patterns, 55,604 instances, 1,003 blocks (`output/zarr/donor-archive/revisions/01M9Q6PN7KG4SZ52Q2EQY2XEXE/pastes/`).
- [x] T049 Build the 3.0.1 Northrend paste atlas: 736 tiles, 2,854 patterns, 100,811 instances, 4,736 blocks (`output/zarr/donor-archive/revisions/01M9QRGXMW9T126DWCSXC910ZB/pastes/`).
- [x] T050 Merge the per-revision atlases into the cross-era rosetta paste atlas: 4,474 patterns, 156,415 instances, 5,739 blocks (`output/zarr/donor-archive/pastes/`). Query for the development map's blank tiles is T057.

## Phase 14: Alpha-mask paste atlas — operator correction (2026-12-16)

- [x] T051 Add `chunk_alpha_signature`/`alpha_key_grid` to `harvester/v316/pastes.py` (16×16×4 `alpha_256` sub-block, quantise 0.25, empty chunk skipped) + unit test.
- [x] T052 Add `signal="mcvt"|"alpha"` to `build_paste_atlas`, `signal`/`alpha_sha256` columns, `blocks.parquet` (one row per block), `macro_blocks`/`largest_block_chunks`; `pastes-merge --atlas-dirs`; CLI `--signal`; `pytest tests/v316/test_pastes.py` 6/6, ruff clean.
- [x] T053 Build the 0.5.3 Azeroth alpha atlas: 685 tiles, 6,915 patterns, 17,934 instances, 821 blocks, 659 macro (`output/zarr/donor-archive/pastes-alpha-0_5_3/`).
- [x] T054 Build the 3.0.1 Northrend alpha atlas: 736 tiles, 4,634 patterns, 97,128 instances, 4,931 blocks, 2,760 macro (`output/zarr/donor-archive/pastes-alpha-3_0_1/`).
- [x] T055 Merge into the cross-era alpha rosetta atlas: 11,514 patterns, 115,062 instances, 5,752 blocks, 3,419 macro (`output/zarr/donor-archive/pastes-alpha/`).
- [x] T056 Render the top 16 non-full-tile macro blocks as a contact sheet (`output/tmp/v318/alpha_macro_contact.png`) via `scripts/v318_alpha_macro_contact.py`.
- [x] T056b **Extend the paste atlas to all donor revisions and maps (2026-12-18).** Full-revision MCVT + alpha atlases for 0.5.3 (9 maps, 1,872 tiles), 2.0.0 (29 maps, 3,384), 3.0.1.8303 (49 maps, 4,745) and 3.0.1.8334 (49 maps, 4,745); cross-era merges now `pastes` 38,397 patterns / 1,928,688 instances / 15,408 blocks (4,715 ≥4×4) and `pastes-alpha` 96,993 patterns / 785,300 instances / 10,583 blocks (4,174 ≥4×4). `_tiles_in_revision` vectorized (0.15 s vs minutes on the 424 MB catalog). Evidence: [paste-atlas-extension-2026-12-18.md](evidence/paste-atlas-extension-2026-12-18.md).
- [x] T057 Query the alpha atlas for the development map's tiles: C# `inspect adt alpha-dump` (57 tiles with overlay alpha, all real-terrain), `v318_alpha_query.py` (32/57 tiles matched, 4,399/6,885 painted chunks, 24 donor tiles, 45 macro blocks), `v318_alpha_match_contact.py` comparison image. Evidence: `evidence/alpha-query-2026-12-16.md`.
- [x] T057 Query the alpha atlas for the development map's tiles: C# `inspect adt alpha-dump` (57 tiles with overlay alpha, all real-terrain), `v318_alpha_query.py` (32/57 tiles matched, 4,399/6,885 painted chunks, 24 donor tiles, 45 macro blocks), `v318_alpha_match_contact.py` comparison image. Evidence: `evidence/alpha-query-2026-12-16.md`. **Superseded by T060 (the cc0eb189 macro piece was a quantisation artifact).**
- [ ] T058 Apply the donor transfer on the matched tiles: for each target chunk whose alpha signature matches a donor pattern, take the donor chunk's height/normals (Z-fit to the target's WDL anchors) and write the 257×257 field; then the normal refiner for the 271 real-terrain tiles (missing chunks only). **Superseded by T061 (whole-tile transfer at the minimap-identified offset).**
- [ ] T059 Operator-owned: viewer verdict on the regenerated development map.

## Phase 15: Minimap-driven donor discovery (2026-12-16)

- [x] T060 Tile-level minimap match (`v318_minimap_donor_match.py`): development minimaps vs 3.3.5 donor minimaps (Azeroth/Kalimdor/Northrend), 32×32 RGB normalised correlation, full-resolution degenerate filter. **DISCOVERY: 105 strong matches (corr ≥ 0.8, up to 0.997), 85 of them BLANK tiles, clustered into 4 copied regions with constant offsets** (Azeroth +33,−50 ×8; Northrend +7,+19 ×7 all blank; Azeroth +7,+1 ×4 all blank; Azeroth −29,−49 ×2). Visual proof: `development_36_43.png` == `Northrend_29_24.png`. Evidence: `evidence/minimap-donor-discovery-2026-12-16.md`.
- [x] T061 Whole-tile terrain transfer for the matched blank tiles — **LANDED 2026-12-16, donor source corrected to the 3.0.1 builds per operator directive.** Probes: the dev WDL at the blanks does NOT match the donor WDL (80 NaN / 14 flat / 172 shaped; the WDL was never copied), 9/110 comparable tiles have WDL shape-MAE ≈ 0 with offset ≈ 0 (double proof of whole-tile copy in the donor's Z frame) → the faithful transfer is a byte-exact donor ADT copy, no Z fit. New `v318_donor_transfer_plan.py` (266 blank rank-1 matches ∩ pairing-fixed, 29 donor maps → `transfer-plan.json`) and C# `development-donor-tile-transfer` (`DevelopmentDonorTileTransferSupport.cs`, multi-root 3.0.1 MPQ read via `NativeMpqService`, byte-copy + provenance CSV with donor SHA-256). Full run: **192/266 transferred**, 74 named skips (30 donor-is-0.5.3-zarr tiles; 44 donor maps absent from all 3.0.1 builds: Azjol_LowerCity 30, ChamberofAspectsRed 12, HallsOfReflection 2); `adt validate` 192/192 passed; two-run SHA-256 determinism 192/192 identical. Evidence: `evidence/t061-donor-tile-transfer-2026-12-16.md`.
- [x] T062 Extract the full 3.3.5 minimap set for all maps (`extract-minimap-tiles`) and re-run the matcher to find more copied regions. **Landed 2026-12-16**: 106 maps discovered (`dataset-list-maps`), 57 maps with PNGs / 5,286 tiles extracted to `output/tmp/v318/minimaps-335-full/`; re-match with all 57 donor dirs + 0.5.3 zarr donors → **326 strong matches (corr ≥ 0.8, up to 0.999), 112 BLANK tiles, 14 copied regions** (new: PVPLordaeron +16,+21 ×3 corr 0.99; PVPLordaeron +24,+13 ×2 blank; Azjol_LowerCity −13,−9 ×2 blank; DeathKnightStart +7,+1 ×2; HallsOfReflection +7,+19 ×2; the old Azeroth +7,+1 region splits into Azeroth 49_27/28 + DeathKnightStart 49_29/30). Atlas `output/tmp/v318/atlas-full/`; lineage report `evidence/minimap-donor-full-report-2026-12-16.md`; receipt `evidence/t062-full-minimap-extraction-2026-12-16.md`.
- [ ] T063 Operator-owned: viewer verdict on the transferred tiles.

## Dependencies

1. Setup (T001–T003) → Foundational (T004–T007) → US1 (T008–T011) → US2 (T012–T016) → US3 (T017–T022) → US4 (T023–T025) → US5 (T026–T028) → Polish (T029–T031).
2. US1 and US2 are P1 and must land before US3; US4 depends on US3's writer; US5 depends on US3's output.
3. Training (T015) and real-client proof are operator-owned; the agent prepares commands and does not run them.
4. Depth prior is optional; no depth regeneration at any task.

## Parallel Execution Examples

- US1: T008 and T009 touch different functions in `corpus.py` and can run in parallel after T004–T005.
- US2: T012 (`model.py`) and T013 (`loss.py`) are independent after T006.
- US3: T017 (`infer.py`) and T019 (`DevelopmentRefinerApplySupport.cs`) are independent after US2.
- US5: T026 (`evaluate.py`) is independent of US4.

## Implementation Strategy

MVP = US1 + US2 (clean corpus and model). Then US3 (inference + rebuild) delivers the first operator-reviewable output. US4 restores donor tiles/textures; US5 adds the gates. No depth GPU run at any stage.










