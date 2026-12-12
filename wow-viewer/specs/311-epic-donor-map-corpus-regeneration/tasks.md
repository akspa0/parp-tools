---

description: "Task list for Epic 311 unified donor-map regeneration"
---

# Tasks: Epic 311 — Unified Donor-Map Regeneration

**Input**: Design documents from `/specs/311-epic-donor-map-corpus-regeneration/`

**Prerequisites**: `plan.md` (required), `spec.md` (required for user stories). No `research.md`, `data-model.md`, `contracts/` or `quickstart.md` exist for this epic; the plan carries the technical context and the spec carries the amendments.

**Tests**: Tests are OPTIONAL and were not explicitly requested. Validation tasks below are the plan's gates (GQ/G0/G1/G2/G3/G3s/G4/G4r/G5), which are §9.2 receipts, not a TDD test-first workflow.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Include exact file paths in descriptions

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Confirm the environment and output roots before any foundation work.

- [x] T001 Confirm approved client roots and build fingerprints (3.0.1-8303/8334/8391, 3.3.5-12340, Cata beta 11927); record exact roots and hashes in `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/evidence/` — no hardcoded client paths in source — confirmed via the D2/T015/T016 receipts (`H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft`, `H:/CLIENTS/WoW335/3.X_Retail_Windows_enUS_3.3.5.12340/World of Warcraft`; all passed as runtime args)
- [x] T002 [P] Create output roots under `wow-viewer/output/exports/` for the unified regeneration, lineage JSON and report set — `cohesive-311-t028/`, `lineage-311-t029/`, `reports/`, `terrain-harvest-311-t015*/`, `field-harvest-311-t016-t019-final/`, `unified-merge-311-t021-t024/`
- [x] T003 [P] Confirm baseline `dotnet build wow-viewer/WowViewer.slnx -c Debug` and `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug` pass before changes — build 0 errors throughout; focused suites green per slice

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The Phase 0 discriminators and anchor fix. No user story work can begin until this phase is complete.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T004 [P] Wire the existing minimap colour+gradient matcher into the Phase 0 quick filter; record a similarity score per tile in `wow-viewer/data-harvester/scripts/multi_era_donor_matcher.py` output (GQ) — implemented as a new `phase0_quick_filter.py` CLI that reuses the matcher primitives and records the score in the classification ledger; receipt: [`phase0-quick-filter-and-pm4-object-mask-2026-12-10.md`](evidence/phase0-quick-filter-and-pm4-object-mask-2026-12-10.md)
- [x] T005 [P] Update PM4 object-mask rasterization for object footprints in `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtPm4MaskBuilder.cs` — receipt: [`phase0-quick-filter-and-pm4-object-mask-2026-12-10.md`](evidence/phase0-quick-filter-and-pm4-object-mask-2026-12-10.md)
- [x] T006 Wire `wow-viewer/data-harvester/src/harvester/asset_matcher.py` as the second discriminator (object-mask component vs asset thumbnail); record agreement per tile — receipt: [`phase0-quick-filter-and-pm4-object-mask-2026-12-10.md`](evidence/phase0-quick-filter-and-pm4-object-mask-2026-12-10.md)
- [x] T007 Fix the self-donor anchor in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/ApprovedClientAdtAdapter.cs`: derive anchor from `FloorDiv(window, 16)` for all rows, removing the forced development-tile anchor — receipt: [`self-donor-anchor-fix-nonvacuous-2026-12-10.md`](evidence/self-donor-anchor-fix-nonvacuous-2026-12-10.md)
- [x] T008 [P] Add a regression test in `wow-viewer/tests/WowViewer.Core.Tests/ApprovedClientAdtAdapterTests.cs` asserting a cross-tile self-donor row samples the window's tile, not the development tile — same receipt (§4.2–4.3: 11/11 green; fails on old anchor)
- [x] T009 Run the non-vacuous proof tile `16_40` through `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DonorAdtTransferSupport.cs`; assert output ≠ base and edge continuity passes (G0) — same receipt (§4.5–4.9: SHA-256 differs, `adt validate` 1/1, edge continuity 576 across-tile edges max|dZ|=0.000004)
- [x] T010 Extend the WDL cell matcher to search 2-based sub-ADT windows (2×2, 2×4, 4×4, 8×8, 16×16) using MPRR subdivision as the guide — new focused script `wow-viewer/data-harvester/scripts/wdl_subwindow_matcher.py` reuses the proven FFT primitives; legacy 17×17 ledger untouched — receipt: [`subwindow-matcher-and-controls-2026-12-10.md`](evidence/subwindow-matcher-and-controls-2026-12-10.md)
- [x] T011 [P] Add shuffled and wrong-map controls for the sub-ADT window matcher (G1) — same receipt (§3–§4: self-donor exact 12/10/15/16/21 vs 0/0/0/0/0 for both controls; NPZ mean-SSD ratios 1.83–4.95×)
- [x] T012 Run ghost-tile reconstruction as a low-res terrain source via `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/GhostPortalAdtWriter.cs` and `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/GhostPortalAdtSupport.cs` — receipt: [`ghost-lowres-terrain-source-2026-12-10.md`](evidence/ghost-lowres-terrain-source-2026-12-10.md)
- [x] T013 [P] Verify ghost tiles are patched the same way as WDL / original / MPRR terrain in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/GhostPortalAdtWriter.cs`; record the 15 no-geometry tiles as anchor-only — same receipt (§4: `adt validate` 269/269, MCVT/MCNR 11,264/11,264, non-mesh identity 44/44, shared-path patch test green, 15 anchor-only IDs)
- [ ] T014 (operator correction 2026-12-11) Harvest every root ADT across all donor-client maps with Inspect donor-corpus, require found = indexed = derived with zero failures, then inspect native WDL cell ambiguity in the separate previews. See [runbook](evidence/all-client-tiles-2026-12-11.md). The five-map ledger and 89-WDL batch do not satisfy this gate.

**Checkpoint**: Foundation ready — user story implementation can now begin in parallel.

---

## Phase 3: User Story 1 — Harvest Lanes (Priority: P1) 🎯 MVP

**Goal**: Produce per-field candidate data from every source, with each lane read-only on the output.

**Independent Test**: For each lane, non-target fields are byte-identical to the source (G2).

- [x] T015 [P] [US1] Terrain lane: sample donor MCVT/MCNR including ghost low-res terrain via `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs` — new `TerrainHarvestLane` + `harvest-terrain` CLI emit a development-frame 257×257 lattice, MCNR bytes and per-tile provenance as candidate data only (no merged ADT); receipt: [`terrain-harvest-lane-2026-12-10.md`](evidence/terrain-harvest-lane-2026-12-10.md)
- [x] T016 [P] [US1] Texture/alpha lane: harvest MTEX/MCLY/MCAL/MCSH from `original_development` first, donor second, via `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTextureReader.cs` — new `TextureHarvestLane` + `harvest-fields` CLI emit a framed `TX16` candidate and per-field provenance (no merged ADT); receipt: [`field-harvest-lanes-2026-12-10.md`](evidence/field-harvest-lanes-2026-12-10.md)
- [x] T017 [P] [US1] MCCV lane: minimap bake via `wow-viewer/src/core/WowViewer.Core.IO/Maps/MccvMinimapBaker.cs`, Museum byte copy as guide only — new `MccvHarvestLane` emits a framed `MC17` candidate; Museum hash recorded as guide, never promoted; same receipt (§5: 2 original, 10 minimap bake)
- [x] T018 [P] [US1] Object lane: harvest MMDX/MMID/MWMO/MWID/MDDF/MODF via `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtPlacementEditor.cs` — new `ObjectHarvestLane` emits a framed `OB18` candidate from root + `_obj0` read-only inputs; same receipt (§5: 5 original, 7 none)
- [x] T019 [P] [US1] Liquid lane: era-aware MH2O/MCLQ harvest; 3.0.1 donors may carry MCLQ where 3.3.5 carries MH2O; convert only when required via `wow-viewer/src/core/WowViewer.Core.IO/Liquids/LiquidConverter.cs` — new `LiquidHarvestLane` emits a framed `LQ19` native-format candidate; no surface fabricated; same receipt (§5–§6: 12 no-signal, conversion path unit-tested)
- [x] T020 [US1] Verify G2: per-lane non-target fields byte-identical to source; record hashes in `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/evidence/` — new `verify-harvest` CLI checks merged-ADT containment, manifest hash/size integrity, staged-source byte identity and candidate shapes across all three harvest roots (66 hash checks, 12 source-identity checks, 66 shape checks, 0 merged ADTs outside cache; all PASS); negative control with one corrupted manifest hash fails as expected; receipt: [`g2-harvest-verification-2026-12-10.md`](evidence/g2-harvest-verification-2026-12-10.md)

**Checkpoint**: All five harvest lanes produce independently verifiable candidate data.

---

## Phase 4: User Story 2 — Unified Merge Convergence (Priority: P1)

**Goal**: One review file per tile covering all fields, and byte-level writes in a fixed order that preserve every structural field.

**Independent Test**: `adt validate` 100%, two runs SHA-256 identical, structural validity (G3/G3s).

- [x] T021 [US2] Define the field precedence table (original → donor → PM4 → generated, with keep-existing flags) in a new owned service under `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/` — do not add members to the 1,485-line `MuseumPm4MapMerger.cs` — receipt: [`unified-merge-service-2026-12-10.md`](evidence/unified-merge-service-2026-12-10.md)
- [x] T022 [US2] Expand `ThreeWayProposal.cs` `AllowedFields` from MCVT/MCNR/MH2O/MCCV/ghost-geometry/object-anchor to every ADT field in the plan's signal inventory — same receipt (§2, §5: 28 fields, 336/336 proposals validate; old review files still parse)
- [x] T023 [US2] Extend `ThreeWayMergeEngine.Propose` in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs` to emit one review file per tile covering all fields, preserving the zero-ADT contract — same receipt (§3.3: 12 review files, 28 fields each, `adtFiles=0`, 0 `.adt` on disk)
- [x] T024 [US2] Implement the fixed byte-level write order (terrain → liquid → texture/alpha → objects → MCCV last) in the new merge service under `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/`, reusing `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` and `FillMissingMh2oFromPm4` — same receipt (§3.4–§3.7: 22 accepted → 2 ADTs, `adt validate` 2/2, non-target identity 0 diffs, two-run SHA-256 identical; `merge-unified` CLI added). **Full-corpus apply DONE 2026-12-11:** `merge-unified --propose` across all 12 manifest tiles → 12 review files / 336 proposals / 0 ADTs; 78 winning fields accepted; `--apply` wrote 12 ADTs (8 base tiles + 4 generated blank-based tiles `14_51`/`15_38`/`16_38`/`21_16`), G3s PASS 12/12, two-run SHA-256 identical 12/12. **Per-MCNK completeness resolved by T041** (rebuild stage) — the earlier MCLY/MCAL/MCSH deferral is closed. Receipt: [`full-corpus-unified-merge-apply-2026-12-11.md`](evidence/full-corpus-unified-merge-apply-2026-12-11.md)
- [x] T025 [US2] Preserve structural fields — MCNK Flags, AreaId, NLayers, HoleMask, positions, MCSE/MCMS/MCRW/MCBB/MCMT, MFBO, skybox-bearing placements and WMO `ShowSkybox` flag — with a structural validity check (G3s) in `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/` — new `AdtStructuralValidator.cs` wired into `merge-unified --apply` as a fail-closed gate; receipt: [`unified-merge-g3-gate-2026-12-10.md`](evidence/unified-merge-g3-gate-2026-12-10.md)
- [x] T026 [US2] Handle era-specific MCLQ vs MH2O in the merge service under `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/`: preserve the donor's native liquid format, convert only when the target requires it via `wow-viewer/src/core/WowViewer.Core.IO/Liquids/LiquidConverter.cs` — new `EraLiquidResolver.cs`; synthetic MCLQ byte-level fixture (no real MCLQ tile in the bounded corpus); same receipt (§3.6)
- [x] T027 [US2] Verify G3: `adt validate` 100%, two runs SHA-256 identical, one review file per tile covering all fields; record in `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/evidence/` — new `verify-g3` CLI; real 2-tile run PASS (validate 2/2, determinism 2/2, reviews 2×28 fields, G3s 2/2); same receipt (§3.3)
- [x] T041 [US2] Rebuild output ADTs so each MCNK carries the complete standard LK sub-chunk set (MCVT/MCNR/MCLY/MCAL/MCRF/MCSH/MCCV/MCLV/MCSE/MCLQ/MH2O) via a new `LkAdtRebuildService` that constructs a complete `LkAdtData` from the staged ADT + harvested TX16/OB18 payloads and writes via `LkAdtWriter.Build`; wire the rebuild as the final stage in `UnifiedMergeService.Apply` (terrain → liquid → texture → objects → mccv → rebuild), honor the 28-field precedence, add a `rebuildApplied` contract to `AdtStructuralValidator`, and update `verify-g3` to derive rebuild status from accepted reviews — real full-corpus re-apply: 12 ADTs, G3s PASS 12/12, per-MCNK inventory on `0_0` shows MCLY=256 MCAL=203 MCRF=19 MCSH=174 MCCV=256 MCSE=256 (MCLQ/MH2O=0: no liquid signal on the 12 tiles, never fabricated); cohesive folder rebuilt (`cohesive-311-rebuild-t038/`, 470 ADTs + WDT + WDL, `adt validate` 470/470, WDT 470 == ADT 470), lineage 13,160 rows; gates G3 + G4/G4r PASS; two-run SHA-256 identical; unit tests 11/11; receipt: [`lkadt-rebuild-complete-mcnk-2026-12-11.md`](evidence/lkadt-rebuild-complete-mcnk-2026-12-11.md)
- [x] T042 [US2] Convert each Cataclysm split ADT family (root + `_tex0` + `_obj0`) into a complete monolithic LK ADT **before** the harvest lanes read donor data, so MCAL alpha is decoded with the correct Cataclysm profile and written in the correct LK row-major big-alpha layout (no interlacing / `\` pattern), and MCCV/texturing/objects transfer. New `CataclysmSplitToLkConverter.cs` (reuses `LkAdtReader`/`AdtTextureReader`/`AdtPlacementReader`/`BlankAdtFactory`/`LkAdtWriter`; MCLY flag 0x100 + cumulative offsets, layer 0 appends nothing); `FieldHarvestSource.Resolve` routes original + donor paths through the converter and nulls raw split companions on conversion. Real full-corpus re-harvest + apply: 12 ADTs, texture payload hashes changed on all 3 textured tiles, decoded alpha `encoding=BigAlpha` aligned 0.5750 > shifted 0.5545 (no diagonal), MCCV=256 on all 12 incl. 4 blank-based tiles, MCAL on textured tiles, MDDF on 5 object tiles; cohesive `cohesive-311-cat2lk/` 470 ADTs + WDT + WDL, `adt validate` 470/470, WDT 470 == ADT 470; lineage 13,160 rows; G3/G3s/G4/G4r PASS; two-run SHA-256 identical; 4/4 focused tests; receipt: [`cataclysm-split-to-lk-donor-fix-2026-12-11.md`](evidence/cataclysm-split-to-lk-donor-fix-2026-12-11.md)

- [x] T043 [US2/US3] G5 visual-defect fixes + whole-map corpus + applied atlas (operator directive 2026-12-11). Fixed MCCV halving (new `MccvBrightnessMode.Full` used by all Epic 311 bake paths), MCSH 4096→512-byte LK bitmask (`McshShadowCodec`), byte-faithful MCSE preservation through the reader/writer round-trip, and terrain-harvest donor fallback (856→0 failures). Harvested the **whole 1,496-tile / 6-donor-map corpus** (80 original-textured tiles), built a zero-byte-free base (352 real + 1,144 valid blanks), applied 1,496 ADTs, overlaid the 44 PM4 ghost-rebuilt tiles (15 no-geometry left anchor-only), regenerated the atlas from the APPLIED output (`provenanceLevel=applied`, 1,452 regenerated / 44 ghost-rebuilt), and re-ran all gates. Cohesive `cohesive-311-fullcorpus/` = 1,496 ADTs + WDT + WDL, 0 zero-byte, `adt validate` 1496/1496; lineage 41,888 rows; G3/G3s/G4/G4r PASS; two-run SHA-256 identical. Receipt: [`g5-visual-defects-and-whole-corpus-2026-12-11.md`](evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md). **G5 operator live-viewer re-proof owed.**

- [x] T044 [US2/US3] Terrain/object transfer fixes (operator G5 re-proof feedback 2026-12-11). Base builder now preserves real-Z MPRR reconstruction from `mccv_minimap_proof_full` (208 tiles) instead of flat blanks; `ApplyTerrainStage` guards against flat donor lattices overwriting real-Z base terrain (MPRR held out as a separate refinement source, not blended). Fixed MCRF refs (base chunk positions restored on real-Z bases: 0_0:19, 14_51:47, 16_32:42 chunks with refs) and WMO/MDDF uniqueID collisions (144→0 duplicates via deterministic tile-based re-keying). 382 real-Z tiles preserved; cohesive folder re-exported + 44 ghost overlay + lineage 41,888 rows; G3/G3s/G4/G4r PASS; atlas regenerated. Receipt: [`g5-visual-defects-and-whole-corpus-2026-12-11.md`](evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md) §4b. **G5 operator re-proof owed.**

- [x] T045 [US2/US3] Museum high-res authority + MCCV revert (operator G5 re-proof 2026-12-11). Reverted MCCV `Full`→`Halved` (viewer applies 2× multiply; Full rendered too bright). Museum 335-dev is now the high-resolution authority: base builder copies 1,090 Museum ADTs (784 ledger tiles have real high-res terrain), and `Apply` passes high-res base ADTs through byte-for-byte — reconstruction (donor/MPRR/texture/objects/MCCV) applies only to tiles with NO high-res terrain. This preserves Museum MCSH/MCAL/MCNR/MCCV bytes directly, eliminating reconstruction artefacts. Fixed 14 corrupt Museum ADTs (trailing zero padding trimmed at valid chunk boundaries). Apply 1,496 written, G3/G3s/G4/G4r PASS, 44 ghost tiles, atlas regenerated. Receipt: [`g5-visual-defects-and-whole-corpus-2026-12-11.md`](evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md) §4c. **G5 operator re-proof owed.**

- [x] T046 [US2/US3] Corrected terrain source rule (operator G5 re-proof 2026-12-11). Reverted the §4c byte-for-byte Museum pass-through (wrongly imported Museum objects/placements/textures). Museum is now a detail REFERENCE only: `AdtMcvtDetail` compares original-development MCVT roughness against Museum MCVT; tiles with >= 60% of Museum detail keep original terrain, others patch from WDL-matched donor lattices. MPRR excluded as a terrain source (bristled point cloud, not a mesh — caused jagged lines/edge mismatch). Base = original-development ADTs only (352 non-empty + 1,144 blanks). Apply: 1,496 written, 267 kept original / 1,229 donor-patched, G3/G3s/G4/G4r PASS, 44 ghost tiles, atlas regenerated. Receipt: [`g5-visual-defects-and-whole-corpus-2026-12-11.md`](evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md) §4d. **G5 operator re-proof owed.**

- [x] T047 [US2/US3] Mixed-signal terrain fix (operator directive 2026-12-11: "mix the signals"; WDL substitution rejected). New `build-mixed-base` CLI: per-tile terrain = original-development real-Z → Museum TERRAIN-ONLY transplant (MCVT+MCNR+BaseHeight per MCNK, byte-level, MCIN-indexed) → blank; manifest records per-tile source (original=347, museum-terrain=817, blank=332). `ApplyTerrainStage`: `AdtHasRealZ` guard first — base terrain kept verbatim, WDL-lattice patch + Museum 60% comparison deleted; terrain proposals resolve to kept-base. MH2O premise disproved (151/151 kept + 30 gained; round-trip test added). MCCV: bake Halved→Full at all output sites; `LkAdtReader` MCAL/MCSH +8 shift fixed; MCCV 2,048/2,048 payloads byte-identical base vs output. Transplant defects found by gates and fixed: +16 offset shift (G3s failed 119 tiles), Museum broken IndexX/IndexY (MCIN now the index authority; 4 flat tiles restored, gap count=0), odd-chunk walk desync. Pipeline run: 1,496 written, G3/G3s/G4/G4r PASS, two-run SHA identical (pre-MCIN-fix base); base rebuilt with MCIN fix and verified (1,038 tiles >10 yd vs Museum's own 1,042; 1,090 at >0.01 yd = T045 parity). **Final apply/export/gate re-run on the fixed base PAUSED at operator direction** (redirected to the TensorStore/Zarr donor-datastore spec + git commit). Receipt: [`t047-mixed-signal-terrain-fix-2026-12-11.md`](evidence/t047-mixed-signal-terrain-fix-2026-12-11.md). **G5 operator re-proof owed.**

**Checkpoint**: The safe crossing exists — all lanes converge into one valid LK ADT set.

---

## Phase 5: User Story 3 — Output, Lineage, Reports and Proof (Priority: P2)

**Goal**: A cohesive viewer-openable folder, full per-field lineage, and a report set that tells the reconstruction story from real manifests.

**Independent Test**: WDT+WDL present with agreeing tile counts; lineage record for every tile/field; reports generated from manifests (G4/G4r).

- [x] T028 [US3] Emit the cohesive folder (WDT + WDL + all ADTs + textures + objects + liquids) under `wow-viewer/output/exports/`; WDL auto-copy must not regress — new `export-unified-map` CLI (`CohesiveFolderExporter.cs` + `CohesiveFolderExportSupport.cs`): full base map byte-copied, merged ADTs overlaid, WDL auto-copied byte-identical, WDT gated to the ADT count; real run `output/exports/cohesive-311-t028/` = 466 ADTs + WDT + WDL, `adt validate` 466/466, WDT tile count 466 == ADT count 466, 0 warnings; receipt: [`cohesive-folder-and-lineage-2026-12-10.md`](evidence/cohesive-folder-and-lineage-2026-12-10.md). **Full-corpus rebuild DONE 2026-12-11:** `export-unified-map` re-run over the full-corpus merged output → `output/exports/cohesive-311-t028/` = **470 ADTs** (466 base + 4 generated tiles) + WDT + WDL, `adt validate` 470/470, WDT 470 == ADT 470, 0 warnings; 12 tiles regenerated (8 differ from base + 4 new). Receipt: [`full-corpus-unified-merge-apply-2026-12-11.md`](evidence/full-corpus-unified-merge-apply-2026-12-11.md)
- [x] T029 [US3] Write the per-tile/per-field lineage JSON record (source, evidence, decision, before/after SHA-256, gate) extending `donor-provenance.json` and the atlas rows — new `write-lineage` CLI (`PerFieldLineageWriter.cs` + `LineageWriterSupport.cs`): consumes US1 terrain+field manifests, US2 accepted reviews and merged/base ADTs; real run `output/exports/lineage-311-t029/lineage.json` = 466 tiles × 28 fields = 13,048 rows with real per-field before/after SHA-256, 0 warnings, plus `lineage.json.atlas.json` (2 atlas-compatible rows); receipt: [`cohesive-folder-and-lineage-2026-12-10.md`](evidence/cohesive-folder-and-lineage-2026-12-10.md)
- [x] T030 [P] [US3] Generate `wow-viewer/output/exports/reports/README.md` — the achievement report from real counts and before/after images — receipt: [`report-set-2026-12-10.md`](evidence/report-set-2026-12-10.md)
- [x] T031 [P] [US3] Generate `wow-viewer/output/exports/reports/workflow.md` embedding the two mermaid charts and gate table from `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/plan.md` — same receipt
- [x] T032 [P] [US3] Generate `wow-viewer/output/exports/reports/lineage.md` from the lineage JSON — same receipt (§2: 466 tiles × 28 fields = 13,048 rows, 0 warnings; 18 non-base rows with real before/after SHA-256)
- [x] T033 [P] [US3] Generate `wow-viewer/output/exports/reports/atlas.md` embedding the existing PNGs from `wow-viewer/data-harvester/scripts/three_way_provenance_atlas.py` and `wow-viewer/data-harvester/scripts/tile_provenance_atlas.py` — same receipt (§2: three PNGs confirmed present)
- [x] T034 [P] [US3] Generate `wow-viewer/output/exports/reports/gates.md` as the proof ledger with real gate output, operator visual proof left pending — same receipt (§3: GQ/G0/G1/G2/G3/G3s/G4/G4r PASS, G5 PENDING)
- [x] T035 [US3] Verify G4/G4r in `wow-viewer/output/exports/reports/gates.md`: WDT+WDL tile counts agree, per-field provenance complete, every number and image in reports comes from a manifest or receipt — new read-only `verify-g4` CLI (`G4VerificationSupport.cs`, dispatch in `Program.cs`); real run = `[G4] PASS` (wdtTiles=466 adtFiles=466 agree=True, WDL SHA `1161bc93…` byte-identical to base + manifest, `adt validate` 466/466) and `[G4r] PASS` (rows=13048 tiles=466 silentDrops=0 fieldsPerTile=28); independent python spot-checks of report numbers trace to lineage.json + cohesive-folder-manifest.json; gates.md updated, G5 stays PENDING; receipt: [`g4-g4r-verification-2026-12-10.md`](evidence/g4-g4r-verification-2026-12-10.md)
- [ ] T036 [US3] Hand off G5 operator live viewer confirmation in `wow-viewer/specs/311-epic-donor-map-corpus-regeneration/evidence/` — operator-owned, not provable by builds or tests

**Checkpoint**: The deliverable is complete at the source/evidence level; only operator visual proof remains.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Continuity and final validation.

- [x] T037 [P] Update `wow-viewer/memory-bank/activeContext.md` and `wow-viewer/memory-bank/progress.md` with the delivered slices and receipts
- [x] T038 [P] Update `wow-viewer/specs/STATUS.md` Epic 311 row with the new gates and output root
- [x] T039 Run the final build and test sweep: `dotnet build wow-viewer/WowViewer.slnx -c Debug` and `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug` — build 0 errors; full suite 2,197 passed / 22 pre-existing unrelated failures; all 71 new Epic 311 tests pass
- [x] T040 Commit the named artifacts only; preserve unrelated dirty work per AGENTS.md — committed per slice; `imgui.ini` and four spec-305 manifests left untouched

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately
- **Foundational (Phase 2)**: Depends on Setup completion — BLOCKS all user stories
- **User Stories (Phase 3+)**: All depend on Foundational completion
  - US1 (harvest lanes) can run in parallel across its five [P] tasks
  - US2 (convergence) depends on US1 candidate data
  - US3 (output/reports) depends on US2
- **Polish (Phase 6)**: Depends on all user stories being complete

### User Story Dependencies

- **US1 (P1)**: Can start after Foundational — no dependencies on other stories
- **US2 (P1)**: Depends on US1 — the merge needs the harvested candidates
- **US3 (P2)**: Depends on US2 — reports read the merged output and lineage

### Within Each User Story

- Core implementation before integration
- Verification gate at the end of each story
- No phase N+1 until phase N is validated, not merely coded (constitution Development Workflow)

### Parallel Opportunities

- All [P] tasks in Phase 1 and Phase 2 can run in parallel within their phase
- US1's five harvest lanes (T015–T019) are disjoint sub-agent slices and can run in parallel
- US3's five report tasks (T030–T034) can run in parallel once lineage JSON exists
- Different user stories cannot run in parallel here because US2 depends on US1 and US3 depends on US2

---

## Implementation Strategy

**MVP scope**: Phase 2 (Foundational) + US1 (harvest lanes). This produces the discriminators and the per-field candidate data — the "first step" the operator asked for — without yet writing the unified output.

**Incremental delivery**:

1. Foundation: correct donor index, quick filter, sub-ADT matcher, ghost source, full batch
2. US1: five independent harvest lanes with byte-identity gates
3. US2: the safe crossing — one merge service, one review file per tile, structural validity
4. US3: cohesive folder, lineage, reports, operator proof
5. Polish: continuity and final validation

**Sub-agent strategy**: Per root AGENTS.md §2, each long-horizon slice runs in a fresh sub-agent with a named deliverable, disjoint write scope and file-based verification. The primary agent keeps architecture, spec interpretation, conflict resolution and operator handoff. No slice may edit `WorldScene`, `ViewerApp`, `AlphaWdtWriter`, or another spec's `tasks.md`.

**Deferred**: ML training, GPU jobs, minimap→mesh-shape models and the zarr/tensorstore dataset work are explicitly out of scope (plan's Deferred section).

- [x] T014a (2026-12-11) Original WDL index, isolated main and ghost previews and WDL-cell-to-MCNK mesh transfer verified on disk. [Receipt](evidence/original-wdl-cells-2026-12-11.md). Review, visual acceptance and production application remain open.
