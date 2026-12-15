# Tasks: 317 — Development Map Rebuild from Minimaps

**Input**: Design documents from `specs/317-development-map-rebuild/`

**Prerequisites**: [`plan.md`](plan.md), [`spec.md`](spec.md), [`research.md`](research.md),
[`data-model.md`](data-model.md), [`contracts/`](contracts/), [`quickstart.md`](quickstart.md)

**Tests**: Included only where a gate needs a runnable check (writer, planner, curation, determinism).
Every `[x]` still requires a §9.2 receipt under `evidence/` with files, exact commands + exit status,
and a criterion→evidence table. Builds and unit tests never prove runtime, visual or client behaviour.

**Organization**: Tasks are grouped by user story so each story is independently implementable and
testable. US1 and US2 are both P1; US1 writes whole tiles (16×16 chunks, trivially ≥4×4), US2 adds
partial regions, swaths and seam feathering.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: can run in parallel (different files, no dependency on an incomplete task)
- **[Story]**: US1 / US2 / US3 / US4
- Every task names an exact file path

## Path Conventions

- Python: `wow-viewer/data-harvester/src/harvester/v317/`, CLI `wow-viewer/data-harvester/scripts/v317_rebuild.py`, tests `wow-viewer/data-harvester/tests/v317/`
- C#: `wow-viewer/src/core/WowViewer.Core.IO/Maps/`, verb `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/`
- Receipts: `wow-viewer/specs/317-development-map-rebuild/evidence/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Package, CLI and test scaffolding; no behaviour yet.

- [x] T001 Create the `harvester.v317` package skeleton with `__init__.py` and `cli.py` (argparse verbs `pair`, `objects`, `estimate`, `curate`, `plan-regions`, `corpus`, `evaluate`; `--comfyui-url` default `http://localhost:8199`; `--vlm-url` default `http://localhost:8090/v1`; dry-run default, `--apply` required for writes) in `wow-viewer/data-harvester/src/harvester/v317/`
- [x] T002 [P] Add the thin CLI wrapper `wow-viewer/data-harvester/scripts/v317_rebuild.py` that dispatches to `harvester.v317.cli` and maps exit codes 0/1/2/3 per [`contracts/cli.md`](contracts/cli.md) §3
- [x] T003 [P] Create `wow-viewer/data-harvester/tests/v317/conftest.py` with synthetic fixtures: a 256×256 minimap PNG, a 257×257 float32 height field, a 17×17/16×16 WDL anchor pair, and a blank LK ADT
- [x] T004 [P] Add `RegionPlan.cs` and `ContiguousRegionWriter.cs` skeletons in `wow-viewer/src/core/WowViewer.Core.IO/Maps/` (public types, no behaviour) and confirm they compile into `WowViewer.Core.IO`
- [x] T005 [P] Add `DevelopmentRebuildSupport.cs` in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/` with argument parsing per [`contracts/cli.md`](contracts/cli.md) §2 and a one-line dispatch in `Program.cs`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared IO, identity, manifest and gate harness that every story uses.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [x] T006 Implement `heightio.py` — canonical little-endian float32 NPZ read/write, `sha256` over canonical bytes, and the `height-index.parquet` schema in `wow-viewer/data-harvester/src/harvester/v317/heightio.py` (cites `data-model.md` §4 `HeightEstimate.height_257`, `HeightEstimate.sha256`)
- [x] T007 [P] Implement `model_identity.py` — `model_key`, `family`, `checkpoint_sha256`, and the fine-tune fields in `wow-viewer/data-harvester/src/harvester/v317/model_identity.py` (cites `data-model.md` §10 `ModelIdentity.model_key`, `ModelIdentity.dataset_digest`, `ModelIdentity.adapter_sha256`)
- [x] T008 [P] Implement `manifest.py` — `run.json` header + `manifest.parquet` writer/reader with the exact columns in `wow-viewer/data-harvester/src/harvester/v317/manifest.py` (cites `data-model.md` §9 `RebuildManifest`; [`contracts/rebuild-manifest.md`](contracts/rebuild-manifest.md) §2–§3)
- [x] T009 [P] Implement `curation.py` — one wrapper over `mismatch_detector`, `v16_curation`, `v50/verify_v18` and the `v25`/`spec103` bucket helpers, emitting `CurationRecord` with a non-empty `reason` on any non-accepted verdict, in `wow-viewer/data-harvester/src/harvester/v317/curation.py` (cites `data-model.md` §5 `CurationRecord.verdict`, `CurationRecord.reason`, `CurationRecord.difficulty_bucket`, `CurationRecord.relief_class`)
- [x] T010 [P] Implement `evaluate.py` — the gate harness that reads a manifest and reports SC-001…SC-005 with named failures, in `wow-viewer/data-harvester/src/harvester/v317/evaluate.py` (cites `data-model.md` §12 invariants 1–5)
- [x] T011 [P] Add `pytest` coverage for T006–T010 in `wow-viewer/data-harvester/tests/v317/test_heightio.py`, `test_model_identity.py`, `test_manifest.py`, `test_curation.py`, `test_evaluate.py`

**Checkpoint**: Foundation ready — US1 can start.

**Receipt (T001–T011):** [`evidence/phase1-foundations-2026-12-14.md`](evidence/phase1-foundations-2026-12-14.md) —
`pytest tests/v317` 36/36, ruff clean, tool build 0 errors, `RegionPlan` 6/6.

---

## Phase 3: User Story 1 — Rebuild a tile from its minimap (Priority: P1) 🎯 MVP

**Goal**: A development tile with a minimap and no real ADT is rebuilt as a non-flat, MCCV-coloured
tile whose height follows the minimap; a tile with real terrain is preserved byte-for-byte. The
minimap→WDL helper (Phase 2a) proves the estimator before any ADT is written.

**Independent Test**: Run the helper on the real tiles and record the coarse WDL MAE; then run the
pipeline on one blank tile and one real tile. The blank tile is non-flat and coloured; the real tile's
output hash equals its base hash.

### Implementation for User Story 1

- [x] T012 [US1] Implement `pairing.py` — enumerate `development_{x}_{y}.png`, pair with the base ADT, measure `terrain_span_yd`, write `pairing.parquet` + summary, in `wow-viewer/data-harvester/src/harvester/v317/pairing.py` (cites `data-model.md` §2 `MinimapTile.sha256`, §3 `TilePairing.has_real_terrain`, `TilePairing.terrain_span_yd`, `TilePairing.status`, `TilePairing.reason`; [`contracts/pairing.md`](contracts/pairing.md) §2–§4)
- [x] T013 [P] [US1] Implement `comfy.py` + `wdl_helper.py` + `depth_model.py` — a thin wrapper over `ComfyUIOrchestrator` (health check, upload, prompt, history, image fetch), the versioned workflow `wow-viewer/data-harvester/workflows/depthanything_v2.json` (`DepthAnythingV2Preprocessor`, `ckpt_name` default `depth_anything_v2_vitl.pth`, `resolution` 512), the **Phase 2a** minimap→17×17 WDL estimate + score against the real WDL, and the **Phase 2b** fused estimator (analytic normals from `minimap_lighting_solver` + depth prior, integrated with `wdl_normal_refiner.solve_native_height`) → 257×257 `height_257` + `confidence_257`, in `wow-viewer/data-harvester/src/harvester/v317/comfy.py`, `wdl_helper.py` and `depth_model.py` (cites `data-model.md` §4 `HeightEstimate.confidence_257`, `HeightEstimate.model_key`, §10 `ModelIdentity.workflow_sha256`, `ModelIdentity.node_class`; [`contracts/height-estimate.md`](contracts/height-estimate.md) §2–§3; research R14; ADR 317 D9–D10)
- [x] T014 [P] [US1] Implement `calibration.py` — least-squares `z = a·d + b` against the 545 WDL anchors with a per-build profile fallback when the anchor span is < 1 yd, in `wow-viewer/data-harvester/src/harvester/v317/calibration.py` (cites `data-model.md` §4 `HeightEstimate.calibration`)
- [x] T015 [US1] Implement `prior.py` — `refine_heightmap` → optional `donor_residual`/`compose_transfer` → `restore_anchors`, reusing `harvester.v60.wdl_refiner` and `harvester.v60.wdl_mesh_refiner`, in `wow-viewer/data-harvester/src/harvester/v317/prior.py` (cites `data-model.md` §4 `HeightEstimate.calibration.anchor_max_error`; research R3)
- [ ] T016 [US1] Implement `vlm.py` + `objects.py` — the two-stage VLM client (`--vlm-url` default `http://localhost:8090/v1`, model `qwen4-35b-a3b-deckard-q4-k-m`; meta-prompt → cached system prompt → structured JSON) and SAM 3.1 **text-prompted** segmentation using the VLM's concept prompts, with the ComfyUI `SAMLoader`/`SAMDetectorCombined` fallback recorded as `sam_path`, and `mask_implausible` when `masked_fraction > 0.5`, in `wow-viewer/data-harvester/src/harvester/v317/vlm.py` and `objects.py` (cites `data-model.md` §6 `ObjectMask.mask_256`, `ObjectMask.sam_path`, `ObjectMask.concept_prompts`, `ObjectMask.system_prompt_sha256`, `ObjectMask.masked_fraction`, `ObjectMask.status`, `ObjectInstance.bbox`, `ObjectInstance.confidence`; [`contracts/objects.md`](contracts/objects.md); research R13, R16; ADR 317 D15–D16) — **partial 2026-12-14:** `objects.py` mask IO + `masked_fraction` + `mask_implausible` gate landed; `vlm.py` and SAM 3.1 text-prompted segmentation remain operator-owned (live VLM + checkpoint).
- [ ] T017 [US1] Wire mask consumption into the depth fit — exclude masked cells, inpaint through the ComfyUI workflow in `inpaint.py` (`GrowMask` → `ImageBlur` → `ImageCompositeMasked` → `VAEEncodeForInpaint`/`InpaintModelConditioning`), fall back to `multiscale_laplacian_inpaint` when ComfyUI is unavailable, and record `masked_fraction`, in `wow-viewer/data-harvester/src/harvester/v317/inpaint.py` and `depth_model.py` (cites `data-model.md` §4 `HeightEstimate.masked_fraction`; [`contracts/height-estimate.md`](contracts/height-estimate.md) §4; research R14; ADR 317 D11) — **partial 2026-12-14:** mask consumption + `multiscale_laplacian_inpaint` fallback + `masked_fraction` landed; the inpaint workflow is `workflows/qwen_image_2_1_inpaint.json` (**qwen-image-2.1**, `TextEncodeQwenImage21` + `QwenImage21Cache` + `ImageCompositeMasked`), not qwen-image-edit. First live GPU run operator-owned.
- [x] T018 [US1] Implement `ContiguousRegionWriter` whole-tile write — write all 256 chunks from `height_257`, recompute MCNR from heights, leave non-written chunks byte-identical, in `wow-viewer/src/core/WowViewer.Core.IO/Maps/ContiguousRegionWriter.cs` (cites `data-model.md` §8 `WrittenRegion.chunks_written`, `WrittenRegion.seam_max_error_yd`; [`contracts/region-plan.md`](contracts/region-plan.md) §5.1, §5.3, §5.4)
- [x] T019 [US1] Add MCCV bake (`MccvMinimapBaker.BakeTileFile`, `MccvBrightnessMode.Full`) and the preservation rule (span ≥ 1 yd → byte-copy) to `ContiguousRegionWriter.cs` (cites `data-model.md` §8 `RebuildTileRecord.mccv`, `RebuildTileRecord.base_sha256`, `RebuildTileRecord.adt_sha256`; FR-004/FR-006)
- [x] T020 [US1] Wire the `development-rebuild` verb end to end — read pairing + height + regions, call the writer, emit `run.json` + `manifest.parquet`, in `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentRebuildSupport.cs` (cites `data-model.md` §9 `RebuildManifest`; [`contracts/rebuild-manifest.md`](contracts/rebuild-manifest.md) §4)
- [x] T021 [US1] Add tests: pairing span/status, calibration anchor fit, prior anchor restore, mask exclusion, whole-tile write + preservation, in `wow-viewer/data-harvester/tests/v317/test_pairing.py`, `test_calibration.py`, `test_prior.py`, `test_objects.py` and `wow-viewer/tests/WowViewer.Core.Tests/ContiguousRegionWriterTests.cs`
- [x] T022 [US1] Bounded real proof: one blank tile + one real tile through `pair` → `estimate` → `curate` → `development-rebuild`; record MAE, MCCV presence, preserved hash equality, `adt validate`; write `evidence/us1-bounded-2026-12-14.md`

**Receipt (T012):** [`evidence/t012-pairing-2026-12-14.md`](evidence/t012-pairing-2026-12-14.md) —
`pytest tests/v317` 41/41, ruff clean, tool build 0 errors; synthetic minimap + inventory only, the
first real pairing run is operator-owned.

**Receipt (T013):** [`evidence/t013-comfy-wdl-helper-2026-12-14.md`](evidence/t013-comfy-wdl-helper-2026-12-14.md) —
`pytest tests/v317` 56/56, ruff clean, live ComfyUI depth run `(512, 512) float32 0.0 1.0`; the
`--stage height` CLI loop is T013b and the first real minimap→WDL score is T022 (operator-owned).

**Receipt (T013b + T014 + T015):** [`evidence/t013b-t014-t015-height-stage-2026-12-14.md`](evidence/t013b-t014-t015-height-stage-2026-12-14.md) —
`pytest tests/v317` 71/71, ruff clean; `estimate --stage height` writes `height/<x>_<y>.npz` +
`height-index.parquet` and refuses a run without `wdl-estimate.parquet`; per-tile affine calibration
(`anchors`/`profile`) and the fan/donor prior with exact anchor restore are unit-tested. No real-tile
MAE, no ADT written, mask consumption is T017.

**Receipt (T016 partial + T017 partial):** [`evidence/t016-t017-mask-consumption-2026-12-14.md`](evidence/t016-t017-mask-consumption-2026-12-14.md) —
`pytest tests/v317` 87/87, ruff clean; `objects.py` mask IO + `masked_fraction` + `mask_implausible`
gate, `inpaint.py` ComfyUI hook + `multiscale_laplacian_inpaint` fallback, and mask consumption in
`run_height_stage` (minimap inpainted before depth; real `mask_256` written, `masked_fraction`
recorded). The inpaint workflow is `workflows/qwen_image_2_1_inpaint.json` (**qwen-image-2.1**,
`TextEncodeQwenImage21` + `QwenImage21Cache` + `ImageCompositeMasked`). `vlm.py` and SAM 3.1
text-prompted segmentation remain operator-owned; the first live GPU inpaint is operator-owned.

**Receipt (T018 + T019):** [`evidence/t018-t019-writer-2026-12-14.md`](evidence/t018-t019-writer-2026-12-14.md) —
`dotnet test` focused 10/10 (6 `RegionPlan` + 4 `ContiguousRegionWriter`), tool build 0 errors;
`HeightNpzReader` reads the Python `height_257` NPZ; `WriteTile` byte-copies a preserved tile and
writes all 256 chunks + bakes MCCV for a rebuilt tile. Bounded real run: `0_0: rebuilt chunks=256
missing=0 mccv=True`, `adt validate` `passed=1 FAILED=0` (256 MCNK). No perimeter blend (T025), no
donor textures (T025), no viewer proof.

**Receipt (T020):** [`evidence/t020-manifest-2026-12-14.md`](evidence/t020-manifest-2026-12-14.md) —
`dotnet test` focused 14/14 (6 `RegionPlan` + 4 `ContiguousRegionWriter` + 4
`DevelopmentRebuildManifest`), tool build 0 errors; `development-rebuild` now copies
`development.wdt`/`development.wdl` and writes `run.json` + `manifest.parquet` (contract §3 columns).
Bounded real run output: `development_0_0.adt`, `development.wdt`, `development.wdl`,
`manifest.parquet`, `run.json`; manifest read-back `rows 1`, `action=rebuilt`, `chunks_written=256`,
`mccv=True`. Curation/mask columns are defaults (`accepted`/`unavailable`) until those ledgers are
wired; no determinism gate (T038), no viewer proof.

**Receipt (T021 + T022):** [`evidence/us1-bounded-2026-12-14.md`](evidence/us1-bounded-2026-12-14.md) —
US1 tests landed across the slices (`pytest tests/v317` 87/87, focused `dotnet test` 14/14). Bounded
real pipeline on a real tile: `pair` 2/2 → WDL `mae_mean 15.17 yd` → height `ok 2 / anchor_max_error
0.0` → `curate` 2 accepted → `development-rebuild` `0_0: rebuilt chunks=256 mccv=True` → `adt
validate passed=1 FAILED=0`; preserved run `adt_sha256 == base_sha256`. The minimap is synthesized,
so the `0_0` MAE (24.77 yd) is not a real-tile accuracy claim; the blank-tile case is unit-proven.

**Checkpoint**: US1 is independently functional and testable.

---

## Phase 4: User Story 2 — Contiguous regions, not 3×3 patchwork (Priority: P1)

**Goal**: Every chunk of every output tile is written (no empty chunks, no 3×3 pastes); donors are
accepted only as ≥4×4-chunk patches whose detail class matches; chunk edges are manifold after the
perimeter blend.

**Independent Test**: Run the assignment + writer on a bounded tile set. Assert `missing_chunks == 0`
on every rebuilt tile, every donor chunk cites a ≥4×4 patch with a matching `detail_class`, and
chunk-edge heights/normals agree.

### Implementation for User Story 2

- [x] T023 [US2] Implement `detail.py` — per-chunk `detail_class` (0–3) from MCAL/MCLY mask imagery (layer count, alpha variance, distinct texture ids), the albedo-processed minimap (shadow-stripped luminance variance) and MPRR regions, in `wow-viewer/data-harvester/src/harvester/v317/detail.py` (cites `data-model.md` §7 `ChunkAssignment.detail_class`, §7.2 `DonorPatch.detail_class`, `DonorPatch.evidence`; research R15; ADR 317 D14) — **landed 2026-12-14:** [receipt](evidence/us2-detail-regions-2026-12-14.md); shadow-stripped minimap + optional MCAL/MCLY/MPRR evidence, `detail.parquet` ledger, `detail` CLI verb.
- [x] T024 [US2] Implement `regions.py` — discover ≥4×4-chunk donor patches whose `detail_class` matches the target, then assign **every chunk** of every tile a source (`donor`/`estimate`/`prior`/`preserved`) with per-chunk D4 transform and Z fit, in `wow-viewer/data-harvester/src/harvester/v317/regions.py` (cites `data-model.md` §7.1 `ChunkAssignment.source`, `ChunkAssignment.donor_ref`, `ChunkAssignment.transform`, `ChunkAssignment.z_scale`, `ChunkAssignment.patch_id`, §7.2 `DonorPatch.min_extent_chunks`, `DonorPatch.chunk_mask`; ADR 317 D12–D13) — **landed 2026-12-14:** [receipt](evidence/us2-detail-regions-2026-12-14.md); 4-connected ≥4×4 patch discovery, full 256-chunk assignment, per-chunk Z fit, `assignments.parquet` + `patches.parquet` + `region-plan.json`, `plan-regions` CLI wired.
- [x] T025 [US2] Implement the per-chunk writer and perimeter blend in `ContiguousRegionWriter.cs` — write all 256 chunks, paste one chunk at a time, blend the last 8 cells of each chunk edge toward its neighbour, recompute MCNR (cites `data-model.md` §8 `WrittenTile.chunks_written`, `WrittenTile.missing_chunks`, `WrittenTile.seam_max_error_yd`; [`contracts/region-plan.md`](contracts/region-plan.md) §5.1–§5.4) — **landed 2026-12-14:** [receipt](evidence/us2-writer-blend-gates-2026-12-14.md); `BuildChunkLattice` (donor 17×17 paste with D4 transform + Z fit) + `ApplyPerimeterBlend` (last 8 cells toward the shared edge) + `DonorHeightProvider` hook; `WriteTile` writes the blended lattice through `PatchTileTerrainFromHeight257`. **2026-12-14 format fix:** `WriteTile` normalises a Cataclysm split base to a monolithic LK v18 ADT first (`TryConvertSplitBaseToLk` → `CataclysmSplitToLkConverter` → `LkAdtWriter.Build`), emits no split siblings (`DeleteSplitSiblings`) and sets `base_sha256` to the LK-normalised base — every output is one valid LK ADT ([receipt](evidence/us2-real-pipeline-2026-12-14.md)).
- [x] T026 [US2] Add the coverage and patch gates to `evaluate.py` — fail on `missing_chunks != 0`, on a `donor` chunk without a ≥4×4 patch, or on a `detail_class` mismatch, in `wow-viewer/data-harvester/src/harvester/v317/evaluate.py` (SC-001; ADR 317 D12–D13) — **landed 2026-12-14:** [receipt](evidence/us2-writer-blend-gates-2026-12-14.md); `evaluate_region_plan` (`assignment_coverage`, `patch_extent`, `detail_agreement`), wired into the `evaluate` verb via `--assignments`/`--patches`.
- [x] T027 [US2] Add tests: detail classification, patch discovery ≥4×4, full 256-chunk assignment, per-chunk paste, perimeter blend manifold, coverage gate, in `wow-viewer/data-harvester/tests/v317/test_detail.py`, `test_regions.py` and `wow-viewer/tests/WowViewer.Core.Tests/ContiguousRegionWriterTests.cs` — **landed 2026-12-14:** `test_detail.py` (8) + `test_regions.py` (10) ([receipt](evidence/us2-detail-regions-2026-12-14.md)), `test_region_gates.py` (6) + 3 writer tests ([receipt](evidence/us2-writer-blend-gates-2026-12-14.md)), plus 2 split-base→LK writer tests ([receipt](evidence/us2-real-pipeline-2026-12-14.md)); `pytest tests/v317` 122/122, focused `dotnet test` 28/28.
- [x] T028 [US2] Bounded real proof: a tile with a real base plus a blank tile, full chunk coverage, donor patches with matching detail class, chunk-edge max error, `adt validate`, determinism; write `evidence/us2-chunk-coverage-2026-12-14.md` — **landed 2026-12-14:** bounded proof [receipt](evidence/us2-us3-bounded-2026-12-14.md) (real LK base + real donor, 223 donor / 33 estimate chunks, `chunks=256 missing=0 mccv=True`, `adt validate FAILED=0`, two-run SHA-256 identical, all 10 checks pass) and **whole-corpus** [receipt](evidence/us2-real-pipeline-2026-12-14.md): real `original_development` base + 2,132 real minimaps + real archive donor → 1,444 tiles written (271 preserved + 1,173 rebuilt, 0 failures), **1,444/1,444 valid monolithic LK ADTs (`MCIN`, 0 split siblings)**, `adt validate files=1444 passed=1444 FAILED=0`, two runs 1,444/1,444 byte-identical, all 10 evaluate checks pass.

**Checkpoint**: US1 and US2 both work independently.

---

## Phase 5: User Story 3 — Curation gates filter bad data (Priority: P2)

**Goal**: Bad donors and bad reconstructions are rejected with a named reason and never written; the
manifest records the bucket and mismatch findings.

**Independent Test**: Feed a known-bad donor (non-finite heights, height-normal mismatch) — rejected
with a named reason. Feed a known-good donor — accepted.

### Implementation for User Story 3

- [x] T029 [US3] Extend `curation.py` to the donor side — run the gates on every donor tile before it
  can supply a residual, and record `subject` as `donor:<build>/<map>/<x>_<y>`, in
  `wow-viewer/data-harvester/src/harvester/v317/curation.py` (cites `data-model.md` §5
  `CurationRecord.subject`, `CurationRecord.gates`, `CurationRecord.verdict`) — **landed 2026-12-14:** [receipt](evidence/us2-us3-bounded-2026-12-14.md); `curate_donors` + `curate-donors` CLI verb.
- [x] T030 [US3] Add the 0-silent-drop gate — every non-written tile has a `CurationRecord` or a
  `TilePairing.reason`, in `wow-viewer/data-harvester/src/harvester/v317/evaluate.py` (cites
  `data-model.md` §12 invariant 2; SC-004) — **landed 2026-12-14:** [receipt](evidence/us2-us3-bounded-2026-12-14.md); `_check_no_silent_drop` + `evaluate_manifest(curation_rows=, pairing_rows=)`.
- [x] T031 [US3] Add curation columns to the manifest writer and assert non-empty `curation_reason`
  when the verdict is not `accepted`, in `wow-viewer/data-harvester/src/harvester/v317/manifest.py`
  (cites `data-model.md` §9 `RebuildManifest` rows; [`contracts/rebuild-manifest.md`](contracts/rebuild-manifest.md) §4.2) — **landed 2026-12-14:** [receipt](evidence/us2-us3-bounded-2026-12-14.md); the C# `DevelopmentRebuildManifest` now writes `missing_chunks`/`donor_chunks`/`estimate_chunks`/`prior_chunks`, and the Python validator already asserts a non-empty reason on a non-accepted verdict.
- [x] T032 [US3] Add tests: known-bad donor rejected with a named reason, known-good donor accepted,
  gate-unavailable path, 0-silent-drop gate, in
  `wow-viewer/data-harvester/tests/v317/test_curation.py` — **landed 2026-12-14:** [receipt](evidence/us2-us3-bounded-2026-12-14.md); +2 curation tests, +2 evaluate tests.
- [x] T033 [US3] Receipt: run the curation lane on a real donor set and record accept/reject counts
  with reasons; write `evidence/us3-curation-2026-12-14.md` — **landed 2026-12-14:** [receipt](evidence/us2-us3-bounded-2026-12-14.md); `curate` 1 accepted / 0 rejected, `curate-donors` 1 accepted / 0 rejected.

**Checkpoint**: US1–US3 independently functional.

---

## Phase 6: User Story 4 — Brush database and visual minimap model (Priority: P3)

**Goal**: A known brush/paste library and a minimap→brush classifier that can drive a rebuild from
the minimap alone.

**Independent Test**: Given a minimap tile, the model returns detected brush identities with
confidence; a rebuild using them matches the real tile within the agreed MAE.

**Note**: Deferred until US1–US3 are accepted. Do not start before the P1/P2 gates pass.

- [ ] T034 [US4] Build the brush/paste library from `harvester.v316.pastes` and
  `harvester.v316.minimap_atlas`, emitting `BrushRecord` rows, in
  `wow-viewer/data-harvester/src/harvester/v317/brushes.py` (cites `data-model.md` §11
  `BrushRecord.brush_id`, `BrushRecord.transform`, `BrushRecord.members`)
- [ ] T035 [US4] Prepare the minimap→brush classifier training command (operator-owned GPU run) and
  the corpus export, in `wow-viewer/data-harvester/src/harvester/v317/brushes.py` and
  `wow-viewer/specs/317-development-map-rebuild/quickstart.md` §9
- [ ] T036 [US4] Add the brush-driven rebuild evaluation (detected brushes → MAE) to
  `wow-viewer/data-harvester/src/harvester/v317/evaluate.py`
- [ ] T037 [US4] Receipt: detected-brush precision/recall and rebuild MAE on a bounded tile set; write
  `evidence/us4-brushes-2026-12-14.md`

**Checkpoint**: All four stories independently functional.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Determinism, runbook, governance sync.

- [x] T038 Add the two-run determinism gate (per-file SHA-256 + manifest row equality) to
  `wow-viewer/data-harvester/src/harvester/v317/evaluate.py` and the C# verb (FR-009; cites
  `data-model.md` §12 invariant 5) — **landed 2026-12-14:** [receipt](evidence/polish-2026-12-14.md); `_check_determinism` compares the full row signature, not just `adt_sha256`.
- [x] T039 [P] Validate [`quickstart.md`](quickstart.md) end to end on a bounded tile set and correct
  any command that does not run as written — **landed 2026-12-14:** [receipt](evidence/polish-2026-12-14.md); §1/§4/§5/§6/§7 corrected to the actual CLI.
- [x] T040 [P] Frozen-file and boundary check: no reader/writer diffs, no `WorldScene`/`ViewerApp`
  members, no source file above ~2,000 lines, no machine-local path in source/tests/docs; record the
  result in `wow-viewer/specs/317-development-map-rebuild/evidence/frozen-check-2026-12-14.md` — **landed 2026-12-14:** [frozen check](evidence/frozen-check-2026-12-14.md); all clean.
- [x] T041 [P] Spec-sync pass: update [`specs/STATUS.md`](../STATUS.md) and
  [`memory-bank/activeContext.md`](../../memory-bank/activeContext.md) with the landed phases and
  receipts; record any divergence as a dated amendment note — **landed 2026-12-14:** [receipt](evidence/polish-2026-12-14.md); STATUS/activeContext/progress updated.
- [ ] T042 Operator proof: full 1,496-tile rebuild + viewer acceptance (SC-006); write
  `evidence/operator-proof-2026-12-14.md` with the operator's verdict — **support landed 2026-12-14:** `inspect development-atlas` renders colour (MCCV), height (hillshade) and minimap atlases for a rebuilt ADT directory (`output/exports/atlas/v317-lk/`); viewer acceptance and verdict remain operator-owned.
- [x] T043 Add the visual gate to `evaluate.py` — `inspect adt render` hillshade vs the minimap
  (SSIM + gradient correlation) plus the VLM `visual_qa` verdict (`contiguous`, `patchwork`, `cliff`,
  `gray`, `confidence`), recorded per tile, in
  `wow-viewer/data-harvester/src/harvester/v317/evaluate.py` (cites `data-model.md` §6
  `ObjectMask.system_prompt_sha256`; [`contracts/objects.md`](contracts/objects.md) §5; research R16;
  ADR 317 F8) — **landed 2026-12-14:** [receipt](evidence/polish-2026-12-14.md); `ssim`/`gradient_correlation`/`visual_gate`/`evaluate_visual` + `evaluate --render-dir/--minimap-dir/--vlm-verdicts`.
- [x] T044 [A5] A/B harness: compare the current rebuilt tiles against the Museum ADTs on the same
  tile — height MAE/RMS, neighbour seam continuity (edge delta between adjacent tiles),
  roughness/curvature statistics, per-chunk detail-class agreement, coverage — in
  `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DevelopmentAbSupport.cs` (new `development-ab`
  verb; cites research R17; ADR 317 D19); write `evidence/museum-ab-2026-12-15.md` — **landed
  2026-12-15:** [receipt](evidence/museum-ab-2026-12-15.md); rebuilt group 6.5× rougher than Museum,
  seams 7.4× worse.
- [x] T045 [A5] Museum base + smooth residual: read the Museum ADT terrain
  (`MuseumPm4MapMerger.ReadDevelopmentAdtHeight257`), compute `R = H_v317 − H_museum` (or a
  low-frequency correction), smooth with a global continuous operator, solve cross-tile shared-edge
  continuity on the tile-neighbourhood graph, restore WDL anchors exactly, in
  `wow-viewer/src/core/WowViewer.Core.IO/Maps/MuseumResidualField.cs` (cites research R17; ADR 317
  D17–D18) — **landed 2026-12-15:** [receipt](evidence/museum-anchored-2026-12-15.md); high-pass
  residual (`SigmaLowCells=8`, `SigmaCells=2`, `HaloCells=24`), world-coordinate shared edge, Museum
  anchors restored (divergence: WDL anchors are 66 yd off the Museum on the worst tiles).
  **A5b (2026-12-15):** operator rejected the first output as "too excited, bumpy"; the residual is
  now `highpass(8)` → `DetrendPlane` → `GaussianBlur(12)` with `HaloCells=48` (passband ~3–4 chunks),
  CLI `--residual-sigma/--residual-sigma-low/--residual-weight/--residual-halo`.
- [x] T046 [A5] Writer: replace the per-chunk donor paste and 8-cell perimeter blend in
  `ContiguousRegionWriter.WriteTile` with the smooth residual field; write all 256 chunks through
  `PatchTileTerrainFromHeight257`; keep the MCCV bake; remove `BuildChunkLattice`'s donor paste from
  the output path (cites research R17; ADR 317 D18) — **landed 2026-12-15:**
  [receipt](evidence/museum-anchored-2026-12-15.md); `--museum-dir` wired.
- [x] T047 [A5] Gates: chunk-boundary discontinuity (second difference across every chunk boundary at
  or below the Museum's own boundary statistics), tile-to-tile seam continuity, WDL anchor max error
  0, `adt validate`, determinism, MCCV present, and A/B improvement vs the current output and the
  Museum baseline; wire into `evaluate.py` (cites research R17; ADR 317 D19) — **landed 2026-12-15:**
  [receipt](evidence/museum-anchored-2026-12-15.md); `evaluate_ab` + `evaluate --ab/--ab-baseline`,
  all 14 checks pass.
- [x] T048 [A5] Bounded real proof + whole-corpus re-run (no GPU; depth cache covers every minimap);
  write `evidence/museum-anchored-2026-12-15.md` with the A/B table and the operator-owned viewer
  verdict — **landed 2026-12-15:** [receipt](evidence/museum-anchored-2026-12-15.md); 1,337 tiles
  (264 preserved + 1,073 rebuilt), `adt validate` 1,337/1,337, determinism 1,337/1,337, MAE 3.89 yd,
  seams 2.21 yd (Museum 2.20), anchor 0.0000; viewer verdict operator-owned. **A5b re-run
  2026-12-15:** `v317-lk-museum-smooth` + `development-merge` → `v317-lk-museum-smooth-merged`;
  MAE **0.55 yd**, roughness ratio **1.15**, seams 2.26 yd, detail agreement **0.921**, anchor
  0.0000, `adt validate` 1,337/1,337, determinism 1,337/1,337, all 14 evaluate checks pass.
- [x] T049 [A6] Objects merge: base `_obj0` + Museum + PM4 MPRL placements (deduplicated, with
  MMDX/MWMO names) through the `UnifiedMergeService` 28-field precedence; no silent drop; in
  `wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/` (cites research R18; ADR 317 D20) — **landed
  2026-12-15:** [receipt](evidence/minimap-pm4-wl-merge-2026-12-15.md); `MinimapMergeService` merges
  base + Museum placements (75,278 MDDF / 3,366 MODF, 0 count mismatches, 0 duplicate unique IDs);
  divergences: MPRL is a ground-contact stream (no model name) so it is carried as the PM4 file +
  MH2O + counts, and the merge is a direct dedup rather than the manifest-driven `UnifiedMergeService`.
- [x] T050 [A6] PM4 merge: MPRR terrain leaves (verification/overlay), MPRL placements, MH2O liquid;
  copy the PM4 data or a provenance sidecar into the output (cites research R18; ADR 317 D20) —
  **landed 2026-12-15:** [receipt](evidence/minimap-pm4-wl-merge-2026-12-15.md); 616 `.pm4` copied,
  176,284 MPRL / 16,868,832 MPRR blocks, 25 tiles MH2O filled from PM4, 476 tiles with PM4.
- [x] T051 [A6] WL* merge: `.wlw`/`.wlm`/`.wll` liquid data into the output (MH2O/MCLQ) or copy the
  WL* files alongside; record the source per tile (cites research R18; ADR 317 D20) — **landed
  2026-12-15:** [receipt](evidence/minimap-pm4-wl-merge-2026-12-15.md); 70 WL* files copied
  alongside, `map:70` recorded on every tile, full list on `merge-report.json`.
- [x] T052 [A6] Low-res verification: WDL 17×17 anchors, PM4 MPRR resolution, minimap 256×256; a
  transposition/resolution mismatch is a named failure (cites research R18; ADR 317 D21) — **landed
  2026-12-15:** [receipt](evidence/minimap-pm4-wl-merge-2026-12-15.md); rebuilt Museum anchor 0.0000,
  preserved base anchor 0.0000, WDL transposition gate 120 yd (max 84.54 rebuilt / 7.44 preserved),
  MPRR 476/476 full 512×512 coverage, minimap 1,337/1,337 256×256, MCCV 1,109 tiles.
- [x] T053 [A6] Bounded real proof + whole-corpus re-run; write
  `evidence/minimap-pm4-wl-merge-2026-12-15.md` with the object/PM4/WL* counts, the low-res
  verification and the A5 A/B gates — **landed 2026-12-15:**
  [receipt](evidence/minimap-pm4-wl-merge-2026-12-15.md); bounded 4 tiles `failed=0`, whole corpus
  1,337 tiles `failed=0`, `adt validate` 1,337/1,337, determinism 1,337/1,337, all 14 evaluate
  checks pass, A/B identical to A5; viewer verdict operator-owned.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup; **blocks all user stories**.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on Foundational; integrates with US1's writer but is independently
  testable (planner + seam gates).
- **US3 (Phase 5)**: depends on Foundational; the donor-side gates are independent of US1/US2 output.
- **US4 (Phase 6)**: depends on US1–US3 being accepted (it consumes the paired corpus and the
  curation verdicts).
- **Polish (Phase 7)**: depends on the desired stories.

### User Story Dependencies

- **US1 (P1)**: no story dependency.
- **US2 (P1)**: no hard dependency on US1; shares `ContiguousRegionWriter.cs` (T018/T019 before
  T025).
- **US3 (P2)**: no story dependency; shares `curation.py` (T009 before T029).
- **US4 (P3)**: depends on US1 (corpus) and US3 (curation verdicts).

### Within Each Story

- Models/IO before services; services before the CLI wiring; core before integration.
- Tests are written with the implementation they gate, and must fail before the fix lands.
- A story is complete only with its receipt.

### Parallel Opportunities

- Setup: T002, T003, T004, T005 in parallel after T001.
- Foundational: T007, T008, T009, T010, T011 in parallel after T006.
- US1: T013 and T014 in parallel; T016 after T013; T018/T019 sequential (same file).
- US2: T023 and T024 sequential (same file); T025 after T019.
- US3: T029–T031 sequential (shared files); T032 after T031.
- Polish: T039, T040, T041 in parallel.

---

## Parallel Example: User Story 1

```text
# After T012 (pairing) lands:
T013  depth_model.py        (Python, independent file)
T014  calibration.py        (Python, independent file)

# After T013:
T016  objects.py            (Python, independent file)
T017  mask consumption      (depth_model.py — after T013)

# After T017:
T018  ContiguousRegionWriter.cs (C#)
T019  MCCV + preservation       (same file — after T018)
```

---

## Implementation Strategy

### MVP First (US1 only)

1. Phase 1 (T001–T005) → Phase 2 (T006–T011).
2. Phase 3 (T012–T022): pairing → estimate → curate → whole-tile write → MCCV → manifest.
3. **STOP and VALIDATE**: one blank tile + one real tile; MAE, MCCV, preservation, `adt validate`.
4. Operator reviews the bounded output before US2 starts.

### Incremental Delivery

1. US1 → bounded proof → operator review.
2. US2 → region/seam proof → operator review.
3. US3 → curation proof.
4. US4 (P3) only after P1/P2 acceptance.
5. Polish → determinism → full-map operator proof.

### Notes

- `[P]` means different files and no dependency on an incomplete task.
- Every `[x]` needs a §9.2 receipt; a green build is not a receipt.
- The rejected verbs (`development-whole-tile-reconstruct`, `development-swath-reconstruct`) are not
  extended; their receipts stay as failure evidence.
- Operator-owned: SAM 3.1 GPU runs, depth-model fine-tuning, the full-map rebuild, viewer acceptance.
