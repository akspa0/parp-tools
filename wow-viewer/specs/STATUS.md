# Spec Status Router

**Spec 325 — Development-Map Terrain Lane (2026-12-18).** [spec](325-development-map-terrain-lane/spec.md) · [plan](325-development-map-terrain-lane/plan.md) · [tasks](325-development-map-terrain-lane/tasks.md). Development-map data only; no new datastores; client data read from the MPQs directly (`MpqArchiveCatalog` + `Md5TranslateResolver`); the development map read from the loose `original_development` files. First deliverable is a read-only target-domain measurement on the 352 root ADTs + minimaps (raw luma vs the alpha-decoupled shadow signal, against the true hillshade and height, with shuffled/wrong-tile controls); training is gated on held-out r ≥ 0.7. 0.5.3/3.0.1/3.3.5 are the pre-alpha lane's data and out of scope.

**Reconstruction approach audit + final decision (2026-12-18).** [`docs/WoWViewer/reconstruction-approach-audit.md`](../docs/WoWViewer/reconstruction-approach-audit.md): 22 approaches with measured outcomes and 11 untried gaps. **Final decision: the development-map lane uses development-map data only; 0.5.3 is the pre-alpha restoration lane's data and is out of scope here.** The audit was 0.5.3-heavy because 0.5.3 is the only revision in the archive with paired `minimap_rgb` + `height_257` (1,749 tiles) — a data-availability bias, not a property of the development map. The development map's own paired supervision is its 352 root ADTs + 2,132 minimaps (development minimaps carry ~2× the shading signal of 0.5.3: raw 0.386 vs 0.2035, high-pass 0.44 vs 0.21 at k=41). Development-map gaps: **G2** the target-domain paired set was never used; **G3** the alpha-decoupled shadow signal (Spec 264: 78–82 % of minimap luminance is MCAL albedo, not shading) was never fed to the model. Next bounded step: a read-only target-domain measurement on the 352 root ADTs + minimaps with the alpha-decoupled shadow signal; if held-out r ≥ 0.7, train a target-domain model on the 352 tiles; if not, the development map's terrain is the Museum base + the 1,337-tile rebuild. G1/G5 are reclassified as pre-alpha-lane gaps.

**Minimap → height regression STOPPED — the wall is the input, not the trainer (2026-12-18).** The operator killed the 200-epoch run at epoch 164; it plateaued at `val_total = 2.1033` from epoch 134 (`grad_rel ≈ 1.07`, `grad_corr ≈ 0.16`). Measured on the 0.5.3 paired tiles: minimap luma vs the true hillshade **0.2035 at best** (az 225° / el 60°), 0.008–0.141 at detail scale, luma vs height **−0.071**; the hillshade modulation (~0.0015) is 24× smaller than the albedo high-pass std (0.036). Alignment is correct (D4 k=0 best; best shift (0,−1) 0.224 vs 0.204). The plateau is the optimum: the model predicts the low-frequency elevation prior and zero detail. The only strong minimap→height correlation is tile identity (2026-12-16 minimap-donor match, 170 tiles at corr 0.8–0.997) — a lookup, not a regression. **Do not restart the training.** The trainer/model/one-shot pipeline remain in the tree (`harvester/v318/minimap_to_height.py`, `scripts/v318_minimap_to_height_train.py`, `scripts/minimap_to_adt.py`, `inspect minimap-to-adt`); `models/v318-minimap-to-height/best.pt` is a prior, not a reconstruction. [Information-limit receipt](318-wdl-refiner-v7/evidence/minimap-to-height-information-limit-2026-12-18.md) · [Trainer receipt](318-wdl-refiner-v7/evidence/minimap-to-height-trainer-2026-12-18.md) · [One-shot receipt](318-wdl-refiner-v7/evidence/minimap-to-height-oneshot-2026-12-18.md)

**Paste atlas extended 2026-12-18 — all 4 donor revisions, all maps, MCVT + alpha.** `pastes/` 38,397 patterns / 1,928,688 instances / 15,408 blocks (4,715 ≥4×4, 82 exact 4×4); `pastes-alpha/` 96,993 patterns / 785,300 instances / 10,583 blocks (4,174 ≥4×4). Per-revision: 0.5.3 (9 maps, 1,872 tiles), 2.0.0 (29 maps, 3,384), 3.0.1.8303 (49 maps, 4,745), 3.0.1.8334 (49 maps, 4,745). `_tiles_in_revision` vectorized (1,872 tiles in 0.15 s vs minutes on the 424 MB catalog); pytest 17 passed, ruff clean. **This is the lane:** 4×4 chunk pastes matched and donated. [Receipt](318-wdl-refiner-v7/evidence/paste-atlas-extension-2026-12-18.md) · [Inventory JSON](../output/tmp/v316_paste_atlas_inventory.json)

**Coverage correction 2026-12-18 — the Museum corpus covers all 159 rebuild-uncovered slots; 0 tiles truly missing.** Operator finding: `42_52` already exists in `WoWMuseum/335-dev/World/Maps/development/` (500,319 bytes; 3 textures, 159 layers, 625 MDDF, 8 MODF) and the 0.5.3 `28_28` donor is not qualified (minimap MAE 44.40, WDL MAE 78.92). Recount of WDT MAIN vs rebuild / `original_development` / Museum: `wdt_tiles=1496 wdt_with_museum=1496 wdt_with_orig=352 wdt_with_rebuild=1337 uncovered_by_rebuild=159 uncovered_with_orig=24 uncovered_with_museum=159 uncovered_with_neither=0`. The 2026-12-17 "135 truly missing" set ignored the Museum and is void. `development-alpha-donor-transfer` gained `--museum-root` and refuses `target-covered-by-museum` (verified on `42_52`, exit 1, no write). The `42_52` staging is a diagnostic control only. [Correction](321-epic-native-client-signal-path/evidence/coverage-museum-correction-2026-12-18.md) · [Recount JSON](../output/tmp/development-coverage-museum-2026-12-18.json) · [Reconstruction efforts record](../docs/WoWViewer/reconstruction-efforts.md)

**Epic 321 T014 prerequisite LANDED 2026-12-18 — `42_52` staged from 0.5.3.3368 Azeroth `28_28` (uncovered tile).** Root cause of the earlier 0-texture output: the minimap matcher's `51_61` → 0.5.3 `32_34` MAE 4.84 was `DeadminesInstance` (dungeon, 183-byte minimap, no `mcly_texture_ids`, 0-row `mtex_texture_paths`). Fixed: the archive donor index skips texture-less tiles (`DevelopmentSwathReconstructSupport.HasTextureData`) and `AlphaDonorTransferSupport` refuses `textureNames.Count == 0`; re-run `42_52` → 0.5.3 Azeroth `28_28` MAE 44.40 (5 textures / 534 layers), `51_61` → original `38_26` MAE 5.17 (terrain only). Staged `42_52` with `--rebuild-root` (guard `Refused: null`): `adt validate` 1/1, `map inspect` 5 textures / 534 layers / 410 MDDF / 5 MODF, PAINT1 readback 0 layer/texture/mask diffs across 534 layers (`mask_hash_equal=True`), placement rebase `off_target=0` / `mddf_mismatch=0` / `modf_mismatch=0`, two-run SHA-256 identical `6d9bb9f6…a3da3`, base untouched (1,913 files). Viewer overlay `output/tmp/development-42_52-alpha-2026-12-18/rebuild-with-42_52/` (1,338 ADTs + WDT/WDL). **Operator T014 viewer verdict owed** → `evidence/viewer-smoke.md`. [Staging receipt](321-epic-native-client-signal-path/evidence/t014-staging-42_52-2026-12-18.md) · [Reconstruction efforts record](../docs/WoWViewer/reconstruction-efforts.md)

**Spec 324 PM4 Slack, Window and MPRR-Z Audit — read-only probes LANDED 2026-12-17 (T001–T021), corrected for the split-ADT companions.** [MPRR-Z receipt](324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) · [MPRR terrain-signal receipt](324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) · [slack-field](324-pm4-slack-window-audit/evidence/slack-field-audit-2026-12-17.md) · [chunk-coverage](324-pm4-slack-window-audit/evidence/chunk-coverage-2026-12-17.md) · [msur-window](324-pm4-slack-window-audit/evidence/msur-window-2026-12-17.md) · [mshd-rectangle](324-pm4-slack-window-audit/evidence/mshd-rectangle-2026-12-17.md) · [claim reconciliation](324-pm4-slack-window-audit/evidence/claim-reconciliation-2026-12-17.md) · [ruled-out register](279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md). Five new read-only probes (`pm4 slack-field-audit`, `chunk-coverage`, `mprr-z`, `msur-window`, `mprr-terrain-signal`) + 19 focused tests; authentic corpus `test_data/original_development` (616 PM4, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`). **Correction:** the development map is Cataclysm split-format — the root ADT carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`. The probes now read the companions (72 `_tex0`, 297 `_obj0` parsed). **MPRR answers:** MPRR carries no terrain Z beyond the leaf liquid height (leaf-type correlations `0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height 0.0158); leaf types are classification only; MPRL Z − ADT terrain Z `medianAbs=24.7246` yd (reproduces Q20), MSUR placement Z − terrain `15.7929`, MODF placement Z − terrain `49.1558` (255 samples), MPRL Z − placement Z `3.1397`; MPRR steep vs MCNR `r=-0.0290`, vs terrain mesh `r=-0.0240`, vs minimap gradient `r=0.1771` (shuffled 0.0001, wrong-tile 0.0159); MPRR walkable vs `_tex0` MCAL/MCLY `r=-0.0133` (shuffled 0.0008, wrong-tile -0.0100, 6,340,608 samples); MPRR covered vs `_obj0` object placements `frac=0.0342` (shuffled 0.0473, wrong-tile 0.0236, 58,338 samples); MPRR steep 10.02% vs WDL steep 11.90% (delta −1.88 pp; MPRR higher on 176 tiles, WDL higher on 246). **Slack/window answers:** every constant field is constant; `uncovered=0` of 177,290,071 bytes; MSVI/MSLK windows back-to-back `517,783/517,783`, MSVT first-use `309/309`; MSHD shared rectangle holds `620/657` exact. Verified: build 0 errors; focused 12/12 (MPRR) + 19/19 (all probes); full PM4 suite 473/473; `pm4 research validate` 0 hard errors. [Spec](324-pm4-slack-window-audit/spec.md)

**Epic 321 T013 LANDED 2026-12-17 — 0.5.3.3368 Azeroth `29_52` → development `62_2` (diagnostic control only).** The target is `development` using `original_development` as the base. `AlphaToLkConverter` now reads the native 1024×1024 alpha pack and `[cx, cy]` layer/hole indexing; new `inspect development-alpha-donor-transfer` reads the Alpha WDT tile, converts in donor coordinates, relocates MCNK positions and translates MDDF/MODF positions + WMO bounds to the target frame. Staged ADT SHA-256 `ae4b5633…9886`, `adt validate` 1/1 `FAILED=0`, PAINT1 readback 0 layer/texture/mask diffs across 895 layers (mask hash equal), 256 MCNK on target, 663 MDDF + 10 MODF rebased, base files unchanged. Verified: build 0 errors; focused 26/26. **Operator policy 2026-12-17:** donor replacement only for tiles the Spec 317 rebuild does not cover; the rebuild output has 1,337 tiles, 159 WDT-indexed slots are uncovered (135 truly missing), and `62_2` is covered, so the staged tile must not be integrated. `development-alpha-donor-transfer` now requires `--rebuild-root` and refuses covered targets. **T014 (live viewer acceptance) remains operator-owned and must use an uncovered tile.** [T013 receipt](321-epic-native-client-signal-path/evidence/t013-alpha-transfer-2026-12-17.md) · [Coverage policy](321-epic-native-client-signal-path/evidence/rebuild-coverage-policy-2026-12-17.md) · [Corrected scope](321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md) · [Dump verify](321-epic-native-client-signal-path/evidence/dump-verify.md) · [Native match](321-epic-native-client-signal-path/evidence/native-match.md)

**Disk cleanup + MPQ reader guard 2026-12-17.** Freed ~137 GB (I: free 18 → 155 GB): removed `output/tmp/*` except `handoffs/`, `output/exports/donor-brush-matcher`, `output/donor-restored-full`, `output/donor-restored-v3-cohesive`, `output/cache`, `output/casc-cache`, and all scratch zarr stores (kept only `output/zarr/donor-archive/`). Kept `output/exports/development-rebuild` and the small northrend-prealpha exports. Added `MpqReaderConsolidationTests.cs` (3 tests) enforcing that MPQ parsing lives only in `MpqArchiveCatalog.cs`, the thin wrappers contain no parsing, and no tool references `NativeMpqService` — the clean new MPQ reader path is the only one.

**Epic 323 Harvest Path Consolidation — implementation slice LANDED 2026-12-17 (T001–T005, T007–T013).** [Evidence](323-epic-harvest-path-consolidation/evidence/harvest-inventory.md) · [consumer map](323-epic-harvest-path-consolidation/evidence/consumer-map.md) · [deprecation](323-epic-harvest-path-consolidation/evidence/deprecation.md) · [contract](323-epic-harvest-path-consolidation/contracts/zarr-address.md) · [quickstart](323-epic-harvest-path-consolidation/quickstart.md). The 5 harvest paths are inventoried; the single harvest path is `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr (quickstart corrected: `--out-frames`, `finalize --build-id`, `verify --rev-id`); the legacy `harvest` NPZ/stream paths (`harvest-tile`, `harvest-map`, `harvest-map-mpq`, `extract-unified`, `harvest-stream`) carry a deprecation notice naming the replacement and the removal condition (deprecated, not deleted); the v50/v60 consumers' signal needs are mapped to the zarr archive with the `mddf`/`modf` gap named; the zarr v3 layout + address grammar contract is verified against the code and linked from `DonorZarrArray`/`DonorArchiveAddress` and `plainfile.py`/`contracts.py`; the verify path now catches an incomplete or corrupt revision (`verify.py` + `tests/v316/test_verify.py`); the contract test asserts the C# and Python readers agree (`tests/v316/test_contract.py` + `DonorArchiveContractTests.cs`). The original tile's chunks predate the 3.0.1 tile by about 10 years; the native 64×64 paint (PAINT1) and the original chunk bytes are kept, not replaced by the downsampled zarr `alpha_256`. Verified: build 0 errors; `pytest tests/v316` 161 passed; ruff clean; `DonorArchiveContract` 5/5 passed. **Remaining (operator-owned):** T006 bounded D316 → zarr end-to-end run, viewer smoke. **Next:** operator T006 + viewer smoke.

**Operator runs 2026-12-17 — Epic 320 T011 + Epic 322 T012 PASSED.** Epic 320 T011 real-client byte-equality on the 3.0.1.8303 client root: 1/1 passed (4.5 s, real bytes) ([evidence](320-epic-archive-layer-consolidation/evidence/byte-equality.md)). Epic 322 T012 byte-equality on `test_data/original_development/World/Maps/development`: 6/6 passed after fixing the real-tile case to compare the no-relocation byte-preserving path (the real ADTs are Cataclysm split-format, not reversed-KNCM) ([evidence](322-epic-adt-writer-consolidation/evidence/byte-equality.md)). **Still operator-owned:** Epic 321 T004/T005 dump runs + T011 re-run, Epic 320 T013 / Epic 321 T014 / Epic 322 T014 viewer smoke, Epic 322 T013 `adt validate`. Commands: [`operator-commands-2026-12-17.md`](../output/tmp/handoffs/operator-commands-2026-12-17.md).

**Epic 322 ADT Writer Consolidation — adapter slice LANDED 2026-12-17 (T005–T011, T015, T016).** [Evidence](322-epic-adt-writer-consolidation/evidence/adapters-2026-12-17.md). `DevelopmentChunkStitchSupport` (byte-copy + stitched write paths) and `DevelopmentDonorTileTransferSupport` now write through `LkAdtWriter.WriteBytePreserving`; the other 7 adapters were audited and are already thin; new `AdtWriterAdapterTests.cs` (2 tests) asserts no raw chunk byte logic; `LkAdtWriter.cs` links the contract. Verified: build 0 errors; 2 adapter + 6 byte-equality + 16 stitch tests pass. **Operator commands:** [`operator-commands-2026-12-17.md`](../output/tmp/handoffs/operator-commands-2026-12-17.md). **Next:** Epic 323 (harvest path consolidation).

**Epic 322 ADT Writer Consolidation — foundations slice LANDED 2026-12-17 (T002–T004).** [Evidence](322-epic-adt-writer-consolidation/evidence/foundations-2026-12-17.md). `LkAdtWriter` gained the ADR 319 `RelocateMcnkPositions` hook (moved verbatim from `DevelopmentChunkStitchSupport`, which now delegates) and the byte-preserving mode (`BuildBytePreserving`/`WriteBytePreserving`); new `AdtWriterByteEqualityTests.cs` (6 tests; real-tile case skips when no client dir is configured). Verified: build 0 errors; 6/6 byte-equality tests; 122 archive tests; 16/16 stitch tests. **Next:** T005–T011 adapter migrations, then T012–T014 operator-owned byte-equality/validate/viewer smoke.

**Epic 322 ADT Writer Consolidation — T001 inventory LANDED 2026-12-17.** [Inventory](322-epic-adt-writer-consolidation/evidence/writer-inventory.md). 19 writers inventoried (3 base, 2 full serializers, 2 separate-format, 4 era converters, 2 brush adapters, 7 development adapters) + 10 additional helpers; duplication summary recorded (MCVT/MCNR patch ×2, MCNK PosX/PosY relocation in `DevelopmentChunkStitchSupport`, MCLY/MCAL big-alpha ×5, MCNR ×5, MCCV ×6, MH2O ×4, MDDF/MODF ×6). **Next:** T002/T003/T004 (base writer hooks + byte-identical regression scaffold), then T005–T011 adapters.

**Epic 321 Native Client Signal Path — implementation slice LANDED 2026-12-17 (T001–T003, T007–T010).** [Evidence](321-epic-native-client-signal-path/evidence/implementation-slice-2026-12-17.md). `inspect adt native-paint-dump --client` now covers a whole map (no `--tiles` required) and a comma-separated `--map` list, enumerating tiles from the map WDT (or probing 64×64 slots) with named skip reasons; new `AdtNativePaintDumpTests.cs` (5 tests, two-run byte-identical). The paint-region matcher reads the native 64×64 PAINT1 donor field when present (`donor_source = "native"`) and falls back to zarr `alpha_256` (`donor_source = "alpha_256"`); `donor_source` is in the ledger schema/summary and the contact sheet; `--donor-paint-dir` added to both CLIs; new native-vs-native test. Verified: build 0 errors; 5/5 dump tests; 122 archive tests; 97 pytest; ruff clean. **Remaining (operator-owned):** T004/T005 whole-corpus dump runs, T006 parse verify, T011 native-vs-native re-run, T012–T014 direct path + viewer smoke. **Next:** Epic 322 (ADT writer consolidation) → 323.

**Epic 320 Archive Layer Consolidation — implementation slice LANDED 2026-12-17 (T002, T004, T006–T010, T012, T014–T017).** [Evidence](320-epic-archive-layer-consolidation/evidence/consolidation-slice-2026-12-17.md). `MpqArchiveCatalog` is the single MPQ implementation; `NativeMpqService` is a thin wrapper; `AlphaArchiveReader` keeps its public API for the viewer but delegates MPQ parsing to `MpqArchiveCatalog.ReadPerAssetFileFromPath`; every tool call site (`inspect`, `converter`, `harvest`, `wdl-read`, `wmo-minimap`, `enrich`, `capture`) and `NativeValidationWorldSceneAdapter` route through `IArchiveCatalog`; `IArchiveReader.cs` links the frozen contract. Tests: new `ArchiveByteEqualityTests.cs` (bounded real-client scaffold; skipped — no client root on this machine) + 17 `MpqArchiveCatalog` feature-parity cases. Verified: build 0 errors; 122 archive tests pass (was 104); 6/6 `AlphaArchiveReader`; full suite Editor 95/0, Curation 39/0, PM4 454/0, Core 2,432 passed / 25 pre-existing unrelated failures / 1 skipped. **Remaining (operator-owned):** T011 real-client byte-equality run (`WOWVIEWER_CLIENT_ROOT`), T013 viewer smoke. **Next:** Epic 321 (native client signal path) → 322 → 323.

**Data-harvesting tooling audit + baseline single path 2026-12-17.** [Report](../docs/audits/data-harvesting-baseline-2026-12-17.md) · [audit JSON](../output/tmp/audit/data-harvesting-audit-2026-12-17.json). We can and do read directly from the client MPQs/CASC via `IArchiveCatalog`; the stupidity is the detours: 3 MPQ readers (`MpqArchiveCatalog` 1,416, `NativeMpqService` 740, `AlphaArchiveReader` 488), 5 harvest paths (NPZ/stream, D316→zarr, PAINT1, chunk/alpha/mcvt/mccv dumps), the zarr detour (matching reads downsampled 16×16 `alpha_256`, not native 64×64 MCAL; native paint only 20 donor tiles), Python re-implementation (`plainfile.py`/`contracts.py` mirror C#), 19 ADT writers. Baseline single path: client → `IArchiveCatalog` → era reader → typed model → base writer → output; zarr is a derived coarse index only. Audit counts: module 4,465 · command 487 · gate 1,437 · store 348 · service 67 · dependency 70 · test 797 · gap 3,023. **Next:** consolidate the MPQ readers, dump native 64×64 paint for the whole corpus (operator-owned MPQ read), re-run the paint-region matcher native-vs-native, collapse the ADT writers. No code changed in the audit.

**Spec 319 Amendment A6 LANDED (bounded) 2026-12-17 — paint-region matching (fresh method; A2–A5 demoted to evidence).** [Diagnosis](319-northrend-prealpha-remix/evidence/fresh-eyes-diagnosis-2026-12-17.md) · [ADR 319 paint-region matching](../docs/architecture/adr-319-paint-region-matching-2026-12-17.md) · [bounded receipt](319-northrend-prealpha-remix/evidence/paint-region-bounded-2026-12-17.md). Read-only probe: dev paint is sparse (57/466 tiles, 6,926/119,296 chunks, 92 painted-chunk components) and **not** byte-identical to donor paint (exact chunk-signature overlap = 1 generic blanket); A5 canvas MAE matches **absence** (top candidate 15/16 empty chunks); A4 "real cross-build brush pattern" is the generic all-0/all-255 blanket; matcher indexed 20 donor tiles (0.4% of 3.0.1 `alpha_256`; 0.5.3 not dumped); US1 ledger 92% → Azeroth `25_56` generic flat height. New `harvester/v319/paint_regions.py` (painted-region discovery, masked 8×8 descriptor, whole-corpus zarr `alpha_256` coarse index, offset consensus, masked MAE/corr/IoU/density verification) + CLIs `v319_paint_region_match.py` / `v319_paint_region_contact.py` + 11 tests. Bounded run: 466 dev tiles, 153 regions, 18 matched, 113 rows, coarse index 561,097 rows (3.0.1 Northrend + 0.5.3 all maps). **Real large-region matches** (contact sheet visually confirmed): dev `1_0` → 0.5.3 Azeroth `1_0` off (0,0) 36/38 consensus; dev `0_1`/`0_0` → 0.5.3 Azeroth `0_0`/`0_1` off (0,0) 188–198/201; dev `2_0` → 0.5.3 Azeroth `2_0`/`31_49` + 3.0.1 Azeroth `31_49` off (0,0) 242–252/253 (agrees with Spec 318 minimap match). 16 ambiguous 2-chunk generic regions flagged `distinctive=false` (`donor_count` 4–8). pytest 96/96, ruff clean. **Next:** widen the donor corpus (2.0.0 + 3.0.1 all maps), add rarity-weighted scoring, whole-corpus native-paint dump (operator-owned MPQ read), then region-paste plan + C# writer. No map/ADT/writer/training/GPU/viewer proof in this slice.

**Spec 318 (WDL→ADT refiner, v7 successor) — source/evidence level landed 2026-12-15 on branch `318-wdl-refiner-v7`.** [Spec](318-wdl-refiner-v7/spec.md) · [plan](318-wdl-refiner-v7/plan.md) · [tasks](318-wdl-refiner-v7/tasks.md) · [bounded proof](318-wdl-refiner-v7/evidence/bounded-proof-2026-12-15.md). Clean corpus builder, v7-lineage U-Net, inference NPZ contract, `development-refiner-apply` writer with donor height/textures, evaluation gates. Verified: pytest 12/12, ruff clean, tool build 0 errors, focused dotnet 4/4. **No real model trained** (operator-owned GPU); no real inference/rebuild/validate proof, no viewer verdict. Depth prior optional; no depth maps regenerated. **Fresh route 2026-12-16** — [audit](318-wdl-refiner-v7/evidence/fresh-route-2026-12-16.md) · [source-policy correction](318-wdl-refiner-v7/evidence/source-policy-correction-2026-12-16.md): the development map is the **target** (it does not exist in any game build); `original_development` is the base on hand; the zarr archive (game data) fills the gaps; `335-dev` and the Museum are **not** sources. Route: learned universal converter (minimap + WDL → height) trained on the 0.5.3 paired supervision, applied to the development map's minimaps + WDL; evaluation reference is the 271 real-terrain `original_development` tiles + WDL anchors. `pytest tests/v318` 22/22, ruff clean. Next: operator-owned corpus build + 30M ONNX retrain (T044). **Deterministic donor-tile / paste route 2026-12-16** — [audit](318-wdl-refiner-v7/evidence/deterministic-donor-audit-2026-12-16.md) · [ADR 318](../docs/architecture/adr-318-deterministic-donor-2026-12-16.md): operator rejected the learned converter and pointed at the deterministic donor-tile tooling (Spec 314 `wdl_normal_refiner.py` 0.855 yd, `wdl_mesh_refiner.py` 3.36 yd, Spec 315 swath paste, `v316/pastes.py` paste atlas). Reframing: WDL is unreliable (low-res index only); terrain is made of swaths/"pastes"; index them into a rosetta paste atlas. Adapted `v316/pastes.py` to read `height_257`/`normal_xyz` and sample the 145 chunk vertices; built the 0.5.3 Azeroth paste atlas (685 tiles, 1,620 patterns, 55,604 instances, 1,003 blocks); 3.0.1 Northrend in progress. `pytest tests/v316/test_pastes.py` 4/4, ruff clean. Next: finish the per-revision atlases, merge into the cross-era rosetta atlas, query it for the development map's blank tiles.

**Spec 319 pre-alpha remix assembly is historical.** The development minimap mosaic, per-chunk and region evidence, and byte-copy relocation work inform development-map restoration. [Spec 319](319-northrend-prealpha-remix/spec.md) · [Operator correction](321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md)

**Spec 318 T061 whole-tile donor transfer 2026-12-16** — [receipt](318-wdl-refiner-v7/evidence/t061-donor-tile-transfer-2026-12-16.md): donor source corrected to the **3.0.1 builds** per operator directive; the faithful transfer is a byte-exact donor ADT copy (dev WDL at the blanks never matched the donor WDL — 80 NaN / 14 flat / 172 shaped — while 9/110 comparable tiles show WDL shape-MAE ≈ 0, double proof of whole-tile copy). New `v318_donor_transfer_plan.py` (266 blank rank-1 matches ∩ pairing-fixed, 29 donor maps) + C# `development-donor-tile-transfer` (multi-root 3.0.1 MPQ read, byte-copy, provenance with donor SHA-256). Full run: **192/266 transferred**, 74 named skips (30 donor-is-0.5.3-zarr; 44 donor maps absent from 3.0.1: Azjol_LowerCity 30, ChamberofAspectsRed 12, HallsOfReflection 2); `adt validate` 192/192; two-run SHA-256 determinism 192/192. **T063 verdict + fix**: objects ARE in the transferred ADTs (117 MDDF / 36,318 doodads, 80 MODF / 339 WMOs — viewer must resolve 3.0.1-era model paths); the 32×32 matcher over-matches (30 donor tiles attract multiple distinct dev tiles); full-res 256×256 verification cuts 266 → 39 candidates ≥ 0.95 → re-transfer **28/39** (11 donor maps absent from 3.0.1), validate 28/28; `run-verified/` is the review candidate.

**Spec 318 T062 full-coverage minimap donor match 2026-12-16** — [receipt](318-wdl-refiner-v7/evidence/t062-full-minimap-extraction-2026-12-16.md) · [lineage report](318-wdl-refiner-v7/evidence/minimap-donor-full-report-2026-12-16.md): minimaps extracted for all 106 maps in the 3.3.5 client (57 maps with PNGs, 5,286 tiles → `output/tmp/v318/minimaps-335-full/`); re-match with all 57 donor dirs + 0.5.3 zarr donors → **326 strong matches (corr ≥ 0.8, up to 0.999), 266 BLANK / 60 real-terrain (pairing-fixed ledger; the first report's "112 blank" used the stale `pairing` ledger and was corrected), 14 copied regions** (was 170/85/5).

**Reconciled 2026-12-07.** Only unimplemented or partially implemented work is registered here.
Completed specs are in [`archived/README.md`](archived/README.md); the 2026-09-23 full audit is in
[`archived/reconciliation-2026-09-23/README.md`](archived/reconciliation-2026-09-23/README.md).
Receipt for this pass: [`../docs/audits/2026-12-07-doc-reality-pass.md`](../docs/audits/2026-12-07-doc-reality-pass.md);
prior 2026-12-05 reconciliation: [`251-epic-viewer-ux-and-code-health/evidence/reconciliation-2026-12-05.md`](251-epic-viewer-ux-and-code-health/evidence/reconciliation-2026-12-05.md).

## Current step â€” operator triage

Nothing new is scheduled. The operator marks each epic backlog item **Want / Drop / Later** in
[`TRIAGE.md`](TRIAGE.md); only then does an epic get phased `tasks.md` and a chosen approach.
Live implementation lanes are Specs 279, 304, 305 and **317**, plus **Epic 311**, which binds Specs
307â€“310 into one donor-map/corpus delivery line built in delegated sub-agent slices (S1â€“S5). Spec 279's
PM4 research lane is active through phases 2Kâ€“2R (two-stage generation probe, exact collidable face
rule, stage-1 reconstruction and shape audit); its open question is the ~57% unclassified stage-1 ring
gap. Specs 304 and 305 still need operator visual proof. Spec 317 (development map rebuild from
minimaps) has its plan artifact set landed and awaits `speckit-tasks`.

## Active epics

| Epic | Scope | Backlog | Status |
|---|---|---|---|
| [248 Formats, Readers, Writers & Conversion](248-epic-formats-and-conversion/spec.md) | Legacy + modern (CASC/FDID/DAT) readers/writers; conversion | F-01â€¦F-31, F-9x | Triage pending |
| [320 Archive Layer Consolidation](320-epic-archive-layer-consolidation/spec.md) | One `IArchiveCatalog` MPQ implementation; route all tools through it; CASC stays; viewer untouched | A-01â€¦A-04 | T001–T012/T014–T017 landed 2026-12-17 (T011 real-client byte-equality passed 1/1); operator-owned T013 viewer smoke remains |
| [321 Native Client Signal Path](321-epic-native-client-signal-path/spec.md) | Native 64×64 paint matching and direct MPQ donors for the development map | N-01–N-04 | T013 landed 2026-12-17 (0.5.3 Azeroth `29_52` → development `62_2`); T014 viewer smoke open. |
| [322 ADT Writer Consolidation](322-epic-adt-writer-consolidation/spec.md) | 19 ADT writers → base writer + thin adapters; byte-identical outputs; viewer untouched | W-01â€¦W-04 | T001–T012/T015–T018 landed 2026-12-17 (T012 byte-equality passed 6/6); operator-owned T013 validate, T014 viewer smoke remain |
| [323 Harvest Path Consolidation](323-epic-harvest-path-consolidation/spec.md) | One harvest path (D316 → zarr); deprecate legacy NPZ/stream; document the zarr/address contract | H-01â€¦H-04 | T001–T005/T007–T013 landed 2026-12-17 (build 0 errors; pytest tests/v316 161 passed; ruff clean; DonorArchiveContract 5/5); operator-owned T006 bounded D316 → zarr run + viewer smoke remain |
| [249 Renderer Performance, Lighting & Correctness](249-epic-renderer-performance-and-correctness/spec.md) | Benchmarks, batching, WMO admission, streaming, lighting | R-01â€¦R-38, R-9x | R-35/R-38 evidence gates planned; FPS/correctness captures owed |
| [250 Map Reconstruction, Composition & Editor Platform](250-epic-reconstruction-and-editor-platform/spec.md) | Map save, undo/session, cartography, generator, plugins | E-01â€¦E-33 | Triage pending |
| [251 Viewer UX, Shell & Code Health](251-epic-viewer-ux-and-code-health/spec.md) | UI consolidation, god-class extraction, governance | U-01â€¦U-34, U-90 | U-01 E1/E3/E4 landed; smoke owed; rest pending |
| [252 World Simulation, Audio & Interaction](252-epic-world-simulation-and-audio/spec.md) | Audio, area context, camera, picking, 5.0.1 physics/weather | W-01â€¦W-25 | Triage pending |
| [253 PM4/PD4 Navmesh](253-epic-pm4-navmesh-research/spec.md) | Decode, field naming, matching, placement restore, generation | P-01â€¦P-11 | P-01/P-02 + P-03 docs selected via Spec 279; rest pending |
| [254 Datasets, Client Datastore & Terrain ML](254-epic-datasets-and-terrain-ml/spec.md) | Multi-build datastore, v50/v60 models, archaeology tooling | D-01â€¦D-30, D-9x | Triage pending |
| [311 Donor-Map Restoration & Corpus Regeneration](311-epic-donor-map-corpus-regeneration/spec.md) | Binds Specs 307â€“310: donor anchor/transfer, clean map, lineage, dataset index (data on hand) | E-01â€¦E-04 | Active; unified pipeline landed T001â€“T035 + full-corpus apply (2026-12-11): anchor fix, sub-ADT matcher, quick filter, ghost source, 5 harvest lanes, unified merge (28-field precedence), G2/G3/G3s/G4/G4r gates, cohesive 470-tile folder (12 regenerated: 8 differ + 4 generated), lineage 13,160 rows, report set. T041 complete per-MCNK sub-chunk rebuild + T042 Cataclysm splitâ†’LK donor conversion (row-major MCAL, MCCV/texture/objects transfer) landed 2026-12-11; re-harvest + re-apply + cohesive `cohesive-311-cat2lk/` + G3/G3s/G4/G4r PASS + two-run SHA-256 identical. T014a [cell previews](311-epic-donor-map-corpus-regeneration/evidence/donor-pipelines-2026-12-11.md) verified from 4,745 ADTs. 2026-12-12: [ghost spike-terrain fix](311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md) â€” inner-MCVT zero leak in the ghost Coons field fixed, regression-tested, `adt mcvt-dump` diagnostic added; operator regeneration of `original-wdl-donors/*` + G5 proof owed. T014 review and G5/T036 operator proof owed |

## Active specs

| Spec | Scope | Status |
|---|---|---|
| [255 WorldScene Decomposition](255-worldscene-decomposition/spec.md) | Split `WorldScene.cs` into owned scene services | W0â€“W7 landed (8,275 â†’ 4,922 lines); smoke T018 owed; W8/W9/E2 gated on R-10 |
| [256 Modern-Data Streaming & M2 Submission](256-modern-data-streaming-performance/spec.md) | Off-thread model loading, native M2 instancing | P0â€“P3, D, A and file splits landed; operator captures T015/T022/T042/T073/T081/T102 owed |
| [259 Ground Effects & WMO Detail Doodads](259-ground-effects-and-wmo-detail-doodads/spec.md) | Grass/foliage on terrain and WMO surfaces | G0/G1 distance/density/fade evidence gates; tint reverted; AC-009/T014â€“T016 open |
| [264 Authentic Shadow-to-Height & Rosetta Placement](264-development-ground-truth-shadow-height-and-object-placement/spec.md) | Calibrate shadow residuals to world Z; object placements | In progress; Poisson SFS dead end; deep elevation network required |
| [265 Two-Stage Residual Elevation Refinement](265-residual-elevation-refinement-and-scale-calibration/spec.md) | Cascaded Î”Z network, error attribution, seam calibration | Active; Phase 1 underway |
| [267 Generative 3D Foundation Refinement & ComfyUI Nodes](267-trellis-pixel3d-comfyui-adt-refinement/spec.md) | Trellis.2 / Pixel3D refinement; ComfyUI node package | Proposed/specified; Phase 1 discovery queued |
| [270 PM4 Object Association Ledger & Placement](270-pm4-object-association-ledger-and-placement/spec.md) | Harvest PM4â†”ADT associations; synthesize `_obj0.adt` | Structural foundations measured; route-node layer, M2 ownership, matching accuracy open |
| [273 Client Ground-Truth Renderer Performance](273-client-ground-truth-renderer-performance/spec.md) | Decompilation renderer refinements; WMO portal occlusion | Partially shipped; lights/streaming committed; WMO culling quarantined |
| [275 Improved Asset Streaming for MPQ and CASC](275-asset-streaming-mpq-casc/spec.md) | Off-thread decode, prefetch, priority queue, DXT streaming | Phases 0/1/3/4/5 + CASC-2 landed; Phase 2 MPQ lookahead and captures T020/T027 open |
| [278 World Dialogue, NPC Barks & Population Dashboard](278-world-dialogue-quest-flavor-and-quick-population/spec.md) | Proximity barks, chat overlay, quest inspector, dashboard | Active; Phase 1 underway |
| [279 PM4 Format Comprehension & Evidence Reference](279-decode-pm4-format/spec.md) | Raw-field/claim/unknown register; falsifiable research | Phases 0â€“1, 2Aâ€“2R validated; two-stage generation probed (stage-1 near 9.15%, 57.15% unclassified); point layer/decode open |
| [281 Offline WoWMuseum ADT Patcher](281-museum-adt-patcher/spec.md) | Batch CLI matching PM4 segments to Museum placements | Spec/plan/tasks authored; P0â€“P6 queued; no implementation |
| [283 v0.7.0 UI Presets and the Explore Museum](283-v070-ui-presets-and-explore/spec.md) | Scene-first shell, scoped presets, Explore museum | v7 dual-dock shell landed; standalone Explore preset and visual proof open |
| [284 Map and Object Converter Revitalization](284-map-object-converter-revitalization/spec.md) | Separate Map/Model/WMO CLI + Editor; 1.60.1 â†’ 0.5.3 | Planning only; 74 pending tasks; no implementation |
| [285 v65 Decoded Terrain and Placement Reference](285-v65-terrain-interchange/spec.md) | Native/raw metadata, placements, layer opacity reports | Planning only; 62 pending tasks; all proof pending |
| [286 View Controls, Contextual Disclosure & Screenshot Guide](286-view-controls-userguide/spec.md) | Selection header, category palette, screenshot guide | U0â€“U5 source/tests/prose landed; runtime/screenshot proof T008/T016/T024/T032/T040/T043/T047/T057 owed |
| [293 Layer-Driven ADT Restoration Workbench](293-layer-driven-adt-restoration/tasks.md) | Donor tile picker, per-tile Z settings, placed-tile labels | Draft; bounded Phase 1 slice landed; visual/save-load proof owed |
| [304 PM4, WL*, LIT Forensics & Rendering](304-pm4-wl-lit-forensic-decode-and-rendering/spec.md) | PM4/WL*/LIT decode fixes, weld editor, weak-signal terrain | Phases 0â€“3, 4D, 4E source landed; T073 visual, Phase 4 LIT, 4C UI open; REA deferred |
| [305 PM4 Field Investigation & Terrain Regeneration](305-pm4-investigation-regeneration/spec.md) | Source/topology receipt, field hypotheses, M2 footprints, regeneration | US1â€“US3 + Amendments A1â€“A3 complete; US4â€“US5 and trained refiner pending selection |
| [306 PM4/MPRR Signal Completeness & Missing-ADT Input](306-pm4-mprr-signal-completeness/spec.md) | PM4 as input where no ADT; MPRR completeness, hidden signals, subdivision depth | Spec/plan/tasks authored; Phase 0â€“3 queued; no implementation |
| [307 Hybrid Donor-Map Restoration](307-hybrid-donor-map-restoration/spec.md) | Multi-era donor matching (3.0.1/3.3.5/4.0.1), WDL gate, PM4 object anchor, mesh-only transfer | Phase 0 + per-tile cell matching landed: 1,894 donors at 0.90; global WDL gate rejected all 1,184, but per-tile 8-transform cell search finds 612 exact 17Ã—17 matches (ledger `output/wdl_cell_matches.json`); mesh transfer queued |
| [308 Clean Development Map Rebuild](308-clean-development-map-rebuild/spec.md) | Museum base + real dev-ADT terrain on 352 tiles, ghost tiles, MH2O, trim, provenance atlas, Arathi object shift | Source/evidence complete: `clean_development` 2,303 tiles, 405 patched, 37 ghost, validate 2,303/2,303, terrain exact, reproducible; atlas + `clean_development_arathi` (3 tiles, 2,618 MDDF/15 MODF shifted); operator visual proof owed |
| [309 Map Lineage & Editor-Construction Forensics](309-map-lineage-forensics/spec.md) | Water-band signature, chunk-flag/MPRR correlation, lineage graph | Phase 1â€“2 complete: flag layout pinned (`+0x00`, liquid `0x3C`, `0x40`=MCCV, `0x8000`=dev constant) with unit test; dev corpus 0 flag band / 55 `MH2O` liquid-band tiles; loose `DeadminesInstance` 36 ADTs + `ExteriorTest` 29 ADTs on hand with SHA-256 manifests; `DeadminesInstance` 19 bandOnly tiles vs `ExteriorTest` 0. Receipt `evidence/flag-layout-and-dungeon-band-2026-12-08.md`. No client MPQ reads (operator directive 2026-12-09). Phase 3 (correlation) + museum-free self-reference amendment queued |
| [310 Corpus-Wide Tile Regeneration](310-corpus-tile-regeneration/spec.md) | Index the datasets on hand (v60 zarr + loose ADTs), match every tile visually, selectively regenerate terrain/normals only | Spec/plan/tasks authored; Phase 0 dataset index queued; no MPQ reads; textures/layers/liquid/viewer switch deferred |
| [313 Zarr v3 Donor-Signal Datastore with Embedding Search](313-zarr-donor-datastore/spec.md) | TensorStore Zarr v3 datastore as the center of donor tooling: per tile/chunk/cell signals (MCVT/MCNR/MH2O/WDL) + decoded metadata markers (AreaID, flags, liquid type, WDL region), embeddinggemma-2 embeddings for instant search; `build-mixed-base` becomes a datastore consumer | Spec authored via speckit-specify (operator directive 2026-12-11: performance #1, replaces hours-long WDL scans); plan/tasks queued |
| [314 WDL-to-Heightmap Refiner](314-wdl-heightmap-refiner/spec.md) | Deterministic 16Ã— height refiner, TensorStore Zarr v3 over OCDBT and separate minimap-to-WDL plan | Stage 1 numeric proof complete on Alpha Kalidar and Wrath Northrend (1,187 native tiles, 208 matching method hashes). Phase 7 T010â€“T014 landed 2026-12-11: WDLâ†”ADTâ†”MCNR relationship map; mesh catalog (compact per-tile arrays: 16 tiles = 24.35 MB, 1.52 MB/tile, projected 1.76 GB for 1,187; idempotent, byte-identical reads, explicit `normal_frame`; first per-chunk layout wrote 12.2 GB/5 tiles and was fixed); normal-guided refiner (Alpha 0.85 vs fan 2.66 yd MAE, Wrath 1.62 vs 2.33, anchors/seams exact); donor residual transfer (3.36 vs raw-copy 28.05 yd MAE, `(16,145)` pack); terrain-only review-gated ADT applier (non-mesh identity true, `adt validate` 1/1, deterministic). Chain re-proved on the compact catalog. Stage 2 pair audit, full-corpus ingest and operator viewer review remain open. [Receipts](314-wdl-heightmap-refiner/evidence/) |
| [315 Donor Brush / Prefab Terrain Matcher](315-donor-brush-matcher/spec.md) | Transform-aware (8Ã— D4 + Z-scale) cell/section matching, macro brush discovery spanning tiles, MCAL/MCLY match signals, fractal seed regeneration, zarr-corpus fill-in, C# TensorStore donor reads | **US1 + US2 + US2-P5b + US3-P7 landed 2026-12-12 (T001â€“T021, T024â€“T026).** US1: `brush-match` + exact GCD shape prefilter + affine Z fit + section windows + texture scorer; full 1,496-tile sweep 24,053 unique (1.36Ã— T014a's 17,711; 7,918 non-identity), two-run SHA-256 identical; S1 flipx MAE 0â€“0.45 yd. US2: `brush-group` (32 brushes / 949 members / 85 disambiguated on 8 tiles) + `brush-apply` review-gated transfer with Z-scale; 945 matches written, validate 8/8, newInnerZero=0, determinism 10/10, 5/8 tiles changed. US2-P5b: `brush-apply --tiles` + `--blank-missing`; 10 tiles with **no base ADT at all** (2,169 unique / 16 non-identity matches) â†’ 25 brushes / 2,206 members / 59 disambiguated, **2,196 matches written**, every tile non-flat (span 279.278â€“1188.212 yd, blank baseline 0.000 yd), 3 written non-identity (`flipx` 2, `rot90` 1), validate 10/10, newInnerZero=0 (gate extended for blank bases), two-run SHA-256 10/10 identical; the 85 null-field rows resolve 85/85 through brush identity. US3-P7: `DonorFractalFitter` (fbm/ridged/domainwarp-fbm, 13-candidate grid, WDL-anchor + minimap-luminance MAE) + `brush-fractal` candidates-only CLI; 52 candidates / 0 accepted at 8 yd (best 31.168 yd), 13/39 at 40 yd, two-run SHA-256 identical, zero ADTs written. [S1](315-donor-brush-matcher/evidence/p0-mirror-pair-2026-12-12.md) Â· [S2](315-donor-brush-matcher/evidence/full-corpus-sweep-2026-12-12.md) Â· [P5](315-donor-brush-matcher/evidence/p5-transfer-2026-12-12.md) Â· [P5b](315-donor-brush-matcher/evidence/p5b-no-adt-transfer-2026-12-12.md) Â· [P7](315-donor-brush-matcher/evidence/p7-fractal-2026-12-12.md). 2026-12-13: T022/T023/T027 landed — `brush-fill --from-datastore` via the working Spec 316 `DonorArchiveReader`; 126 `absent` cells filled on two real Kalimdor tiles, all gates pass, 210.00 vs 398.73 chunks/s vs the loose-file path ([receipt](315-donor-brush-matcher/evidence/datastore-fill-2026-12-13.md)). Open: MCLY decode, corpus-level S4 replay, prefab-family alignment, operator G5 proof |

| [316 Multi-Era Donor Harvest (TensorStore/Zarr v3 + Gemma embeddings)](316-multi-era-donor-harvest/spec.md) | Harvest all map-attached data from 0.5.3/2.0.1(3.0.1Ã—3 builds: 8303/8334/8391)/3.3.5/4.0.1 into one revisioned TensorStore Zarr v3 archive; every ADT/chunk/cell/signal directly addressable and copyable (FR01a); pre-computed cross-map MCVT+WDL correlations (FR01b); complete signal corpus incl. object/liquid/loss masks + DBC names + texture-PNG lane (FR07/FR08/A1); Gemma-embedding search; multi-threaded Zarr-first harvest, zero-MPQ replay; Python-owned TensorStore (FR09, no C# plugin); supersedes Spec 313's single-build scope; replacement for the deleted v50/v60 zarr datasets | **Phase 1+2 complete 2026-12-12** ([receipt](316-multi-era-donor-harvest/evidence/phase1-2-receipt-2026-12-12.md)): `harvester/v316/` package (contracts, `donor-stream-v1`, TensorStore Zarr v3 writer with staging/finalize/resume, A2 gate, addressing, plain-file reader), CLI `scripts/v316_dataset.py`, C# `DonorArchiveAddress` mirror; `pytest tests/v316` 58/58, ruff clean, solution build succeeded, C# address tests 14/14; T010 gate 257 objects round-trip byte-identically, corrupted denormal fixture rejected, resume skipped 10/257. **Phase 3 US1 (T011â€“T014) complete 2026-12-12** ([receipt](316-multi-era-donor-harvest/evidence/phase3-us1-receipt-2026-12-12.md)): `inventory.py`, manifest ledgers + verification report, C# `donor-archive-export` (LK/Cata/alpha) writing `D316` frames; end-to-end synthetic run 771 frames â†’ 259 written / 512 absent-with-reason, `verify --no-source-reads` 259/259; `pytest tests/v316` 65/65. **Phase 4 US2 (T017â€“T021) complete 2026-12-13** ([receipt](316-multi-era-donor-harvest/evidence/phase4-us2-receipt-2026-12-13.md)): three-stage correlation (WDL/minimap candidates, 8-transform MCVT verification with Z-scale fit, PasteBlock split-on-mismatch), request object, `correlate`/`correlate-query`/`query` CLI; CLI run 1 candidate â†’ 256 chunk matches â†’ 1 exact block; `pytest tests/v316` 76/76. **Phase 5 US2b (T022â€“T025) complete 2026-12-13** ([receipt](316-multi-era-donor-harvest/evidence/phase5-us2b-receipt-2026-12-13.md)): Zarr v3 embedding index + exact search + `benchmark` gate, embedding stage in `query`, `embed`/`query --similar-to` CLI, operator-owned unsloth lane prepared; `pytest tests/v316` 83/83. **Phase 6 US3 (T026â€“T027) complete 2026-12-13** ([receipt](316-multi-era-donor-harvest/evidence/phase6-us3-receipt-2026-12-13.md)): `replay.py` archive-only reconstruction + `replay` CLI; 258 signals reconstructed with `source_reads=0` and exact byte parity; `pytest tests/v316` 88/88. **Phase 7 US4 (T028â€“T034) complete 2026-12-13** ([receipt](316-multi-era-donor-harvest/evidence/phase7-us4-receipt-2026-12-13.md)): FR07 coverage report, WDBC name tables, texture-PNG store with measured alpha, synthesized-minimap derived layer, control corpus, object/liquid mask math; `pytest tests/v316` 95/95. **Phase 8 T037 + Phase 9 complete 2026-12-13** ([T037 receipt](316-multi-era-donor-harvest/evidence/phase8-us5-partial-receipt-2026-12-13.md) Â· [final audit](316-multi-era-donor-harvest/evidence/phase9-final-audit-2026-12-13.md)): complete-tile audit + `completeness` CLI, operator runbook, 33 `[x]` tasks with 33 receipt links, 0 C# TensorStore references; `pytest tests/v316` 97/97. **Open:** T035/T036 (C# archive reader + transfer/PM4 wiring); T015/T016/T024 and real-client proof operator-owned. **T047 (2026-12-13):** DBC-resolved metadata lane â€” `metadata/<build>/` area/map name tables, derived labelled `derived/area_crosswalk/` (`match_kind`/`confidence`/`candidate_count`), `names`/`area-crosswalk`/`area-resolve` CLI; `pytest tests/v316` 120/120. **T048/T049 (2026-12-13):** remaining signal kinds (`mfbo_flight_bounds`, `mcrf`, `liquid_instances`, `pm4_mprr`/`pm4_mprl`), opt-in raw custody blobs, derived `object-masks` + `tileset-ids` lanes; synthetic e2e 1294 written / 0 failed, verify 1294/1294; `pytest tests/v316` 125/125. **A12 (2026-12-13):** signal right-sizing â€” 33 required / 6 derived-optional / 26 deferred kinds, `--kinds required` default, coverage `deferred` state, normals (`mcnr` + `normal_xyz`) required for every era; Phase 11 T050â€“T056 planned ([contract](316-multi-era-donor-harvest/contracts/signal-requirements.md)) |
| [317 Development Map Rebuild from Minimaps](317-development-map-rebuild/spec.md) | Rebuild the development map from its minimaps: pair every minimap to its real tile, estimate 257x257 height with a depth model (DepthAnything), write contiguous >=4x4-chunk regions (no 3x3 patchwork), apply the v50/v60 curation gates, bake MCCV on every tile, preserve real base terrain; long-term brush database + visual minimap model | **Plan + tasks landed 2026-12-14** ([plan](317-development-map-rebuild/plan.md), [research](317-development-map-rebuild/research.md) R1â€“R13, [data-model](317-development-map-rebuild/data-model.md), [contracts](317-development-map-rebuild/contracts/), [quickstart](317-development-map-rebuild/quickstart.md), [tasks](317-development-map-rebuild/tasks.md) T001â€“T042): DepthAnything-v2 **via the local ComfyUI server** (`DepthAnythingV2Preprocessor`, verified live on `localhost:8199`) + per-tile WDL-anchor calibration, WDL prior + donor residual + anchor restore, v50/v60 curation wrapper, contiguous >=4x4 region planner + `ContiguousRegionWriter`, MCCV bake, manifest/determinism gates. **Amendment A1 (operator directive):** SAM 3.1 (`SAMLoader` + `SAMDetectorCombined`, `sam3.1_multiplex_fp16`) object-occlusion masks feed the depth fit and emit a basic object detector. No implementation yet; US1 (T012â€“T022) is the MVP |
| [324 PM4 Slack, Window and MPRR-Z Audit](324-pm4-slack-window-audit/spec.md) | Read-only audit of PM4 constant/reserved fields, inter-chunk padding, MPRR Z vs MPRL/placement Z, MSUR window layout, MSHD a/b/c rectangle | Spec authored 2026-12-17 via speckit-specify; Titi delta recorded ([delta](279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md)); plan/tasks queued |

**Spec 317 Amendment A2 landed 2026-12-14** â€” operator decisions recorded in
[ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) D9â€“D11 and
[research R14](317-development-map-rebuild/research.md): the minimaps are the authored record (so the
MAE gate is honest); the estimator is **fused** (analytic shape-from-shading normals primary +
DepthAnything-v2 low-frequency prior via ComfyUI); the **minimapâ†’17Ã—17 WDL helper ships first**
(Phase 2a) before the 257Ã—257 field (Phase 2b); segmentation is SAM 3.1 and mask grow/feather/composite/
inpaint run as ComfyUI workflows. Glossary:
[`glossary-317-development-rebuild-2026-12-14.md`](../docs/architecture/glossary-317-development-rebuild-2026-12-14.md).

**Spec 317 Amendment A3 landed 2026-12-14** â€” operator correction recorded in
[ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) D12â€“D14 and
[research R15](317-development-map-rebuild/research.md): the output invariant is **full chunk coverage**
(every one of the 256 chunks per tile written, `missing_chunks == 0`) and the writer pastes **one chunk
at a time**; the â‰¥4Ã—4 rule is a **donor-identification** rule (patches whose MCAL/MCLY mask imagery and
`detail_class` agree), not an output rule. `detail_class` comes from MCAL/MCLY masks, the albedo
minimap and MPRR. Perimeter blend = last 8 cells toward the neighbour. `data-model.md` Â§7 is now
`ChunkAssignment` + `DonorPatch`; `contracts/region-plan.md` rewritten; tasks T023â€“T028 updated.

**Spec 317 Amendment A4 landed 2026-12-14** â€” operator directive recorded in
[ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) D15â€“D16 and
[research R16](317-development-map-rebuild/research.md): the local VLM (`http://localhost:8090/v1`,
`qwen4-35b-a3b-deckard-q4-k-m`) runs **two-stage** prompting (meta-prompt â†’ cached, hashed system
prompt â†’ structured JSON) for terrain description, object concept prompts, detail classification and
the visual gate; SAM 3.1 is driven by its **text encoder** in Python using those concept prompts
(ComfyUI `SAMDetectorCombined` is the recorded fallback); the visual gate is `inspect adt render`
SSIM/gradient correlation plus a VLM `visual_qa` verdict. New
[`contracts/objects.md`](317-development-map-rebuild/contracts/objects.md); tasks T016/T043 updated.
No open forks remain.

**Spec 317 Phase 1 foundations landed 2026-12-14 (T001â€“T011)** â€”
[receipt](317-development-map-rebuild/evidence/phase1-foundations-2026-12-14.md): `harvester.v317`
package (`heightio`, `model_identity`, `manifest`, `curation`, `evaluate`, `cli`), `scripts/v317_rebuild.py`,
C# `RegionPlan`/`ContiguousRegionWriter` surface + `development-rebuild` verb. Verified: `pytest
tests/v317` 36/36, ruff clean, tool build 0 errors, `RegionPlan` 6/6.

**Spec 317 T012 pairing landed 2026-12-14** â€”
[receipt](317-development-map-rebuild/evidence/t012-pairing-2026-12-14.md): C#
`development-tile-inventory` (ADT span + hash + WDL anchors) + Python `pairing.py` ledger
(`paired`/`minimap_only`/`adt_only`, measured `has_real_terrain`). Verified: `pytest tests/v317` 41/41,
ruff clean, tool build 0 errors.

**Spec 317 T013 landed 2026-12-14** â€”
[receipt](317-development-map-rebuild/evidence/t013-comfy-wdl-helper-2026-12-14.md): `comfy.py` +
`workflows/depthanything_v2.json` + `wdl_helper.py` (Phase 2a) + `depth_model.py` (Phase 2b fused
estimator). Verified: `pytest tests/v317` 56/56, ruff clean, live ComfyUI depth run
`(512, 512) float32 0.0 1.0`.

**Spec 317 T013b + T014 + T015 landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/t013b-t014-t015-height-stage-2026-12-14.md):
`estimate --stage height` writes `height/<x>_<y>.npz` + `height-index.parquet` and refuses a run
without `wdl-estimate.parquet`; `calibration.py` fits `z = a*d + b` against the 545 WDL anchors with a
`profile` fallback; `prior.py` does `refine_heightmap` -> optional donor residual -> exact
`restore_anchors`. Verified: `pytest tests/v317` 71/71, ruff clean.

**Spec 317 T016/T017 partial landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/t016-t017-mask-consumption-2026-12-14.md):
`objects.py` mask IO + `masked_fraction` + `mask_implausible` gate, `inpaint.py` ComfyUI hook +
`multiscale_laplacian_inpaint` fallback, and mask consumption in `run_height_stage` (minimap
inpainted before depth; real `mask_256` written, `masked_fraction` recorded). The inpaint workflow is
`workflows/qwen_image_2_1_inpaint.json` — **qwen-image-2.1** (`TextEncodeQwenImage21` +
`QwenImage21Cache` + `ImageCompositeMasked`), not qwen-image-edit. Verified: `pytest tests/v317`
87/87, ruff clean. `vlm.py` and SAM 3.1 text-prompted segmentation remain operator-owned; the first
live GPU inpaint is operator-owned.

**Spec 317 T018/T019 landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/t018-t019-writer-2026-12-14.md): new `HeightNpzReader`
reads the Python `height_257` NPZ; `ContiguousRegionWriter.WriteTile` byte-copies a preserved tile and
writes all 256 chunks + bakes MCCV for a rebuilt tile; `development-rebuild` gained `--height-dir`.
Verified: focused `dotnet test` 10/10, tool build 0 errors; bounded real run `0_0: rebuilt chunks=256
missing=0 mccv=True`, `adt validate passed=1 FAILED=0` (256 MCNK).

**Spec 317 T020 landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/t020-manifest-2026-12-14.md): `development-rebuild`
copies `development.wdt`/`development.wdl` and writes `run.json` + `manifest.parquet` (contract §3
columns) via the new `DevelopmentRebuildManifest`. Verified: focused `dotnet test` 14/14, tool build
0 errors; real output has all five files and the manifest reads back `rows 1`, `action=rebuilt`,
`chunks_written=256`, `mccv=True`. Curation/mask columns are defaults until those ledgers are wired.

**Spec 317 T021/T022 landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/us1-bounded-2026-12-14.md): US1 tests across the slices
(`pytest tests/v317` 87/87, focused `dotnet test` 14/14); bounded real pipeline on a real tile:
`pair` 2/2 → WDL `mae_mean 15.17 yd` → height `ok 2 / anchor_max_error 0.0` → `curate` 2 accepted →
`development-rebuild` `0_0: rebuilt chunks=256 mccv=True` → `adt validate passed=1 FAILED=0`;
preserved run `adt_sha256 == base_sha256`. The minimap is synthesized, so the `0_0` MAE (24.77 yd) is
not a real-tile accuracy claim; the blank-tile case is unit-proven. Next: T023/T024 (US2 detail +
region planner), then T025 (per-chunk paste + perimeter blend).

**Spec 317 T023/T024 landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/us2-detail-regions-2026-12-14.md): `detail.py`
(shadow-stripped minimap + optional MCAL/MCLY/MPRR evidence → per-chunk `detail_class` 0–3,
`detail.parquet`, `detail` verb) and `regions.py` (4-connected ≥4×4 donor-patch discovery, full
256-chunk assignment, per-chunk Z fit, `assignments.parquet` + `patches.parquet` +
`region-plan.json`, `plan-regions` verb). Verified: `pytest tests/v317` 105/105, ruff clean. Next:
T025 (per-chunk paste + perimeter blend) and T026 (coverage + patch gates).

**Spec 317 T025/T026 landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/us2-writer-blend-gates-2026-12-14.md):
`ContiguousRegionWriter` builds a per-chunk lattice (donor 17×17 paste with D4 transform + Z fit) and
applies the last-8-cell perimeter blend before the proven MCVT/MCNR writer; `evaluate.py` gained
`evaluate_region_plan` (coverage, patch extent, detail agreement) wired into the `evaluate` verb.
Verified: `pytest tests/v317` 111/111, focused `dotnet test` 13/13, tool build 0 errors, ruff clean.
Next: T028 (bounded real proof) and US3 (T029–T033 curation).

**Spec 317 T028 + US3 (T029–T033) landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/us2-us3-bounded-2026-12-14.md): bounded real pipeline
on a real LK base + a synthetic self-donor ledger (223 donor / 33 estimate chunks, 2 patches):
`chunks=256 missing=0 mccv=True`, `adt validate FAILED=0`, two-run SHA-256 identical, all 10 evaluate
checks pass; `curate_donors` + `curate-donors` verb, `_check_no_silent_drop`, and the C# manifest now
writes `missing_chunks`/`donor_chunks`/`estimate_chunks`/`prior_chunks`. Verified: `pytest tests/v317`
115/115, ruff clean, tool + test builds 0 errors. Next: US4 (T034–T037) or Polish (T038–T043).

**Spec 317 Polish (T038–T041, T043) landed 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/polish-2026-12-14.md): determinism compares the full
manifest row signature; the quickstart is corrected to the actual CLI; the frozen check is clean; the
visual gate (`ssim`/`gradient_correlation`/`visual_gate`/`evaluate_visual`) is wired into `evaluate`.
Verified: `pytest tests/v317` 122/122, ruff clean. Remaining: T042 (operator proof) and US4.

**Spec 317 T028 real-donor proof 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/us2-us3-bounded-2026-12-14.md): the bounded run now uses
a real Spec 316 archive donor (`0_5_3_3368/Azeroth/0_0`, rev `01M9Q6PN7KG4SZ52Q2EQY2XEXE`, height
−19.23…106.95 yd) read via `scripts/v317_real_donor_ledger.py`; 223 donor / 33 estimate chunks, 6
patches, `chunks=256 missing=0 mccv=True`, `adt validate FAILED=0`, two-run SHA-256 identical
(`12ad4cb1…5d7257`), all 10 evaluate checks pass. `pytest tests/v317` 122/122, ruff clean.

**Spec 317 T028 whole-corpus real-data pipeline + valid-LK output fix 2026-12-14** -
[receipt](317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md): base is the real
**`test_data/original_development/World/Maps/development`** map (466 root ADTs + `_tex0`/`_obj0`
siblings, 1,496 tiles with WDL, 271 real terrain), 2,132 real minimaps extracted from the 3.3.5 client
MPQ, real pairing (362 paired + 1,770 minimap-only), whole-corpus live ComfyUI depth (1,496 tiles,
1,489 ok / 7 failed, WDL MAE 33.24 yd mean / 355.58 max), height (1,489 ok, `anchor_max_error 0.0`),
curation 1,444 accepted / 45 rejected, detail 2,132 tiles, real archive donor
(`0_5_3_3368/Azeroth/0_0`), plan 1,444 tiles / 72,348 donor / 227,940 estimate / 69,376 preserved /
6 patches, rebuild **1,444 tiles (271 preserved + 1,173 rebuilt, 0 failures)**. **Format fix:**
`ContiguousRegionWriter.WriteTile` now converts a Cataclysm split base to a monolithic LK v18 ADT
(`CataclysmSplitToLkConverter` → `LkAdtWriter`, `HasHeaderlessMcnk` guard in the converter) before
patching and emits no split siblings, so **1,444/1,444 outputs carry `MCIN` (valid LK) with 0
siblings**; `adt validate files=1444 passed=1444 FAILED=0`, all 10 evaluate checks pass, two-run
determinism 1,444/1,444 identical. The WDL MAE is far above the 8 yd SC-003 threshold — a real
measurement, not a pass.

**Spec 317 minimap orientation fix + corrected rebuild 2026-12-15** -
[receipt](317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md): `extract-minimap-tiles`
was resolving `map<y>_<x>.blp` first, so every extracted minimap held the transposed tile's image and
the rebuilt MCCV showed another tile's minimap. Orientation probe on real ADT terrain: tile `x_y`
matches client `map<x>_<y>.blp` at rot0 (r 0.63–0.97); WDL anchors are correctly oriented. Fixed the
extractor (same-order first, swapped order only as a counted/warned fallback, 30 tiles), re-extracted
2,132 minimaps and re-ran the pipeline: 1,337 tiles written (264 preserved + 1,073 rebuilt, 0
failures), `adt validate files=1337 passed=1337 FAILED=0`, two-run determinism 1,337/1,337 identical,
all 10 evaluate checks pass, WDL MAE 33.41 yd mean / 350.10 max. Added a depth cache
(`ComfyClient(cache_dir=...)`, `<out>/depth-cache`) and batched the WDL stage so the GPU runs once per
minimap. `pytest tests/v317` 123/123, ruff clean.

**Spec 317 Amendment A5/A5b landed 2026-12-15** -
[receipt](317-development-map-rebuild/evidence/museum-anchored-2026-12-15.md): Museum-anchored
smooth residual rebuild (T044–T048). The per-chunk donor paste and 8-cell perimeter blend are
removed from the output path; the Museum ADT terrain is the base and the v317 height field is a
smooth residual with cross-tile continuity (`MuseumResidualField.cs`, `--museum-dir`). **A5b:** the
operator rejected the first A5 output as "too excited, bumpy" (the `highpass(8)+blur(2)` filter kept
the 1–2 chunk-scale depth noise); the residual is now `highpass(8)` → `DetrendPlane` →
`GaussianBlur(12)` with `HaloCells=48` (passband ~3–4 chunks). Whole corpus 1,337 tiles (264
preserved + 1,073 rebuilt), `adt validate` 1,337/1,337, determinism 1,337/1,337, all 14 evaluate
checks pass; rebuilt MAE **0.55 yd** (old 3.89), roughness ratio **1.15** (old 3.49), seams 2.26 yd
(Museum 2.20), detail agreement **0.921** (old 0.663), anchor 0.0000. `pytest tests/v317` 126/126,
focused `dotnet test` 19/19, ruff clean.

**Spec 317 Amendment A6 landed 2026-12-15** -
[receipt](317-development-map-rebuild/evidence/minimap-pm4-wl-merge-2026-12-15.md):
`MinimapMergeService` + `development-merge` merge the A5 terrain with the objects (base + Museum
placements, 75,278 MDDF / 3,366 MODF, dedup, unique IDs re-keyed), the PM4 data (616 `.pm4` copied,
176,284 MPRL / 16,868,832 MPRR, 25 tiles MH2O filled) and the WL* liquid files (70 copied), and
verify the low-res data (WDL 17×17, MPRR 512×512 full coverage on 476/476 tiles, minimap 256×256,
MCCV 1,109 tiles). Whole corpus 1,337 tiles, 0 failed, `adt validate` 1,337/1,337, determinism
1,337/1,337, all 14 evaluate checks pass. `MinimapMergeServiceTests` 3/3. **Open:** operator viewer
verdict (T042) on `output/exports/development-rebuild/v317-lk-museum-smooth-merged/`.

**Spec 316 Phase 11 (A12 signal right-sizing) landed 2026-12-13** â€”
[receipt](316-multi-era-donor-harvest/evidence/phase11-a12-signal-rightsizing-2026-12-13.md).
T050â€“T053/T055/T056: 33 required / 6 derived-optional / 26 deferred registry split,
four-state coverage, `--kinds required` exporter default with `raw_adt` on, real
authored-minimap `minimap_rgb` lane + `minimap-real` CLI verb, and LK/Cata MCNR â†’
`normal_xyz` decode with validity masks. `pytest tests/v316` 130/130, solution build
0 errors. **T054 landed 2026-12-13** â€” [receipt](316-multi-era-donor-harvest/evidence/t054-real-tile-2026-12-13.md): real `Kalimdor_0_0` required-set chain, 1553 written / 0 failed / 10 absent, verify 1553/1553 zero source reads, coverage 26 deferred / 0 required gaps; fixed silent required-kind gaps and BLOB/TABLE absent-frame validation. T016 (full harvest) remains operator-owned.

## Operator verification owed on shipped code

Each epic's `tasks.md` carries a verification sweep (V-tasks): proof-only checks on code that
already shipped, including v0.6.0-alpha2 items (M2 texture-wrap fix, `LkAdtWriter` chunk fixes,
DATâ†’LK export client load, DAT Cartography layer, export buttons). Archived specs retain their
receipts under [`archived/`](archived/README.md).

## Release line

`eng/Version.props` = `0.7.3` (release prepared 2026-12-17, awaiting operator tag/push; notes at
[`../docs/releases/v0.7.3.md`](../docs/releases/v0.7.3.md); CI publishes 4 viewer ZIPs + 4 ten-tool
CLI ZIPs). Previous stable: `v0.7.2` (2026-12-07), `v0.7.1` (2026-11-30), `v0.7.0` (2026-11-27).

## Status rules

- An epic backlog item is **not** scheduled until marked Want in `TRIAGE.md`.
- `[x]` requires a Â§9.2 receipt (files, commands + exit status, criterionâ†’evidence with real output).
  Compilation and unit tests never prove runtime, visual, FPS, audio or client behaviour.
- Archived specs are history, not authority. An archived design is authority only for the epic item
  whose `plan.md` adopts it by link.
- New work: add an item to the owning epic (operator-approved wording, Â§9.1) or a new spec number
  â‰¥ 306 registered here. Follow root `AGENTS.md` Â§9â€“11.
- Weekly `speckit-weekly-reconciliation` audits the active registry; monthly `speckit-cleanup`
  remains for the deeper receipt/symbol audit. Ledger:
  [`../docs/agent/governance.md`](../docs/agent/governance.md).
