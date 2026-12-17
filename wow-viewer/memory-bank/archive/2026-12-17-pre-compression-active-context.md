# Active Context — wow-viewer

**Updated 2026-12-17.** Registry: [`specs/STATUS.md`](../specs/STATUS.md). Release: `v0.7.1` (`v0.7.2` prepared, awaiting tag/push).
**Epic 321 native paint dump + matcher — ALL OPERATOR RUNS PASSED 2026-12-17.** [Alpha WDT fix](../specs/321-epic-native-client-signal-path/evidence/alpha-wdt-fix-2026-12-17.md) · [native match](../specs/321-epic-native-client-signal-path/evidence/native-match.md). Operator: the tooling tried reading ADTs out of the 0.5.3 client, which uses MPQ-compressed alpha WDTs. `AdtNativePaintDumpSupport.RunClient` now reads the map WDT first and, when `AlphaWdtReader.IsAlphaWdt` is true, enumerates tiles with `AlphaWdtReader.ReadExistingTiles` and reads each tile with `AlphaWdtReader.TryReadTile` (new `DumpAlphaTile`: native 64×64 alpha from `McalAlphaPackFull`, 256×256 fallback; layer 0 empty). LK path unchanged. Operator re-ran: 3.0.1 Northrend 736/0, 0.5.3 all maps **1872 written / 0 skipped**, dev 466/0. Operator correction: dev `2_0` must match Azeroth `2_0`, not `31_49` — added `same_coordinate` to `PaintRegionCandidate` + ledger schema and made it the top sort key in `match_region`, the match script and the contact sheet; re-ran the matcher (agent-owned, dumps on disk): dev `2_0` → Azeroth `2_0` is now top, `31_49` demoted. Verified: 98 pytest, ruff clean, 6/6 dump tests, `verify-all.ps1` ALL GATES PASSED. **Next:** Epic 321 T006 (parse-verify dumps), T012 (direct client → output path), T015/T016 (docs); viewer smoke stays operator-owned.

**Agent-driven implementation + automated verification — scripts LANDED 2026-12-17.** [Receipt](../specs/323-epic-harvest-path-consolidation/evidence/verify-all-2026-12-17.md). New [`scripts/verify-all.ps1`](../scripts/verify-all.ps1) runs the agent-owned gates (solution build, focused C# guard/contract tests, `pytest tests/v316 tests/v319`, `ruff`) and prints a pass/fail summary; new [`scripts/run-operator-runs.ps1`](../scripts/run-operator-runs.ps1) runs the operator-owned MPQ reads (Epic 321 T004/T005/T011, Epic 323 T006, Epic 322 T013) and writes each step's raw output into the owning spec's `evidence/` file. Verified: `verify-all.ps1` exit 0 — build 0 errors, 159 C# tests, 258 pytest, ruff clean; both scripts parse clean. **Next:** operator runs `pwsh -File wow-viewer/scripts/run-operator-runs.ps1` (one command), then the agent records the receipts and marks the tasks `[x]`; viewer smoke stays a human verdict. Handoff: [`handoff-2026-12-17-next-chat-agent-automation.md`](../output/tmp/handoffs/handoff-2026-12-17-next-chat-agent-automation.md).
**Disk cleanup + MPQ reader guard 2026-12-17.** Freed ~137 GB (I: free 18 → 155 GB): removed `output/tmp/*` except `handoffs/` (donor316 61 GB, v317-real 5.5 GB, v319 4 GB, donor-adt-cache 1.5 GB, v318 1.2 GB), `output/exports/donor-brush-matcher` (8.1 GB), `output/donor-restored-full` (1.4 GB), `output/donor-restored-v3-cohesive` (1 GB), `output/cache`, `output/casc-cache`, and all scratch zarr stores (kept only `output/zarr/donor-archive/`). Kept `output/exports/development-rebuild` (5.3 GB) and the small northrend-prealpha exports. Added `MpqReaderConsolidationTests.cs` (3 tests) enforcing that MPQ parsing lives only in `MpqArchiveCatalog.cs`, the thin wrappers contain no parsing, and no tool references `NativeMpqService` — the clean new MPQ reader path is the only one.
**Epic 323 Harvest Path Consolidation — implementation slice LANDED 2026-12-17 (T001–T005, T007–T013).** [Evidence](../specs/323-epic-harvest-path-consolidation/evidence/harvest-inventory.md) · [consumer map](../specs/323-epic-harvest-path-consolidation/evidence/consumer-map.md) · [deprecation](../specs/323-epic-harvest-path-consolidation/evidence/deprecation.md) · [contract](../specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md) · [quickstart](../specs/323-epic-harvest-path-consolidation/quickstart.md). The 5 harvest paths are inventoried; the single harvest path is `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr (quickstart corrected to the real CLI: `--out-frames`, `finalize --build-id`, `verify --rev-id`); the legacy `harvest` NPZ/stream paths (`harvest-tile`, `harvest-map`, `harvest-map-mpq`, `extract-unified`, `harvest-stream`) carry a deprecation notice naming the replacement and the removal condition (deprecated, not deleted); the v50/v60 consumers' signal needs are mapped to the zarr archive with the `mddf`/`modf` gap named; the zarr v3 layout + address grammar contract is verified against the code and linked from `DonorZarrArray`/`DonorArchiveAddress` and `plainfile.py`/`contracts.py`; the verify path now catches an incomplete or corrupt revision (`verify.py` + `tests/v316/test_verify.py`); the contract test asserts the C# and Python readers agree (`tests/v316/test_contract.py` + `DonorArchiveContractTests.cs`). The original tile's chunks predate the 3.0.1 tile by about 10 years; the native 64×64 paint (PAINT1) and the original chunk bytes are kept, not replaced by the downsampled zarr `alpha_256`. Verified: build 0 errors; `pytest tests/v316` 161 passed; ruff clean; `DonorArchiveContract` 5/5 passed. **Remaining (operator-owned):** T006 bounded D316 → zarr end-to-end run, viewer smoke. **Next:** operator T006 + viewer smoke.
**Operator runs 2026-12-17 — Epic 320 T011 + Epic 322 T012 PASSED.** Epic 320 T011 real-client byte-equality on the 3.0.1.8303 client root: 1/1 passed (4.5 s, real bytes) ([evidence](../specs/320-epic-archive-layer-consolidation/evidence/byte-equality.md)). Epic 322 T012 byte-equality on `test_data/original_development/World/Maps/development`: 6/6 passed after fixing the real-tile case to compare the no-relocation byte-preserving path (the real ADTs are Cataclysm split-format, not reversed-KNCM) ([evidence](../specs/322-epic-adt-writer-consolidation/evidence/byte-equality.md)). **Still operator-owned:** Epic 321 T004/T005 dump runs + T011 re-run, Epic 320 T013 / Epic 321 T014 / Epic 322 T014 viewer smoke, Epic 322 T013 `adt validate`. Commands: [`operator-commands-2026-12-17.md`](../output/tmp/handoffs/operator-commands-2026-12-17.md).
**Epic 322 ADT Writer Consolidation — adapter slice LANDED 2026-12-17 (T005–T011, T015, T016).** [Evidence](../specs/322-epic-adt-writer-consolidation/evidence/adapters-2026-12-17.md). `DevelopmentChunkStitchSupport` (byte-copy + stitched write paths) and `DevelopmentDonorTileTransferSupport` now write through `LkAdtWriter.WriteBytePreserving`; the other 7 adapters were audited and are already thin (delegate to `LkAdtWriter`/`ContiguousRegionWriter`/`MuseumPm4MapMerger`/`MccvMinimapBaker`/`MinimapMergeService`/`DonorArchiveTransferSupport`); new `AdtWriterAdapterTests.cs` (2 tests) asserts no raw chunk byte logic; `LkAdtWriter.cs` links the contract. Verified: build 0 errors; 2 adapter + 6 byte-equality + 16 stitch tests pass. **Operator commands:** [`operator-commands-2026-12-17.md`](../output/tmp/handoffs/operator-commands-2026-12-17.md) (Epic 320 T011, Epic 321 T004/T005/T011, Epic 322 T012, viewer smoke). **Next:** Epic 323 (harvest path consolidation).
**Epic 322 ADT Writer Consolidation — foundations slice LANDED 2026-12-17 (T002–T004).** [Evidence](../specs/322-epic-adt-writer-consolidation/evidence/foundations-2026-12-17.md). `LkAdtWriter` gained the ADR 319 `RelocateMcnkPositions` hook (moved verbatim from `DevelopmentChunkStitchSupport`, which now delegates) and the byte-preserving mode (`BuildBytePreserving`/`WriteBytePreserving`); new `AdtWriterByteEqualityTests.cs` (6 tests; real-tile case skips when no client dir is configured). Verified: build 0 errors; 6/6 byte-equality tests; 122 archive tests; 16/16 stitch tests. **Next:** T005–T011 adapter migrations (one ADT write path), then T012–T014 operator-owned byte-equality/validate/viewer smoke.
**Epic 322 ADT Writer Consolidation — T001 inventory LANDED 2026-12-17.** [Inventory](../specs/322-epic-adt-writer-consolidation/evidence/writer-inventory.md). 19 writers inventoried (3 base: `LkAdtWriter` 721, `AdtTerrainWriter` 286, `ContiguousRegionWriter` 444; 2 full serializers: `LkAdtWriter` LK v18 + `AlphaWdtWriter` 1,451 alpha; 2 separate-format: `LkWdtWriter`, `WdlWriter`; 4 era converters; 2 brush adapters; 7 development adapters) + 10 additional helpers. Key duplication: MCVT/MCNR in-place patch in `AdtTerrainWriter` and `MuseumPm4MapMerger`; MCNK PosX/PosY relocation in `DevelopmentChunkStitchSupport.RelocateMcnkPositions` (the T002 hook); MCLY/MCAL big-alpha in 5 places; MCNR in 5; MCCV in 6; MH2O in 4; MDDF/MODF in 6. **Next:** T002/T003/T004 (base writer hooks + byte-identical regression scaffold), then T005–T011 adapters.
**Epic 321 Native Client Signal Path — implementation slice LANDED 2026-12-17 (T001–T003, T007–T010).** [Evidence](../specs/321-epic-native-client-signal-path/evidence/implementation-slice-2026-12-17.md). `inspect adt native-paint-dump --client` now covers a whole map (no `--tiles` required) and a comma-separated `--map` list, enumerating tiles from the map WDT (or probing 64×64 slots) with named skip reasons (`missing-adt`/`bad-tile-token`/`parse-error`); new `AdtNativePaintDumpTests.cs` (5 tests, two-run byte-identical). The paint-region matcher (`harvester/v319/paint_regions.py`) reads the native 64×64 PAINT1 donor field when present (`donor_source = "native"`) and falls back to zarr `alpha_256` (`donor_source = "alpha_256"`); `donor_source` is in the ledger schema/summary and the contact sheet; `--donor-paint-dir` added to both CLIs; new native-vs-native test. Verified: build 0 errors; 5/5 dump tests; 122 archive tests; 97 pytest; ruff clean. **Remaining (operator-owned):** T004/T005 whole-corpus dump runs (3.0.1 Northrend 736, 0.5.3 1,214), T006 parse verify, T011 native-vs-native re-run, T012–T014 direct path + viewer smoke. **Next:** Epic 322 (ADT writer consolidation) → 323.
**Epic 320 Archive Layer Consolidation — implementation slice LANDED 2026-12-17 (T002, T004, T006–T010, T012, T014–T017).** [Evidence](../specs/320-epic-archive-layer-consolidation/evidence/consolidation-slice-2026-12-17.md). `MpqArchiveCatalog` is the single MPQ implementation; `NativeMpqService` is a thin wrapper; `AlphaArchiveReader` keeps its public API for the viewer but delegates MPQ parsing to `MpqArchiveCatalog.ReadPerAssetFileFromPath` (new; exact former algorithm); every tool call site (`inspect`, `converter`, `harvest`, `wdl-read`, `wmo-minimap`, `enrich`, `capture`) and `NativeValidationWorldSceneAdapter` route through `IArchiveCatalog`; `IArchiveReader.cs` links the frozen contract. Tests: new `ArchiveByteEqualityTests.cs` (bounded real-client scaffold; skipped — no client root on this machine) + 17 `MpqArchiveCatalog` feature-parity cases (zlib/bzip2/encryption/sector/hash-collision/locale/priority/listfile). Verified: build 0 errors; 122 archive tests pass (was 104); 6/6 `AlphaArchiveReader`; full suite Editor 95/0, Curation 39/0, PM4 454/0, Core 2,432 passed / 25 pre-existing unrelated failures / 1 skipped. **Remaining (operator-owned):** T011 real-client byte-equality run (`WOWVIEWER_CLIENT_ROOT`), T013 viewer smoke. **Next:** Epic 321 (native client signal path) → 322 → 323.
**Data-harvesting cleanup epics 320–323 authored + planned + tasked 2026-12-17 (Spec Kit specify + plan + tasks); Epic 320 first slice LANDED.** [320 Archive Layer Consolidation](../specs/320-epic-archive-layer-consolidation/tasks.md) · [321 Native Client Signal Path](../specs/321-epic-native-client-signal-path/tasks.md) · [322 ADT Writer Consolidation](../specs/322-epic-adt-writer-consolidation/tasks.md) · [323 Harvest Path Consolidation](../specs/323-epic-harvest-path-consolidation/tasks.md). Each has `spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md`, `checklists/requirements.md`, `tasks.md`; registered in `specs/STATUS.md` and `specs/registry.md`. Task counts: 320 = 17 tasks (T001–T017), 321 = 16 (T001–T016), 322 = 18 (T001–T018), 323 = 13 (T001–T013). **Epic 320 first slice (T001/T003/T005) landed 2026-12-17** ([evidence](../specs/320-epic-archive-layer-consolidation/evidence/baseline.md)): `MpqArchiveCatalog` gained `ScanNestedWrapperArchives` (`.mdx.mpq`/`.mdl.mpq`/`.m2.mpq`); `NativeMpqService` is now a thin wrapper over `MpqArchiveCatalog` (no MPQ parsing of its own; `NativeMpqServiceFactory.Create()` returns `MpqArchiveCatalog`; `ListFiles` kept as a compatibility helper); build 0 errors, 104 archive tests pass. All four carry the viewer-safety constraint (no viewer change; byte-equality regression + operator viewer smoke are the gates). Key plan facts: 320 — `MpqArchiveCatalog` is the superset (bzip2, `ReadFileCopiesLowestFirst`, `IArchiveFileSourceResolver`, deterministic ordering); `AlphaArchiveReader` is used by the **viewer** (`MpqDataSource`, `VlmDatasetExporter`, `AlphaEmbeddedAdtReader`) for per-asset MPQ fallback, so its public API is preserved; 321 — widen `adt native-paint-dump --client` to whole maps, matcher fine verification native-vs-native with `donor_source` flag; 322 — base `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter` + 9 thin adapters, byte-identical regression; 323 — D316 → zarr single harvest path, legacy NPZ/stream deprecated, zarr/address contract documented. **Next:** Epic 320 T002/T004 (byte-equality regression + feature-parity test), T006–T010 (route the call sites + `AlphaArchiveReader` wrapper), then 321 → 322 → 323.
**Data-harvesting tooling audit + baseline single path 2026-12-17.** [Report](../docs/audits/data-harvesting-baseline-2026-12-17.md) · [audit JSON](../output/tmp/audit/data-harvesting-audit-2026-12-17.json). Operator: "why can't we just read directly out of the game clients and into an output... audit the fuck out of all the data-harvesting tooling. Figure out the baseline single path for every fucking thing." **Answer: we can and do** — `IArchiveCatalog` (`MpqArchiveCatalog` / `NativeMpqService` / `CascStorage`) reads the client archives, the C# readers comprehend them, the C# writers write them. The stupidity is the detours: **3 MPQ readers** (`MpqArchiveCatalog` 1,416, `NativeMpqService` 740, `AlphaArchiveReader` 488), **5 harvest paths** (NPZ/stream, D316→zarr, PAINT1, chunk/alpha/mcvt/mccv dumps), **the zarr detour** (matching reads downsampled 16×16 `alpha_256`, not native 64×64 MCAL; native paint only 20 donor tiles), **Python re-implementation** (`plainfile.py`/`contracts.py` mirror C#), **19 ADT writers**. Baseline single path: client → `IArchiveCatalog` → era reader → typed model → base writer → output; zarr is a derived coarse index only. Audit counts: module 4,465 · command 487 · gate 1,437 · store 348 · service 67 · dependency 70 · test 797 · gap 3,023. **Next:** consolidate the MPQ readers, dump native 64×64 paint for the whole corpus (operator-owned MPQ read), re-run the paint-region matcher native-vs-native, collapse the ADT writers. No code changed in the audit.
**Spec 319 Amendment A6 LANDED (bounded) 2026-12-17 — paint-region matching (fresh method; A2–A5 demoted to evidence).** [Diagnosis](../specs/319-northrend-prealpha-remix/evidence/fresh-eyes-diagnosis-2026-12-17.md) · [ADR 319 paint-region matching](../docs/architecture/adr-319-paint-region-matching-2026-12-17.md) · [bounded receipt](../specs/319-northrend-prealpha-remix/evidence/paint-region-bounded-2026-12-17.md). Operator: "our current matcher is a pile of shit... look at the data and its structure and come up with a fresh method of patching and matching." Read-only probe: dev paint is sparse (57/466 tiles, 6,926/119,296 chunks, 92 painted-chunk components) and **not** byte-identical to donor paint (exact chunk-signature overlap = 1 generic blanket); A5 canvas MAE matches **absence** (top candidate 15/16 empty chunks); A4 "real cross-build brush pattern" is the generic all-0/all-255 blanket; matcher indexed 20 donor tiles (0.4% of 3.0.1 `alpha_256`; 0.5.3 not dumped); US1 ledger 92% → Azeroth `25_56` generic flat height. New `harvester/v319/paint_regions.py` (painted-region discovery, masked 8×8 descriptor, whole-corpus zarr `alpha_256` coarse index, offset consensus, masked MAE/corr/IoU/density verification) + CLIs `v319_paint_region_match.py` / `v319_paint_region_contact.py` + 11 tests. Bounded run: 466 dev tiles, 153 regions, 18 matched, 113 rows, coarse index 561,097 rows (3.0.1 Northrend + 0.5.3 all maps). **Real large-region matches** (contact sheet visually confirmed): dev `1_0` → 0.5.3 Azeroth `1_0` off (0,0) 36/38 consensus; dev `0_1`/`0_0` → 0.5.3 Azeroth `0_0`/`0_1` off (0,0) 188–198/201; dev `2_0` → 0.5.3 Azeroth `2_0`/`31_49` + 3.0.1 Azeroth `31_49` off (0,0) 242–252/253 (agrees with Spec 318 minimap match). 16 ambiguous 2-chunk generic regions flagged `distinctive=false` (`donor_count` 4–8). pytest 96/96, ruff clean. **Next:** widen the donor corpus (2.0.0 + 3.0.1 all maps), add rarity-weighted scoring, whole-corpus native-paint dump (operator-owned MPQ read), then region-paste plan + C# writer. No map/ADT/writer/training/GPU/viewer proof in this slice.
**Spec 319 Amendment A5 LANDED 2026-12-16 — canvas-based alpha brush pattern matching (replaces A2–A4 identical-chunk grouping).** [Receipt](../specs/319-northrend-prealpha-remix/evidence/canvas-swath-discovery-2026-12-16.md). Operator: "it's literally blank and black tiles with no data" — A2–A4 could only find uniform blankets. New `harvester/v319/canvas_swaths.py` (reuses `native_swaths.py` parser/types unmodified): `assemble_layer_canvas` builds a true (h*64)×(w*64) native canvas (row-interleaved 64×64 chunks, missing layers → zeros, no resize), `canvas_is_informative` rejects uniform and requires graded coverage, `discover_canvas_windows` slides stride-1 with a graded prefix-sum prefilter, `build_donor_canvas_index` indexes exact signatures + coarse perceptual hashes, `query_canvas_window` scores by full-canvas MAE at a constant chunk offset with total-mass and painted-mask-IoU gates (MAE alone rates a faint blob and an opaque speck as similar). CLIs `scripts/v319_canvas_swath_match.py` (parquet + summary) and `scripts/v319_canvas_swath_contact.py` (256×256 dev-vs-donor canvases, per-canvas 99th-percentile contrast stretch because real MCAL alpha is faint 1–35). Bounded run: 466 dev dumps vs 20 wide 3.0.1 Northrend donors → 315,016 windows scanned, 9,752 informative, **11 candidates** (top donors `Northrend_36_28`/`Northrend_44_32` 3 each), contact sheet `output/tmp/v319/canvas-swath-contact.png` visually confirmed to show aligned brush shapes, not blankets. pytest 85/85, ruff clean. **Next:** operator eye-review of the 11 contact rows; bounded follow-up with `--window 2` (128×128) to test whether smaller windows recover more of A4's byte-exact single-chunk hits. No writer, ADT, training or GPU change.
**Spec 319 Amendment A3 LANDED 2026-12-16 — native-resolution MCAL/MCLY swath matching.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/native-swath-discovery-2026-12-16.md). New C# `adt native-paint-dump` writes deterministic `PAINT1` binaries (6-byte magic + int32 tileX/tileY/chunkCount=256; 256 chunks in `chunkY*16+chunkX` order; per chunk int32 layerCount then per layer int32 textureId/flags/alphaMapOffset/effectId + **4096 raw uint8 native 64×64 alpha bytes**), with a bounded `--client/--map/--tiles` MPQ-read mode for donor dumps via `MpqArchiveCatalog`. New `harvester/v319/native_swaths.py`: strict parser, lossless `(texture_id, flags, alpha bytes)` signature, MAE/agreement scoring, 4-connected seed-anchored swath discovery, constant-offset query — no minimap gate, no zarr, no resizing. CLIs `scripts/v319_native_swath_match.py` (parquet + summary, `signal_source` provenance) and `scripts/v319_native_swath_contact.py` (per-layer 64×64 dev-vs-donor + labels). Bounded real run: 466 dev dumps vs 29 native 3.0.1.8303 Northrend donor dumps → **16 swaths, 24 byte-exact candidates (score 1.0, MAE 0)**, top donor `Northrend_40_16` (24 rows), contact sheet `output/tmp/v319/native-swath-contact.png`. **Honest limit:** all 24 candidates are ONE uniform generic paint signature (layer 0 alpha all 0, layer 1 alpha all 255), not fractal brush patterns; tolerance probe (0.05) found 0 candidates. pytest 78/78, ruff clean, tool build 0 errors. **Next:** operator eye-review of the contact sheet; then widen the 3.0.1 donor dump or authorise an amendment relaxing the texture-ID-sequence rule for cross-build brush patterns. No writer change, training, GPU or viewer proof in this slice.
**Spec 319 Amendment A2 first slice LANDED 2026-12-16 — alpha-mask-guided swath matcher (discovery + ledger + contact sheet, NO writer changes).** [Receipt](../specs/319-northrend-prealpha-remix/evidence/swath-discovery-2026-12-16.md). New `harvester/v319/swaths.py`: `load_dev_alpha_grid` (delegates to `chunkledger.load_dev_alpha`), `alpha_key_grid` (reuses `v316.pastes.chunk_alpha_signature` verbatim), `discover_swaths` (4-connected equal-key blocks, empty chunks skipped, documented `key_alias` near-key tolerance), `query_swath` (constant-offset donor-block match against `blocks.parquet`/`instances.parquet`, rarity-weighted deterministic ranking), `minimap_crop_corr` (mean-removed RGB cosine on the swath crop) + dev/donor minimap loaders. CLIs `scripts/v319_swath_match.py` (`swath-ledger.parquet` + `swath-summary.json`) and `scripts/v319_swath_contact.py` (four-panel dev-alpha / donor-alpha / dev-minimap / donor-minimap sheet). Bounded run over all 57 dev alpha tiles: **28 swaths, 10 with atlas candidates, 63 candidate rows, 6 passing `min_corr=0.5`** (all dev `48_24`, a 4-chunk swath); top donor maps Azeroth 5 / Northrend 1; best match dev `48_24` → `3_0_1_8303` Northrend `43_32` offset `(6,0)` corr **0.8813**, with an Azeroth `30_56` ambiguity at corr 0.72–0.83. The 22-chunk generic-alpha swaths all fail the minimap gate. pytest 71/71, ruff clean. **Next:** operator eye-review of `output/tmp/v319/swath-contact.png`; if accepted, wire swath placements into the US2 stitch plan (still no writer change until signed off). No training, GPU, ADT write or viewer proof in this slice.
**Spec 319 US2 (T012–T021) LANDED 2026-12-16 — stitch plan + C# `development-chunk-stitch` + first viewer-loadable `northrend_prealpha` assembly.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/assembly-bounded-2026-12-16.md). Python: `stitch.py` `resolve_chunk` (`score-then-coherence`: agreement at gate → sourced; contested → higher total score unless ≥2 of 4 neighbours' winners share a donor map with a candidate; no rows → `no_candidate`, rejected-only → `below_gate`), `build_stitch_plan` (256 ordered chunk entries; byte-copy fast path when one donor covers 100% of sourced chunks or a Spec 318 verified transfer covers the tile; zero-coverage tiles skipped; coverage report), `scripts/v319_stitch_plan.py` (`--ledger --verdicts --consensus-gate --conflict-policy --out --tiles/--tiles-file --verified-transfers`). C#: `DevelopmentChunkStitchSupport.cs` + `RemixStitchManifest.cs` + `development-chunk-stitch` dispatch — strict plan validation (256 entries, source-or-hole, unknown fields rejected), MPQ byte-copy, per-chunk zarr composition Z-anchored to the dev chunk-dump base with flat holes and `FeatherNeighbourRing` semantics, WDT/WDL synthesis, `manifest.parquet` (per-tile + per-chunk provenance). Bounded real run over the 34-tile seed set (28 Spec 318 verified transfers + 6 Northrend `+7,+19` region tiles): **34/34 byte-copy, 0 chunk-stitch** (seed tiles are blank dev tiles with no matchable signal), `adt validate` 34/34 `FAILED=0`, two-run SHA-256 identical (37 files), manifest 8,738 rows. pytest 63/63, ruff clean, tool build 0 errors, focused dotnet 15/15. **Next:** US3 T022–T024 (ledger diff, gate sweep, operator verdict loop) or operator viewer verdict on `output/exports/northrend-prealpha/`; minimap export deferred.
**Spec 319 US1 (T007–T011) LANDED 2026-12-16 — full chunk ledger + verdict view.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/chunk-ledger-bounded-2026-12-16.md). `chunkledger.py`: `flag_region_consistency` (T008 `inconsistent_region` flag — same-channel scored 4-neighbours, cross-tile when the neighbour tile is in the run; consistent = same rev+map + Manhattan-adjacent donor chunk), `aggregate_verdicts`/`write_verdicts` (T009 `ChunkVerdict` → `chunk-verdicts.parquet`, gate 0.6, deterministic tie-break), `merge_atlases` + `alpha_atlas_dir` (legacy `pastes` mcvt/mcnr + alpha-only `pastes-alpha` — the merge is required: `pastes-alpha` carries no mcvt hashes), CLI `--tiles-file/--alpha-atlas/--consensus-gate/--verdicts-out`, `scripts/v319_verdict_map.py` PNG state map. Full real run over all 271 real-terrain dev tiles (dump source, merged atlases, no seeds — `seeds.json` absent): 208,128 rows, 16,510 scored (all exact); verdicts **15,106 sourced / 702 contested (all ratio 0.5, mcvt-vs-alpha disagreement) / 53,568 hole**; 16,299/16,510 rows flagged `inconsistent_region`; top donors Azeroth@0.5.3 (16,005) and Northrend@3.0.1 (505) — **one donor tile, Azeroth 25_56, absorbs 92% of scored rows** (generic repeating signatures; exact-hash identity alone is weak provenance). pytest 38/38, ruff clean. **Next:** US2 stitch plan (T012+) consumes `chunk-ledger.parquet` + `chunk-verdicts.parquet` and must weigh region coherence against the dominant donor tile; seeds.json authoring would unlock seed-driven shortlists beyond exact hits.
**Spec 319 northrend-prealpha-remix — spec authored 2026-12-16 (branch `319-northrend-prealpha-remix`).** [Spec](../specs/319-northrend-prealpha-remix/spec.md) · [checklist](../specs/319-northrend-prealpha-remix/checklists/requirements.md). Operator directive: piece together the pre-alpha "Northrend Sneak Peek" map (BlizzCon 2003 zone photo attached) from the development map's data + the whole corpus, as a NEW viewer-loadable map — a remix experiment for the tooling. US1 identify (ledger of Northrend-derived dev tiles + corpus matches, full-res verification, region-consistency flags), US2 assemble (`northrend_prealpha` map folder: WDT/WDL/ADTs/minimaps, evidence-derived relative positions, deterministic, named gap policy default = holes), US3 iterate (gate changes → ledger diffs → re-assembly). Assumptions: the BlizzCon photo is conceptual reference only (placement comes from the copied-region offsets); donor terrain from 3.0.1; map name `northrend_prealpha`. **Next:** `speckit-plan` on operator approval.
**Spec 318 T063 verdict + full-res verification fix (2026-12-16).** Operator feedback on the 192-tile transfer: objects missing, some tiles right/some wrong, adjacent-tile inconsistency ("not terrible"). Diagnostics: (1) objects ARE in the transferred ADTs (117 with MDDF = 36,318 doodads, 80 with MODF = 339 WMOs, 63 neither — chunk-walked; the zarr `mddf`/`modf` signals read 0 for all donors, a signal gap) — missing objects in the viewer are a client-asset resolution issue (3.0.1-era WMO/M2 paths must resolve in the viewing client), not a transfer bug; (2) the 32×32 matcher over-matches: 30 donor tiles attract multiple dev tiles with distinct minimaps (bladesedgearena 31_19 ← 20 dev tiles, 32_20 ← 14) — generic-tile false positives; (3) new `v318_t063_fullres_verify.py` recomputes correlation at 256×256: **39/266 pass ≥ 0.95** (bulk 0.74–0.95). Re-transfer with the verified plan: **28/39 transferred** (11 skipped: Azjol_LowerCity ×8, ChamberofAspectsRed ×3 absent from 3.0.1), `adt validate` 28/28. `output/tmp/v318/donor-transfer/run-verified/` is the operator-review candidate; the 192-tile run is superseded for review. **Next:** operator re-check on the 28 verified tiles; optional high-pass/structural verification to separate true stamps from lookalikes; decision on the 74 skips (0.5.3 donor route vs 3.3+ donor source).
**Spec 318 T061 LANDED 2026-12-16 — whole-tile donor terrain transfer from the 3.0.1 builds (operator-corrected donor source).** [Receipt](../specs/318-wdl-refiner-v7/evidence/t061-donor-tile-transfer-2026-12-16.md). Probes: the dev WDL at the blanks does NOT match the donor WDL (80 NaN / 14 flat / 172 shaped — the WDL was never copied); 9/110 comparable tiles have WDL shape-MAE ≈ 0 with offset ≈ 0 (double proof of whole-tile copy in the donor's Z frame) → the faithful transfer is a **byte-exact donor ADT copy, no Z fit**. New `v318_donor_transfer_plan.py` (266 blank rank-1 matches ∩ pairing-fixed, 29 donor maps → `transfer-plan.json`) and C# `development-donor-tile-transfer` (`DevelopmentDonorTileTransferSupport.cs`: multi-root 3.0.1 MPQ read via `NativeMpqService`, byte-copy, provenance CSV with donor SHA-256, copies development.wdt/wdl). Full run: **192/266 transferred**, 74 named skips (30 donor-is-0.5.3-zarr tiles: Azeroth@zarr ×9, Kalimdor@zarr ×19, Kalidar@zarr ×2; 44 donor maps absent from all 3.0.1 builds: Azjol_LowerCity ×30, ChamberofAspectsRed ×12, HallsOfReflection ×2); `adt validate` **192/192 passed**; two-run SHA-256 determinism **192/192 identical**. Outputs `output/tmp/v318/donor-transfer/{transfer-plan.json,run1,run2}`.
**Spec 318 T062 LANDED 2026-12-16 — full 3.3.5 minimap extraction + expanded donor match.** [Receipt](../specs/318-wdl-refiner-v7/evidence/t062-full-minimap-extraction-2026-12-16.md) · [lineage report](../specs/318-wdl-refiner-v7/evidence/minimap-donor-full-report-2026-12-16.md). Extracted minimaps for **all 106 maps** in the 3.3.5 client (`extract-minimap-tiles`; 57 maps with PNGs, 5,286 tiles → `output/tmp/v318/minimaps-335-full/`), re-ran `v318_minimap_donor_match.py` with all 57 donor dirs + 0.5.3 zarr donors: **326 strong matches (corr ≥ 0.8, up to 0.999), 266 BLANK / 60 real-terrain tiles (pairing-fixed ledger; the first report's "112 blank" used the stale `pairing` ledger and was corrected), 14 copied regions** (was 170/85/5). New regions: PVPLordaeron +16,+21 ×3 (corr 0.99); PVPLordaeron +24,+13 ×2 blank; Azjol_LowerCity −13,−9 ×2 blank; DeathKnightStart +7,+1 ×2 (the old Azeroth +7,+1 region split: 49_27/28→Azeroth, 49_29/30→DeathKnightStart); HallsOfReflection +7,+19 ×2. Atlas `output/tmp/v318/atlas-full/` (31 donor atlases). Note: many blank matches are single tiles at scattered offsets (e.g. 57_15..57_17 all → DrakTheronKeep 34_31, corr 0.978) — T061 treats each matched pair individually, not only clustered regions.
**Spec 318 DISCOVERY — development blanks are copied donor tiles, identified by minimap match (2026-12-16, T060, superseded by T062 full-coverage pass)** — [receipt](../specs/318-wdl-refiner-v7/evidence/minimap-donor-discovery-2026-12-16.md) · [lineage report](../specs/318-wdl-refiner-v7/evidence/match-atlas-report-2026-12-16.md) · [handoff](handoff-2026-12-16-spec318-minimap.md). Tile-level minimap match (`v318_minimap_donor_match.py`): development minimaps vs donor minimaps (3.3.5 client PNGs + the 0.5.3 zarr `minimap_rgb` maps via `--zarr-archive/--zarr-rev-ids`), 32×32 RGB normalised correlation, full-resolution degenerate filter. **170 strong matches (corr ≥ 0.8, up to 0.997), 85 of the first-pass matches BLANK tiles, clustered into copied regions with constant offsets**: Northrend +7,+19 ×7 all blank (33_44..36_45); Azeroth@0.5.3 +33,−50 ×5 (61_1..62_2); Azeroth +33,−50 ×3 (63_0..63_2); Azeroth +7,+1 ×4 all blank (49_27..49_30); Azeroth@0.5.3 −7,−29 ×2 (22_28, 27_14). Visual proof: `development_36_43.png` == `Northrend_29_24.png` (same image). Atlas with legend + region annotations: `output/tmp/v318/atlas/development_match_atlas.png` (+ per-donor used atlases); lineage report `specs/318-wdl-refiner-v7/evidence/match-atlas-report-2026-12-16.md` (full 170-match table). The alpha-atlas chunk query (T057) is superseded — the `cc0eb189` "macro piece" was a quantisation artifact.
**Spec 318 DISCOVERY — development blanks are copied donor tiles, identified by minimap match (2026-12-16, T060)** — [receipt](../specs/318-wdl-refiner-v7/evidence/minimap-donor-discovery-2026-12-16.md) · [plan](../specs/318-wdl-refiner-v7/evidence/paste-minimap-plan-2026-12-16.md). Operator directive: "build the correlation between pastes and minimaps then use minmaps to drive terrain pastes." Tile-level minimap match (`v318_minimap_donor_match.py`): development minimaps vs 3.3.5 donor minimaps (Azeroth/Kalimdor/Northrend), 32×32 RGB normalised correlation, full-resolution degenerate filter (the earlier black-to-black and flat-colour matches were artifacts). **105 strong matches (corr ≥ 0.8, up to 0.997), 85 of them BLANK tiles, clustered into 4 copied regions with constant offsets**: Azeroth +33,−50 ×8 (61_1..63_2); Northrend +7,+19 ×7 all blank (33_44..36_45); Azeroth +7,+1 ×4 all blank (49_27..49_30); Azeroth −29,−49 ×2 (2_0, 2_1). Visual proof: `development_36_43.png` == `Northrend_29_24.png` (same image). The earlier alpha-atlas query (T057) is superseded — the `cc0eb189` "macro piece" was a quantisation artifact (gradient 0.15–0.28 vs flat 0.267 collapsed by the 0.25 quantise). **Next:** T061 whole-tile terrain transfer for the matched blanks (donor ADTs from the 3.3.5 client MPQs, C# owns ADT parsing), T062 full 3.3.5 minimap extraction for all maps to find more regions, T063 operator viewer verdict. No training, no depth regeneration, no ADT written yet.
**Spec 318 alpha-mask atlas query LANDED 2026-12-16 (T057)** — [receipt](../specs/318-wdl-refiner-v7/evidence/alpha-query-2026-12-16.md). New C# `inspect adt alpha-dump` (single file + `--input-dir`/`--output-dir`) reads the development `_tex0` MCAL overlay into a 256×256×4 float32 grid; `scripts/v318_alpha_query.py` matches each target chunk's alpha signature to the cross-era alpha atlas and ranks donors; `scripts/v318_alpha_match_contact.py` renders target-vs-donor alpha. Results: 57 development tiles carry overlay alpha (all real-terrain; 276 `_tex0` skipped with no MCAL overlay), 32/57 tiles matched, 4,399/6,885 painted chunks matched (63.9%), 24 donor tiles, 45 macro blocks. Distinctive macro piece `cc0eb189` (39 atlas instances, 4 tiles) spans development tiles 47_24/47_25/48_24/48_25/49_24/49_25 (contiguous 3×2) with blocks up to 87 chunks (10×16), donor 3.0.1 Northrend 22_17/23_17 (40–54% coverage, rarity 0.54–3.46). High-coverage 93–94% matches on 15_34/16_34/17_34 are the common default alpha `4808d265` (76,204 instances). Comparison image `output/tmp/v318/alpha_match_49_25_vs_northrend_22_17.png`. Tool build 0 errors, ruff clean. **Next:** T058 apply donor transfer on the matched tiles (donor height/normals Z-fit to target WDL anchors), then normal refiner for the 271 real-terrain tiles. No training, no depth regeneration, no ADT written, no viewer proof.
**Spec 318 alpha-mask paste atlas LANDED 2026-12-16** — [receipt](../specs/318-wdl-refiner-v7/evidence/alpha-paste-atlas-2026-12-16.md) · [plan](../specs/318-wdl-refiner-v7/evidence/alpha-paste-atlas-plan-2026-12-16.md). `v316/pastes.py` now keys on the 16×16×4 `alpha_256` paint (`--signal alpha`), writes `blocks.parquet` (one row per grown block) and `macro_blocks`/`largest_block_chunks`; `pastes-merge --atlas-dirs` merges explicit per-revision atlases. Built: 0.5.3 Azeroth (685 tiles, 6,915 patterns, 17,934 instances, 821 blocks, 659 macro), 3.0.1 Northrend (736 tiles, 4,634 patterns, 97,128 instances, 4,931 blocks, 2,760 macro), cross-era alpha rosetta (`output/zarr/donor-archive/pastes-alpha/`: 11,514 patterns, 115,062 instances, 5,752 blocks, 3,419 macro). Contact sheet `output/tmp/v318/alpha_macro_contact.png` (top 16 non-full-tile macro blocks). `pytest tests/v316/test_pastes.py` 6/6, ruff clean. **Next:** T057 query the alpha atlas for the development map's blank tiles (match target alpha-mask signature to donor patterns), then donor residual transfer / normal refiner. No training, no depth regeneration.
**NEXT FRESH CHAT — Spec 318 alpha-mask paste route (2026-12-16).** Handoff: [`output/tmp/handoffs/handoff-2026-12-16-alpha-paste.md`](../output/tmp/handoffs/handoff-2026-12-16-alpha-paste.md). Branch `318-wdl-refiner-v7`. Operator rejected the learned minimap→height converter (failed repeatedly: Spec 114/117/121/139/317) and pointed at the deterministic donor-tile tooling already in the codebase. **Deep audit** — [receipt](../specs/318-wdl-refiner-v7/evidence/deterministic-donor-audit-2026-12-16.md) · [ADR 318](../docs/architecture/adr-318-deterministic-donor-2026-12-16.md): Spec 314 `wdl_normal_refiner.py` (0.855 yd Alpha / 1.618 yd Wrath), Spec 314 `wdl_mesh_refiner.py` donor residual transfer (3.36 yd), Spec 315 `DevelopmentSwathReconstructSupport.cs` whole-tile swath paste, `harvester/v316/pastes.py` paste atlas. **Operator reframing**: WDL is unreliable (low-res index only); terrain is made of swaths/"pastes"; index them into a rosetta paste atlas. **Landed**: adapted `v316/pastes.py` to read `height_257`/`normal_xyz` and sample the 145 chunk vertices; built the 0.5.3 Azeroth atlas (685 tiles, 1,620 patterns, 55,604 instances, 1,003 blocks), the 3.0.1 Northrend atlas (736 tiles, 2,854 patterns, 100,811 instances, 4,736 blocks), and merged them into the cross-era rosetta atlas at `output/zarr/donor-archive/pastes/` (4,474 patterns, 156,415 instances, 5,739 blocks); `pytest tests/v316/test_pastes.py` 4/4, ruff clean. **Operator correction (2026-12-16, latest)**: the MCVT+MCNR+MCLY atlas is NOT the assignment — **use the alpha masks as the guidance per chunk**; find donors in the corpus that build up every other chunk, then find the macro things built from many chunks (big works of art, dedicated scene pieces); it is obvious in the alpha mask data. Alpha data probed: `alpha_256` (256,256,4) float32, `mcly_layer_mask` (16,16,4), `mcly_texture_ids` (16,16,4); `output/tmp/v318/alpha_probe.png` shows the paint (roads/rivers/fields/towns); `output/tmp/v318/alpha_paste_probe.png` shows the top alpha-mask blocks. **Next**: build the paste atlas keyed on the alpha mask (not MCVT+MCNR+MCLY), find the donors that build up every other chunk, find the macro scene pieces, render a contact sheet. No training, no depth regeneration.
**Spec 318 fresh route (2026-12-16, superseded by the deterministic donor-tile route above).** Handoff: [`handoff-2026-12-16-spec318-inversion.md`](handoff-2026-12-16-spec318-inversion.md). Branch `318-wdl-refiner-v7`. Operator rejected the deterministic-inversion / clean-light-variant / bounded-residual route and asked for a fresh look at the existing zarr data. **Fresh audit** — [receipt](../specs/318-wdl-refiner-v7/evidence/fresh-route-2026-12-16.md): the 0.5.3 revision is the only paired supervision (1,758 tiles with minimap + height + normals + WDL; **no MCCV**); 3.0.1 has height + normals but no minimap/height_257; the 3.0.1 `development_nonweighted` is 9 blank tiles. Two bugs fixed: (1) the corpus builder accepted blank tiles with all-zero minimaps — now rejects `absent_signal:minimap_rgb`/`height_257` via the `present_*` flags; (2) the model input fed real 0.5.3 normals at training but a flat normal at inference — `IN_CHANNELS` is now 8 (wdl_outer, wdl_inner, minimap RGB, depth, object, liquid), normals dropped. Verified: `pytest tests/v318` 22/22, ruff clean, real-archive check 9 written / 10 absent-minimap / 1 missing-height. **Source policy corrected 2026-12-16** — [note](../specs/318-wdl-refiner-v7/evidence/source-policy-correction-2026-12-16.md): the development map is the **target** (it does not exist in any game build); `original_development` is the base on hand; the zarr archive (game data) fills the gaps; `335-dev` and the Museum are **not** sources. **Route**: learned universal converter (minimap + WDL → height) trained on the 0.5.3 paired supervision, applied to the development map's minimaps + WDL (`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`); 3.0.1 is a donor-residual source; evaluation reference is the 271 real-terrain `original_development` tiles + WDL anchors. Next: operator-owned corpus build + 30M ONNX retrain (T043); no depth regeneration, no training by the agent.
**Spec 318 (WDL→ADT refiner, v7 successor) — source/evidence level landed 2026-12-15 on branch `318-wdl-refiner-v7`.** [Spec](../specs/318-wdl-refiner-v7/spec.md) · [plan](../specs/318-wdl-refiner-v7/plan.md) · [tasks](../specs/318-wdl-refiner-v7/tasks.md) · [bounded proof](../specs/318-wdl-refiner-v7/evidence/bounded-proof-2026-12-15.md). Clean corpus builder, v7-lineage U-Net (residual on WDL fan, anchors exact, Laplacian spike gate), inference NPZ contract, `development-refiner-apply` writer (predicted height is terrain, donor height + MCLY/MCAL/MTEX applied), evaluation gates. Verified: pytest 12/12, ruff clean, tool build 0 errors, focused dotnet 4/4, 5-tile corpus smoke (4 written, 1 named rejection), 1-epoch CPU train smoke. **No real model trained** — operator owns GPU training; no real inference/rebuild/validate proof, no viewer verdict. Depth prior optional; no depth maps regenerated. Next: operator runs `v318_train.py` on the full corpus, then agent runs bounded inference→rebuild→validate→evaluate.
**Spec 317 Amendment A5b landed 2026-12-15** — [receipt](../specs/317-development-map-rebuild/evidence/museum-anchored-2026-12-15.md):
the operator rejected the A5 output as "too excited, bumpy" (the `highpass(8)+blur(2)` filter kept the
1–2 chunk-scale depth noise). The residual is now `highpass(8)` → `DetrendPlane` → `GaussianBlur(12)`
with `HaloCells=48` (passband ~3–4 chunks). Whole corpus 1,337 tiles (264 preserved + 1,073 rebuilt),
`adt validate` 1,337/1,337, determinism 1,337/1,337, all 14 evaluate checks pass; rebuilt group MAE
**0.55 yd** (old 3.89), roughness ratio **1.15** (old 3.49), seams 2.26 yd (Museum 2.20), detail
agreement **0.921** (old 0.663), anchor 0.0000. **Spec 317 Amendment A6 landed 2026-12-15** —
[receipt](../specs/317-development-map-rebuild/evidence/minimap-pm4-wl-merge-2026-12-15.md):
`MinimapMergeService` + `development-merge` merge the A5 terrain with the objects (base + Museum
placements, 75,278 MDDF / 3,366 MODF, dedup, unique IDs re-keyed), the PM4 data (616 `.pm4` copied,
176,284 MPRL / 16,868,832 MPRR, 25 tiles MH2O filled) and the WL* liquid files (70 copied), and verify
the low-res data (WDL 17×17, MPRR 512×512 full coverage on 476/476 tiles, minimap 256×256, MCCV 1,109
tiles). Whole corpus **1,337 tiles, 0 failed**, `adt validate` 1,337/1,337, determinism 1,337/1,337,
all 14 evaluate checks pass. The smooth merged deliverable is
`output/exports/development-rebuild/v317-lk-museum-smooth-merged/`. **Open:** operator viewer verdict
(T042) on the smooth merged output.
**STOP — development reconstruction attempts all rejected 2026-12-14.** Read
[`handoff-2026-12-14-reconstruction-failures.md`](handoff-2026-12-14-reconstruction-failures.md)
first. The operator wants a learned/structured minimap→ADT converter with a WDL prior and donor
residual, not donor copy/paste. No reconstruction output is accepted; do not use any as a base.
**Session handoff:** [`handoff-2026-12-13-spec316-harvest.md`](handoff-2026-12-13-spec316-harvest.md) —
harvest state, **do-not-convert Alpha→LK** directive, AreaID crosswalk, "harvest once" checklist.
Prior handoff: [`handoff-2026-12-12-spec316.md`](handoff-2026-12-12-spec316.md) — MCNK header
regression fix, output cleanup, Spec 316 spec/plan/tasks, all operator directives A1–A3.
**Spec 316 Phase 1+2 landed 2026-12-12** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase1-2-receipt-2026-12-12.md).
**Spec 316 Phase 3 US1 (T011–T014) landed 2026-12-12** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase3-us1-receipt-2026-12-12.md).
**Spec 316 Phase 4 US2 (T017–T021) landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase4-us2-receipt-2026-12-13.md).
**Spec 316 Phase 5 US2b (T022–T025) landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase5-us2b-receipt-2026-12-13.md).
**Spec 316 Phase 6 US3 (T026–T027) landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase6-us3-receipt-2026-12-13.md).
**Spec 316 Phase 7 US4 (T028–T034) landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase7-us4-receipt-2026-12-13.md).
**Spec 316 Phase 8 T037 + Phase 9 landed 2026-12-13** — [T037 receipt](../specs/316-multi-era-donor-harvest/evidence/phase8-us5-partial-receipt-2026-12-13.md) ·
[final audit](../specs/316-multi-era-donor-harvest/evidence/phase9-final-audit-2026-12-13.md).
**Spec 316 T035 MCAL alpha landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase8-us5-mcal-alpha-2026-12-13.md).
**Spec 316 A4–A7 landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a4-a7-2026-12-13.md).
**Spec 316 A8 ragged lanes landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a8-ragged-2026-12-13.md).
**Spec 316 A9 liquid lane landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a9-liquid-2026-12-13.md).
**Spec 316 T036 PM4/MPRR wiring landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-t036-pm4-wiring-2026-12-13.md).
**Spec 316 bounded real 3.3.5 Kalimdor slice landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-real-slice-3_3_5-kalimdor-2026-12-13.md).
**Spec 316 MCCV lane on real Northrend landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-mccv-northrend-2026-12-13.md).
**Spec 316 Alpha 0.5.3 full-signal harvest landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-alpha-0_5_3-2026-12-13.md).
**Spec 316 T047 DBC-resolved metadata lane landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-metadata-lane-2026-12-13.md).
**Spec 316 T048/T049 signal completeness + raw custody + derived lanes landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-signal-completeness-2026-12-13.md).
**Spec 316 A12 signal right-sizing LANDED 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/phase11-a12-signal-rightsizing-2026-12-13.md) · [contract](../specs/316-multi-era-donor-harvest/contracts/signal-requirements.md). 33 required / 6 derived-optional / 26 deferred kinds; `--kinds required` default; coverage four-state; real `minimap_rgb` lane; LK/Cata `normal_xyz` decode + validity masks. `pytest tests/v316` 130/130, solution build 0 errors.
**T054 real-tile proof landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/t054-real-tile-2026-12-13.md): real `Kalimdor_0_0` required-set chain, 1553 written / 0 failed / 10 absent, verify 1553/1553 zero source reads, coverage 26 deferred / 0 required gaps. Fixed silent required-kind gaps in the exporter and BLOB/TABLE absent-frame validation in `stream.py`; Python 142/142, C# `DonorArchive` 24/24, ruff clean. **Next bounded step:** T016 full seven-revision harvest and the artwork lanes, both operator-owned; commands in [quickstart §12](../specs/316-multi-era-donor-harvest/quickstart.md).
**Spec 316 T057 multi-tile transfer landed 2026-12-13** — [receipt](../specs/316-multi-era-donor-harvest/evidence/multi-tile-transfer-2026-12-13.md): `--tiles`/`--out-dir` batch (mutually exclusive with `--tile`/`--out`), fresh 2-tile real 3.3.5 archive, 2/2 valid, 842,648 bytes / 1172 ms = 1.706 tiles/s / 0.686 MB/s, `adt validate` 2/2 `FAILED=0`; C# `DonorArchive` 31/31, Python 142/142. **Next bounded step:** T016 full harvest operator-owned.
**Spec 315 T022/T023/T027 `brush-fill --from-datastore` landed 2026-12-13** — [receipt](../specs/315-donor-brush-matcher/evidence/datastore-fill-2026-12-13.md): `DonorArchiveReader`-backed fill of 126 `absent` cells on two real Kalimdor tiles, all `corpus-fill`, gates pass, 210.00 vs 398.73 chunks/s vs loose-file path; build 0 errors, focused 7/7, Python 142/142. **Next bounded step:** operator G5 viewer proof; MCLY decode and corpus-level S4 replay remain open.
Full pre-consolidation detail: [`archive/2026-12-05-pre-harness-consolidation-active-context.md`](archive/2026-12-05-pre-harness-consolidation-active-context.md).

## Live lanes

- **Spec 317 development map rebuild — plan + tasks + ADR landed · 2026-12-14.**
  **ComfyUI verified live** (`localhost:8199`, ComfyUI 0.48.0, RTX 4070 Ti SUPER, models root
  `J:\fresh\models`): `DepthAnythingV2Preprocessor` (`vitg/vitl/vitb/vits`, default `vitl`,
  `resolution` 512), `SAMLoader`/`SAMDetectorCombined` with `sam3.1\sam3.1_multiplex_fp16.safetensors`,
  and the full image/mask/inpaint node set (`GrowMask`, `ImageBlur`, `ImageCompositeMasked`,
  `VAEEncodeForInpaint`, `InpaintModelConditioning`, `SetLatentNoiseMask`, `KSampler`).
  **Amendment A2 (operator decisions):** the minimaps are the authored record (MAE gate is honest);
  the estimator is **fused** — analytic shape-from-shading normals primary, DepthAnything low-frequency
  prior; the **minimap→17×17 WDL helper ships first** (Phase 2a) before the 257×257 field (Phase 2b);
  mask grow/feather/composite/inpaint run as ComfyUI workflows. Recorded in
  [ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) D9–D11 and
  [research R14](../specs/317-development-map-rebuild/research.md); glossary at
  [`glossary-317-development-rebuild-2026-12-14.md`](../docs/architecture/glossary-317-development-rebuild-2026-12-14.md).
  **Amendment A3 (operator correction):** the output invariant is **full chunk coverage** — every one
  of the 256 chunks per tile is written (`missing_chunks == 0`), pasted **one chunk at a time**; the
  ≥4×4 rule is a **donor-identification** rule (patches whose MCAL/MCLY mask imagery and `detail_class`
  agree), not an output rule. `detail_class` comes from MCAL/MCLY masks, the albedo minimap and MPRR.
  Perimeter blend = last 8 cells toward the neighbour (F4 option B). Recorded in ADR 317 D12–D14,
  research R15, `data-model.md` §7 (`ChunkAssignment`/`DonorPatch`), `contracts/region-plan.md`, plan
  Amendment A3, tasks T023–T028. **Amendment A4 (operator directive):** the local VLM
  (`http://localhost:8090/v1`, `qwen4-35b-a3b-deckard-q4-k-m`) runs **two-stage** prompting (meta-prompt
  → cached, hashed system prompt → structured JSON) for terrain description, object concept prompts,
  detail classification and the visual gate; SAM 3.1 is driven by its **text encoder** in Python using
  those concept prompts (ComfyUI `SAMDetectorCombined` is the recorded fallback); the visual gate is
  `inspect adt render` SSIM/gradient correlation plus a VLM `visual_qa` verdict. Recorded in ADR 317
  D15–D16/F5/F8, research R16, `contracts/objects.md`, plan Amendment A4, tasks T016/T043.
  **No open forks remain.** **T001–T011 landed 2026-12-14** —
  [receipt](../specs/317-development-map-rebuild/evidence/phase1-foundations-2026-12-14.md):
  `harvester.v317` package (`heightio`, `model_identity`, `manifest`, `curation`, `evaluate`, `cli`),
  `scripts/v317_rebuild.py`, 36 pytest tests, C# `RegionPlan`/`ContiguousRegionWriter` surface +
  `development-rebuild` verb, `RegionPlan` 6/6, tool build 0 errors, ruff clean. **T012 pairing landed
  2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/t012-pairing-2026-12-14.md):
  C# `development-tile-inventory` (ADT span + hash + WDL anchors) + Python `pairing.py` ledger
  (`paired`/`minimap_only`/`adt_only`, measured `has_real_terrain`); `pytest tests/v317` 41/41.
  **T013 landed 2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/t013-comfy-wdl-helper-2026-12-14.md):
  `comfy.py` + `workflows/depthanything_v2.json` + `wdl_helper.py` (Phase 2a) + `depth_model.py`
  (Phase 2b fused estimator); `pytest tests/v317` 56/56 and a live ComfyUI depth run
  `(512, 512) float32 0.0 1.0`. **T013b + T014 + T015 landed 2026-12-14** —
  [receipt](../specs/317-development-map-rebuild/evidence/t013b-t014-t015-height-stage-2026-12-14.md):
  `estimate --stage height` writes `height/<x>_<y>.npz` + `height-index.parquet` and refuses a run
  without `wdl-estimate.parquet`; `calibration.py` fits `z = a·d + b` against the 545 WDL anchors with
  a `profile` fallback; `prior.py` does `refine_heightmap` → optional donor residual → exact
  `restore_anchors`. `pytest tests/v317` 71/71, ruff clean. **T016/T017 partial landed 2026-12-14** —
  [receipt](../specs/317-development-map-rebuild/evidence/t016-t017-mask-consumption-2026-12-14.md):
  `objects.py` mask IO + `masked_fraction` + `mask_implausible` gate, `inpaint.py` ComfyUI hook +
  `multiscale_laplacian_inpaint` fallback, and mask consumption in `run_height_stage` (minimap
  inpainted before depth; real `mask_256` written, `masked_fraction` recorded). The inpaint workflow is
  `workflows/qwen_image_2_1_inpaint.json` — **qwen-image-2.1** (`TextEncodeQwenImage21` +
  `QwenImage21Cache` + `ImageCompositeMasked`), not qwen-image-edit. `pytest tests/v317` 87/87, ruff
  clean. **Live smoke 2026-12-14:** qwen-image-2.1 inpaint on a real 256×256 minimap returned
  `path: comfyui` (composite diff inside mask 8.276 vs outside 0.652), and the end-to-end height stage
  ran `ok 1 / failed 0`, `anchor_max_error 0.0`, `height_257 (257,257)` range `-26.32…171.59` yd,
  `calibration_kind anchors`, `masked_fraction 0.25` (`scripts/v317_inpaint_smoke.py`,
  `scripts/v317_height_smoke.py`; artifacts under `output/tmp/`). **T018/T019 landed 2026-12-14** —
  [receipt](../specs/317-development-map-rebuild/evidence/t018-t019-writer-2026-12-14.md): new
  `HeightNpzReader` reads the Python `height_257` NPZ; `ContiguousRegionWriter.WriteTile` byte-copies a
  preserved tile and writes all 256 chunks + bakes MCCV for a rebuilt tile; `development-rebuild`
  gained `--height-dir`. Focused `dotnet test` 10/10, tool build 0 errors; bounded real run
  `0_0: rebuilt chunks=256 missing=0 mccv=True`, `adt validate passed=1 FAILED=0` (256 MCNK).
  **T020 landed 2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/t020-manifest-2026-12-14.md):
  `development-rebuild` copies `development.wdt`/`development.wdl` and writes `run.json` +
  `manifest.parquet` (contract §3 columns); focused `dotnet test` 14/14, tool build 0 errors; real
  output has all five files and the manifest reads back `rows 1`, `action=rebuilt`,
  `chunks_written=256`, `mccv=True`. Curation/mask columns are defaults (`accepted`/`unavailable`)
  until those ledgers are wired. **T021/T022 landed 2026-12-14** —
  [receipt](../specs/317-development-map-rebuild/evidence/us1-bounded-2026-12-14.md): US1 tests across
  the slices (`pytest tests/v317` 87/87, focused `dotnet test` 14/14); bounded real pipeline on a real
  tile: `pair` 2/2 → WDL `mae_mean 15.17 yd` → height `ok 2 / anchor_max_error 0.0` → `curate` 2
  accepted → `development-rebuild` `0_0: rebuilt chunks=256 mccv=True` → `adt validate passed=1
  FAILED=0`; preserved run `adt_sha256 == base_sha256`. The minimap is synthesized, so the `0_0` MAE
  (24.77 yd) is not a real-tile accuracy claim; the blank-tile case is unit-proven. **T023/T024 landed
  2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/us2-detail-regions-2026-12-14.md):
  `detail.py` (shadow-stripped minimap + optional MCAL/MCLY/MPRR evidence → per-chunk `detail_class`
  0–3, `detail.parquet`, `detail` verb) and `regions.py` (4-connected ≥4×4 donor-patch discovery,
  full 256-chunk assignment, per-chunk Z fit, `assignments.parquet` + `patches.parquet` +
  `region-plan.json`, `plan-regions` verb). **T025/T026 landed 2026-12-14** —
  [receipt](../specs/317-development-map-rebuild/evidence/us2-writer-blend-gates-2026-12-14.md):
  `ContiguousRegionWriter` now builds a per-chunk lattice (donor 17×17 paste with D4 transform + Z fit)
  and applies the last-8-cell perimeter blend before the proven MCVT/MCNR writer; `evaluate.py` gained
  `evaluate_region_plan` (coverage, patch extent, detail agreement) wired into the `evaluate` verb.
  `pytest tests/v317` 111/111, focused `dotnet test` 13/13, tool build 0 errors, ruff clean. **T028 +
  US3 (T029–T033) landed 2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/us2-us3-bounded-2026-12-14.md):
  bounded real pipeline on a real LK base + a synthetic self-donor ledger (223 donor / 33 estimate
  chunks, 2 patches): `chunks=256 missing=0 mccv=True`, `adt validate FAILED=0`, two-run SHA-256
  identical, all 10 evaluate checks pass; `curate_donors` + `curate-donors` verb, `_check_no_silent_drop`,
  and the C# manifest now writes `missing_chunks`/`donor_chunks`/`estimate_chunks`/`prior_chunks`.
  `pytest tests/v317` 115/115, ruff clean, tool + test builds 0 errors. **Polish (T038–T041, T043)
  landed 2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/polish-2026-12-14.md):
  determinism now compares the full manifest row signature; the quickstart §1/§4/§5/§6/§7 is corrected
  to the actual CLI; the frozen check is clean (no reader/writer diff, max file 501 lines, no
  machine-local paths); the visual gate (`ssim`/`gradient_correlation`/`visual_gate`/`evaluate_visual`)
  is wired into `evaluate --render-dir/--minimap-dir/--vlm-verdicts`. **Whole-corpus real-data pipeline
  + valid-LK fix 2026-12-14** — [receipt](../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md):
  base is the real **`test_data/original_development/World/Maps/development`** map (466 root ADTs +
  `_tex0`/`_obj0` split siblings, 1,496 tiles with WDL, 271 real terrain), 2,132 real minimaps from the
  3.3.5 client MPQ, real pairing (362 paired + 1,770 minimap-only), live ComfyUI depth (1,496 tiles,
  1,489 ok / 7 failed, WDL MAE 33.24 yd mean / 355.58 max), real height (`anchor_max_error 0.0`,
  1,489 ok), curation 1,444 accepted / 45 rejected, detail 2,132 tiles, real archive donor
  (`0_5_3_3368/Azeroth/0_0`), plan 1,444 tiles / 72,348 donor / 227,940 estimate / 69,376 preserved /
  6 patches, rebuild **1,444 tiles (271 preserved + 1,173 rebuilt, 0 failures)**.
  **`WriteTile` now normalises a Cataclysm split base to a monolithic LK v18 ADT before patching**
  (`CataclysmSplitToLkConverter` → `LkAdtWriter`, `HasHeaderlessMcnk` guard for headerless `_tex0`
  MCNKs, no split siblings emitted), so **1,444/1,444 outputs are valid LK ADTs (`MCIN`) with 0
  siblings**; `adt validate files=1444 passed=1444 FAILED=0`, all 10 evaluate checks pass, two-run
  determinism 1,444/1,444 identical. `pytest tests/v317` 122/122, ruff clean, focused `dotnet test`
  28/28. **Remaining:** T042 (viewer acceptance, operator-owned) and US4 (T034–T037 brush library +
  visual minimap model, P3). The WDL MAE (33.24 yd) is far above the 8 yd SC-003 threshold — a real
  measurement, not a pass. No viewer proof.
  [Plan](../specs/317-development-map-rebuild/plan.md) · [research](../specs/317-development-map-rebuild/research.md) ·
  [data-model](../specs/317-development-map-rebuild/data-model.md) · [contracts](../specs/317-development-map-rebuild/contracts/) ·
  [quickstart](../specs/317-development-map-rebuild/quickstart.md) ·
  [tasks](../specs/317-development-map-rebuild/tasks.md) T001–T042. The rejected copy/paste lanes are
  not extended. Design: DepthAnything-v2 **metric** checkpoint → 257×257 height, per-tile affine
  calibration against the 545 WDL anchors, WDL prior (`refine_heightmap`) + optional donor residual
  (`donor_residual`/`compose_transfer`) + exact anchor restore; v50/v60 curation wrapper with named
  reasons; contiguous ≥4×4-chunk region planner + new `ContiguousRegionWriter` (whole-region write,
  Coons seam feather, byte-preserved non-written chunks); MCCV bake at `Full` brightness; manifest +
  two-run determinism gate. **Amendment A1 (operator directive):** SAM 3.1 segments objects obscuring
  the ground, masks them out of the depth fit, and emits a basic object detector (instance list).
  Recorded tension: v50 `direct_geometry_model` forbids DepthAnything-family; the exception is scoped
  to `harvester.v317` and not applied to the v50 guard. **Next bounded step:** US1 setup + foundational
  (T001–T011), then pairing on real minimaps (T012). No code written yet; no runtime/visual claim.

- **Spec 315 donor brush writer — neighbour feather + donor texturing · 2026-12-14.**
  [Receipt](../specs/315-donor-brush-matcher/evidence/neighbour-feather-and-texture-2026-12-14.md).
  Root cause of the "chunk spike" output: `DonorBrushTransfer` writes each chunk into the shared
  257×257 lattice, so a written chunk's perimeter is also its eight neighbours' perimeter, and
  `PatchTileTerrainFromHeight257` rewrote each neighbour with the donor edge + base interior.
  `FeatherNeighbourRing` now keeps written chunks fixed and rebuilds each non-written ring chunk's
  interior as a Coons patch (shared edge = donor, far edge = base, no cascade). New
  [`DonorBrushTextureTransfer`](../src/core/WowViewer.Core.IO/Maps/DonorBrushTextureTransfer.cs)
  rebuilds written chunks with the donor's MCLY/MCAL/MTEX (the terrain writer preserves non-mesh
  bytes, so written chunks were keeping the base's absent textures and rendering gray); wired into
  `brush-apply --from-datastore` and `brush-fill --from-datastore`. Verified: focused `DonorBrush`
  45/45, tool build 0 errors, full solution build 0 errors. Bounded real run on `0_0,1_0`
  (rev `01M9QRGXMW9T126DWCSXC910ZB`): 12 written / 12 textured / 15 edge conflicts, validate 2/2,
  `newInnerZero=0`, `spikeTiles=0`, determinism 4/4; output ADTs 304 KB → 392 KB. **Open:** operator
  viewer proof.

- **Spec 316 A12 signal right-sizing — LANDED at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase11-a12-signal-rightsizing-2026-12-13.md) ·
  [contract](../specs/316-multi-era-donor-harvest/contracts/signal-requirements.md).
  The v50/v60 catalogs were built for large-corpus ML training; the current donor-tile
  restoration work consumes far less. Binding split implemented in `contracts.py`:
  **33 required**, **6 derived-optional**, **26 deferred** (single authority, import-time
  disjointness guard). `coverage.py` reports `present` / `recorded-absent` / `deferred` /
  `derived-optional` / `not-harvested`; only a required kind with no rows is a gap.
  Exporter default is `--kinds required` with `raw_adt` on and whole-WDT custody opt-in;
  summary carries `kind_set` + sorted `kinds`. Real authored-minimap lane reads the client
  BLP via `BlpRgbReader` into `minimap_rgb` (missing/undecodable recorded absent), with a
  `minimap-real` CLI verb for decoded RGB import. LK/Cata MCNR now decodes into `normal_xyz`
  with `normal_mask`/`mcnr_mask_257` validity masks. Verified: `pytest tests/v316` 130/130,
  focused C# 3/3, solution build 0 errors. **Open:** T054 operator real-tile proof;
  real authored BLPs absent from synthetic fixtures (recorded `minimap_blp_missing`).

- **Spec 316 T048/T049 signal completeness + raw custody + derived lanes — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-signal-completeness-2026-12-13.md).
  Closed the handoff §4 gaps: `mfbo_flight_bounds` (grid `(2,3,3)`), `mcrf` (256 variable
  rows), `liquid_instances` (multi-layer MH2O/MCLQ rows), `pm4_mprr`/`pm4_mprl` (24/4-byte
  rows from the client `.pm4`), and opt-in `raw_adt`/`raw_wdl`/`raw_wdt` blob custody
  (`raw/<map>/<kind>/`). New derived lanes: [`object_masks.py`](../data-harvester/src/harvester/v316/object_masks.py)
  (`mddf_mask`/`modf_mask`/`object_mask` 257×257) and [`tilesets.py`](../data-harvester/src/harvester/v316/tilesets.py)
  (`mcly_tileset_ids` via `metadata/<build>/tileset_map.parquet`, fail-closed
  `tileset_map_missing`). CLI gained `object-masks`, `tileset-ids`. Verified: tool build
  0 errors; `pytest tests/v316` 125/125; ruff clean; synthetic loose-root e2e
  **1294 written / 0 failed / 262 absent**, `verify --no-source-reads` 1294/1294,
  `object-masks` 26 cells, raw custody 1 written + verify ok (189,737-byte blob).
  **Open:** PM4/liquid rows are 0 on the synthetic tile (no `.pm4`/MH2O) and recorded
  absent, not fabricated; real-client tiles operator-owned. **Finding:** `LkAdtReader`
  reads MCRF at the payload while `LkAdtWriter` records the FourCC position — frozen
  code, recorded in the receipt, not changed.

- **Spec 316 T047 DBC-resolved metadata lane — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-metadata-lane-2026-12-13.md).
  New [`metadata.py`](../data-harvester/src/harvester/v316/metadata.py) writes
  `metadata/<build>/area_names.parquet` + `map_names.parquet` from the archive's own
  `dbc/<build>/*.parquet`, builds the cross-era AreaID mapping as a **derived, labelled**
  table (`derived/area_crosswalk/<src>__<dst>.parquet` with `match_kind`/`confidence`/
  `candidate_count`; unmatched recorded as `-1`, never guessed), and resolves a tile's
  `area_id_16` to names. `dbc.py` gained an additive `map_id` column (AreaTable
  ContinentID). CLI gained `names`, `area-crosswalk`, `area-resolve`. This replaces the
  2012-era `area_crosswalk.csv` dependency (handoff §3). Verified: `pytest tests/v316`
  120/120 (114 + 6 new), ruff clean; CLI smoke on a synthetic two-build archive produced
  `exact_name 2 / normalized_name 1`, `ambiguous 1`, `unmatched 0`. **Open:** real-client
  DBC coverage per build is operator-owned (`dbc` must run first); `mcly_tileset_ids`
  still needs the C# DBC loader (3.3.5 `TextureFileData` is a DB2).

- **Spec 316 Alpha 0.5.3 full-signal harvest — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-alpha-0_5_3-2026-12-13.md).
  0.5.3 stores tiles inside the WDT, so the exporter now enumerates the WDT MAIN table
  instead of probing loose ADTs. Alpha now emits the full set: `height_257`, `normal_xyz`,
  `shadow_mask`, `mcnk_flags_16`, `hole_mask_16`, `area_id_16`, `wdt_flags`,
  `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`, `mtex_texture_paths`, `mmdx`,
  `mwmo`, `mddf`, `modf`, `liquid_present/height/type`, `wdl_*`. LK also emits
  `mcly_layer_mask`. `--kinds all` now means all supported kinds (raw custody is opt-in;
  an alpha WDT is ~750 MB). Alpha MCLQ `float.MaxValue` sentinels are sanitized.
  Verified: `Azeroth_0_0`/`Azeroth_1_0` → 1570 frames → **1570 written / 0 failed / 0
  absent / no unavailable signals**, `verify --no-source-reads` 1570/1570; `pytest
  tests/v316` 114/114; solution build 0 errors. **Open:** alpha→LK transfer
  (`AlphaToLkConverter` lane) not exercised; minimap/texture artwork lanes not run on
  this slice; full harvest operator-owned.

- **Spec 316 MCCV lane on real Northrend — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-mccv-northrend-2026-12-13.md).
  MCCV was never harvested: `mccv_rgb` was absent from the exporter. `BuildMccv257` now
  writes the 257×257 grid; `Northrend_20_20` transfers with `mccv=true`, `mcal=true`,
  `placements=true` (757 MDDF / 1 MODF), 2,696,839 bytes, `adt validate` 1/1, A2 gate
  1548/1548. The alpha grid resolution was fixed (256×256 tile grid, 16×16 per chunk,
  down/up-sampled 4×). **MCSH is dropped from the default harvest** (operator directive:
  not a signal we use). Verified: `pytest tests/v316` 114/114, solution build 0 errors,
  focused C# 10/10. **Open:** `mccv_rgb` per-kind reporting is coarser than per-tile
  presence; no live viewer proof.

- **Spec 316 T036 PM4/MPRR wiring — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-t036-pm4-wiring-2026-12-13.md).
  `donor-archive-transfer --pm4 <dir>` falls back to `Pm4AdtTerrainExporter` when the archive
  has no `mcvt`, overlays the archive's non-terrain signals, and emits a `pm4` provenance
  block + sidecar; `pm4-provenance --from-transfer` records it in
  `pm4/<build>/provenance.parquet`. Two transfer defects fixed en route: the `base_height`
  signal (MCNK `+0x70`) is now carried, and
  [`DonorArchiveReader.ReadChunkSignal`](../src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs)
  slices one chunk out of the whole-tile Zarr chunk. En route fixes: ragged frames now
  ingest through the stream, liquid heights are finite, missing MCNR falls back to the
  neutral up-normal. Verified: `pytest tests/v316` 111/111, solution build 0 errors,
  focused C# 62/62; PM4-sourced tile `0_0` valid (308,372 bytes, 256 chunks) with a
  provenance row; archive tile `0_1` preserves base heights `0/3/6` and distinct chunk
  heights. **Independent audit passed:** PM4 terrain byte-identical to the exporter
  output, archive terrain byte-identical to the archive arrays, provenance row ==
  sidecar == PM4 digest. **A2 gate passed:** 3092 written / 0 failed / 518
  absent-with-reason, `verify --no-source-reads` `ok:true`. **Open:** the
  MCCV/MCLY/MCAL/placement lanes are carried but not yet gate-proven on a textured tile
  (real harvested tile, operator-owned); real-archive CLI parity and live viewer proof
  operator-owned.

- **Spec 316 A9 liquid lane — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a9-liquid-2026-12-13.md).
  `liquid_present`, `liquid_height`, `liquid_type_256` are emitted per chunk (81 cells) from
  MH2O/MCLQ; `donor-archive-transfer` rebuilds `AdtLiquidChunk`. Verified: solution build 0
  errors; `LkAdt` + `DonorArchiveReader` 29/29; `pytest tests/v316` 108/108. **Open:**
  multi-layer liquid is flattened to one full-chunk layer; `liquid_instances` remains unwritten;
  real-archive CLI parity is operator-owned.

- **Spec 316 A8 ragged lanes — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a8-ragged-2026-12-13.md).
  `mddf`, `modf`, `mmdx`, `mwmo`, `mtex_texture_paths` are written as per-tile plain files
  (`row_count`/`row_bytes` header) with a presence grid; `verify_archive` reads them;
  [`DonorArchiveReader.ReadRagged`](../src/core/WowViewer.Core.IO/Maps/DonorArchiveReader.cs)
  and `donor-archive-transfer` carry MTEX names, model names and placements into the rebuilt
  ADT. Verified: `pytest tests/v316` 108/108, ruff clean, solution build 0 errors,
  `DonorArchiveReader` 4/4. **Open:** real-archive CLI parity (operator), `liquid_instances`
  and `pm4_*` ragged writers.

- **Spec 316 A4–A7 — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a4-a7-2026-12-13.md).
  A4: `area_id_16` + `wdt_flags` signal kinds, emitted by the exporter for LK and alpha.
  A5: `development_3_3_5` self-donor registry entry for the loose `original_development`
  corpus. A6: [`pastes.py`](../data-harvester/src/harvester/v316/pastes.py) groups
  MCVT+MCNR+MCLY chunk patterns and grows 4-connected paste blocks; CLI `pastes`. A7:
  [`minimap_atlas.py`](../data-harvester/src/harvester/v316/minimap_atlas.py) groups tiles
  into `tileset_id` signatures; CLI `minimap-atlas`. Verified: `pytest tests/v316` 107/107,
  ruff clean, solution build 0 errors, `LkAdt` 25/25. **Open:** exact-match paste detection
  (no tolerance/embedding merge yet), DBC tileset naming, operator long runs.

- **Spec 316 T035 MCAL alpha — COMPLETE at source/evidence level · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase8-us5-mcal-alpha-2026-12-13.md).
  New [`LkAdtAlphaEncoder.cs`](../src/core/WowViewer.Core.IO/Maps/LkAdtAlphaEncoder.cs) slices
  the tile `alpha_256` grid into 64×64 big-alpha blocks with MCLY `0x100` + cumulative offsets;
  the LK exporter now emits `alpha_256` (decoded via `AdtMcalDecoder`), and
  `donor-archive-transfer` writes MCAL. Verified: solution build 0 errors; focused tests 7/7
  (`LkAdtAlphaEncoder` 4 + `DonorArchiveReader` 3). **Open:** T035 ragged lanes
  (`mddf`/`modf`/`mtex_texture_paths`) and T036 PM4/MPRR archive wiring; real-archive CLI
  parity is operator-owned.

- **Spec 316 Phase 8 T037 + Phase 9 — COMPLETE · 2026-12-13.**
  [T037 receipt](../specs/316-multi-era-donor-harvest/evidence/phase8-us5-partial-receipt-2026-12-13.md) ·
  [final audit](../specs/316-multi-era-donor-harvest/evidence/phase9-final-audit-2026-12-13.md).
  New [`completeness.py`](../data-harvester/src/harvester/v316/completeness.py) audits terrain/MCCV/
  textures/placements and names missing groups; CLI `completeness`. Operator runbook at
  [`docs/donor-archive-runbook.md`](../docs/donor-archive-runbook.md). Final audit: 33 `[x]` tasks
  with 33 receipt links, 0 C# TensorStore references, FR01–FR10 + A1/A2/A3 traceable. Verified:
  `pytest tests/v316` 97/97, ruff clean, solution + tool builds succeeded. **Open:** T035/T036
  (C# archive reader + transfer/PM4 wiring), T015/T016/T024 and real-client proof operator-owned.

- **Spec 316 Phase 7 US4 (T028–T034) — COMPLETE · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase7-us4-receipt-2026-12-13.md).
  New [`coverage.py`](../data-harvester/src/harvester/v316/coverage.py) (FR07 baseline + present/
  recorded-absent/not-harvested report), [`dbc.py`](../data-harvester/src/harvester/v316/dbc.py)
  (WDBC → `dbc/<build>/<table>.parquet`), [`textures.py`](../data-harvester/src/harvester/v316/textures.py)
  (content-addressed PNG + measured `has_alpha`), [`minimaps.py`](../data-harvester/src/harvester/v316/minimaps.py)
  (hillshade synthesis in the labeled derived layer), [`control.py`](../data-harvester/src/harvester/v316/control.py)
  (labeled control corpus), [`masks.py`](../data-harvester/src/harvester/v316/masks.py) (object/liquid
  mask rasterizers); CLI gained `coverage`, `dbc`, `texture`, `minimap`, `control`. Verified:
  `pytest tests/v316` 95/95, ruff clean; coverage report 58 baseline kinds (3 present, 55
  not-harvested, 0 silent); control corpus 4 entries. **Next:** Phase 8 US5 (T035–T037).

- **Spec 316 Phase 5 US2b (T022–T025) — COMPLETE · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase5-us2b-receipt-2026-12-13.md).
  [`embed.py`](../data-harvester/src/harvester/v316/embed.py) implements the Zarr v3 vector
  index + `index.parquet` + `meta.json`, L2-normalized exact brute-force search, and a
  `benchmark` gate; [`addressing.py`](../data-harvester/src/harvester/v316/addressing.py) runs
  the embedding stage without suppressing exact matches; the CLI gained `embed` and
  `query --similar-to`; [`v316_finetune_embedding.py`](../data-harvester/scripts/v316_finetune_embedding.py)
  prepares the operator-owned unsloth lane. Verified: `pytest tests/v316` 83/83, ruff clean;
  CLI built a 2-row index and returned suggestions with `authority:"suggestion"` while the
  exact address stayed first; p95 gate test < 1 s and cold-restart identical. **Next:** Phase 6
  US3 (T026–T027); T024 remains operator-owned GPU.

- **Spec 316 Phase 4 US2 (T017–T021) — COMPLETE · 2026-12-13.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase4-us2-receipt-2026-12-13.md).
  [`correlate.py`](../data-harvester/src/harvester/v316/correlate.py) now implements the three
  stages: D4 transforms + MCVT→17×17 grid + Z-scale fit, WDL/minimap signatures and candidate
  generation, per-chunk verification with AreaID/flag evidence, and PasteBlock aggregation that
  splits on transform/scale mismatch (315 A1). [`addressing.py`](../data-harvester/src/harvester/v316/addressing.py)
  gained the single request object (`query`), and the CLI gained real `correlate`,
  `correlate-query` and `query` verbs. Verified: `pytest tests/v316` 76/76, ruff clean; CLI run
  on a two-map synthetic archive: 1 candidate → 256 chunk matches → 1 block (`transform_id=0`,
  `z_scale=1.0`, `coverage=1.0`, `provenance=exact`); `correlate-query` and `query` returned the
  expected rows. **Next:** Phase 5 US2b (T022–T025); T024 remains operator-owned GPU.

- **Spec 316 Phase 3 US1 (T011–T014) — COMPLETE · 2026-12-12.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase3-us1-receipt-2026-12-12.md).
  New [`inventory.py`](../data-harvester/src/harvester/v316/inventory.py) (loose-root map/WDT/ADT/WDL/
  minimap/PM4 inventory with absent-with-reason rows and Parquet ledger); [`store.py`](../data-harvester/src/harvester/v316/store.py)
  now writes `manifest/sources.parquet`, `tiles.parquet`, `chunks.parquet` and
  `verification-report.json/.parquet`, and resume reconstructs rows/counters; [`verify.py`](../data-harvester/src/harvester/v316/verify.py)
  gained `summarize_verification`. New C# [`DonorArchiveExportSupport.cs`](../tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs)
  (`donor-archive-export`, registered in [`Program.cs`](../tools/inspect/WowViewer.Tool.Inspect/Program.cs))
  decodes LK/Cata via `LkAdtReader`, alpha via `AlphaWdtReader`, WDL via `WdlSummaryReader`, and
  writes `D316` frames. Verified: `pytest tests/v316` 65/65, ruff clean, tool build succeeded;
  end-to-end on a synthetic loose root: exporter 771 frames (256 mcvt + 256 mcnr + 256 mcsh + 3
  tile-level), store wrote 259 / recorded 512 absent with named reasons, `verify --no-source-reads`
  259/259. **Next:** Phase 4 US2 (T017–T021); T015/T016 remain operator-owned.

- **Spec 316 Phase 1 + Phase 2 (T001–T010) — COMPLETE · 2026-12-12.**
  [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase1-2-receipt-2026-12-12.md).
  New `data-harvester/src/harvester/v316/` package: [`contracts.py`](../data-harvester/src/harvester/v316/contracts.py)
  (seven-revision registry, FR07 signal registry, dense shapes), [`stream.py`](../data-harvester/src/harvester/v316/stream.py)
  (`donor-stream-v1`), [`store.py`](../data-harvester/src/harvester/v316/store.py) (TensorStore Zarr v3
  writer, staging/finalize, `catalog.parquet` + `revisions.parquet`, resume), [`verify.py`](../data-harvester/src/harvester/v316/verify.py)
  (A2 gate + `verify_archive`), [`addressing.py`](../data-harvester/src/harvester/v316/addressing.py)
  (grammar, O(1) index, `fetch`), [`plainfile.py`](../data-harvester/src/harvester/v316/plainfile.py)
  (dependency-free Zarr v3 reader), `correlate.py`/`embed.py` stubs. CLI
  [`v316_dataset.py`](../data-harvester/scripts/v316_dataset.py) (build/finalize/verify/fetch/
  correlate/embed/query, dry-run default). C# [`DonorArchiveAddress.cs`](../src/core/WowViewer.Core.IO/Maps/DonorArchiveAddress.cs)
  + 14 tests. `tensorstore==0.1.87` added to the manifest (v60 already imported it).
  Verified: `pytest tests/v316` 58/58, ruff clean, `dotnet build WowViewer.slnx` succeeded,
  `DonorArchiveAddress` 14/14. T010 gate on a synthetic LK tile: 257 objects written/finalized,
  `fetch` byte-identical, `verify --no-source-reads` 257/257, corrupted denormal fixture rejected
  with `plausibility.denormal`, resume skipped 10/257. Deviations recorded in the receipt
  (per-object `catalog.parquet` + `revisions.parquet`; additive `absent_reason`/metadata columns;
  additive optional header fields; MCVT↔WDL corner rule; later-phase forms fail closed).
  **Next:** Phase 3 US1 (T011–T016); T015/T016 remain operator-owned.

- **PM4 Terrain Weak-Signal Z-Band Amplifier (`±2.778` / `5.333` / `5.4`) · 2026-12-12.**
  Added opt-in GPU vertex Z amplification & live tile band telemetry on the PM4 terrain overlay
  (experiment apparatus for the unproven scaled floor-band hypothesis; zero `WorldScene`/`ViewerApp`
  members added): [`Pm4TerrainWeakSignalAmplifier.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainWeakSignalAmplifier.cs),
  [`Pm4TerrainTileMesh.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainTileMesh.cs),
  [`Pm4TerrainOverlayService.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayService.cs),
  [`Pm4TerrainOverlayRenderer.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayRenderer.cs),
  [`Pm4OverlayMeshRenderer.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs),
  and [`Pm4TerrainWeakSignalPanel.cs`](../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4TerrainWeakSignalPanel.cs)
  (wired into [`Pm4WorkbenchSidebarService.cs`](../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4WorkbenchSidebarService.cs)).
  Supports `TileMinZ` (floor anchor), `SeaLevelZero`, `LiquidMedianZ`, and `ManualZ` anchors;
  centered vs. above-floor band presets (`±2.778` = `5.556` yd, `5.333` yd, `5.400` yd); C0-continuous
  piecewise / isolated / whole-tile scaling (`1x`–`512x` with `33.334x`/`100x`/`192x`); band
  footprint highlight/masking; MPRL pin sync; and per-tile in-band vertex/MPRL counts.
  Verified: `WoWViewer.csproj` & `WowViewer.Core.Tests.csproj` build (`0` errors with
  `-p:SkipUiReferenceCheck=true`); focused tests `13/13`, full `FullyQualifiedName~Pm4` `86/86` pass.
  **Operator proof owed:** inspect real PM4/ADT floor tiles in the viewer using **PM4 Tools → PM4 Terrain Weak-Signal Amplifier**.

- **PM4 Object Identity, UI Cleanup, and MPRR/MSUR Leaf-Class Tree · 2026-12-12.**
  Updated PM4 UI semantics and inspection to align with Titi's PM4 spec and local Spec 279/304
  receipts: added [`Pm4SemanticLabels.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Pm4SemanticLabels.cs),
  [`Pm4ObjectIdentityBuilder.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4ObjectIdentityBuilder.cs),
  and [`Pm4HierarchyTreeService.cs`](../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4HierarchyTreeService.cs);
  updated [`InspectorPayloadsService.cs`](../src/viewer/WoWViewer/Workbench/Services/InspectorPayloads/InspectorPayloadsService.cs),
  [`Pm4WorkbenchService.cs`](../src/viewer/WoWViewer/Workbench/Services/Pm4Workbench/Pm4WorkbenchService.cs),
  [`Pm4WorkbenchSidebarService.cs`](../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4WorkbenchSidebarService.cs),
  and 6-type MPRR terrain overlay rendering (`Pm4TerrainTileMesh.cs`, `Pm4TerrainOverlayRenderer.cs`,
  `Pm4TerrainOverlayService.cs`). Deleted obsolete `Pm4GeneratedPlacements.cs`, placement Z markers,
  and PM4 centroid pins (keeping Spec 295 shape-match centroid calibration intact).
  Verified: `WoWViewer.csproj` and `WowViewer.Core.Tests.csproj` build cleanly (`0` errors with
  `-p:SkipUiReferenceCheck=true`; sandboxed `VerifyUiReference` hits PowerShell OneDrive config warning);
  unit tests pass (`Pm4IdentityAndLeafTree|Mprr` 10/10, `FullyQualifiedName~Pm4` 83/83).
  **Operator proof owed:** open viewer on a PM4/ADT tile (e.g. `00_00`) to visually verify the
  Context Panel PM4 Identity card, 6-color MPRR terrain overlay + leaf highlighting, and UI layout.

- **315 MCNK header layout revert (fixes the de622cf3 regression) · 2026-12-12.**
  [Ground-truth evidence](../specs/315-donor-brush-matcher/evidence/mcnk-header-layout-ground-truth-2026-12-12.md).
  `de622cf3`'s "standard LK layout" rewrite (posZ 0x64) was a misdiagnosis: byte dumps of a real
  3.3.5 retail ADT (DeadminesInstance_30_30, H:\CLIENTS\WoW335) and a 3.0.1 beta donor
  (Azeroth_26_50) prove posX@0x68 = exactly (32−tileY)·533.33, posY@0x6C = exactly
  (32−tileX)·533.33, **posZ/base height@0x70**, size bookkeeping@0x58/0x60; the corpus inventory
  already proved base@0x70 (ADT-derived heights match native WDLs exactly, nativeMaxDeltaYd=0).
  The `original_development` corpus is Cataclysm split ADTs with the same tail. The wrong layout
  collapsed donor meshes (full-corpus written 18,469 → 4,145, conflicts 5,584 → 19,908) and put
  the MCCV offset integer into the writer's posZ slot. Reverted writer/reader/viewer parser to the
  measured layout (viewer position block also corrected: X/Y were read from 0x74/0x78 pre-fix).
  Kept: MHDR fix, neutral MCCV, MCSE overflow guard, stack-trace output. Commit `8ca39743`.
  Focused tests 241/241 (`MeshPreviewCopiesTwoSourceAdts` fails on de622cf3, passes here). Full
  corpus re-run: **written=18,469 / conflicts=5,584 — exact recovery**, validate 1496/1496,
  spikeTiles=0, determinism 1498/1498; output `full-corpus-transfer-lk2` + `provenance-lk2.csv`
  (18,469 rows). **Operator G5 real-client proof still owed** (now the first G5 priority).
  **Operator verdict on lk2 (2026-12-12, viewer): rejected — "random fucked up patchwork".**
  Directives recorded as [Spec 315 Amendments A1–A3](../specs/315-donor-brush-matcher/spec.md):
  A1 transfer unit = complete ADT tile (per-cell sprinkle is matcher evidence only; accepted
  map outputs on hand: `donor-restored-full` 1,494 tiles / `donor-restored-v3-cohesive`
  2,252 tiles, zero tiny, uniform format); A2 complete tiles must carry MCCV + MCLY/MCAL
  textures + MDDF/MODF placements (terrain-only whole-tile transfer renders white/gray); A3
  revive the PM4/MPRR terrain-recovery lane (`pm4 terrain-recovery`) as the donor source for
  tiles the ADT corpora cannot supply. Spec 316 multi-era donor harvest (TensorStore/Zarr v3 +
  Gemma embeddings, 0.5.3/2.0.1/3.0.1/3.3.5/4.0.1) authored via speckit-specify and registered;
  supersedes Spec 313's single-build scope and replaces the deleted v50/v60 zarr datasets.
  **Spec 316 plan complete 2026-12-12** (commit `5a1eca1e`): [plan](../specs/316-multi-era-donor-harvest/plan.md)
  (6 delivery phases, FR01–FR10 traceable), [research](../specs/316-multi-era-donor-harvest/research.md)
  (R1–R16), [data-model](../specs/316-multi-era-donor-harvest/data-model.md) (12 entities; FR07
  baseline = all 29 v50 catalog signals + v60 additions, 6 recorded gaps), [contracts](../specs/316-multi-era-donor-harvest/contracts/)
  (ingest `donor-stream-v1`, addressing + single request object, 3-stage correlation with
  PasteBlock split-on-mismatch enforcing A1), [quickstart](../specs/316-multi-era-donor-harvest/quickstart.md).
  Key decisions: addressing IS the array index (dense 64×64 tile grid, O(1)); seven revisions in
  one archive; ragged only where data is ragged; embeddings exact brute-force keyed by
  model@revision#finetune_run. Amendments: 316 A1 texture-PNG lane; 315 R7 storage wording
  superseded (Python TensorStore, C# plain-file Zarr v3 reader). **Next:** `speckit-tasks` over
  the six phases (start: schema + store + stream + address round-trip); whole-tile pipeline
  adopts A2 fields + A3 MPRR source; operator tests the cohesive map folders, not the
  brush-apply outputs.

- **315 full donor corpus + provenance · 2026-12-12.** [P5c receipt](../specs/315-donor-brush-matcher/evidence/p5c-full-corpus-provenance-2026-12-12.md).
  Whole 1,496-tile map rebuilt from donor terrain on a **uniform LK base** (`--blank-all`), with
  `--provenance` emitting one row per written chunk (target tile/chunk → donor map/tile/chunk,
  transform, zScale, zOffset, MAE). 18,469 written, 3,392 non-identity across all 8 D4 transforms;
  `adt validate` 1496/1496; `spikeTiles=0`; determinism 1498/1498; 1,496 LK / 0 Alpha. Donors:
  Northrend 4,599, Azeroth 2,435, PVPZone03 2,140, PVPZone04 1,999, PVPZone01 1,609, EmeraldDream
  1,577, NorthrendBG 1,389, Kalimdor 1,158, Expansion01 1,022. Corrections: `--accept-all` skipped
  unique matches (14,568 → 18,469); staging copied the real Alpha base so the map was mixed-format
  (now uniform LK); the MCVT gate flagged legitimate donor bowls and steep chunks (now fails on
  spike tiles, >half the chunks wild). Operator G5 proof owed.

- **315 US2 P5b no-ADT transfer proof — COMPLETE · 2026-12-12.** [P5b receipt](../specs/315-donor-brush-matcher/evidence/p5b-no-adt-transfer-2026-12-12.md).
  The US2 8-tile run used tiles that all already had real ADTs; this is the first transfer where the
  donor supplies terrain that did not exist. `brush-apply` gained `--tiles` and `--blank-missing`
  (blank LK base via `BlankAdtFactory.CreateBlank` + `LkAdtWriter.Build`, never silent). 10 tiles with
  **no base ADT at all** (`36_20, 38_42, 15_38, 22_20, 35_20, 41_41, 26_36, 27_36, 35_43, 36_19`;
  2,169 unique / 16 non-identity matches): 25 brushes / 2,206 members / 59 disambiguated; **2,196
  matches written**, 26 edge-conflict skips; every tile non-flat (span 279.278–1188.212 yd, blank
  baseline 0.000 yd); 3 written non-identity (`flipx` 2, `rot90` 1); `adt validate` 10/10; mcvt
  newInnerZero=0 (gate extended to check only written chunks on a blank base); two-run SHA-256 10/10
  identical. The 85 null-field rows in the US2 grouped ledger resolve 85/85 through brush identity —
  no grouper fix needed. Build 0 errors; focused tests 68/68. Operator G5 viewer proof owed.

- **Viewer load fixes · 2026-12-12.** Operator: viewer hangs at the loading bar on the no-ADT output, and loading a random folder is a regression. Fixed: `LkAdtWriter` MH2O/MFBO/MTXF MHDR offsets were 8 bytes too large (guarded by `LkAdtWriterMhdrOffsetTests` 2/2); `--blank-missing` staged blanks inside the map folder (now a sibling); `StandardTerrainAdapter.EnumerateIndexedMapTiles` walked the whole data-source root (exports = 60,037 files, 2,004 ms) inside the constructor — now a bounded 64×64 probe; the loose-map-folder action was gated on `MpqDataSource` and `LooseFileDataSource` was never instantiated — it now opens a standalone loose source when no client is loaded. Build 0 errors; core filter 160/160. **Hang not yet proven fixed** — the MHDR defect does not touch this viewer's terrain path and the enumeration stall was ~2 s. Next: `--verbose` and the last `[Terrain]` line.

- **315 US2b — non-vacuous transfer proof on no-ADT tiles · 2026-12-12.** [P5b receipt](../specs/315-donor-brush-matcher/evidence/p5b-no-adt-transfer-2026-12-12.md) · [T030 checklist](../specs/315-donor-brush-matcher/evidence/t030-operator-g5-checklist-2026-12-12.md).
  **Viewer-hang correction (same day):** operator reported the viewer hangs on these ADTs. Two real
  defects found and fixed: (1) `LkAdtWriter` wrote MH2O/MFBO/MTXF MHDR offsets 8 bytes too large
  (`ofsMTXF` 314539 vs the real chunk at 314551, so a reader seeking there read size 1,296,257,861) —
  fixed, with `LkAdtWriterMhdrOffsetTests` 2/2 as the guard; (2) `--blank-missing` staged blank ADTs
  **inside** the map folder (`<out>/_blank-base/`), duplicating every tile coordinate in a nested
  directory with no WDT — now a sibling (`us2b-no-adt-transfer_blank-base`). Output regenerated with
  identical counts; broader regression filter 160/160. The MHDR defect is not proven to be the hang
  cause (this viewer reads those chunks by scan and the ADT has no MH2O/MFBO); if the hang persists,
  the next diagnostic is the viewer log plus the exact folder/action.
  Operator correction accepted: US2's 8 tiles **all already had real development ADTs**, so that run
  proved the writer, not the matching. Measured: 466 root ADTs (352 non-zero, 114 zero-byte); the
  1,496-tile ledger has only **352** real-ADT tiles and **1,144 with no ADT at all**, which carry
  **19,187 unique / 5,602 non-identity** matches. `brush-apply` gained `--tiles` and `--blank-missing`
  (generates `BlankAdtFactory` + `LkAdtWriter` bases, prints `blank-base` per tile, never silent).
  Bounded run on 10 no-ADT tiles: **2,196 written**, 26 edge-conflict skips, every tile non-flat
  (span 279.278–1188.212 yd vs a 0.000 yd blank baseline), 3 written non-identity. Gates: validate
  10/10, mcvt newInnerZero 0, two-run SHA-256 10/10 identical; base ADTs verified ABSENT before the
  run. Build 0 errors; focused tests 68/68. **Next:** operator G5 proof of `us2b-no-adt-transfer/`
  (checklist written), then the operator-owned full-corpus run (group 1,496 tiles → transfer 1,144
  no-ADT tiles). T022/T023 still blocked on Spec 313's C# Zarr reader.

- **315 US3 P7 fractal lane (T024–T026) — COMPLETE · 2026-12-12.** [P7 receipt](../specs/315-donor-brush-matcher/evidence/p7-fractal-2026-12-12.md).
  `DonorFractalFitter` (fbm/ridged/domainwarp-fbm, fixed 13-candidate grid, least-squares
  `a·field + b + c·u + d·v` fit, WDL-anchor MAE + minimap luminance proxy) + `brush-fractal` CLI
  emitting `fractal-candidates.json` only. Bounded run on `32_24, 41_23, 62_63, 36_22` (highest
  `absent` tiles with a base ADT): 52 candidates, **0 accepted / 52 rejected at 8 yd** (best 31.168 yd
  on `62_63`), 13/39 at 40 yd; two-run SHA-256 identical; zero `.adt` written. Build 0 errors;
  `DonorFractal` tests 8/8; US2 filter 58/58. **Next:** T022/T023 `brush-fill` still blocked on Spec
  313's C# Zarr reader (no Zstd decoder; `ZarrTileDatasetLoader.LoadTile` throws). Operator G5 viewer
  proof of `us2-transfer/` still owed.

- **315 US2 Step 2 (T018–T021) — COMPLETE · 2026-12-12.** [P5 receipt](../specs/315-donor-brush-matcher/evidence/p5-transfer-2026-12-12.md).
  The paused handoff's open failure was a bad test fixture (per-chunk lattices whose shared edges
  disagreed), not a production defect; the fixture was rebuilt from one consistent global lattice.
  Bounded 8-tile run: 32 brushes / 949 members / 85 disambiguated; **945 matches written**, 4
  edge-conflict skips; `adt validate` 8/8; mcvt nonFinite 0 / newInnerZero 0 (62 pre-existing base
  inner-zero chunks preserved); determinism 10/10 identical; 5/8 tiles changed. Build 0 errors;
  focused tests **58/58** (re-verified 2026-12-12).

- **315 US1 + US2 landed · 2026-12-12** [S1](../specs/315-donor-brush-matcher/evidence/p0-mirror-pair-2026-12-12.md) · [S2](../specs/315-donor-brush-matcher/evidence/full-corpus-sweep-2026-12-12.md) · [P5](../specs/315-donor-brush-matcher/evidence/p5-transfer-2026-12-12.md).
  US1 (T001–T014): `brush-match` CLI, exact GCD shape prefilter, affine Z fit, section windows and
  texture-signal scorer; full 1,496-tile sweep 24,053 unique (1.36× T014a's 17,711; 7,918
  non-identity), two-run SHA-256 identical; S1 flipx MAE 0–0.45 yd vs identity 0–0.44. US2
  (T015–T021): `brush-group` (32 brushes / 949 members / 85 disambiguated on 8 tiles) and
  `brush-apply` review-gated transfer with Z-scale; 945 matches written, validate 8/8,
  newInnerZero=0, determinism 10/10, 5/8 tiles changed. Corrections en route: 1/8-quantised
  prefilter → exact GCD key; exact matches made authoritative; transfer test fixture rebuilt from a
  consistent lattice; MCVT gate now compares against the base (62 pre-existing inner-zero chunks
  preserved, 0 new). **Open:** US3 fill/fractal (T022–T026), MCLY/MCAL decode, `--from-datastore`
  (Spec 313), corpus-level S4 replay, prefab-family alignment, operator G5 proof.

- **311 Ghost spike-terrain fix · 2026-12-12** [Receipt](../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md).
  Operator-reported donor tiles rendering as spikes root-caused: the ghost Coons field read
  mixed-parity dense cells (never written by `BuildCoarseField`) as 0, so `WriteGhostTile` stored
  `0 − baseHeight` into all 64 inner MCVT vertices of every chunk. Fixed via NaN-initialised
  neighbour field + mixed-parity edge interpolation in `MuseumPm4MapMerger`; regression tests
  `GhostCoonsMixedParityTests` 2/2; fresh producer run `output/exports/ghost_portal_adt_mcvt-fix-check2`
  shows 0 wild spans on 31_20 (was 250/256). New diagnostic: `inspect adt mcvt-dump`.
  **Open:** operator re-run of `Build-OriginalWdlDonors.ps1` to regenerate the stale
  `original-wdl-donors/*` folders + viewer G5 proof; speckit spec 315 (donor brush matcher) drafted.

- **311 T014a · 2026-12-11** [Original WDL cell replay](../specs/311-epic-donor-map-corpus-regeneration/evidence/donor-pipelines-2026-12-11.md) supersedes whole-tile matching and /8. Verified 15,896 main and 935 ghost MCNK meshes. Operator inspection pending in output/exports/original-wdl-donors. No production apply.

- **Spec 314 Phase 7 — WDL↔ADT↔MCNR chain (2026-12-11, DONE at source/evidence level).** Five
  delegated slices landed the full identify→match→patch chain. (1) Relationship map
  [`wdl-adt-mcnr-relationship-map-2026-12-11.md`](../specs/314-wdl-heightmap-refiner/evidence/wdl-adt-mcnr-relationship-map-2026-12-11.md)
  pins the exact WDL↔dense↔MCNK↔MCNR transforms, normal frames and residual equations. (2) T011
  mesh catalog [`wdl_mesh_catalog.py`](../data-harvester/src/harvester/v60/wdl_mesh_catalog.py):
  compact per-tile arrays with a chunk axis (16 tiles = 24.35 MB, 1.52 MB/tile; projected 1.76 GB for
  1,187 tiles), idempotent, byte-identical reads, explicit `normal_frame`. **Correction:** the first
  per-chunk-array layout wrote 12.2 GB for 5 tiles (per-array OCDBT metadata) and filled the drive;
  fixed to per-tile arrays (~1,600× smaller). (3) T010 normal refiner
  [`wdl_normal_refiner.py`](../data-harvester/src/harvester/v60/wdl_normal_refiner.py):
  Alpha MCNR 0.85 vs fan 2.66 yd MAE, Wrath 1.62 vs 2.33, anchors/perimeter/shared edges exact;
  **correction: Wrath v16 store is renderer-frame, not grid-frame**. (4) T012 donor transfer
  [`wdl_mesh_refiner.py`](../data-harvester/src/harvester/v60/wdl_mesh_refiner.py): 3.36 vs raw-copy
  28.05 yd MAE, `(16,145)` pack, 0 yd added seam. (5) T014 ADT applier
  [`WdlDonorAdtPatchSupport.cs`](../src/core/WowViewer.Core.IO/PM4Terrain/WdlDonorAdtPatchSupport.cs):
  terrain-only MCVT/MCNR, non-mesh identity true, `adt validate` 1/1, two-run SHA-256 identical.
  Chain re-proved on the compact catalog (rank 30_26→30_28 centered MAE 20.85; apply 256 chunks,
  non-mesh identity true, deterministic). **Open:** full-corpus ingest (16 of 1,187 tiles; ~0.4 s/tile
  now), Stage 2 pair audit, operator viewer proof, v1 transfer contract ratification. Receipts in
  [`specs/314-wdl-heightmap-refiner/evidence/`](../specs/314-wdl-heightmap-refiner/evidence/).

- **Spec 314 WDL refiner (2026-12-11).** CPU `fan-v1` produces 257×257 heights with exact WDL
  anchors and 21 exact shared native edges. TensorStore Zarr v3/OCDBT holds 1,187 native WDL tiles
  from Alpha Kalidar and Wrath Northrend. Native holdout MAE is 2.66 / 2.33 yd and repeated
  outputs matched. Three Alpha WDL/ADT disagreement cases are separate evidence. Use the
  [quickstart](../specs/314-wdl-heightmap-refiner/quickstart.md) to replay. Next Stage 2 action is
  the [authored minimap/native WDL pair audit](../specs/314-wdl-heightmap-refiner/research.md#stage-2-minimap-to-wdl).
  The operator owns viewer import review. [Receipt](../specs/314-wdl-heightmap-refiner/evidence/native-wdl-donor-benchmark-2026-12-11.md)

- **Epic 311 T047 — Mixed-signal terrain fix (2026-12-11, DONE at source/evidence level; final re-run PAUSED at operator direction).**
   Operator directive: "mix the signals" — per-tile terrain = original-development real-Z → Museum
   TERRAIN-ONLY transplant (MCVT+MCNR+BaseHeight, MCIN-indexed, byte-level) → blank; Museum
   objects/textures/MCCV/liquid never copied; WDL-matched donor terrain substitution REJECTED
   ("you cannot just replace the written chunks with WDL matches"). New `build-mixed-base` CLI +
   `TransplantTerrainOnly`; `ApplyTerrainStage` guards with `AdtHasRealZ` first (WDL lattice +
   Museum 60% paths deleted); terrain proposals resolve to kept-base. MH2O premise disproved
   (151/151 kept + 30 gained; round-trip test added). MCCV: bake Halved→Full at all output sites;
   `LkAdtReader` MCAL/MCSH +8 shift fixed; 2,048/2,048 MCCV payloads byte-identical. Transplant
   defects fixed en route: +16 offset shift (G3s failed 119 tiles), Museum broken IndexX/IndexY
   (MCIN now the index authority; 4 flat tiles restored, gap count=0), odd-chunk walk desync.
   Pipeline run: 1,496 written, G3/G3s/G4/G4r PASS, two-run SHA identical (pre-MCIN-fix base);
   fixed base verified (1,038 tiles >10 yd vs Museum's own 1,042; 1,090 at >0.01 yd = T045 parity).
   Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/t047-mixed-signal-terrain-fix-2026-12-11.md`
   (includes the operator-requested mermaid workflow charts).
   **Open:** final apply/export/gate re-run on the MCIN-fixed base (PAUSED at operator direction);
   T036 operator live-viewer re-proof (G5); NEW speckit feature: TensorStore Zarr v3 donor
   datastore + embeddinggemma-2 search (operator directive, replaces hours-long WDL scans).
- **Epic 311 T046 — Corrected terrain source rule (2026-12-11, DONE at source/evidence level).**
   Operator corrected T045: Museum ADTs are a detail REFERENCE only — never a source of
   objects/placements/textures/MCCV. Reverted the byte-for-byte Museum pass-through that wrongly
   imported Museum objects. MPRR is a bristled point cloud, not a mesh — excluded as a terrain source
   (it caused the jagged lines/edge mismatch). Confirmed rule: compare original-development MCVT
   roughness against Museum MCVT; keep original when >= 60% of Museum detail, else patch from the
   WDL-matched donor lattice. Base = original-development ADTs only (352 non-empty + 1,144 blanks).
   Apply: 1,496 written, 267 kept original / 1,229 donor-patched, objects from harvest only,
   **G3/G3s/G4/G4r PASS**, 44 ghost tiles, atlas regenerated. Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md` §4d.
   **Open:** T036 operator live-viewer re-proof (G5) of `cohesive-311-fullcorpus/`.
- **Epic 311 T045 — Museum high-res authority + MCCV revert (2026-12-11, DONE at source/evidence level).**
   Operator G5 re-proof: MCCV too bright, MCSH grid lines, alpha masks weird, textures dark, MPRR
   terrain lines, terrain overwritten on tiles with existing high-res data. Reverted MCCV `Full`→
   `Halved` (viewer applies 2× multiply). Museum 335-dev is now the high-resolution authority:
   base builder copies 1,090 Museum ADTs (784 ledger tiles have real high-res terrain), and `Apply`
   passes high-res base ADTs through byte-for-byte — reconstruction applies only to tiles with NO
   high-res terrain. This preserves Museum MCSH/MCAL/MCNR/MCCV bytes directly, eliminating the
   reconstruction artefacts. Fixed 14 corrupt Museum ADTs (trailing zero padding trimmed at valid
   chunk boundaries). Apply 1,496 written, **G3/G3s/G4/G4r PASS**, 44 ghost tiles, atlas regenerated.
   Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md` §4c.
   **Open:** T036 operator live-viewer re-proof (G5) of `cohesive-311-fullcorpus/`; the remaining
   visual defects (MCSH grid lines, alpha, dark textures, MPRR lines) are expected to be resolved by
   the Museum pass-through but require operator visual confirmation.
- **Epic 311 T044 — terrain/object transfer fixes (2026-12-11, DONE at source/evidence level).**
   Operator G5 re-proof: real-Z terrain flattened, `_obj0` objects missing, WMOs with shared uniqueID
   not rendering. All confirmed and fixed. Base builder now preserves real-Z MPRR reconstruction from
   `mccv_minimap_proof_full` (208 tiles) instead of flat blanks; `ApplyTerrainStage` guards against
   flat donor lattices overwriting real-Z base terrain (MPRR held out as a separate refinement source,
   not blended into the main donor pass). MCRF refs restored via valid base chunk positions
   (0_0:19, 14_51:47, 16_32:42 chunks with refs); WMO/MDDF uniqueIDs re-keyed deterministically
   (144→0 duplicates). 382 real-Z tiles preserved. Cohesive `cohesive-311-fullcorpus/` re-exported +
   44 ghost overlay + lineage 41,888 rows; **G3/G3s/G4/G4r PASS**; atlas regenerated. Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md` §4b.
   **Open:** T036 operator live-viewer re-proof (G5) of `cohesive-311-fullcorpus/`.
- **Epic 311 T043 — G5 visual-defect fixes + whole-map corpus + applied atlas (2026-12-11, DONE at source/evidence level).**
   Operator G5 feedback: MCCV very dark, MCSH corrupted, original texturing missing on most tiles,
   ghost tiles missing, atlas stale/proposal-level; then escalated that the whole map corpus must be
   used and asked why 114 output ADTs were 0 bytes. All premises confirmed and fixed. MCCV: added
   `MccvBrightnessMode.Full` (no halving) and switched all Epic 311 bake paths off `Halved`; byte check
   shows stored R=66 == minimap R=66 (not 33). MCSH: `AdtTextureChunkReader` expands the 512-byte LK
   bitmask to 4096 texels, which `LkAdtWriter` wrote verbatim; new `McshShadowCodec.PackToLkBitmask`
   repacks to canonical 512 bytes in both rebuild paths; byte check shows MCSH sizes all 512. Also
   added byte-faithful MCSE preservation through the reader/writer round-trip (fixes G3s MCSE
   violation on `1_1`) and terrain-harvest donor fallback (856→0 failures). Harvested the **whole
   1,496-tile / 6-donor-map corpus** (80 original-textured tiles), built a zero-byte-free base
   (352 real + 1,144 valid blanks), applied 1,496 ADTs, overlaid the 44 PM4 ghost-rebuilt tiles
   (15 no-geometry left anchor-only), regenerated the atlas from the APPLIED output
   (`provenanceLevel=applied`, 1,452 regenerated / 44 ghost-rebuilt / 80 original-textured). Final
   `output/exports/cohesive-311-fullcorpus/` = 1,496 ADTs + WDT + WDL, **0 zero-byte ADTs**,
   `adt validate` 1496/1496; lineage 41,888 rows; **G3/G3s/G4/G4r PASS**; two-run SHA-256 identical.
   Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/g5-visual-defects-and-whole-corpus-2026-12-11.md`.
   **Open:** T036 operator live-viewer re-proof (G5) of `cohesive-311-fullcorpus/`; T014 89-map batch
   operator-owned; 1 field-harvest tile has no signal (honest, not fabricated).
- **Epic 311 T042 — Cataclysm split→LK donor conversion (2026-12-11, DONE at source/evidence level).**
   Operator directive: convert each Cataclysm split ADT family (root + `_tex0` + `_obj0`) to a
   monolithic LK ADT **before** the harvest lanes read donor data. Root cause confirmed: the lanes
   read raw split files, `AdtTextureReader` decoded alpha with the `Cataclysm400` profile, and the
   stale raw MCLY alpha offsets were written into the rebuilt LK MCAL → interlaced / `\` alpha,
   missing MCCV/texturing/objects. New `CataclysmSplitToLkConverter.cs` (262 lines) reuses
   `LkAdtReader`/`AdtTextureReader`/`AdtPlacementReader`/`BlankAdtFactory`/`LkAdtWriter`: alpha
   rebuilt as row-major 64×64 big-alpha with MCLY flag 0x100 + cumulative offsets (layer 0 appends
   nothing); `FieldHarvestSource.Resolve` routes original + donor paths through the converter and
   nulls raw split companions on conversion. Real full-corpus re-harvest + apply: 12 ADTs, texture
   payload hashes changed on all 3 textured tiles; decoded alpha `encoding=BigAlpha` with aligned
   match 0.5750 > shifted 0.5545 (no diagonal); MCCV=256 on all 12 incl. the 4 blank-based tiles
   (`14_51`/`15_38`/`16_38`/`21_16`); MCAL on textured tiles, MDDF on 5 object tiles. Cohesive
   `output/exports/cohesive-311-cat2lk/` = 470 ADTs + WDT + WDL, `adt validate` 470/470, WDT 470 ==
   ADT 470; lineage 13,160 rows; **G3/G3s/G4/G4r PASS**; two-run SHA-256 identical 12/12; 4/4
   focused tests. Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/cataclysm-split-to-lk-donor-fix-2026-12-11.md`.
   **Open:** T036 operator live-viewer proof (G5); T014 89-map batch operator-owned; MCLQ/MH2O stay 0
   on the 12 tiles (no liquid signal, never fabricated).
- **Epic 311 LkAdtRebuild — complete per-MCNK sub-chunk set (2026-12-11, DONE at source/evidence level).**
   The previous output ADTs were byte-patches of a flat-header base carrying only MCVT/MCNR/MCSE per
   MCNK; MCLY/MCAL/MCSH/MCLQ/MH2O/MCRF were absent and the texture stage explicitly deferred the
   per-MCNK rewrite. New `LkAdtRebuildService.cs` constructs a complete `LkAdtData` per tile from the
   staged ADT (`LkAdtReader`) + harvested TX16 texture / OB18 objects payloads, overlays per-MCNK
   MCLY/MCAL/MCSH/MCRF (MCRF refs derived by placement position per chunk), preserves structural
   fields + MFBO, and writes via `LkAdtWriter.Build`. Wired into `UnifiedMergeService.Apply` as the
   final stage (terrain → liquid → texture → objects → mccv → rebuild), honoring the 28-field
   precedence. `AdtStructuralValidator` gained a `rebuildApplied` contract (accepts MCLY/MCAL/MCSH/
   MCRF + MTXF + matching NLayers; still preserves flags/AreaId/HoleMask/positions/MCSE/MCLV/MFBO/
   skyboxes; never clears HoleMask). `verify-g3` derives per-tile rebuild status from accepted reviews.
   Full-corpus re-apply: 12 ADTs, G3s PASS 12/12, two-run SHA-256 identical 12/12; per-MCNK inventory
   on `0_0` shows MCLY=256 MCAL=203 MCRF=19 MCSH=174 MCCV=256 MCSE=256 (MCLQ/MH2O=0: all 12 tiles
   have no liquid signal, never fabricated); rebuilt sizes 455 KB→3.3 MB on textured tiles.
   `export-unified-map` → `output/exports/cohesive-311-rebuild-t038/` = **470 ADTs** + WDT + WDL,
   `adt validate` 470/470, WDT 470 == ADT 470; lineage 470×28 = 13,160 rows. Gates: **G3 PASS**,
   **G4/G4r PASS**. Unit tests 11/11 (rebuild + structural validator). Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/lkadt-rebuild-complete-mcnk-2026-12-11.md`.
   **Open:** T036 operator live-viewer proof (G5); MCLQ/MH2O stay 0 on the 12 sampled tiles (no liquid
   signal); T014 89-map donor batch is operator-owned.
- **Epic 311 full-corpus unified merge apply (2026-12-11, DONE at source/evidence level).**
   Ran the full-corpus `merge-unified --propose → accept → --apply` across all 12 US1 manifest tiles
   (8 terrain / 12 field). `--propose` → 12 review files / 336 proposals / 0 ADTs; 78 winning (non-base)
   fields accepted. Operator directive: the 4 tiles without a base ADT (`14_51`, `15_38`, `16_38`,
   `21_16`) got a **generated valid empty LK ADT** (`map generate-blank` / `BlankAdtFactory`) in a
   combined base (`output/tmp/fullcorpus-blank-base/`, 470 ADTs) and the merged data was transposed in.
   `--apply` wrote **12 ADTs**, G3s PASS 12/12, two-run SHA-256 identical 12/12. `export-unified-map`
   rebuilt `output/exports/cohesive-311-t028/` = **470 ADTs** + WDT + WDL, `adt validate` 470/470,
   WDT 470 == ADT 470, 0 warnings; **12 tiles regenerated** (8 differ from base + 4 new). Lineage
   regenerated to 470 × 28 = 13,160 rows. Gates re-run: **G3 PASS**, **G4/G4r PASS** (constants in
   `G4VerificationSupport.cs` updated 466→470 / 13,048→13,160). Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/full-corpus-unified-merge-apply-2026-12-11.md`.
   **Open:** T036 operator live-viewer proof (G5); the 4 generated tiles carry flat-height-0 terrain
   where no terrain candidate existed (MCCV/objects/liquid transposed in).
- **Epic 311 T021–T024 — unified merge service / US2 safe crossing (2026-12-10, DONE at source/evidence level).**
   New `UnifiedMergeService.cs` (938 lines) holds the 28-field precedence table, manifest-driven winner
   resolution and fixed byte-level write order (terrain → liquid → texture → objects → MCCV last), reusing
   `PatchTileTerrainFromHeight257`, `FillMissingMh2oFromPm4` and `MccvMinimapBaker.BakeTileFile`.
   `ThreeWayProposal` allowed-value arrays expanded to supersets (old files still validate);
   `ThreeWayMergeEngine.ProposeUnified` emits one 28-field review file per tile with zero ADTs; new
   `merge-unified --propose|--apply` CLI. Real 12-tile propose: 12 files, 336 proposals, 0 ADTs.
   Bounded 2-tile apply: 22 accepted → 2 ADTs, `adt validate` 2/2, non-target identity 0 diffs,
   two-run SHA-256 identical. Build 0 errors; focused tests 27/27. Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/unified-merge-service-2026-12-10.md`.
   **Open:** MCLY/MCAL/MCSH per-MCNK rewrite deferred to the texture lane; no grounded PM4 liquid on the
   sampled tiles (MH2O kept from base); T025–T027 and all US3 tasks remain open; operator live-viewer proof owed.
- **Epic 311 T028–T029 — cohesive folder + per-field lineage, US3 first half (2026-12-10, DONE at source/evidence level).**
   New `export-unified-map` CLI (`CohesiveFolderExporter.cs` + `CohesiveFolderExportSupport.cs`): byte-copies the
   FULL base map (466 root ADTs; split `_obj0`/`_tex0` excluded per plan), overlays the merged ADTs, auto-copies
   WDL byte-identical, writes/gates WDT to the ADT count. Real run `output/exports/cohesive-311-t028/`:
   466 ADTs + `development.wdt` + `development.wdl`, `adt validate` 466/466, WDT 466 == ADT 466, 0 warnings;
   overlay verified (cohesive `0_0`/`13_28` == merged ≠ base). New `write-lineage` CLI
   (`PerFieldLineageWriter.cs` + `LineageWriterSupport.cs`): consumes US1 terrain+field manifests, US2 accepted
   reviews, merged/base ADTs; emits per-tile/per-field lineage extending `donor-provenance.json` + atlas rows.
   Real run `output/exports/lineage-311-t029/lineage.json`: 466 tiles × 28 fields = 13,048 rows, real per-field
   before/after SHA-256, 0 warnings; `lineage.json.atlas.json` 2 rows. Build 0 errors; focused tests 9/9
   (full suite 20 pre-existing unrelated failures unchanged). Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/cohesive-folder-and-lineage-2026-12-10.md`.
   **Open:** T030–T034 report set; T035 G4/G4r in gates.md; T036 operator live-viewer proof; full-corpus merge
   (all review files accepted) is operator-owned review.
- **Epic 311 T015 — terrain harvest lane (2026-12-10, DONE at source/evidence level).**
   New `TerrainHarvestLane.cs` + `harvest-terrain` CLI emit a development-frame 257×257 lattice,
   256×448 MCNR bytes and per-tile provenance (source, SSD, `wdlDeltaYd`, transform, window, hashes)
   as **candidate data only** — no merged ADT, no writer fork. Bounded 9-tile real run: 2 original,
   5 donor, 1 ghost, 1 original (`16_40` via repaired base); 0 `.adt` files in either output root.
   Build 0 errors; focused tests 3/3. Receipt
   `specs/311-epic-donor-map-corpus-regeneration/evidence/terrain-harvest-lane-2026-12-10.md`.
   **Open:** `GeneratedWdlMprr` path wired but unexercised (no tile lacked both ledger and ghost);
   live WDL+MPRL resolver inputs remain a later slice. Operator visual proof owed.
- **Epic 311 T004–T006 — Phase 0 minimap quick filter + PM4 object mask (2026-12-10, DONE at source/evidence level).**
   New `data-harvester/scripts/phase0_quick_filter.py` (529 lines) reuses `multi_era_donor_matcher`
   (32×32 RGB+gradient cosine, era priority, 0.90), `teacher_prior` mask chain and `asset_matcher`
   as two discriminators; writes a classification ledger only. Bounded 24-tile real run:
   **easy=0, hard=24, 24/24 rows (no drops)**; 16 clear the minimap threshold, 11 have a real
   donor object mask, max agreement 0.4118 < 0.50 floor — zero easy is honest, no gate lowered.
   `AdtPm4MaskBuilder.cs` 324→427 lines adds `TryBuildWithObjects` with an identity-grouped MSUR
   object-footprint mask; legacy `TryBuild` unchanged. Build 0 errors; focused test 1/1.
   Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/phase0-quick-filter-and-pm4-object-mask-2026-12-10.md`.
   **Open:** no 3.3.5/development-native object mask; 0.5.3 asset library vs 3.0.1 masks may be
   conservative; operator decides agreement floor or supplies masks, then re-run. No runtime/visual proof.
- **Epic 311 T007–T009 — self-donor anchor fix + non-vacuous proof (2026-12-10, DONE).**
   Root cause: `ApprovedClientAdtAdapter` forced `anchor = development tile` for self-donor rows, but
   ledger `windowX/windowY` are absolute donor-WDL positions; 709/1,095 self-donor rows sampled the
   wrong ADT. Fixed to `FloorDiv(window, 16)` for **all** rows (no stand-in guarantee kept). Added a
   cross-tile regression test (`16_40`: window `(257,630)` → anchor `(16,39)` ≠ dev `(16,40)`) that
   fails on the old anchor. Non-vacuous proof on `16_40`: output SHA-256 `dcbe56a9…` ≠ base
   `0d7d4017…`; `adt validate` 1/1; edge continuity 2160/2160 exact per axis and 576 across-tile
   edges max|dZ|=0.000004. Build 0 errors; focused tests 11/11. **Data caveat:** the base corpus's
   `16_39`/`16_40` ADTs have zeroed MCNK offsets, so a staged copy under `output/tmp/` had its two
   header offset fields repaired before the proof; without that repair the result is vacuous.
   Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/self-donor-anchor-fix-nonvacuous-2026-12-10.md`.
   **Open:** operator live-viewer proof; decide authority of flat-header corpus ADTs; non-identity D4 rows untested.
- **Epic 311 Slice D2 — terrain (MCVT/MCNR) donor transfer + texture direction (2026-12-10).**
  **Goal:** restore to a **single set of LK ADTs** (root `Adt`, 128-byte-header MCNK), merging from
  `original_development` + PM4 MPRR data + on-disk approved clients. We do **NOT** write split
  `_tex0`/`_obj0`/`_obj1` or Cataclysm-format ADTs. Terrain lane DONE + 7-tile proof (see
  `progress.md` 2026-12-10 entry; `output/exports/donor-mesh-transfer-full/`; receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/donor-adt-transfer-2026-12-10.md`).
  **WRONG-TURN reverted:** a mis-scoped "texture-transfer" task brief framed the work as writing a
  byte-level per-MCNK MTEX/MCLY/MCAL transfer **into a `_tex0.adt`** (split headerless MCNK,
  Cataclysm400). That is the wrong direction of flow (split-file/Cataclysm writing). It was
  implemented then fully reverted (deleted `DonorTextureTransfer.cs` + `DonorTextureTransferTests.cs`,
  restored `DonorAdtTransferSupport.cs` to LK-only). Verified build 0, zero texture refs, 19 LK tests.
  **Correct NEXT (not done):** harvest texture + alpha-mask layer data (MTEX names + per-MCNK MCLY +
  MCAL alpha) **from `original_development`** and apply it into the **single merged LK ADT set** — never
  a split `_tex0`/`_obj0`. Precedent: `Pm4AdtTerrainExporter` Museum-texture overlay and Slice H
  `--museum-textures`, but with `original_development` as the texture source and LK root output.
- **Epic 311 Slice G — ghost portal mesh → ADT terrain (2026-12-10, DONE at file-proof level).**
  New `GhostPortalAdtWriter` stages a minimal Museum byte-template base and calls the shipped
  `MuseumPm4MapMerger.Merge` unchanged (no writer fork), then extracts 44 rebuilt ghost ADTs +
  authored neighbour anchors into `output/exports/ghost_portal_adt/` (269 ADTs, WDT, WDL,
  `ghost-portal-coverage.json`, logs). Museum is a byte template only, never a height source;
  terrain comes from PM4 MSLK→MSPI→MSPV portal samples + neighbour edges. Stitch 23,616 edges;
  verifier 44/44 pass, failMax|dZ|=0.000061; `adt validate` 269/269; non-mesh identity 44/44;
  two runs 272/272 files byte-identical; focused tests 4/4. Receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md`.
  **Open:** operator live-viewer confirmation of the 44 rebuilt tiles; 22 authored-corner
  discontinuities warned, not failed; one tile's computed terrain matched its template so the
  shipped merger's internal counter reports 43 writes (all 44 ADTs present and validated).
- **Epic 311 Slice H — generated-ADT chunk joins + Museum MCCV + texture/alpha (2026-12-09/10, DONE).**
  Fixed `SnapChunkEdges` grouped→interleaved MCVT indexing (`row*9+col` → `row*17+col`); regenerated
  stale `a2-output`. Added byte-faithful Museum MCCV copy (`--museum-mccv`, `Copy` mode) and dropped
  the muddy sharpen default. Regenerated `mccv_minimap_proof_full`: 222 generated, 195 Museum MCCV,
  26 minimap-fallback, 1 (`49_60`) none, 190 texture overlays. **Follow-up 2026-12-10:** added
  `Pm4AdtEdgeContinuityVerifier` + `verify-adt-edge-continuity` CLI and wired/corrected
  `Pm4TileBoundaryStitcher` via `stitch-tile-boundaries` (dry-run default). Across-tile seams were
  failing on 171/222 generated tiles; byte-level MCVT stitch now passes 222/222 with
  `failMax|dZ|=0.000061` (BEFORE max 821.0). A non-idempotence defect (71 files changed on re-apply,
  caused by float round-trip through `BaseHeight`) was fixed by 1e-4 yd height-grid snapping; the
  proof folder is now a fixed point (second apply changes 0 bytes). Seam tests 5/5 (Y axis + verifier
  + idempotence); `adt validate` 688/688; two stitched copies SHA-256 identical 688/688. Proof folder
  patched in place. Receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/generated-adt-fixes-2026-12-09.md`
  (follow-up section). **Open:** operator live-viewer confirmation of coherent mesh + Museum MCCV
  appearance; 11 authored-corner disagreements and 10 neighbour-less tiles warned, not failed;
  manifest `Sha256` fields stale for the 222 stitched ADTs (no current consumer). Terrain BLPs are
  resolved from the client archive/loose-overlay root, not copied into the export (0 loose BLPs is
  correct; no approved loose terrain BLP source exists).
- **Spec Kit 312 — mesh-library-harvest (2026-12-09, spec only).** Branch `312-mesh-library-harvest`;
  spec + requirements checklist created. Operator directive: minimap-identification model is
  **deferred** (recorded in spec's Deferred section); current work remains Epic 311 regeneration.
  Next: `speckit-plan` only on operator go-ahead.
- **Epic 311 Slice F — PM4-only ADT coverage + MCCV bake + Museum texture transfer (2026-12-09).**
  All 616 PM4 tiles now exist as ADTs: generated the 222 pm4-only tiles via `Pm4AdtTerrainExporter`
  (reused, not forked) in a new CLI `inspect pm4-investigation export-pm4-only-adts`. Proof set
  `output/exports/mccv_minimap_proof_full/` = 466 base + 222 generated = 688 ADTs + WDT declaring
  688; `adt validate` 688/688; two runs SHA-256 identical 222/222. MCCV baked on a deterministic
  mini-sample of 5 (0_2,1_2,13_36,13_50,13_51; none of the 17 seeded sample fall in the 222);
  49_60 has no minimap PNG (reported, not fabricated). **Dated amendment (operator 2026-12-09):**
  (1) opt-in MCCV sharpen/contrast filter `--mccv-sharpen` (`MccvBakeFilters.MuseumStyle`, default
  null keeps Slice E bytes); (2) `--museum-textures` overlays Museum MTEX/MCLY/MCAL onto generated
  tiles (190/222; Museum approved as input for this amendment only). Atlas updated: pm4-only rows
  carry `generatedAdt`, `notes.generatedAdtCoverage` (count 222, baked 5, overlay 190); verifier
  ALL CHECKS PASSED. Focused tests 5/5 new; build 0 errors. Receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/pm4-only-adt-coverage-2026-12-09.md`.
  **Open:** real-client visual proof operator-owned; 32 generated tiles got no Museum overlay.
- **Epic 311 Slice E — minimap→MCCV bake (byte-level) + proposal type + proof set (2026-12-09).**
  Development-map minimaps (`test_data/original_development/World/Textures/Minimap`, in scope; no
  Museum input) baked into ADT MCCV via byte-level patching: overwrite 580 payload bytes in place
  when MCCV exists, otherwise insert an MCCV sub-chunk, set flag 0x40 and fix MCIN/MHDR/MCNK-size
  offsets. Brightness mapping `png >> 1` so the viewer's rgb*2 multiply reconstructs the minimap
  colour (white→neutral 127) instead of doubling it. Proposal type `field:"MCCV"`,
  `source:"minimap"`, `action:"replace"` through the review gate (`ProposeMccv`/`Apply`, optional
  `sources.minimap`, old review files still parse/validate). CLI
  `inspect pm4-investigation bake-minimap-mccv --probe|--propose|--apply|--verify`. Phase 0:
  466 root ADTs, 90,112 MCNKs, 10,550 chunks already carry MCCV+flag (51 ADTs) → both paths used.
  Proof set `output/exports/mccv_minimap_proof/` (WDT + 466 ADTs + 2,252 PNGs, 17 seeded tiles
  baked): `adt validate` 466/466, masked non-MCCV identity 17/17, two-run SHA-256 identical 17/17.
  Focused tests 16/16 (10 new `MccvMinimapBakerTests`); full suite 22 pre-existing unrelated
  failures. Receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/minimap-mccv-bake-2026-12-09.md`.
  **Open:** viewer visual proof operator-owned; scaling the bake beyond the 17-tile sample.
- **Epic 311 E-05 — all-maps donor ledger + expanded targets + WDL gate (2026-12-09, Slice D1).**
  All 3.0.1-8303 maps as donors (89 WDL maps); targets = base + ghost (59/44/15 unchanged) +
  PM4-only (222) tiles; WDL gate = candidate filter, tolerance amended by operator 533 → 100 →
  **133 yd final**; **self-donor added** (original development WDL, byte-identical to the PM4 base,
  own window masked) — best donor for 1,095/1,496 tiles. Union ledger
  `output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` (1,496 chosen + 8,976 candidate
  rows, `donorMap`/`donorBuild`/`wdlDeltaYd` per row) from 5 validated maps + self-donor; full
  89-map batch operator-owned (commands in the receipt, ~10 min/map, resumable). **Fixed a real
  matcher defect** in `wdl_cell_matcher_fast.py` (reversed-patch FFT SSD → spurious exact zeros +
  rot180-shifted transform labels; `antiTranspose` duplicated `transpose`); brute-force validated.
  CLI `--tolerance` gate added (skip + warning, never silent); atlas regenerated in place: 741
  tiles (donor-proposed 346, pm4-only 222, ghost 44/15, base-only 114), sample seed 3018303
  population 352 → 17 review files via the real CLI (zero ADTs, all pending, `wdlDeltaYd`
  populated; 1 real self-donor donor ADT for `0_0`). Verifier ALL CHECKS PASSED. Receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/all-maps-donor-ledger-2026-12-09.md`.
  **Open:** operator 89-map batch + atlas re-run; client-donor ADT extraction (stand-ins remain
  for 16 of 17 sampled tiles); per-map MPQ archive resolution for review metadata.
- **Epic 311 E-05 — review-gated three-way merge (2026-12-09).** Operator decision: neither donor
  nor base auto-wins terrain; `--propose` writes per-tile review files and zero ADTs, `--apply`
  writes only accepted proposals. Amendment in `specs/311-epic-donor-map-corpus-regeneration/spec.md`.
  Slice A evidence (`evidence/donor-extraction-and-proposal-schema-2026-12-09.md`) corrected the
  premise: no approved client ships a `development` map; donors are whole client map corpora
  (EmeraldDream, Northrend, …). Slice B landed `ThreeWayProposal.cs`, `ThreeWayMergeEngine.cs`,
  `Pm4ThreeWayMergeSupport.cs` + CLI registration + 6 tests; receipt
  `evidence/three-way-merge-cli-2026-12-09.md`. Independent check: build 0 errors, 6/6 tests,
  propose 0 ADTs, apply 1 ADT, `adt validate` 1/1, non-terrain SHA-256 identical, deterministic.
  **Open:** approved-client ADT format adapter (bounded proof used a real-byte stand-in), donor
  selection policy across the whole corpus, `wdlDeltaYd` from the fast matcher, PM4 ghost/anchor
  byte-level writers. No viewer smoke/visual proof — operator-owned.
- **Epic 311 E-05 — provenance atlas + sampled reviews (2026-12-09, Slice C).** Operator asked for
  proof-in-the-pudding: an atlas of every tile the merge would patch, with source and location, plus
  a random sample of regenerated tiles (not just `0_0`). Delivered
  `output/exports/atlas/three_way_merge_provenance.{png,json}` (519 tiles: donor-proposed 290,
  ghost-rebuilt 44, ghost-no-geometry 15, base-only 163, no-PM4 7; seed 3018303) and 17 real
  `--propose` review files at `output/tmp/three-way-real/sampled-reviews/` (zero ADTs). Script
  `data-harvester/scripts/three_way_provenance_atlas.py` reuses the existing atlas convention.
  Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/three-way-provenance-atlas-2026-12-09.md`.
  Atlas is proposal-level provenance; nothing applied. Independent check: PNG/JSON/counts/fields
  verified, 17 reviews pending, 0 ADTs.
- **Epic 311 E-05 — all-maps donor ledger + minimap→MCCV bake (2026-12-09, Slices D1+E).** D1:
  `build_all_maps_donor_ledger.py` loops every 3.0.1-8303 WDL map → union ledger
  `output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` (1,496 chosen + 8,976 candidates,
  `donorMap` per row; self-donor = original development WDL, own window masked, best donor for
  1,095/1,496; Expansion01 bit-exact on 401). **Matcher defect fixed:** `wdl_cell_matcher_fast.py`
  placed the reversed patch in FFT padding (spurious zeros, wrong transforms, only 7/8 dihedral
  elements) — fixed and brute-force validated; gate default now 133 yd (operator amendments
  533→100→133), over-tolerance rows recorded not dropped. Atlas regenerated: 741 tiles
  (donor-proposed 346, ghost 44/15, base-only 114, pm4-only 222). Full 89-map batch commands are
  operator-owned (receipt §8). E: minimap→MCCV bake via byte-level `MccvMinimapBaker.cs`
  (insert+overwrite, flag 0x40, MCIN/MHDR offset fix), proposal type `MCCV`/`minimap`, CLI
  `bake-minimap-mccv --probe|--propose|--apply|--verify`; brightness `stored = png >> 1` so the
  viewer's rgb*2 multiply reconstructs the minimap. Proof set `output/exports/mccv_minimap_proof/`
  (WDT + 466 ADTs + 2,252 minimaps, 17 seeded tiles baked). Independent check: 16/16 focused tests,
  `adt validate` 466/466, masked non-MCCV identity 17/17, deterministic 17/17. **Open:** operator
  viewer visual proof; approved-client ADT height adapter (D2); full 89-map batch; corpus-wide bake.

- **Spec 305 — PM4 investigation / terrain regeneration.** US1–US3 complete (T001–T026). Amendment A1: translucent PM4 overlay, deterministic MPRR refiner baseline, steep↔shadow hypothesis. A2: `Pm4TerrainFolderExporter` regenerates LK ADT/WDT/WDL folders; real run exported 4 tiles (2 patched, 2 inferred), including `33_38`/`42_49` absent from the source WDT. A3: Titi-derived MPRL contact refinement (±1.6 yd step residual). **Open:** US4–US5, trained refiner, A1.3 steep↔shadow probe re-pointed at the regenerated WDT. Receipts in `specs/305-pm4-investigation-regeneration/evidence/`.
- **Spec 304 — PM4/WL*/LIT forensics.** Phases 0–3, 4D and 4E source work landed. **Open:** T073 live visual proof, Phase 4 LIT rendering (T032–T040), Phase 4C weak-signal UI (T059–T060). REA/Ghidra T044–T053 **deferred by operator**.
- **Spec 275 — asset streaming.** Phases 0/1/3/4/5 + CASC-2 landed. **Open:** Phase 2 MPQ lookahead, operator flight captures T020/T027.
- **Spec 279 — PM4 format comprehension.** T022 closed by a read-only MPRR leaf-shape probe: leaves are variable-size power-of-two squares (1..32) in a 256-root quadtree forest; all four fixtures partition 512x512 exactly once; small leaves correlate with steep donor normals on 14_50 (57.98x, shuffled control −0.0001). Receipt: `specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md`. No production rendering change; T021/T023/T024 remain open.
- **Documentation reality pass (2026-12-06).** Audit at `docs/audits/2026-12-06-doc-reality-audit.md`: 25 findings (14 High / 9 Med / 2 Low) across 36 docs. Remediated: 8 `docs/wowdev-wiki/` claims, 4 UI-control counts (194→198), refuted MPRR 4-byte framing in `docs/architecture/pm4-chunk-semantics.md`, and stale status headers in Specs 286/304. Historical release snapshots (194 controls) left intact. No code/tasks/memory-bank changes beyond this handoff.
- **PM4 Terrain overlay X-Ray fix (2026-12-06).** Operator reported the overlay looks x-ray-like. `Pm4TerrainOverlayRenderer` ignored the `xRay` flag (A1 regression) and always disabled depth test. Restored `xRay` gating: X-Ray off → depth test + polygon offset (-1,-1) so the overlay sits on the surface; X-Ray on → draw on top. A1's low alpha retained. Build 0 errors; **live visual confirmation operator-owned**.
- **PM4 coverage-gap program (2026-12-06).** Register `specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md`: 37 questions, 3 Resolved / 2 Refuted / 17 Partial / 12 Open / 3 operator-blocked; SC-005 full-comprehension claim explicitly withheld. Rank-1 test Q11 (`MPRL._0x14`) **Resolved**: polygon edge ordinal with `−1`/`0x3FFF` interior sentinel, 88.10% vs 26.16% shuffled, 2,406/2,406 interior markers; rivals refuted. Receipt `phase-2e-mprl-0x14-2026-12-06.md`. Reference §2/§3.12/§4.2/§4.7/§4.13/§7/§9 rewritten to lead with the verified 16-byte MPRR quadtree; refuted 4-byte framing retained as history. Next ranked tests: Q02 MSHD rectangle, Q19 adjacency-component metric.
- **PM4 core integration with Titi's naming (2026-12-06).** Operator directed that new knowledge enter code, not just docs, and that Titi's names win. `Pm4MprlEntry` fields renamed to Titi's `TileId`/`TouchedMsurIndex`/`PolygonEdgeIndex`/`InteriorMarker` (byte layout unchanged); `MprrTerrainGrid` now exposes Titi-named `MprrLeaf`/`MprrInnerNode`, `Leaves`, `InnerNodes`, `LeafSizeHistogram`, `MaxDepth`, `LeafAt(x,y)` while preserving all existing behavior. 15 focused tests pass; full PM4 suite 236/236; build 0 errors. Naming authority: Titi's PM4.md URL. No rendering change; visual proof operator-owned.
- **M2 footprint axis-convention fix (2026-12-06, Spec 279 phase-2f).** `PlacementAlignmentService.ProjectFootprintCells` had grid X/Y swapped relative to Titi's MPRR cell axes (cell x along world −Y, cell y along world −X); fixed (grid x from placement Y), the probe's WMO projection aligned to the same convention, and a convention-pinning test added. Probe re-run on the same 10 tiles: micro recall 0.6191 vs 0.1035 shuffled-placement / 0.2956 shuffled-label controls; walkable-in-footprint 0.1942 vs 0.2220. Disposition SUPPORTED as a placement/scale constraint signal; Q16 unchanged. Receipts: `phase-2f-m2-terrain-footprint-2026-12-06.md` correction section, Spec 305 US3 amendment, reference §7 follow-up.
- **Titi upstream check + Q02 MSHD rectangle probe (2026-12-06).** Fetched current Titi PM4.md (101,885 bytes) vs local snapshot (19,889): 942 insertions / 82 deletions, including a new "Community update of 2026-12 (parp-tools d0d86151, spec 304)" section and expanded generation rules. Delta receipt: `specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md`. Rank-2 test Q02 run via new read-only `inspect pm4 mshd-rectangle` probe: all three documented positive groups reproduce bit-exactly; fit `0.9019` vs shuffled-group `0.7370` and random-rectangle `0.4977`; `b=1` arm 140/140 zero-surface tiles; MSVT-span arm `r=0.7242`/`0.7298`; Mdbh-count rival refuted under that metric. Disposition **Partially answered** — rectangle description supported, rival (b) clamped geometry spans not excluded, exact origin U. Receipt `phase-2g-mshd-rectangle-2026-12-06.md`; T030B added; register Q02 + reference §7 Q21 updated. Build 0 errors; 10/10 focused tests. No runtime/visual proof.
- **Q19 MSLK adjacency-component probe (2026-12-06).** Rank-3 test, the only Q-row previously Open. New read-only `inspect pm4 mslk-adjacency` probe with six explicit metrics and union-find components. **34.4% claim Refuted** — not reproducible under any metric (closest `C_flag1` 0.4383, 9.43 pp away); upstream retracts it; plausible origin is a per-tile polygon-level unlinked share (corpus 9.33%, 6/276 tiles ≥34.4%). One-way 1,417 = 1,114 absent-target + 301 metric-definition + 2 genuine asymmetry. Positive controls 0.9793/1.0000; negatives 0.0000/0.0090/0.1274 (random-pair absolute <0.10 threshold missed, retained as limitation). Receipt `phase-2h-mslk-adjacency-component-2026-12-06.md`; T032A added; register Q19 + reference §7 Q19 updated; register now 0 Open Q-rows. Build 0 errors; 6/6 focused tests. No runtime/visual proof.
- **PM4 research harness (2026-12-06).** Operator asked for an automatic testing harness. Built `inspect pm4 research status|validate|run|next` over a 37-row manifest (`specs/279-decode-pm4-format/evidence/research-manifest.json`, seed 20261206). Report/recommend-only: runs registered probes, validates §9.2 receipt shape, detects status drift, ranks next format question. `status` found real Q11 drift (register Partially answered vs receipt Resolved); register + manifest synced to Resolved, counts now Resolved 4 / Refuted 3 / Partially answered 16 / Open 11 / Operator-blocked 3. `next` excludes task/residual rows via `kind` field. Research program run: `status` 0 drift; `validate` 37 receipts / 0 hard errors / 166 soft warnings; `run` 10 passed / 0 failed / 32 skipped; `next` → Q02. Build 0 errors; 9/9 harness tests. Receipt `research-harness-receipt-2026-12-06.md`; README `research-harness-README.md`. Cannot generate hypotheses, resolve operator-blocked rows or prove runtime/visual behavior.
- **Q02 stored-vs-computed rectangle follow-up (2026-12-06, harness `next`).** New read-only `inspect pm4 mshd-rectangle-origin` probe with wrong-group/shuffled controls, companion-ADT MODF extents and cross-axis reconciliation. **Partially answered, leaning COMPUTED**: STORED refuted in three tested forms (tile-alignment `0.3937`, discrete endpoints `72` distinct over `127`, same-`b` constancy `0.3333`); COMPUTED supported for MSVT/MSCN/ADT-MODF (`r=0.9776/0.9776/0.8471`, wrong-group separation 3.3–13×, `223/242=0.9215` margins within one tile span, median `+28.53 yd` reproducing upstream `+28 yd`). Three cross-axis correlations reconciled as group-level shared-geometry effects (each collapses under wrong-group). Exact origin still U; 19 margin outliers and 2 geometry sources inconclusive; no byte-level rectangle object located. Receipt `phase-2i-mshd-rectangle-origin-2026-12-06.md`; T030C added; register Q02 + reference §7 Q21 + manifest updated; harness now runs the new probe. Build 0 errors; 8/8 focused tests. No runtime/visual proof.
- **Q05 MSUR._0x1c placement-Z probe (2026-12-06, harness `next`).** New read-only `inspect pm4 msur-placement-z` probe with 3×3-tile MODF/MDDF matching, equal-elevation/scaled counterexamples, bit-0x04 liquid floors and shuffled/wrong-tile controls. **Partially answered**: placement Z strongly supported (`1052/1066 = 0.9869` bit-exact placement-object arm vs external `1057/1061 = 0.9962` not exactly reproduced; `920/993 = 0.9265` grouped; shuffled control `1/993 = 0.0010`, 50× MAE increase); scaled counterexample unchanged, equal-elevation `453/509 = 0.8900`. Bit-0x04 class-20/21 liquid-height reading supported on a small population (0/2 placement matches, 6/10 near named canal/moonwell/ziggurat heights). Build-drift rival untested (operator-owned); 56 equal-elevation residuals unclassified; no MLIQ/MH2O bytes read. Receipt `phase-2j-msur-placement-z-2026-12-06.md`; T030D added; register Q05 + reference §7 Q05 + manifest updated; harness now runs the new probe. Build 0 errors; 6/6 focused tests. No runtime/visual proof.
- **Titi upstream delta + stage-1 generator probe (2026-12-07, Spec 279).** Re-fetched Titi PM4.md: 42,112 bytes vs prior 101,885 (469 insertions / 1,050 deletions). New `How the generator was built` section (L313–355) is the first upstream statement of a two-stage mesh reconstruction — stage 1 per model in model coordinates (WMOs only, shared by every placement), stage 2 per placement in float32 world coordinates — matching the operator-relayed Titi quotes. Delta receipt `titi-upstream-delta-2026-12-07.md`. Delegated a read-only `inspect pm4 generator-stage` probe: inverse MODF transform maps MSUR rings to model coordinates, grouped by resolved model, with self/different-model/shuffled controls. **Partially answered**: real per-model signal `3,236/36,442 = 0.0888` vs 0/1,815 different-model and 0/22,335 shuffled; too low to confirm stage 1 as stated. 50.5% polygons unmatched, 39% of matched rings ambiguous, 88 models excluded by caps; PM4 stores only post-stage-2 rings. Receipt `phase-2k-generator-stage-2026-12-07.md`; manifest row added (`rowId: null`); register unchanged. Build 0 errors; 9/9 focused tests. No runtime/visual proof. An unrequested About-box credit line was reverted.
- **Direct stage-1 reconstruction probe (2026-12-07, Spec 279 phase-2l/2m).** Built `inspect pm4 stage1-reconstruct`: reads WMO MOPY/MOVI/MOVT source triangles, applies Titi's directed merge + own-floor cut + step-group removal in model coordinates, compares reconstructed rings to PM4 model-space rings. Phase 2L hit a coverage blocker (0/251 models had loose WMO source; the client stores WMOs inside MPQs). Phase 2M added an MPQ-backed source resolver via the existing `MpqArchiveCatalog` (delegate adapter so PM4 does not reference IO) and fixed two probe-local reader bugs (chunk data offset off-by-8; byte-reversed chunk tags `REVM`/`PGOM`/...). **Coverage resolved: 251/251 models via MPQ; claim not established.** Bounded-sample run (`--max-triangles-per-group 150`, 848 groups truncated): 142,010 triangles in, 78,139 rings out; near-match `737/78,139 = 0.0094` vs unmerged baseline `379/78,139 = 0.0049` and shuffled `0`; **positive-self control failed** (`69,726/78,139 = 0.8923`), so the ring metric is not clean. Receipts `phase-2l-stage1-reconstruction-2026-12-07.md` (blocker) and `phase-2m-stage1-mpq-coverage-2026-12-07.md` (coverage + result). Build 0 errors; 20/20 focused tests. No runtime/visual proof.
- **Stage-1 performance + ring-identity fix (2026-12-07, Spec 279 phase-2n).** Follow-up to phase-2m. Adjacency-indexed merge (edge→polygon map keyed by welded directed endpoints; `MergeLegacy` retained as the equivalence oracle), spatially indexed cut (cutter data computed once, uniform XY grid, scratch buffers; `CutLegacy` retained), canonical ring key/matcher, centroid-cell ring index; self-match short-circuits true and degenerate/duplicate-corner rings are excluded and counted. New `Pm4Stage1ReconstructionIndexes.cs` holds `VertexWelder`/`CutterGrid`/`RingMatchIndex` so the probe stays at 1,817 lines. **Uncapped run completes in 266.8 s** (phase 2M: >26 min, did not finish): 1,059,943 triangles in, 505,990 rings out, 70,184 degenerate excluded, denominator 435,806; near `4,288/435,806 = 0.0098`, exact `2,908/435,806 = 0.0067`, baseline `1,862/435,806 = 0.0043`, shuffled `0`, **positive-self `435,806/435,806 = 1.0000` (fixed)**. Diagnostics `merge-pair-checks=2,096,536`, `cutter-tests=60,677,688`, `match-comparisons=9,058`. Claim still `partially-answered` (0.98% is ~2.3× baseline, far below 0.5). Receipt `phase-2n-stage1-performance-2026-12-07.md`. Build 0 errors; 26/26 focused tests. No runtime/visual proof.
- **Stage-1 controlled fixture (2026-12-07, Spec 279 phase-2o).** Follow-up to phase-2n. Added `--no-cut`/`--cut none`, `--single-placement`, `--face-rule current|authority`, a single-placement MODF filter, corner/area histograms, centroid offset, a model→placement→model round-trip residual and a current-vs-authority transform delta. New `Pm4Stage1ReconstructionDiagnostics.cs` keeps the probe at 1,964 lines. **92 single-placement models** (≥5 floor). Cut ON vs OFF: near `2,243/129,841 = 0.0173` vs `2,857/154,603 = 0.0185` (+0.12 pp), exact `0.0099` vs `0.0109`, centroid offset `11.45` vs `10.58` yd — **the cut is not the primary cause**. Constants audit: current face rule selects `290,331` faces vs authority `12,314` (23.6×); current-vs-authority transform max delta `139.85` yd; round-trip residual `0.0033` yd. Authority-rule arm: near `177/6,218 = 0.0285`, but only 6,218 rings vs 34,453 PM4 rings (under-selects). Evidence points to **(a) the transform plus the source-face rule**, not (b) the cut; stage-2 is not needed to explain the gap. Receipt `phase-2o-stage1-controlled-fixture-2026-12-07.md`. Build 0 errors; 33/33 focused tests. No runtime/visual proof.
- **Stage-1 exact face rule + transform fit (2026-12-07, Spec 279 phase-2p).** Follow-up to phase-2o. Implemented Titi's exact collidable predicate `0x08 OR (0x20 AND NOT 0x04)` plus the separate walkable filter (unit normal z ≥ 0.6), and added a per-model translation/yaw fit. **The exact rule is a real correction:** 60,904 faces (current 290,331; phase-2o authority 12,314), 30,934 rings vs 34,453 PM4 (0.90×), near-match `2,829/30,934 = 0.0915` (5.3× the current 0.0173), histograms aligned (sub-0.01 yd² fragments 11,910 → 109). **The transform is ruled out as a per-model translation:** offset spread 37.96 yd (not constant) and applying the fitted translation drops near matches 2,829 → 0; a yaw fit also gives 0. Remaining gap is shape/selection (merge/cut/stage-2), not a rigid transform. New `Pm4Stage1ReconstructionWmoSource.cs` keeps the probe at 1,662 lines. Receipt `phase-2p-stage1-face-rule-transform-2026-12-07.md`. Build 0 errors; 38/38 focused tests. No runtime/visual proof.
- **Stage-1 matched-pair shape audit (2026-12-07, Spec 279 phase-2q).** Follow-up to phase-2p. New `Pm4Stage1ShapeAudit.cs` classifies the 28,105 non-matching exact-rule rings by nearest-centroid pairing: **over-merge 3,998 (14.23%)**, **under-merge 3,087 (10.98%)**, **cut remainder 266 (0.95%)**, **stage-2 alteration 2,516 (8.95%)**, **unclassified 18,238 (64.89%)**. All four attributed classes separate from the shuffled control (real/shuffled 2.80×/2.35×/36.6×/15.3×); matching control is 0 in every non-match bucket. **Over-merge is the largest attributed cause; cut remainder is negligible.** The dominant outcome is unclassified, so the classifier does not close the gap. Receipt `phase-2q-stage1-shape-audit-2026-12-07.md`. Build 0 errors; 47/47 focused tests. No runtime/visual proof.
- **Stage-1 many-to-many ring-set alignment (2026-12-07, Spec 279 phase-2r).** Follow-up to phase-2q. New `Pm4Stage1RingSetAlignment.cs` replaces nearest-centroid pairing with XY area-overlap (Sutherland–Hodgman convex clip, uniform grid, coverage threshold 0.8). **Unclassified only modestly reduced: 18,238 (64.89%) → 16,062 (57.15%)** — 2,176 rings recovered (11.93% of the former bucket, 7.74 pp). New classes: over-merge 2,076 (7.39%), under-merge 2,943 (10.47%), cut remainder 6,917 (24.61%), stage-2 107 (0.38%). Most recovered rings landed in **cut remainder**, inflated by one-way containment in very large PM4 rings; stage-2 collapsed 2,516 → 107 for the same reason. Matching control 0 in every non-match bucket; shuffled control separates. Receipt `phase-2r-stage1-ring-set-alignment-2026-12-07.md`. Build 0 errors; 54/54 focused tests. No runtime/visual proof.
- **Stage-1 cut-remainder refinement (2026-12-07, Spec 279 phase-2s).** Follow-up to phase-2r. Added two guards to the cut branch: two-way area ratio `min/max >= 0.1` and boundary contact (a reconstructed corner within 0.05 yd of the PM4 ring boundary). **The cut bucket was inflated:** 6,917 (24.61%) splits into **718 genuine cut remainders (2.55%)** and **6,199 containment artifacts (22.06%)**. Two-way guard fails 4,577/6,917 (66.2%), boundary guard fails 5,496 (79.5%); only 718 (10.4%) pass both. Over-merge, under-merge, stage-2 and unclassified are unchanged, so the attributed total stays 12,043 (42.85%). Cut separation improves 2.13× → 5.30×; containment artifact is only 1.99× (weak residual). Receipt `phase-2s-stage1-cut-refinement-2026-12-07.md`. Build 0 errors; 61/61 focused tests. No runtime/visual proof.
- **Research driver + probe-spec emitter (2026-12-07, Spec 279).** New `pm4 research drive` and `pm4 research spec` orchestration layer (`Pm4ResearchDriveSupport.cs`). `drive` loops `next` → run the registered probe → write a §9.2 receipt stub → set the manifest `probed` flag → optional git commit, with `--max-iterations`, `--stop-on-failure`, `--dry-run`, `--no-commit`; if the next question has no probe it emits a structured `probe-spec.json` and stops. `spec` emits that JSON (question, rivals, controls, expected output, suggested probe name, ready-to-paste manifest registration). The harness stays report/recommend-only; the driver never promotes a status. Build 0 errors; 10/10 ResearchDrive tests + 10/10 ResearchHarness tests. Receipt `research-driver-receipt-2026-12-07.md`. **Still hand-guided:** implementing a probe for a question that has none, reading the numbers and authoring the real disposition, promoting a status, and all operator-owned proof.
- **Q07 MSLK flag-bit geometry probe + first live driver run (2026-12-07, Spec 279).** Implemented the probe the driver emitted (`Pm4MslkFlagBitProbe` + `pm4 q07-remaining-mslk-0x00-bits`), registered it, and ran `pm4 research drive --max-iterations 1` live: Q07 ran (exit 0), a receipt stub was written, the manifest `probed` flag set, and the driver committed (`f6841725`). **Geometry rivals resolved:** flag `0x01` fully shared edge (`669,956/669,956 = 1.0000` on-target and collinear, zero separation), flag `0x04` non-collinear (`0.27%` collinear), bit `0x08` higher target (`95.92%` higher, mean `+1.08` yd). Flag `0x02` partly supported (`54.25%` collinear vs `0.27%` for `0x04`). Bit `0x10` locality untested, so Q07 stays `Partially answered`. Positive control `673,910/673,910 = 1.0000`; shuffled-label separation `0.3445` (absolute `<0.50` arm not met because the corpus base rate is `65.56%`). Receipt `phase-2t-mslk-flag-bits-2026-12-07.md`; driver stub `research-drive-Q07-2026-12-07.md`. Build 0 errors; 9/9 focused tests. No runtime/visual proof.
- **Q09 MSPV/MSPI path-kind probe + second live driver run (2026-12-07, Spec 279).** Implemented the probe the driver emitted (`Pm4MspvMspiPathKindProbe` + `pm4 q09-mspv-mspi-path-kinds`), registered it, and ran `pm4 research drive --max-iterations 5 --stop-on-failure` live: Q09 ran (exit 0), receipt stub written, manifest `probed=true`, committed (`846fb561`), then the driver hit Q18 (no probe) and emitted its spec. **Verticality confirmed** (99.98–100% vertical wall quads); **portal-centre rival reproduced exactly** (`447,759/824,318 = 0.5432`, complement `0.4568`); strict bottom-on-source/top-on-target contact **not supported** (`0.0001` for 4-index) but secondary any-edge metrics show ~half the quads touch both boundaries. Drops/jumps/portals/traversability roles remain unlabeled, so Q09 stays `Partially answered`. Controls: positive `0.5432` pass, shuffled `0.0000` pass, wrong-target `0.0000` pass. Receipt `phase-2u-mspv-mspi-path-kinds-2026-12-07.md`; driver stub `research-drive-Q09-2026-12-07.md`. Build 0 errors; 11/11 focused tests. No runtime/visual proof.
- **Q18 stretched-surface vertical-extent probe + third live driver run (2026-12-07, Spec 279).** Implemented the probe the driver emitted (`Pm4StretchedSurfaceVerticalExtentProbe` + `pm4 q18-what-sets-the-vertical-extent-of-stretched-0`), registered it, and ran `pm4 research drive --max-iterations 5 --stop-on-failure` live: Q18 ran (exit 0), receipt stub written, manifest `probed=true`, committed (`6f0b32a5`), then the driver hit Q20 (no probe) and emitted its spec. **Neither named rival explains the vertex Z:** on 100,920 stretched `_0x1c == 0` surfaces (352,219 vertices), ground (MCVT) median residual `42.10` yd / within-0.1 rate `0.0009`; water (MH2O) median `18.82` yd / within-0.1 rate `0.0055`. Water is the better rival but both are far above tolerance, so the result supports the "other vertical extent source" rival. Controls separate (shuffled ground `+65.18`, shuffled water `+82.42`, wrong-tile `+5.72`/`+9.14`); missing companion does not crash. Q18 stays `Partially answered`. Receipt `phase-2v-stretched-surface-vertical-extent-2026-12-07.md`; driver stub `research-drive-Q18-2026-12-07.md`. Build 0 errors; 10/10 focused tests. No runtime/visual proof.
- **Q20 / Q03 / Q08 / Q13 / Q14 probes + live driver runs (2026-12-07, Spec 279).** Fixed `next` ranking (`9f9f3418`) so unprobed questions outrank probed ones regardless of priority, then implemented and ran all remaining analyzable `Q01`–`Q20` probes via `pm4 research drive`: **Q20** (`phase-2w`, `fdcce718`/`9bb4ca0c`, 9/9 tests) MSUR floor median `53.3060` yd vs MPRL `24.7246` yd — neither usable at 0.1 yd, MPRR has no terrain Z; **Q03** (`phase-2x`, `99fd0dac`/`e1032ccf`, 6/6 tests) addressed-topology same-class `0.9902` vs shuffled `0.2717` / wrong-target `0.5649` across all 7 classes incl. `0x14`/`0x15`, placement linkage sparse (`0.0143`); **Q08** (`phase-2y`, `2fc48ec5`/`b9c7b0be`) `1,273,335/1,273,335` constant `0xFFFF` across present/absent targets with `0.0000` control deltas, refuting presence-varying bits; **Q13** (`phase-2z`, `417c035d`/`33f3d349`) single-tile `00_00`: `10/10` MDBI = MODF uniqueId (`0/10` controls), `16/16` non-empty MDBF are WMO paths (`8` exact + `8` destruction variants); **Q14** (`phase-3a`, `c14f048f`/`ad5bceec`, 10/10 tests) `2,684/2,684` MDSF→MSUR & MDOS→MDBI-pool, legacy reading refuted (`1/526`), weak negative controls keep status `Partially answered`. No runtime/visual proof.
- **PM4 research doc-facts automation (2026-12-07, Spec 279).** Committed in `5d72afac` and extended to all three managed PM4 docs (`docs/research/pm4-format-reference.md`, `docs/wowdev-wiki/pm4-pd4-draft.md`, `docs/wowdev-wiki/pm4-data-relationships.md`). `pm4 research docs [--dry-run|--check]` regenerates the marker-delimited per-chunk "Measured facts" table in all three docs (`16` chunks, `15` rows with findings, `0` missing receipts; `pm4 research docs --check` reports all 3 `current`; prose outside markers preserved) and `pm4 research drive` updates them automatically unless `--no-docs`. `31/31` harness/drive/docs tests pass. No runtime/visual proof.
- **`wl-draft.md` §5.4 liquid renderer alignment (2026-12-07, Spec 304).** Added `WlDisplayProcessor.ComputeVertexNormals` (upward `+Z`) and `ShouldSkipWlFragmentForBakedCoverage` (`MH2O`/`MCLQ > WL*`), and updated `LiquidRenderer.cs` (no `WorldScene`/`ViewerApp` members) for per-vertex normals, magma wave/caustic suppression (`uWaveScale=0`), per-tile baked-over-`WL*` overlap arbitration (`ArbitrateWlAgainstBakedLiquids=true`), and back-to-front draw sorting. Updated `wl-draft.md` §7. `WoWViewer.csproj` builds `0` errors (`VerifyUiReference` pass); `14/14` `WlDisplayProcessor|LiquidConvergence` tests pass. **Live visual confirmation operator-owned.**
- **Harness `research-question` unlock + T021 live driver run (2026-12-07, Spec 279).** Committed in `5d72afac` (`research(pm4): doc-facts automation, research-question unlock, and T021 live drive run`). Extended `next`/`spec`/`drive` via `IsAnalyzableKind` to accept `research-question` alongside `format-question`, unlocked the 6 concrete read-only rows (`T021`, `2D residuals`, `P3 nodes`, `2A roles`, `Absent targets`, `P1-H2/H3`), wired `Pm4PointReferenceProbe` as `t021-point-reference` (`Pm4PointReferenceSupport.cs`), and ran `pm4 research drive` live (`22s`, exit `0`). Across `502` files (`1,273,335` links): `source-zero-based` subtype edge ordinal separates strongly (`OtherBnd=674,013`, `AuxEdge=143,325`, `AuxPlane=536,142` vs `source-shift-1-control` `137`/`71`/`3,120`), while all point-index candidates stay <= `0.2%` / fail vs hashed control (`source-MSCN` `Both=1` vs `209`; `source-MPRL-raw` `0`; `source-MPRL-ZXY` `10`). Driver wrote `research-drive-T021-2026-12-07.md` and set `T021` `probed=true`. `39/39` focused tests pass; `docs --check` `current`; `status` `0` drift. No runtime/visual proof.
- **`2D residuals` probe + live driver run (2026-12-07, Spec 279).** Implemented `Pm4SteepnessGeneralityProbe` (`pm4 2d-residuals-whole-map-steepness-generality-mcnr`, `0ffd8186`) and ran `pm4 research drive --max-iterations 5 --stop-on-failure` live (`81486368`, then emitted `probe-spec.json` for **`P3 nodes`**). Across `502` MPRR tiles (`280` with companion root ADTs; `33_38`/`42_49` absent): `201/207` subdivided steep tiles have `small > large` (`187` at `>=2x`), corpus small-leaf steep rate `0.2571` vs large-leaf `0.0251` (`10.24x` enrichment; `14_50` reproduces `57.98x`; all 6 controls pass). Resolved the Phase 2D `MVER`/`MCNR` conflict across `280/280` ADTs (`3,512,320` samples): `MVER` chunk size at `+4` is `4` while `MVER` payload at `+8` is `18`, and `MCVT` normal Z matches `MCNR` byte `+2` (`MAE=0.0152` vs `0.8663`/`0.8660`). Build `0` errors; `36/36` focused tests pass; `docs --check` `current`; `status` `0` drift. No runtime/visual proof.

- **Ground-effects perf regression fix (2026-12-07, Spec 259).** Operator A/B: ground effects ON → sub-1 FPS, OFF → 60 FPS on `Azeroth.wdt` tile `34_24`. Ranked diagnosis: per-instance `RenderInstance` GL churn (dominant steady-state), `GetMdx` forcing synchronous archive read + CPU decode + GL upload on the render thread (regression mechanism), per-frame allocations, `SyncState()` negligible. Fixed in `GroundEffectSceneService.cs` only: existing `IGpuInstancedModelRenderer` path (same as `WmoDoodadController`, guarded by `SupportsGpuInstancedOpaque`, CPU fallback, fade preserved), `TryGetLoadedMdx` + `QueueMdxLoad` instead of `GetMdx`, persistent batch scratch. No density/distance/placement/fade/default change, no instance cap, no new `WorldScene`/`ViewerApp` member, no renderer/reader/tint/UI change. File 616 lines. Build 0 errors. Receipt `specs/259-ground-effects-and-wmo-detail-doodads/evidence/perf-regression-fix-2026-12-07.md`. **Open:** operator A/B re-test and FPS/visual proof; if FPS stays sub-1 with a stationary camera, residual is models that fail `SupportsGpuInstancedOpaque` and needs a separate approved change.
- **PM4 UI refactor continuation (2026-12-08).** Repaired the operator's in-flight, uncommitted PM4 UI refactor so the full solution builds `0` errors and PM4 tests pass `7/7`. New `Pm4SemanticLabels.cs` + `Pm4ObjectIdentityBuilder.cs` (`Pm4ObjectIdentitySnapshot`) were mid-flight and did not compile; fixed 5 files (missing `using WoWViewer.Terrain.Pm4;`, `public` snapshot record, `Pm4File` alias, `ViewerApp.ExportDir`). Wired the previously-orphaned MPRR leaf-class mask/highlight backend into a new "PM4 Terrain Leaf Classes (MPRR)" sidebar section. Updated the PM4 terrain test to the new leaf-type classification. Refactor also removed deprecated features (`Pm4GeneratedPlacements`, `ShowPm4PlacementZ*`, centroids, type-40/80 filters, `Pm4SplitCk24ByMscnRef`). Full detail in `progress.md`. **Uncommitted; live visual confirmation of the leaf-class filter operator-owned.**
- **Inspector readout wrapping (2026-12-08).** PM4/ADT flag rows no longer need shift+horizontal-scroll: `SharedUiWidgets.DrawLabeledValue` now wraps on measured pixel width (`CalcTextSize` vs `GetContentRegionAvail`) instead of a fixed 96-char threshold. Applies to all `StatusReadout` rows. Full solution `0` errors; live visual confirmation operator-owned.
- **Sidebar wrapping + in-app Manual + Titi credit (2026-12-08).** Both dock bodies now `PushTextWrapPos(0f)` so no panel can force horizontal scroll. New `Help > Manual` popup holds the PM4 format reference moved out of the PM4 sidebar; About credits Titi (wowdecomp) for PM4 decoding. UI registry + reference regenerated. Titi upstream delta recorded at `specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-08.md` (new `Ruled out` register; external claims only). Full solution `0` errors; UI doc tests 4/5 (one pre-existing icon-label drift). Live visual confirmation operator-owned.
- **Minimap/PM4 terrain-correlation discovery (2026-12-08).** Read-only: two delegated surveys + two existing CLI probes. Premises corrected (MPRR is classification not height; minimap-alone refuted; PM4↔WMO partly built). steep↔shadow probe BLOCKED — both WDTs are stubs with no embedded tile data; m2-terrain-footprint REPRODUCED 0.6191 vs 0.1035/0.2956 controls (union-level, not identity). Receipt `specs/279-decode-pm4-format/evidence/minimap-pm4-terrain-correlation-discovery-2026-12-08.md`. Next bounded phases P1 (WDT with embedded tiles → re-run steep↔shadow), P2 (MPRR-conditioned refinement vs bilinear vs height_257), P3 (M2-only vs WMO-only footprint overlap) await operator selection. No code/status change.
- **PM4↔minimap↔terrain correlation on real harvested data (2026-12-08).** Corrected the above: real data is the harvested corpora, not stub WDTs. Joined development + residual elevation corpora to 616 real PM4 files: 211/270 tiles join. Two new read-only probes: PM4 collision mask weakly identifies minimap object pixels (+0.02 over shuffled/wrong-tile) but omitting it does not improve height correlation; MPRR steepness is a weak relief proxy (r=+0.29 vs shuffled +0.14) but not a residual predictor. Residual is relief-dominated (r=+0.64); WDL prior underestimates relief by ~196 yd. **Dominant refinement target is relief compression, not object omission.** Receipt `specs/279-decode-pm4-format/evidence/pm4-minimap-terrain-correlation-real-data-2026-12-08.md`. Next: P1 MPRR-conditioned relief restoration vs bilinear; P2 per-pixel MPRR↔height-gradient; P3 WDL relief calibration baseline.
- **Spec 306 authored — PM4/MPRR signal completeness + missing-ADT input (2026-12-08).** New spec/plan/tasks at `specs/306-pm4-mprr-signal-completeness/`, registered in STATUS. Goal: PM4 as input where no ADT exists (WoWMuseum context), MPRR completeness, hidden signals, subdivision depth. Harness `next` → `P3 nodes`.
- **Spec 306 Phase 1/2 full-corpus results (2026-12-08).** Ran `mprr-leaf-shape` on **all 616** PM4 files: 114 are empty stubs (blocks=0); all 502 with data partition exactly (0 gaps/overlaps, square power-of-two leaves). Depth varies: 288 reach 1×1 (depth 5), 127 depth 4, 11 depth 3, 76 flat depth 0 — the format supports 1×1 but not every tile uses it (corrects the 5-tile sample). Hidden-byte probe on all 616: +0x06/+0x07 constant zero across 4,287,660 blocks. Receipts: `evidence/mprr-subdivision-depth-full-corpus-2026-12-08.md`, `evidence/mprr-hidden-byte-probe-2026-12-08.md`.
- **Spec 306 index/sentinel probe (2026-12-08).** Operator correction: PM4 non-values are often indexes/sentinels/windows. `mprr_index_sentinel_probe.py` on all 616 files: MPRR leaf `+0x00`/`+0x02` is a **validated in-bounds MPRL window** (133,482 non-empty, 0 out-of-bounds, lengths 1–22; 3,114,391 count-0 = valid empty windows). MPRL `+0x16 == 0x3FFF` interior sentinel confirmed on 48,887/178,588 records. `+0x06` constant 0 across 3,247,873 leaves — never a non-zero sentinel; padding vs always-"none" sentinel unresolved. Receipt `evidence/mprr-index-sentinel-probe-2026-12-08.md`.
- **Spec 306 absent-tile + rare-bit probes (2026-12-08).** (a) `pm4_absent_tile_reconstruction_probe.py`: 1,114 cross-tile links point to **59 absent tiles**; existence, adjacency and surface-count lower bounds recoverable from links (`29_47` ≥2,799 surfaces, `47_16` ≥3,621). (b) `pm4_rare_bit_probe.py`: every rare-but-non-zero bit in MPRR/MPRL/MSLK maps to a known field's value range (large child indices, float mantissa, known flags) — **no unexplained hidden bit band**. Receipts `evidence/pm4-absent-tile-reconstruction-2026-12-08.md`, `evidence/pm4-rare-bit-probe-2026-12-08.md`.
- **Spec 306 headless PM4→GLB export (2026-12-08).** `pm4_glb_export.py` (pure-Python glTF 2.0 writer, no external lib): real tile `14_50` → 3,166 collision triangles / 3 classes / valid 153,972-byte GLB; ghost mode → 59 absent tiles as diagnostic quads / valid 13,544-byte GLB. Viewer already has `Pm4GlbExporter` (live-world path); this is the headless proof path. Receipt `evidence/pm4-glb-export-2026-12-08.md`.
- **Spec 306 ghost-tile reconstruction from PM4 links (2026-12-08).** Operator rejected the WoWMuseum 335-dev ADTs (untrusted). Reconstructed the absent tiles' **portal boundaries** from the PM4 cross-tile links: each link's `MspiFirstIndex`/`MspiIndexCount` window selects MSPI→MSPV portal quads in the source tile; transformed to world space they are the absent tile's boundary. **44 of 59 absent tiles** have recoverable portal geometry (571 polygons); the GLB also carries a centre marker for **all 59** absent tiles. Valid 111,216-byte GLB, 45 primitives, at `wow-viewer/output/exports/pm4_glb/ghost_portals.glb`. 15 are anchor-only links. Real PM4-link data, not a third-party ADT. Receipt `evidence/ghost-portal-reconstruction-2026-12-08.md`.
- **Spec 306 merged Museum + PM4-restored map (2026-12-08).** `inspect pm4-investigation export-folder` → 616 PM4-derived LK ADTs (all inferred). `merge_museum_pm4_map.py` copied the Museum map folder (2,303 ADTs), overlaid the 616 PM4 ADTs, copied the 616 PM4 files (SHA-256 intact), merged the WDTs (union 2,361 tiles). Output `wow-viewer/output/exports/merged_development/`: 2,364 ADTs, 616 PM4 files, valid LK WDT; sample PM4 ADT passes `inspect adt validate`. **Tradeoff:** PM4 ADTs are terrain-only, so the 552 overlapping Museum ADTs lose their MDDF/MODF objects; 1,751 Museum-only tiles keep theirs. Receipt `evidence/merged-museum-pm4-map-2026-12-08.md`. Queued: Phase 0 join manifest, Phase 3 input contract, extend rare-bit probe to MSUR/MSVT/MSCN/MSHD/MDB*. No production code/training/GPU.
- **Steep↔shadow measured + merge rebuilt "against the Museum" (2026-12-08).** Operator corrections: the steep↔minimap-shadow correlation was never measured; the merge replaced Museum tiles; the Museum terrain is WDL-regenerated so the merge must be **against** it; tile `0_0` is a Rosetta stone. (a) `mprr_steep_shadow_probe.py` on 207 joined tiles: `corr(steep, luminance) = -0.1104` vs shuffled `+0.0001` / wrong-tile `-0.0125`; steep cells 19% darker (`0.3997` vs `0.4924`); `143/207` tiles darker; `corr(steep, gradient) = +0.2056`. Real but weak. (b) `museum_tile_completeness_probe.py`: Museum has 2,364 complete-terrain ADTs (605,184/605,184 chunks), 4,075 MDDF + 3,405 MODF on 1,700 tiles; the 616 PM4 tiles carry **zero** objects; all 59 ghost tiles are in the Museum. (c) `inspect pm4-investigation rosetta-calibrate` on tile `0_0`: real ADT `0..15.2` yd vs WDL `-12..106` yd, `r = 0.0000` under every flip/transpose, no WDL tile above `|r| = 0.0003` — the WDL+MPRL fallback was misaligned. (d) New `MuseumPm4MapMerger` + `inspect pm4-investigation merge-museum-pm4`: Museum base, per chunk only MCVT replaced with `Museum coarse + clamp(MPRR relief, ±1.5 yd)`. Output `output/exports/merged_development_pm4terrain`: 2,364 ADTs, 616 PM4 files, WDT 2,364; MTEX/MDDF/MODF/MCLY preserved 616/616, `|dZ|` mean 0.61 / max 1.50 yd, 264 tiles changed, `inspect adt validate` passes. **Follow-up (same day):** T017 fixed the `FromFallback` frame (both axes ADT placement space; MPRL in-bounds `meanAbs` 0.000 -> 12.975); T018 rebuilt **44 of 59** ghost tiles as ADTs from the MSLK->MSPI->MSPV portal quads (IDW surface, Museum textures/layers/objects kept, 15 geometry-less tiles byte-identical); T019 recomputes MCNR normals from the refined heights. Verified: ghost 44 rebuilt / 15 identical / 0 problems, 1,704/1,748 Museum-only tiles byte-identical, 70/70 PM4/MPRR/HybridTerrain tests. Receipts `evidence/mprr-steep-shadow-correlation-2026-12-08.md`, `evidence/museum-pm4-terrain-merge-2026-12-08.md`. **Open:** the 15 geometry-less ghost tiles stay Museum terrain; WDL/MPRL still do not reproduce the real `0_0` ADT (`r ~ 0`).

- **Ghost portal Z vs WDL (2026-12-08).** `inspect pm4-investigation ghost-portal-wdl`: 44/59 ghost tiles have portal geometry. Per-sample mean within 5 yd `7/44`, `r >= 0.5` `11/44`, but tile-level `|portalMin - wdlMin| <= 5 yd` on **13/44 (30%)**. The portal polygons are vertical walls, so their mean/max are wall tops; the minimum is the ground contact and corroborates the WDL on those 13 tiles (`35_40` 0.05, `50_28` 0.11, `31_20` 0.41, `47_16` 0.54). On the other 31 the portal minimum is far from the WDL (up to 258 yd on `34_42`), so the portal points alone cannot decide the tile Z. Receipt `evidence/ghost-portal-wdl-2026-12-08.md`.

- **PM4 docs + patched ADT set (2026-12-08).** All three managed PM4 docs now carry the 2026-12-08 findings: `docs/research/pm4-format-reference.md` §4.14 + extended §5 coordinates, `docs/wowdev-wiki/pm4-pd4-draft.md` §6 + Appendix B commands, `docs/wowdev-wiki/pm4-data-relationships.md` §7.1; each has a top-summary bullet. `pm4 research docs --check` reports all three `current`. `make_patched_adt_set.py` emits `output/exports/patched_development` with only the **308** ADTs that differ from the Museum (264 refined + 44 ghost), plus WDT and 616 PM4 files; `inspect adt validate` passes on a sample.

- **Byte-level ADT patch fix (2026-12-08).** The first per-chunk merge re-serialised through `LkAdtReader`/`LkAdtWriter`, which drops MH2O and MFBO and can reorder chunks. `MuseumPm4MapMerger` now copies the Museum ADT verbatim and overwrites only the 145 MCVT floats and 448 MCNR bytes per MCNK, based on the Museum's own MCVT so the output is provably Museum terrain ±1.5 yd. Verified: top-level chunk set preserved 555/555, MTEX/MDDF/MODF/MCLY 555/555, `|dZ|` mean 1.16 / max 1.50 yd, `adt validate` passes with MH2O+MFBO present. Patched set regenerated: 593 refined + 44 ghost.

- **Relief removed + liquid grounded (2026-12-08).** The `\` artifact and wonky chunks came from the MPRR refiner's per-vertex relief stepping at every steep/non-steep leaf boundary; MPRR carries no ground Z, so it cannot improve terrain. `MaxMprrRelief` is now `0` and the merger skips unchanged writes, so the Museum terrain is preserved exactly and only the 44 ghost tiles are rebuilt. `mprr_liquid_height_probe.py`: the MPRR liquid-leaf height at `+0x04` is **already grounded** — `53,359/54,065` comparisons (`98.7%`) within 0.25 yd of the ADT's `MH2O` surface, median miss `0.049` yd. `WL*` is not needed to ground it; the remaining use is the 26 tiles with liquid leaves and no `MH2O`. Receipt `evidence/mprr-liquid-height-2026-12-08.md`.

- **Ghost tiles from neighbours + minimap height measured (2026-12-08).** Ghost-tile terrain now comes from the four neighbours' shared edges (exact boundary copy + weighted interior blend), so the tile is seamless; fallbacks are the tile's own `MH2O` liquid surface (terrain within ~2.7 yd of liquid), then a `WL*` body, then the portal IDW. 44 of 59 ghost tiles rebuild, 15 have no geometry. `wl_liquid_grounding_probe.py`: 70 WL* files cover 118 tiles but only 4 ghost tiles. `minimap_height_predictor_probe.py`: a deterministic least-squares minimap→height model is **not usable** — `r = 0.2017`, mean error `104.75` yd vs a `105.73` yd mean-height baseline (0.97 yd improvement). The minimap is a residual signal, not a standalone height source. Receipt `evidence/minimap-height-predictor-2026-12-08.md`.
- **Spec 308 clean development map rebuild (2026-12-08).** Operator suspected the Museum base was fake; `map_source_audit_probe.py` refuted that (352 tiles, 98.13% within 0.1 yd, 330/352 faithful, 9 bad tiles). Built `pm4-investigation clean-development-map`: Museum base, MCVT/MCNR replaced from the real development ADTs on all 352 overlapping tiles, ghost tiles, MH2O fill, trailing-zero trim. **Format correction:** the development root ADT's MCVT is interleaved and relative to the MCNK base height (not grouped/absolute); `ofsHeight` points at the data. Output `output/exports/clean_development`: 2,303 tiles, 405 patched, 1,898 Museum-only, 37 ghost rebuilt, 22 without geometry, 616 PM4 files, WDT 2,297. `adt validate` 2,303/2,303; terrain 13,066,240/13,066,240 within 0.01 yd (mean 0.000000, max 0.000061); non-mesh identity 2,302/2,303 (one `MHDR.ofsMH2O` pointer); two runs byte-identical (2,994 files). Also fixed the interleaved `McvtToDense`/`EncodeNormals` order in the merger. 71/71 PM4/MPRR/HybridTerrain/CleanDevelopmentMap tests pass. Receipt `specs/308-clean-development-map-rebuild/evidence/clean-development-rebuild-2026-12-08.md`. **Live visual confirmation operator-owned.**
- **Spec 308 provenance atlas + Arathi object shift (2026-12-08).** `tile_provenance_atlas.py` renders `output/exports/atlas/development_tile_provenance.png` + `.json` (dev-adt 466, museum 1,821, ghost-rebuilt 37, ghost-no-geometry 15, arathi-basin 16, corrupt-padding 9). All 16 Arathi tiles are Museum-only (no dev ADT); 9 have PM4. `arathi_shift_fit_probe.py` fits a per-tile translation by matching PM4 `MSUR` placement-Z to Museum placement heights: `40_41` (540,-300), `41_41` (110,160), `41_42` (590,-290) yd, hit rates 4.5–8.1%. New `pm4-investigation arathi-object-shift` applies the shift via `AdtPlacementEditor` to 2,618 MDDF + 15 MODF rows on 3 tiles; output `output/exports/clean_development_arathi`, `adt validate` 2,303/2,303, re-fit returns `dx=0 dy=0`. Receipts `evidence/tile-provenance-atlas-and-arathi-shift-2026-12-08.md`, `evidence/arathi-object-shift-2026-12-08.md`. **Visual confirmation operator-owned.**
- **Spec 307 per-tile WDL cell matching (2026-12-08).** Operator correction: the global WDL gate was the wrong test; each tile must be matched separately against the donor WDL field, including terrain cells and rotation/mirror. `wdl_terrain_cell_matcher.py` now runs all 1,496 development WDL tiles with all 8 dihedral transforms plus translation: **612 exact 17×17 matches** (609 identity, 2 `rot270`, 1 `rot90`), 645 within 1 yd, 651 within SSD 256, median SSD 12,945. Per-tile ledger `output/wdl_cell_matches.json` (`windowY`/`windowX`/`ssd`/`transform`). The global gate had rejected all 1,184 evaluable matches. Receipt `specs/307-hybrid-donor-map-restoration/evidence/per-tile-cell-match-2026-12-08.md`. **Next:** map each exact-match window to the donor `height_257` and patch MCVT/MCNR only.
- **Spec 307 T021–T023 donor mesh transfer (2026-12-09).** Self-donor lane implemented: `MuseumPm4MapMerger.ReadDevelopmentAdtHeight257` builds the 257×257 lattice from a development root ADT, and `PatchTileTerrainFromHeight257` samples it into the source tile's 145 MCVT positions via `DonorHeight257Sampler.SampleTile` and patches only MCVT/MCNR through the existing `WriteTerrain`. **Format finding:** development root ADTs carry **no `MCIN`** (`REVM`+`RDHM`+256 `KNCM`), so the patch walks `MCNK`/`KNCM` directly; each chunk's own base height is preserved so the MCNK header stays byte-identical. CLI `inspect pm4-investigation donor-mesh-transfer --dev-adt --gate --out [--map]` reads `selfDonorGate.acceptedPairs[]`, skips missing/zero-byte ADTs, exports only changed tiles + WDT + PM4. Bounded run on 6 non-flat accepted pairs: 1,397/1,536 chunks replaced, 139 kept; `adt validate` 6/6; `nonMeshDiffs=0` on all 6; two runs SHA-256 identical; 3 synthetic tests + 6 sampler tests green. Receipt `specs/307-hybrid-donor-map-restoration/evidence/donor-mesh-transfer-2026-12-09.md`. **Open:** full 1,073-pair run (T040) and live visual proof are operator-owned; only 54 of 1,260 accepted pairs are usable non-flat (rest are flat-on-flat or reference absent ADTs).
- **Spec 308 WL* terrain prior (2026-12-08).** Operator correction: User Story 2 missed the `WL*` signals and the ±2.7 yd terrain band around the water plane. Spec now has FR-009–FR-011 + SC-006. `wl_terrain_prior_probe.py`: 70 `WL*` files, 76 tiles with a body, 61 with a real development ADT, **15 prior-only** (no dev ADT), 3 `WLW` at ~0 sea level (`17_15..17_18` 0.133, `17_19`/`17_20`/`18_20` −0.002), deep bodies `19_18` −96.3 and `19_19` −163.7, high `34_48` 78.8. Manifest `output/exports/atlas/wl_terrain_prior.json`; receipt `specs/308-clean-development-map-rebuild/evidence/wl-terrain-prior-2026-12-08.md`. **Open:** whether the clean map should write the flat prior for the 15 prior-only tiles or keep Museum terrain; the prior is the input for the future minimap model.
- **Spec 308 weak-signal terrain atlas (2026-12-08).** Operator asked to farm erased/flattened tiles, mark them on the atlas, and derive a rehydration level from adjacent terrain. `weak_signal_atlas_probe.py` classifies every clean-map tile with the v60 signal-class rule: **1,304 weak, 898 strong, 101 other**; each weak tile gets `ownMedian`, `adjacentMedian` (four-neighbour median) and `rehydrationOffset` (e.g. `0_3` flat 0.0, adjacent 15.586). Atlas `output/exports/atlas/development_weak_signal.png` + `.json`; receipt `specs/308-clean-development-map-rebuild/evidence/weak-signal-atlas-2026-12-08.md`. **Open:** whether every flat tile is erased or genuine water (all-zero ocean regions have adjacent 0.0); rehydration itself is future model work.
- **Spec 307 fast whole-field matcher (2026-12-08).** Operator: "cells are too small, compare against entire tiles, not bounded by ADT boundaries; use Python/ML acceleration." `wdl_cell_matcher_fast.py`: FFT SSD over the whole 1025×1025 donor field, 8 dihedral transforms, donor-coverage mask so zero padding cannot match. `--donor-npz`/`--dev-divisor` for the 3.0.1 Northrend WDL. **Open:** the whole-field search can find repeated identical WDL windows, so the exact-match location is ambiguous without the minimap guess; the coverage mask and a tie-break are the next step.
- **Spec 309 map lineage forensics authored (2026-12-08).** Operator: ADTs carry a perimeter water band (Designer Island, DeadminesInstance) that fingerprints lineage and may hold stuffed erased terrain; build a lineage tool from chunk flags + MPRR leaf types. `adt_water_band_probe.py` Phase 0: development corpus 352 tiles, **no perimeter-only band** (49 perimeter-water tiles are fully-water ocean), development MCNK flag reads `0x8000` so the split-format flag layout is unpinned, and the dungeon maps are still in client MPQs. Spec/plan/tasks at `specs/309-map-lineage-forensics/`; receipt `evidence/water-band-probe-2026-12-08.md`. **Next:** pin the flag layout, extract DeadminesInstance/Designer Island, re-run.
- **Spec 310 corpus-wide tile regeneration authored (2026-12-08).** Operator: index a folder of game clients better than the listfile, match every tile visually across the whole corpus, selectively regenerate terrain/normals/textures/layers-alpha/liquid from donors, and let the viewer switch data sources between clients. Spec/plan/tasks/checklist at `specs/310-corpus-tile-regeneration/`. Starting tooling: `multi_era_donor_matcher.py`, `wdl_cell_matcher_fast.py`, `donor_restoration_probe.py`. **Supporting numbers:** fast 3.0.1 cell matcher **861 exact** matches; `donor_restoration_probe.py` on that ledger gives **742 fill-missing**, 122 skip-exists, 632 skip-poor-match; the 3.0.1 store carries `height_257`, `normal_xyz`, `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256` for every matched tile. Phase 0 (corpus index) queued.

## Next bounded action

**Spec 317 — A5 + A6 landed 2026-12-15; operator viewer verdict (T042) is the next step.**
Receipts: [`museum-anchored-2026-12-15.md`](../specs/317-development-map-rebuild/evidence/museum-anchored-2026-12-15.md)
(A5, Museum-anchored smooth residual) and
[`minimap-pm4-wl-merge-2026-12-15.md`](../specs/317-development-map-rebuild/evidence/minimap-pm4-wl-merge-2026-12-15.md)
(A6, minimap + PM4 + WL* + objects merge). State: 1,337 tiles in
`output/exports/development-rebuild/v317-lk-museum-merged/` (264 preserved + 1,073 rebuilt),
`adt validate 1337/1337`, determinism 1,337/1,337, all 14 evaluate checks pass, rebuilt MAE 3.89 yd,
seams 2.21 yd (Museum 2.20), roughness ratio 3.49, anchor 0.0000. Depth cache at
`output/tmp/v317-real/height-fixed/depth-cache/` so **no more depth GPU runs are needed**. Next:
operator opens `v317-lk-museum-merged/` in the viewer (T042) and judges coherence; the 966
Museum-only tiles have no rebuilt counterpart, and the detail-class agreement (0.663) is a
height-based proxy. The earlier Museum A/B handoff is
[`evidence/handoff-2026-12-15-museum-ab-analysis.md`](../specs/317-development-map-rebuild/evidence/handoff-2026-12-15-museum-ab-analysis.md).

**Spec 315's next step is operator-owned.** The engineering lane is at a clean stopping point:
US1, US2, US2b and US3-P7 all have receipts, and the non-vacuous transfer proof now exists on 10
tiles that had no base ADT. **Next bounded step:** operator runs the G5 viewer proof against
`output/exports/donor-brush-matcher/us2b-no-adt-transfer/` using
[`t030-operator-g5-checklist-2026-12-12.md`](../specs/315-donor-brush-matcher/evidence/t030-operator-g5-checklist-2026-12-12.md),
then decides whether to run the full-corpus pass (group the 1,496-tile ledger, then transfer the
1,144 no-ADT tiles with `--blank-missing`; commands in the same checklist). T022/T023 `brush-fill`
stays blocked on Spec 313's C# Zarr reader (no Zstd decoder; `ZarrTileDatasetLoader.LoadTile`
throws), and T027/T029 are blocked behind it. Two open decisions: the default `--threshold-mae` for
the fractal lane, and aligning `brush-library.json` with the existing terrain-art prefab family ids
(open ADR fork).

**Epic 311 texture/alpha harvest (operator's earlier request, NOT done yet): harvest texture and alpha-mask layer
data (MTEX names + per-MCNK MCLY layers + MCAL alpha) from `original_development` and apply it into the
single merged LK ADT set.** The output stays a single LK root ADT; do NOT write split `_tex0`/`_obj0`/`_obj1`
or Cataclysm files. Start from `original_development` root ADTs (per-tile `development_<x>_<y>.adt`), read
their MTEX/MCLY/MCAL (reuse `LkAdtReader`/`AdtTextureReader`), and overlay onto the merged LK ADTs via the
existing `Pm4AdtTerrainExporter`/Slice-H `--museum-textures` precedent, but sourced from `original_development`.
Nothing has been built on this yet (the earlier attempt was mis-scoped to `_tex0` and reverted).

Spec 308 is complete at the source/evidence level: `output/exports/clean_development` is the clean
map (2,303 tiles, 405 patched from the real development ADTs, 37 ghost rebuilt, 22 without
geometry, 616 PM4 files, WDT 2,297). **Next bounded step:** operator opens
`output/exports/clean_development` in the viewer and confirms the 9 previously-bad tiles
(`25_34`, `15_34`, `18_34`, `26_34`, `48_17`, `25_35`, `18_37`, `18_36`, `18_35`) now show the
development terrain, and that objects/textures/liquid are intact. Residual source gaps: 53
zero-byte development ADTs and 22 geometry-less ghost tiles keep Museum terrain; the 61 dev ADTs
outside the WDT are out of scope.

Spec 307 T021–T023 are complete at the source/evidence level: `donor-mesh-transfer` patches
MCVT/MCNR only and exports changed tiles + WDT + PM4. **Next bounded step:** operator runs the full
1,073-pair transfer (T040) into a fresh output root and opens it in the viewer; the bounded 6-tile
run at `output/exports/patched_development/t021-bounded` is the reference for that run.

Research lane (Spec 279): all analyzable `Q01`–`Q20` rows plus `T021` and `2D residuals` are now probed in `specs/279-decode-pm4-format/evidence/research-manifest.json` (37 rows, 24 registered probes, 0 drift; `pm4 research docs --check` `current`; `36/36` harness/drive/docs/2D-residuals tests pass). `pm4 research drive` emitted `wow-viewer/output/pm4-research/probe-spec.json` for **`P3 nodes`** (`p3-nodes-path-node-sub-unknowns-cell-width-row-w`: derive row/cell layout from leaf rects and run headers with a permuted-order control), leaving 4 unprobed `research-question` rows queued (`P3 nodes`, `2A roles`, `Absent targets`, `P1-H2/H3`). **Next bounded step:** implement and register the `P3 nodes` probe from `probe-spec.json` (note: [`Pm4PathNodeProbe`](../../src/core/WowViewer.Core.PM4/Research/Pm4PathNodeProbe.cs) already exists — inspect whether it covers `P3 nodes` or needs extending) and re-run `pm4 research drive`. Operator lane unchanged: run Spec 304 **T073** on the rebuilt viewer — confirm PM4 Terrain at viewer tile `(50,14)` with PM4 Objects and debug bounds off, then X-Ray, both layer toggles and camera travel; repeat the hitch route and capture `[Scene Maintenance]` substep timings if a stall recurs.

## Proof owner

Operator owns all live viewer smoke tests, screenshots, FPS/audio proof, release ZIP verification and tag pushes. Builds and unit tests are not runtime proof (§9.2).

## Gaps

- No live visual confirmation for PM4 Terrain, WL* weld editing or the v0.7.0 UI refactor.
- Release ZIP must be checked to contain `data/population/{0.5.3,3.3.5a}/dialogue_flavor.json`.
- Fully baked GLB tile sets through the export workbench need a separate §9.1 amendment.

## Constraints

Preserve working format readers and `AlphaWdtWriter`; keep core libraries UI-free and Alpha/Standard terrain adapters separate. No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines. `[x]` requires a full §9.2 receipt.

**Worktree note:** `.gitignore` and `imgui.ini` were dirty before this session — preserve, do not commit blindly. Spec 305 research/spec/receipt and `HybridTerrainHeightResolver.cs` also carry uncommitted operator work.
