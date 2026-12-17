# Progress — wow-viewer

- 2026-12-17 · **Epic 321 native paint dump + matcher — ALL OPERATOR RUNS PASSED.** [Alpha WDT fix](../specs/321-epic-native-client-signal-path/evidence/alpha-wdt-fix-2026-12-17.md) · [native match](../specs/321-epic-native-client-signal-path/evidence/native-match.md). Operator: the tooling tried reading ADTs out of the 0.5.3 client, which uses MPQ-compressed alpha WDTs. `AdtNativePaintDumpSupport.RunClient` now reads the map WDT first and, when `AlphaWdtReader.IsAlphaWdt` is true, enumerates tiles with `AlphaWdtReader.ReadExistingTiles` and reads each tile with `AlphaWdtReader.TryReadTile` (new `DumpAlphaTile`: native 64×64 alpha from `McalAlphaPackFull`, 256×256 fallback; layer 0 empty). LK path unchanged. Operator re-ran: 3.0.1 Northrend 736/0, 0.5.3 all maps **1872 written / 0 skipped**, dev 466/0. Operator correction: dev `2_0` must match Azeroth `2_0`, not `31_49` — added `same_coordinate` to `PaintRegionCandidate` + ledger schema and made it the top sort key in `match_region`, the match script and the contact sheet; re-ran the matcher (agent-owned, dumps on disk): dev `2_0` → Azeroth `2_0` is now top, `31_49` demoted. Verified: 98 pytest, ruff clean, 6/6 dump tests, `verify-all.ps1` ALL GATES PASSED. **Next:** Epic 321 T006 (parse-verify dumps), T012 (direct client → output path), T015/T016 (docs); viewer smoke stays operator-owned.

- 2026-12-17 · **Epic 321 Alpha 0.5.3 native paint dump fix LANDED.** [Evidence](../specs/321-epic-native-client-signal-path/evidence/alpha-wdt-fix-2026-12-17.md). Operator: the tooling tried reading ADTs out of the 0.5.3 client, which uses MPQ-compressed alpha WDTs. `AdtNativePaintDumpSupport.RunClient` now reads the map WDT first and, when `AlphaWdtReader.IsAlphaWdt` is true, enumerates tiles with `AlphaWdtReader.ReadExistingTiles` and reads each tile with `AlphaWdtReader.TryReadTile` (new `DumpAlphaTile`: native 64×64 alpha from `McalAlphaPackFull`, 256×256 fallback; layer 0 empty). LK path unchanged; `--tiles` parsing factored into `ParseTileTokens`. New test `Run_ClientAlphaWdt_ReadsTilesFromAlphaWdtNotLooseAdts` (6 dump tests). Verified: build 0 errors; 6/6 dump tests; `verify-all.ps1` ALL GATES PASSED (160 C# tests, 258 pytest, ruff clean). **Next:** operator re-runs `run-operator-runs.ps1 -Only 321T005,321T011` (3.0.1 Northrend dump already passed 736/0).

- 2026-12-17 · **Agent-driven implementation + automated verification scripts LANDED.** [Receipt](../specs/323-epic-harvest-path-consolidation/evidence/verify-all-2026-12-17.md). New `wow-viewer/scripts/verify-all.ps1` (agent-owned gates: solution build, focused C# guard/contract tests, `pytest tests/v316 tests/v319`, `ruff`; pass/fail summary; exit 1 on failure) and `wow-viewer/scripts/run-operator-runs.ps1` (operator-owned MPQ reads: Epic 321 T004/T005/T011, Epic 323 T006, Epic 322 T013; writes each step's raw output into the owning spec's `evidence/` file; regenerates the dev native paint dump from `test_data/original_development` before T011). Verified: `verify-all.ps1` exit 0 — build 0 errors, 159 C# tests, 258 pytest, ruff clean; both scripts parse clean. **Next:** operator runs `run-operator-runs.ps1`; agent records the receipts; viewer smoke stays a human verdict.

- 2026-12-17 · **Disk cleanup + MPQ reader guard.** Freed ~137 GB (I: free 18 → 155 GB): removed `output/tmp/*` except `handoffs/` (donor316 61 GB, v317-real 5.5 GB, v319 4 GB, donor-adt-cache 1.5 GB, v318 1.2 GB), `output/exports/donor-brush-matcher` (8.1 GB), `output/donor-restored-full` (1.4 GB), `output/donor-restored-v3-cohesive` (1 GB), `output/cache`, `output/casc-cache`, and all scratch zarr stores (kept only `output/zarr/donor-archive/`). Kept `output/exports/development-rebuild` (5.3 GB) and the small northrend-prealpha exports. Added `MpqReaderConsolidationTests.cs` (3 tests) enforcing that MPQ parsing lives only in `MpqArchiveCatalog.cs`, the thin wrappers contain no parsing, and no tool references `NativeMpqService` — the clean new MPQ reader path is the only one. Verified: build 0 errors; 3/3 guard tests pass.

- 2026-12-17 · **Epic 323 Harvest Path Consolidation — implementation slice LANDED (T001–T005, T007–T013).** [Evidence](../specs/323-epic-harvest-path-consolidation/evidence/harvest-inventory.md) · [consumer map](../specs/323-epic-harvest-path-consolidation/evidence/consumer-map.md) · [deprecation](../specs/323-epic-harvest-path-consolidation/evidence/deprecation.md) · [contract](../specs/323-epic-harvest-path-consolidation/contracts/zarr-address.md) · [quickstart](../specs/323-epic-harvest-path-consolidation/quickstart.md). The 5 harvest paths are inventoried; the single harvest path is `inspect donor-archive-export` → D316 frames → `v316_dataset.py build` → zarr (quickstart corrected: `--out-frames`, `finalize --build-id`, `verify --rev-id`); the legacy `harvest` NPZ/stream paths (`harvest-tile`, `harvest-map`, `harvest-map-mpq`, `extract-unified`, `harvest-stream`) carry a deprecation notice naming the replacement and the removal condition (deprecated, not deleted); the v50/v60 consumers' signal needs are mapped to the zarr archive with the `mddf`/`modf` gap named; the zarr v3 layout + address grammar contract is verified against the code and linked from `DonorZarrArray`/`DonorArchiveAddress` and `plainfile.py`/`contracts.py`; the verify path now catches an incomplete or corrupt revision (`verify.py` + `tests/v316/test_verify.py`); the contract test asserts the C# and Python readers agree (`tests/v316/test_contract.py` + `DonorArchiveContractTests.cs`). The original tile's chunks predate the 3.0.1 tile by about 10 years; the native 64×64 paint (PAINT1) and the original chunk bytes are kept, not replaced by the downsampled zarr `alpha_256`. Verified: build 0 errors; `pytest tests/v316` 161 passed; ruff clean; `DonorArchiveContract` 5/5 passed. **Remaining (operator-owned):** T006 bounded D316 → zarr end-to-end run, viewer smoke. **Next:** operator T006 + viewer smoke.

- 2026-12-17 · **Operator runs — Epic 320 T011 + Epic 322 T012 PASSED.** Epic 320 T011 real-client byte-equality on the 3.0.1.8303 client root: 1/1 passed (4.5 s, real bytes) ([evidence](../specs/320-epic-archive-layer-consolidation/evidence/byte-equality.md)). Epic 322 T012 byte-equality on `test_data/original_development/World/Maps/development`: 6/6 passed after fixing the real-tile case to compare the no-relocation byte-preserving path (the real ADTs are Cataclysm split-format, not reversed-KNCM) ([evidence](../specs/322-epic-adt-writer-consolidation/evidence/byte-equality.md)). **Still operator-owned:** Epic 321 T004/T005 dump runs + T011 re-run, Epic 320 T013 / Epic 321 T014 / Epic 322 T014 viewer smoke, Epic 322 T013 `adt validate`. Commands: [`operator-commands-2026-12-17.md`](../output/tmp/handoffs/operator-commands-2026-12-17.md).

- 2026-12-17 · **Epic 322 ADT Writer Consolidation — adapter slice LANDED (T005–T011, T015, T016).** [Evidence](../specs/322-epic-adt-writer-consolidation/evidence/adapters-2026-12-17.md). `DevelopmentChunkStitchSupport` (byte-copy + stitched write paths) and `DevelopmentDonorTileTransferSupport` now write through `LkAdtWriter.WriteBytePreserving`; the other 7 adapters were audited and are already thin; new `AdtWriterAdapterTests.cs` (2 tests) asserts no raw chunk byte logic; `LkAdtWriter.cs` links the contract. Verified: build 0 errors; 2 adapter + 6 byte-equality + 16 stitch tests pass. **Operator commands:** [`operator-commands-2026-12-17.md`](../output/tmp/handoffs/operator-commands-2026-12-17.md) (Epic 320 T011, Epic 321 T004/T005/T011, Epic 322 T012, viewer smoke). **Next:** Epic 323 (harvest path consolidation).

- 2026-12-17 · **Epic 322 ADT Writer Consolidation — foundations slice LANDED (T002–T004).** [Evidence](../specs/322-epic-adt-writer-consolidation/evidence/foundations-2026-12-17.md). `LkAdtWriter` gained the ADR 319 `RelocateMcnkPositions` hook (moved verbatim from `DevelopmentChunkStitchSupport`, which now delegates) and the byte-preserving mode (`BuildBytePreserving`/`WriteBytePreserving`); new `AdtWriterByteEqualityTests.cs` (6 tests; real-tile case skips when no client dir is configured). Verified: build 0 errors; 6/6 byte-equality tests; 122 archive tests; 16/16 stitch tests. **Next:** T005–T011 adapter migrations (one ADT write path), then T012–T014 operator-owned byte-equality/validate/viewer smoke.

- 2026-12-17 · **Epic 322 ADT Writer Consolidation — T001 inventory LANDED.** [Inventory](../specs/322-epic-adt-writer-consolidation/evidence/writer-inventory.md). 19 writers inventoried (3 base: `LkAdtWriter` 721, `AdtTerrainWriter` 286, `ContiguousRegionWriter` 444; 2 full serializers: `LkAdtWriter` LK v18 + `AlphaWdtWriter` 1,451 alpha; 2 separate-format: `LkWdtWriter`, `WdlWriter`; 4 era converters; 2 brush adapters; 7 development adapters) + 10 additional helpers. Key duplication: MCVT/MCNR in-place patch in `AdtTerrainWriter` and `MuseumPm4MapMerger`; MCNK PosX/PosY relocation in `DevelopmentChunkStitchSupport.RelocateMcnkPositions` (the T002 hook); MCLY/MCAL big-alpha in 5 places; MCNR in 5; MCCV in 6; MH2O in 4; MDDF/MODF in 6. **Next:** T002/T003/T004 (base writer hooks + byte-identical regression scaffold), then T005–T011 adapters.

- 2026-12-17 · **Epic 321 Native Client Signal Path — implementation slice LANDED (T001–T003, T007–T010).** [Evidence](../specs/321-epic-native-client-signal-path/evidence/implementation-slice-2026-12-17.md). `inspect adt native-paint-dump --client` now covers a whole map (no `--tiles` required) and a comma-separated `--map` list, enumerating tiles from the map WDT (or probing 64×64 slots) with named skip reasons (`missing-adt`/`bad-tile-token`/`parse-error`); new `AdtNativePaintDumpTests.cs` (5 tests, two-run byte-identical). The paint-region matcher (`harvester/v319/paint_regions.py`) reads the native 64×64 PAINT1 donor field when present (`donor_source = "native"`) and falls back to zarr `alpha_256` (`donor_source = "alpha_256"`); `donor_source` is in the ledger schema/summary and the contact sheet; `--donor-paint-dir` added to both CLIs; new native-vs-native test. Verified: build 0 errors; 5/5 dump tests; 122 archive tests; 97 pytest; ruff clean. **Remaining (operator-owned):** T004/T005 whole-corpus dump runs (3.0.1 Northrend 736, 0.5.3 1,214), T006 parse verify, T011 native-vs-native re-run, T012–T014 direct path + viewer smoke. **Next:** Epic 322 (ADT writer consolidation) → 323.

- 2026-12-17 · **Epic 320 Archive Layer Consolidation — implementation slice LANDED (T002, T004, T006–T010, T012, T014–T017).** [Evidence](../specs/320-epic-archive-layer-consolidation/evidence/consolidation-slice-2026-12-17.md). `MpqArchiveCatalog` is the single MPQ implementation; `NativeMpqService` is a thin wrapper; `AlphaArchiveReader` keeps its public API for the viewer but delegates MPQ parsing to the new `MpqArchiveCatalog.ReadPerAssetFileFromPath` (exact former algorithm); every tool call site (`inspect`, `converter`, `harvest`, `wdl-read`, `wmo-minimap`, `enrich`, `capture`) and `NativeValidationWorldSceneAdapter` route through `IArchiveCatalog`; `IArchiveReader.cs` links the frozen contract. Tests: new `ArchiveByteEqualityTests.cs` (bounded real-client scaffold; skipped — no client root on this machine) + 17 `MpqArchiveCatalog` feature-parity cases (zlib/bzip2/encryption/sector/hash-collision/locale/priority/listfile). Verified: build 0 errors; 122 archive tests pass (was 104); 6/6 `AlphaArchiveReader`; full suite Editor 95/0, Curation 39/0, PM4 454/0, Core 2,432 passed / 25 pre-existing unrelated failures / 1 skipped. **Remaining (operator-owned):** T011 real-client byte-equality run (`WOWVIEWER_CLIENT_ROOT`), T013 viewer smoke. **Next:** Epic 321 (native client signal path) → 322 → 323.

- 2026-12-17 · **Epic 320 first slice LANDED (T001/T003/T005) — archive layer consolidation.** [Evidence](../specs/320-epic-archive-layer-consolidation/evidence/baseline.md). `MpqArchiveCatalog` gained `ScanNestedWrapperArchives` (`.mdx.mpq`/`.mdl.mpq`/`.m2.mpq`; the `.wmo.mpq` scan already existed) and excludes those wrapper files from the top-level archive list; `NativeMpqService` is now a thin wrapper over `MpqArchiveCatalog` (no MPQ parsing of its own; `NativeMpqServiceFactory.Create()` returns `MpqArchiveCatalog`; `ListFiles` kept as a compatibility helper over `GetAllKnownFiles`). Verified: `dotnet build WowViewer.slnx -c Debug` → 0 errors; `dotnet test WowViewer.Core.Tests --filter "FullyQualifiedName~Archive"` → 104 passed, 0 failed. **Next:** T002/T004 (byte-equality regression + feature-parity test), T006–T010 (route the tool call sites through `IArchiveCatalog`; `AlphaArchiveReader` wrapper with the public API preserved for the viewer), then 321 → 322 → 323.

- 2026-12-17 · **Data-harvesting cleanup epics 320–323 tasked (Spec Kit tasks).** [320 tasks](../specs/320-epic-archive-layer-consolidation/tasks.md) · [321 tasks](../specs/321-epic-native-client-signal-path/tasks.md) · [322 tasks](../specs/322-epic-adt-writer-consolidation/tasks.md) · [323 tasks](../specs/323-epic-harvest-path-consolidation/tasks.md). Task counts: 320 = 17 (T001–T017), 321 = 16 (T001–T016), 322 = 18 (T001–T018), 323 = 13 (T001–T013). Each epic now has the full Spec Kit artifact set (`spec.md`, `plan.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md`, `checklists/requirements.md`, `tasks.md`). All four carry the viewer-safety constraint (no viewer change; byte-equality regression + operator viewer smoke are the gates). **Next:** implement 320 (T001–T017) → 321 → 322 → 323.

- 2026-12-17 · **Data-harvesting cleanup epics 320–323 planned (Spec Kit plan).** [320 Archive Layer Consolidation](../specs/320-epic-archive-layer-consolidation/plan.md) · [321 Native Client Signal Path](../specs/321-epic-native-client-signal-path/plan.md) · [322 ADT Writer Consolidation](../specs/322-epic-adt-writer-consolidation/plan.md) · [323 Harvest Path Consolidation](../specs/323-epic-harvest-path-consolidation/plan.md). Each has `plan.md`, `research.md`, `data-model.md`, `contracts/`, `quickstart.md` (plus the earlier `spec.md` + `checklists/requirements.md`). Key plan facts: 320 — `MpqArchiveCatalog` is the superset (bzip2, `ReadFileCopiesLowestFirst`, `IArchiveFileSourceResolver`, deterministic ordering); `AlphaArchiveReader` is used by the **viewer** (`MpqDataSource`, `VlmDatasetExporter`, `AlphaEmbeddedAdtReader`) for per-asset MPQ fallback, so its public API is preserved; 321 — widen `adt native-paint-dump --client` to whole maps, matcher fine verification native-vs-native with `donor_source` flag; 322 — base `LkAdtWriter` + `AdtTerrainWriter` + `ContiguousRegionWriter` + 9 thin adapters, byte-identical regression; 323 — D316 → zarr single harvest path, legacy NPZ/stream deprecated, zarr/address contract documented. **Next:** `speckit-tasks` for 320, then implement 320 → 321 → 322 → 323.

- 2026-12-17 · **Data-harvesting cleanup epics 320–323 authored (Spec Kit specify).** [320 Archive Layer Consolidation](../specs/320-epic-archive-layer-consolidation/spec.md) · [321 Native Client Signal Path](../specs/321-epic-native-client-signal-path/spec.md) · [322 ADT Writer Consolidation](../specs/322-epic-adt-writer-consolidation/spec.md) · [323 Harvest Path Consolidation](../specs/323-epic-harvest-path-consolidation/spec.md). Each has `spec.md` + `checklists/requirements.md`; registered in `specs/STATUS.md` and `specs/registry.md`. All four carry the viewer-safety constraint (no viewer change; byte-equality regression + operator viewer smoke are the gates). **Next:** `speckit-plan` on operator approval, starting with 320 (the foundation) then 321 (the operator's direct-client complaint), 322, 323.

- 2026-12-17 · **Data-harvesting tooling audit + baseline single path.** [Report](../docs/audits/data-harvesting-baseline-2026-12-17.md) · [audit JSON](../output/tmp/audit/data-harvesting-audit-2026-12-17.json). Operator: "why can't we just read directly out of the game clients and into an output... audit the fuck out of all the data-harvesting tooling. Figure out the baseline single path for every fucking thing." **Answer: we can and do** — `IArchiveCatalog` (`MpqArchiveCatalog` / `NativeMpqService` / `CascStorage`) reads the client archives, the C# readers comprehend them, the C# writers write them. The stupidity is the detours: **3 MPQ readers** (`MpqArchiveCatalog` 1,416, `NativeMpqService` 740, `AlphaArchiveReader` 488), **5 harvest paths** (NPZ/stream, D316→zarr, PAINT1, chunk/alpha/mcvt/mccv dumps), **the zarr detour** (matching reads downsampled 16×16 `alpha_256`, not native 64×64 MCAL; native paint only 20 donor tiles), **Python re-implementation** (`plainfile.py`/`contracts.py` mirror C#), **19 ADT writers**. Baseline single path: client → `IArchiveCatalog` → era reader → typed model → base writer → output; zarr is a derived coarse index only. Audit counts: module 4,465 · command 487 · gate 1,437 · store 348 · service 67 · dependency 70 · test 797 · gap 3,023. **Next:** consolidate the MPQ readers, dump native 64×64 paint for the whole corpus (operator-owned MPQ read), re-run the paint-region matcher native-vs-native, collapse the ADT writers. No code changed in the audit.

- 2026-12-17 · **Spec 319 Amendment A6 LANDED (bounded) — paint-region matching (fresh method; A2–A5 demoted to evidence).** [Diagnosis](../specs/319-northrend-prealpha-remix/evidence/fresh-eyes-diagnosis-2026-12-17.md) · [ADR 319 paint-region matching](../docs/architecture/adr-319-paint-region-matching-2026-12-17.md) · [bounded receipt](../specs/319-northrend-prealpha-remix/evidence/paint-region-bounded-2026-12-17.md). Operator: "our current matcher is a pile of shit... look at the data and its structure and come up with a fresh method of patching and matching." Read-only probe: dev paint is sparse (57/466 tiles, 6,926/119,296 chunks, 92 painted-chunk components) and **not** byte-identical to donor paint (exact chunk-signature overlap = 1 generic blanket); A5 canvas MAE matches **absence** (top candidate 15/16 empty chunks); A4 "real cross-build brush pattern" is the generic all-0/all-255 blanket; matcher indexed 20 donor tiles (0.4% of 3.0.1 `alpha_256`; 0.5.3 not dumped); US1 ledger 92% → Azeroth `25_56` generic flat height. New `harvester/v319/paint_regions.py` (painted-region discovery, masked 8×8 descriptor, whole-corpus zarr `alpha_256` coarse index, offset consensus, masked MAE/corr/IoU/density verification) + CLIs `v319_paint_region_match.py` / `v319_paint_region_contact.py` + 11 tests. Bounded run: 466 dev tiles, 153 regions, 18 matched, 113 rows, coarse index 561,097 rows (3.0.1 Northrend + 0.5.3 all maps). **Real large-region matches** (contact sheet visually confirmed): dev `1_0` → 0.5.3 Azeroth `1_0` off (0,0) 36/38 consensus; dev `0_1`/`0_0` → 0.5.3 Azeroth `0_0`/`0_1` off (0,0) 188–198/201; dev `2_0` → 0.5.3 Azeroth `2_0`/`31_49` + 3.0.1 Azeroth `31_49` off (0,0) 242–252/253 (agrees with Spec 318 minimap match). 16 ambiguous 2-chunk generic regions flagged `distinctive=false` (`donor_count` 4–8). pytest 96/96, ruff clean. **Next:** widen the donor corpus (2.0.0 + 3.0.1 all maps), add rarity-weighted scoring, whole-corpus native-paint dump (operator-owned MPQ read), then region-paste plan + C# writer. No map/ADT/writer/training/GPU/viewer proof in this slice.

- 2026-12-16 · **Spec 319 Amendment A3 LANDED (T033–T038) — native-resolution MCAL/MCLY swath matching.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/native-swath-discovery-2026-12-16.md). Operator's corrected unit: native 64×64 MCAL per chunk + full MCLY layer stack (texture IDs/flags/alpha), contiguous blocks at constant offset, no minimap gate. New C# `adt native-paint-dump` writes deterministic `PAINT1` binaries (256 chunks, 4096 raw alpha bytes per layer) with a bounded `--client/--map/--tiles` MPQ-read mode for donor dumps via `MpqArchiveCatalog`; dev dump `written=466 skipped=0`, independent parse confirmed exact structure. New `harvester/v319/native_swaths.py` (strict parser, lossless `(texture_id, flags, alpha bytes)` signature, MAE/agreement scoring, 4-connected seed-anchored swath discovery, constant-offset query) + CLIs `v319_native_swath_match.py` (parquet + summary with `signal_source` provenance) and `v319_native_swath_contact.py` (per-layer 64×64 dev-vs-donor + labels). Bounded real run: 466 dev dumps vs 29 native 3.0.1.8303 Northrend donor dumps → **16 swaths, 24 byte-exact candidates (score 1.0, MAE 0)**, top donor `Northrend_40_16` (24 rows), contact sheet `output/tmp/v319/native-swath-contact.png`. Honest limit: all 24 candidates are ONE uniform generic paint signature (alpha all 0 / all 255), not fractal brush patterns; tolerance probe (0.05) found 0 candidates. pytest 78/78, ruff clean, tool build 0 errors. Next: operator eye-review of the contact sheet; then widen the 3.0.1 donor dump or authorise an amendment relaxing the texture-ID-sequence rule for cross-build brush patterns. No writer change, training, GPU or viewer proof.

- 2026-12-16 · **Spec 319 Amendment A2 — operator verdict: per-chunk matching is nonsense; match swaths.** Operator on the relocated viewer result: "this is really the only result that is actually correct in that whole thing... you still are not matching against parts of tiles and then placing just that part, or parts of swaths, and then just that paste. There's a lot of nonsense matches that are not matches to the minimaps nor what I think are matches by my eye." Evidence: 92% of 16,510 scored chunks → one generic donor tile (Azeroth 25_56); 16,299 inconsistent_region flags; 702 contested; only the byte-exact whole-tile copy is correct. Spec 319 amended: match contiguous multi-chunk swaths (alpha paint + height shape + minimap crop agree at one constant offset), place only the matched swath, rest = declared holes; use the Spec 318 paste atlas (`v316/pastes.py` blocks/macro_blocks) as the index; operator's eye-verified swaths are ground truth. Per-chunk ChunkVerdict demoted to candidate source, not placement authority. Next: implement swath matcher + swath placement.

- 2026-12-16 · **Spec 319 A2 first slice LANDED (T028–T032) — alpha-mask-guided swath matcher: discovery + ledger + contact sheet, NO writer changes.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/swath-discovery-2026-12-16.md). New `harvester/v319/swaths.py` reuses `v316.pastes.chunk_alpha_signature` verbatim; `discover_swaths` grows 4-connected equal-key blocks (empty chunks skipped, documented `key_alias` near-key tolerance); `query_swath` requires every swath chunk to map into one donor block at one constant offset with rarity-weighted deterministic ranking; `minimap_crop_corr` is the eye gate, not the driver. CLIs `v319_swath_match.py` (`swath-ledger.parquet` + `swath-summary.json`) and `v319_swath_contact.py` (four-panel dev-alpha / donor-alpha / dev-minimap / donor-minimap sheet). Bounded run over all 57 dev alpha tiles: **28 swaths, 10 with atlas candidates, 63 rows, 6 passing `min_corr=0.5`** (all dev `48_24`, a 4-chunk swath); top donor maps Azeroth 5 / Northrend 1; best dev `48_24` → `3_0_1_8303` Northrend `43_32` offset `(6,0)` corr **0.8813**, with an Azeroth `30_56` ambiguity (corr 0.72–0.83). The 22-chunk generic-alpha swaths all fail the minimap gate. pytest 71/71, ruff clean. Next: operator eye-review of `output/tmp/v319/swath-contact.png`; if accepted, wire swath placements into the US2 stitch plan (no writer change until signed off). No training, GPU, ADT write or viewer proof.

- 2026-12-16 · **Spec 319 US2 landed (T012–T021) — stitch plan + C# `development-chunk-stitch` + first `northrend_prealpha` assembly.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/assembly-bounded-2026-12-16.md). Python: `stitch.py` `resolve_chunk` (`score-then-coherence` v1: agreement at gate → sourced; contested → higher total score unless ≥2 of 4 neighbours' winners share a donor map with a candidate; no rows → `no_candidate`, rejected-only → `below_gate`), `build_stitch_plan` (256 ordered chunk entries; byte-copy fast path when one donor covers 100% of sourced chunks or a Spec 318 verified transfer covers the tile; zero-coverage tiles skipped; coverage report), `scripts/v319_stitch_plan.py` (`--ledger --verdicts --consensus-gate --conflict-policy --out --tiles/--tiles-file --verified-transfers`). C#: `DevelopmentChunkStitchSupport.cs` + `RemixStitchManifest.cs` + `development-chunk-stitch` dispatch — strict plan validation (256 entries, source-or-hole, unknown fields rejected), MPQ byte-copy, per-chunk zarr composition Z-anchored to the dev chunk-dump base with flat holes and `FeatherNeighbourRing` semantics, WDT/WDL synthesis, `manifest.parquet` (per-tile + per-chunk provenance). Bounded real run over the 34-tile seed set (28 Spec 318 verified transfers + 6 Northrend `+7,+19` region tiles): **34/34 byte-copy, 0 chunk-stitch** (seed tiles are blank dev tiles with no matchable signal; chunk-stitch path covered by the synthetic end-to-end test), `adt validate` 34/34 `FAILED=0`, two-run SHA-256 identical (37 files), manifest 8,738 rows (34 tile + 8,704 chunk, every chunk names its donor). pytest 63/63, ruff clean, tool build 0 errors, focused dotnet 15/15. Honest limits: plan chunk coverage 0 sourced / 8,704 holes; no minimap export; no placements on chunk-stitch tiles; viewer verdict operator-owned. Next: US3 T022–T024 or operator viewer verdict on `output/exports/northrend-prealpha/`.
- 2026-12-16 · **Spec 319 US1 landed (T007–T011) — full chunk ledger over all real-terrain dev tiles.** [Receipt](../specs/319-northrend-prealpha-remix/evidence/chunk-ledger-bounded-2026-12-16.md). Region-consistency flags (`inconsistent_region` on scored rows whose scored 4-neighbours map to non-neighbouring donors), `ChunkVerdict` aggregation (sourced/contested/hole + consensus_ratio, deterministic tie-break), merged-atlas support (`merge_atlases` + `--alpha-atlas` — the legacy `pastes` atlas is mcvt-only and must merge with alpha-only `pastes-alpha`). Full run: **271 real-terrain tiles, 208,128 rows, 16,510 scored (all exact); verdicts 15,106 sourced / 702 contested (all ratio 0.5, mcvt-vs-alpha) / 53,568 hole; 16,299 inconsistent_region flags**. Top donors: Azeroth@0.5.3 (16,005), Northrend@3.0.1 (505); **one donor tile (Azeroth 25_56) absorbs 92% of scored rows — weak-provenance risk flagged for US2**. Verdict state map `output/tmp/v319/chunk-verdict-map.png` via new `v319_verdict_map.py`. 38 tests pass, ruff clean. Committed `abc39b24`. Next: US2 T012–T021 (stitch plan + C# `development-chunk-stitch`).
- 2026-12-16 · **Spec 319 T003a landed — dump-based dev source (operator directive: no zarr dev harvest).** New C# `adt chunk-dump` (`AdtChunkDumpSupport.cs`: per root ADT, 256×146 float32 `[base, mcvt[145]]`, skips `_tex0`/`_obj0`) + `chunkledger.py` dump-source mode (`--dev-chunkdump-dir`/`--dev-alpha-dir` reading the `alpha-dump` bins; `_tex0` alpha-stem lookup fix). Dumped 466 root ADTs (`output/tmp/v319/dev-chunkdump`) + 57 alpha tiles. Ledger smoke on 8 real-terrain tiles: **574 exact mcvt hits + 243 exact alpha hits** (vs 6,131/6,144 degenerate from the blank zarr dev signals) — the ledger now scores real dev terrain. 25 tests pass, ruff clean. Committed `00088a65`. Next: full US1 ledger over all real-terrain tiles → stitch plan → `development-chunk-stitch`.
- 2026-12-16 · **Spec 319 tasks generated.** [tasks.md](../specs/319-northrend-prealpha-remix/tasks.md): 27 tasks in 6 phases — Phase 0 records the landed mosaic (T000); Setup T001–T003; Foundational T004–T006 (chunk signature extraction, atlas query, named rejections); US1 T007–T011 (ledger CLI, region-consistency flags, ChunkVerdict aggregation, bounded real run); US2 T012–T021 (consensus/conflict policy, stitch-plan writer per contract, coverage tracking, C# `development-chunk-stitch` + WDT/WDL synthesis + manifest, bounded assembly run); US3 T022–T024 (ledger diff, gate sweep, verdict loop); Polish T025–T027. MVP = US1 bounded ledger + US2 byte-copy fast path assembly of the seeded Northrend region. Next: implement Phase 1/2 (T001–T006).
- 2026-12-16 · **Spec 319 plan phase complete.** [plan.md](../specs/319-northrend-prealpha-remix/plan.md) · [research.md](../specs/319-northrend-prealpha-remix/research.md) (R1 reuse paste-atlas chunk signatures; R2 three evidence channels mcvt/alpha/mcnr; R3 reuse DonorBrushTransfer lattice writer + FeatherNeighbourRing, byte-copy fast path; R4 WDT/WDL synthesis for the new map; R5 human seeds = mosaic hand labels + Spec 318 verified regions; R6 object placements only via byte-copy until the zarr mddf/modf gap is re-harvested; R7 determinism/provenance) · [data-model.md](../specs/319-northrend-prealpha-remix/data-model.md) (ChunkLedgerRow → ChunkVerdict → StitchPlan → RemixMapFolder → RemixManifest) · [contracts/stitch-plan.md](../specs/319-northrend-prealpha-remix/contracts/stitch-plan.md) · [quickstart.md](../specs/319-northrend-prealpha-remix/quickstart.md). Roadmap: A chunk ledger → B stitch plan → C C# `development-chunk-stitch` writer → D map assembly (WDT/WDL synthesis + minimaps + manifest) → E iteration. Next: `speckit-tasks`.
- 2026-12-16 · **Spec 319 Amendment A1 — chunk-level matching and stitching (operator directive).** Operator: "we did full tiles only and not chunks — if we could figure out how to stitch all the regeneration stuff we have to do this right, then we'd have the best damn tool for resorting the tiles back into these early development maps." Spec 319 amended: matching drops to **chunk granularity** (the Spec 316 zarr already stores per-chunk `mcvt`/`mcnr`/`alpha_256`/`mcly_*` signals); US1 gains a per-chunk ledger (every dev chunk → matching corpus chunks with scores), US2 gains a stitching stage (consensus across evidence sources, named conflict policy, per-chunk coverage tracking, tile complete when all 256 chunks sourced or hole-marked), US0 gains per-chunk state maps. New success criterion: every chunk in the assembled map names its source or its hole marker. Next: `speckit-plan`.
- 2026-12-16 · **Spec 319 mosaic reconstruction landed (US0).** New `scripts/v319_dev_minimap_mosaic.py` stitches all 2,132 development minimaps (span 0..63 × 0..63) into `output/tmp/v319/development-mosaic.png` (16384², plus a 2048² overview and a state-coloured variant: green=real terrain, amber=blank-with-minimap, dark=missing). **Discovery in the mosaic: the dev minimaps carry hand-drawn pre-alpha Northrend zone annotations** — visible labels include "Dragonblight" (maroon zone wash around tiles ~36-44 × 34-41), "Lake /Intergrasp", "VCham", "Nothing" — the authors' own workspace, direct evidence for which dev parts belong to pre-alpha Northrend. Spec 319 gained US0 (mosaic reconstruction) recording this. Next: operator marks the pre-alpha Northrend regions on the mosaic; matcher ledger seeds from those regions.
- 2026-12-16 · **Spec 319 northrend-prealpha-remix — spec authored (branch `319-northrend-prealpha-remix`).** [Spec](../specs/319-northrend-prealpha-remix/spec.md) · [checklist](../specs/319-northrend-prealpha-remix/checklists/requirements.md). Operator directive: piece together the pre-alpha "Northrend Sneak Peek" map (BlizzCon 2003 zone photo) from the development map's data + the whole corpus, as a NEW viewer-loadable map — a remix experiment for the tooling. US1 identify (ledger of Northrend-derived dev tiles + corpus matches, full-res verification, region-consistency flags), US2 assemble (`northrend_prealpha` map folder: WDT/WDL/ADTs/minimaps, evidence-derived relative positions, deterministic, named gap policy default = holes), US3 iterate. Assumptions: the BlizzCon photo is conceptual reference only (placement comes from the copied-region offsets); donor terrain from 3.0.1; map name `northrend_prealpha`. Next: `speckit-plan` on operator approval.
- 2026-12-16 · **Spec 318 T063 verdict + full-res verification fix.** Operator viewer feedback on the 192-tile transfer: objects missing, some tiles right/some wrong, adjacent-tile inconsistency ("not terrible"). Diagnostics: (1) objects ARE in the transferred ADTs (117 with MDDF = 36,318 doodads, 80 with MODF = 339 WMOs, 63 neither — chunk-walked directly; the zarr `mddf`/`modf` signals read 0 for all donors, a signal gap) — missing objects in the viewer are a client-asset resolution issue (3.0.1-era WMO/M2 paths must resolve in the viewing client), not a transfer bug; (2) the 32×32 matcher over-matches: 30 donor tiles attract multiple dev tiles with distinct minimaps (bladesedgearena 31_19 ← 20 dev tiles, 32_20 ← 14) — generic-tile false positives, the "neighbours wrong" symptom; (3) new `v318_t063_fullres_verify.py` recomputes correlation at 256×256: 39/266 pass ≥ 0.95 (bulk 0.74–0.95). Re-transfer with the verified plan: **28/39 transferred** (11 skipped: Azjol_LowerCity ×8, ChamberofAspectsRed ×3 absent from 3.0.1), `adt validate` 28/28. `run-verified/` is the operator-review candidate; the 192-tile run is superseded for review. Next: operator re-check on the 28 verified tiles; optional high-pass/structural verification to separate true stamps from lookalikes.
- 2026-12-16 · **Spec 318 T061 — whole-tile donor terrain transfer from the 3.0.1 builds (operator-corrected donor source).** [Receipt](../specs/318-wdl-refiner-v7/evidence/t061-donor-tile-transfer-2026-12-16.md). Probes: dev WDL at the blanks does not match the donor WDL (80 NaN / 14 flat / 172 shaped — the WDL was never copied); 9/110 comparable tiles have WDL shape-MAE ≈ 0 with offset ≈ 0 → the faithful transfer is a byte-exact donor ADT copy, no Z fit. New `v318_donor_transfer_plan.py` (266 blank rank-1 matches ∩ pairing-fixed, 29 donor maps → `transfer-plan.json`) and C# `development-donor-tile-transfer` (`DevelopmentDonorTileTransferSupport.cs`: multi-root 3.0.1 MPQ read via `NativeMpqService`, byte-copy, provenance CSV with donor SHA-256). Full run: **192/266 transferred**, 74 named skips (30 donor-is-0.5.3-zarr tiles; 44 donor maps absent from all 3.0.1 builds: Azjol_LowerCity 30, ChamberofAspectsRed 12, HallsOfReflection 2); `adt validate` 192/192 passed; two-run SHA-256 determinism 192/192 identical. Outputs `output/tmp/v318/donor-transfer/{transfer-plan.json,run1,run2}`. Next: T063 operator viewer verdict; decision on the 74 skips.
- 2026-12-16 · **Spec 318 T062 — full 3.3.5 minimap extraction + expanded donor match.** [Receipt](../specs/318-wdl-refiner-v7/evidence/t062-full-minimap-extraction-2026-12-16.md) · [lineage report](../specs/318-wdl-refiner-v7/evidence/minimap-donor-full-report-2026-12-16.md). Extracted minimaps for all 106 maps in the 3.3.5 client (`extract-minimap-tiles`; 57 maps with PNGs, 5,286 tiles → `output/tmp/v318/minimaps-335-full/`), re-ran `v318_minimap_donor_match.py` with all 57 donor dirs + 0.5.3 zarr donors: **326 strong matches (corr ≥ 0.8, up to 0.999), 266 BLANK / 60 real-terrain tiles (pairing-fixed ledger; the first report's "112 blank" used the stale `pairing` ledger and was corrected), 14 copied regions** (was 170/85/5 with partial coverage). New regions: PVPLordaeron +16,+21 ×3 (corr 0.99); PVPLordaeron +24,+13 ×2 blank; Azjol_LowerCity −13,−9 ×2 blank; DeathKnightStart +7,+1 ×2; HallsOfReflection +7,+19 ×2; the old Azeroth +7,+1 region split into Azeroth 49_27/28 + DeathKnightStart 49_29/30. Atlas `output/tmp/v318/atlas-full/` (31 donor atlases). Note: many blank matches are single tiles at scattered offsets (57_15..57_17 all → DrakTheronKeep 34_31, corr 0.978) — T061 treats each matched pair individually.

- 2026-12-16 · **Spec 318 atlas legend + lineage report + fresh-chat handoff (T060 follow-up).** `v318_match_atlas.py` now renders a title, a legend (colour swatches + per-donor counts + unmatched/no-minimap counts), and the copied-region annotations (outlined boxes labelled `donor offset(+x,+y) xN`) directly on `output/tmp/v318/atlas/development_match_atlas.png`; per-donor source atlases get the same title treatment. New `v318_match_report.py` generates the lineage report [`specs/318-wdl-refiner-v7/evidence/match-atlas-report-2026-12-16.md`](../specs/318-wdl-refiner-v7/evidence/match-atlas-report-2026-12-16.md): how to read the atlas, headline numbers (170 strong matches; donor breakdown Azeroth 17 / Kalimdor 45 / Northrend 16 / 0.5.3 zarr 92), the copied-region table, the lineage narrative (whole tiles copied with the minimap; constant per-region offsets; exact whole-tile restoration possible), the full 170-match table, and honest limits. Handoff for the next fresh chat: [`handoff-2026-12-16-spec318-minimap.md`](handoff-2026-12-16-spec318-minimap.md). Ruff clean.
- 2026-12-16 · **Spec 318 DISCOVERY — development blanks are copied donor tiles, identified by minimap match (T060).** [Receipt](../specs/318-wdl-refiner-v7/evidence/minimap-donor-discovery-2026-12-16.md) · [plan](../specs/318-wdl-refiner-v7/evidence/paste-minimap-plan-2026-12-16.md). Operator directive: "build the correlation between pastes and minimaps then use minmaps to drive terrain pastes." New `scripts/v318_minimap_donor_match.py`: development minimaps vs 3.3.5 donor minimaps (Azeroth/Kalimdor/Northrend from `minimaps-donor/`), 32×32 RGB normalised correlation, full-resolution degenerate filter (mean < 20, std < 15, < 64 unique colours — the earlier black-to-black and flat-colour corr-1.0 matches were artifacts). Results: 1,284 dev / 1,564 donor usable, **105 strong matches (corr ≥ 0.8, up to 0.997), 85 of them BLANK tiles**, clustered into 4 copied regions with constant offsets: Azeroth +33,−50 ×8 (61_1..63_2, 6 blank), Northrend +7,+19 ×7 all blank (33_44..36_45), Azeroth +7,+1 ×4 all blank (49_27..49_30), Azeroth −29,−49 ×2 (2_0, 2_1, real). Visual proof: `development_36_43.png` == `Northrend_29_24.png` (same image — same snowy terrain, same red building). Also landed: `v318_paste_minimap_corr.py` (0.5.3 paste↔minimap correlation, 481 tiles, 4,583 patterns, mean alpha↔minimap corr 0.708) and `v318_minimap_paste_query.py` (superseded by the tile-level discovery). The alpha-atlas query (T057) is superseded — `cc0eb189` was a quantisation artifact. Honest limits: only the minimap is compared; the donor terrain transfer is not run; donor minimap coverage is partial (full 3.3.5 extraction would find more regions); no ADT written; no viewer proof. Next: T061 whole-tile terrain transfer, T062 full minimap extraction, T063 operator viewer verdict.
- 2026-12-16 · **Spec 318 alpha-mask atlas query landed (T057).** [Receipt](../specs/318-wdl-refiner-v7/evidence/alpha-query-2026-12-16.md). New C# `inspect adt alpha-dump` (`AdtAlphaDumpSupport.cs`, single file + `--input-dir`/`--output-dir`) reads the development `_tex0` MCAL overlay into a 256×256×4 float32 grid (57 tiles written, 276 skipped with no MCAL overlay; all 57 are real-terrain). New `scripts/v318_alpha_query.py` matches each target chunk's alpha signature to the cross-era alpha atlas (`pastes-alpha/`) and ranks donors by distinct matched chunks (rarity-weighted); `scripts/v318_alpha_match_contact.py` renders target-vs-donor alpha. Results: 32/57 tiles matched, 4,399/6,885 painted chunks matched (63.9%), 24 donor tiles, 45 macro blocks. Distinctive macro piece `cc0eb189` (39 atlas instances, 4 tiles) spans development tiles 47_24/47_25/48_24/48_25/49_24/49_25 (contiguous 3×2) with blocks up to 87 chunks (10×16), donor 3.0.1 Northrend 22_17/23_17 (40–54% coverage, rarity 0.54–3.46). High-coverage 93–94% matches on 15_34/16_34/17_34 are the common default alpha `4808d265` (76,204 instances). Comparison image `output/tmp/v318/alpha_match_49_25_vs_northrend_22_17.png`. Verified: tool build 0 errors, ruff clean. No donor transfer applied, no ADT written, no training, no depth regeneration, no viewer proof. Next: T058 apply donor transfer on the matched tiles.
- 2026-12-16 · **Spec 318 alpha-mask paste atlas landed.** [Receipt](../specs/318-wdl-refiner-v7/evidence/alpha-paste-atlas-2026-12-16.md) · [plan](../specs/318-wdl-refiner-v7/evidence/alpha-paste-atlas-plan-2026-12-16.md). Operator correction: use the alpha masks as the per-chunk guidance. `v316/pastes.py` gained `chunk_alpha_signature`/`alpha_key_grid` (16×16×4 `alpha_256` sub-block, quantise 0.25, empty chunk skipped), `signal="mcvt"|"alpha"` on `build_paste_atlas`, `signal`/`alpha_sha256` columns, `blocks.parquet` (one row per grown block), `macro_blocks`/`largest_block_chunks`, and `merge_paste_atlases(..., atlas_dirs=...)`; CLI `pastes --signal` + `pastes-merge --atlas-dirs`. Built: 0.5.3 Azeroth alpha atlas (685 tiles, 6,915 patterns, 17,934 instances, 821 blocks, 659 macro), 3.0.1 Northrend alpha atlas (736 tiles, 4,634 patterns, 97,128 instances, 4,931 blocks, 2,760 macro), cross-era alpha rosetta (`output/zarr/donor-archive/pastes-alpha/`: 11,514 patterns, 115,062 instances, 5,752 blocks, 3,419 macro). New `scripts/v318_alpha_macro_contact.py` rendered the top 16 non-full-tile macro blocks to `output/tmp/v318/alpha_macro_contact.png`. Verified: `pytest tests/v316/test_pastes.py` 6/6, ruff clean. No training, no depth regeneration, no donor transfer yet. Next: T057 query the alpha atlas for the development map's blank tiles.
- 2026-12-16 · **Spec 318 alpha-mask paste route — operator correction: use the alpha masks as the guidance per chunk.** [Handoff](../output/tmp/handoffs/handoff-2026-12-16-alpha-paste.md). Operator rejected the MCVT+MCNR+MCLY paste atlas contact sheet ("does not give me any fucking hope at all... I don't think you understood the assignment"): **use the alpha masks to guide you; they are the guidance per chunk; find donors in the corpus that build up every other chunk, then find the macro things built from many chunks to form big works of art (dedicated scene pieces); it is obvious in the alpha mask data.** Probed the alpha data: `alpha_256` (256,256,4) float32, `mcly_layer_mask` (16,16,4), `mcly_texture_ids` (16,16,4); `output/tmp/v318/alpha_probe.png` shows the paint (roads/rivers/fields/towns); `output/tmp/v318/alpha_paste_probe.png` shows the top alpha-mask blocks (chunk signature = quantised 16×16×4 alpha sub-block, empty chunks skipped). Next: build the paste atlas keyed on the alpha mask (not MCVT+MCNR+MCLY), find the donors that build up every other chunk, find the macro scene pieces, render a contact sheet. No training, no depth regeneration.
- 2026-12-16 · **Spec 318 deterministic donor-tile / paste route — deep audit + grill decisions + paste-atlas adaptation.** [Audit](../specs/318-wdl-refiner-v7/evidence/deterministic-donor-audit-2026-12-16.md) · [ADR 318](../docs/architecture/adr-318-deterministic-donor-2026-12-16.md). Operator rejected the learned minimap→height converter (failed repeatedly: Spec 114/117/121/139/317) and pointed at the deterministic donor-tile tooling already in the codebase. Deep audit found: Spec 314 `wdl_normal_refiner.py` (0.855 yd Alpha / 1.618 yd Wrath), Spec 314 `wdl_mesh_refiner.py` donor residual transfer (3.36 yd), Spec 315 `DevelopmentSwathReconstructSupport.cs` whole-tile swath paste, and `harvester/v316/pastes.py` **paste atlas** (the "rosetta map of swaths/pastes"). Operator reframing: WDL is unreliable (low-res index only); terrain is made of swaths/"pastes" (MCVT+MCNR+MCLY patterns copied everywhere); index them into a rosetta paste atlas. Grill decisions (ADR 318): donor residual transfer for the 1,144 blanks; normal refiner for the 271 real-terrain tiles (fill only missing chunks; `stored_frame=renderer`); swath paste as the donor matcher; flat-WDL blanks use the donor's full height anchored to the target's flat WDL value; unmatched flat-minimap blanks stay flat, no-donor-cleared-gate blanks use the best donor; paste atlas per-revision first (0.5.3, 3.0.1) then cross-era merge; query = WDL prefilter + minimap high-res match; block size 2. Landed: adapted `v316/pastes.py` to read `height_257`/`normal_xyz` and sample the 145 chunk vertices (`_chunk_arrays_from_dense`), added `--out` for per-revision atlases; `pytest tests/v316/test_pastes.py` 4/4, ruff clean. Built: 0.5.3 Azeroth atlas (685 tiles, 1,620 patterns, 55,604 instances, 1,003 blocks), 3.0.1 Northrend atlas (736 tiles, 2,854 patterns, 100,811 instances, 4,736 blocks), cross-era rosetta merge (4,474 patterns, 156,415 instances, 5,739 blocks). No training, no depth regeneration.
- 2026-12-16 · **Spec 318 source-policy correction — development map is the target, not a source.** [Note](../specs/318-wdl-refiner-v7/evidence/source-policy-correction-2026-12-16.md). Operator correction: the development map does not exist in any game build; the tooling's purpose is to regenerate it from the game's data (the zarr archive), filling the gaps in `original_development` (the base on hand); `335-dev` is a converted-to-LK copy of `original_development` and the Museum is a fan-made 2021 recreation — **neither is a source**. Corrected `fresh-route-2026-12-16.md` (removed "applied to the 3.3.5 development minimaps" and "Museum is the evaluation reference"), `activeContext.md`, `handoff-2026-12-16-spec318-inversion.md`, `tasks.md` (T043/T044). Route: learned universal converter (minimap + WDL → height) trained on the 0.5.3 paired supervision, applied to the development map's minimaps + WDL (`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`); evaluation reference is the 271 real-terrain `original_development` tiles + WDL anchors. No code change; no training run (operator-owned); no depth regeneration.
- 2026-12-16 · **Spec 318 fresh route — existing zarr data audit + corpus/input fixes.** [Receipt](../specs/318-wdl-refiner-v7/evidence/fresh-route-2026-12-16.md). Operator rejected the deterministic-inversion / clean-light-variant / bounded-residual route and asked for a fresh look at the existing zarr data. Audit: 0.5.3 is the only paired supervision (1,758 tiles with minimap + height + normals + WDL; **no MCCV**); 3.0.1 has height + normals but no minimap/height_257; 3.0.1 `development_nonweighted` is 9 blank tiles. Fixed: (1) `corpus.py` now rejects blank tiles with all-zero minimaps via the `present_minimap_rgb`/`present_height_257` flags (`absent_signal:*`); the earlier smoke run had written 4 such tiles; (2) `model.py` `IN_CHANNELS` 11 → 8, normals dropped from `build_input` (real 0.5.3 normals at training vs flat normal at inference was a distribution mismatch). Verified: `pytest tests/v318` 22/22, ruff clean, real-archive check 9 written / 10 absent-minimap / 1 missing-height. Route: learned universal converter (minimap + WDL → height) on the 0.5.3 paired supervision, applied to the development map's minimaps + WDL. No training run (operator-owned), no depth regeneration, no viewer proof. Next: operator-owned corpus build + 30M ONNX retrain (T044).
- 2026-12-16 · **Spec 318 Phase B + Phase C — deterministic gate failed; learned residual refiner scope + clean-signal corpus.** [Phase B receipt](../specs/318-wdl-refiner-v7/evidence/deterministic-bounded-2026-12-16.md) · [Phase C receipt](../specs/318-wdl-refiner-v7/evidence/phase-c-corpus-and-training-2026-12-16.md). Phase B: 8 development tiles with authored MCCV (`1_1, 3_0, 3_3, 60_1, 62_3, 62_4, 62_5, 63_5`), real lighting JSON + MCCV albedo division + fan 0.02 + 300 iters; 6 real-terrain tiles (3_3/62_3 flat Museum) mean height MAE vs Museum **1.24 yd** (pass < 2) but mean Laplacian **2.57** vs Museum **0.20** (fail < 1.5) → deterministic path fails the roughness gate. Phase C: spec Amendment A1 (bounded-residual refiner: input = clean light variant + lighting params + WDL; output = bounded residual, anchors exact, Laplacian spike gate); `corpus.py` stores `clean_light_variant` + `lighting_azimuth_deg`/`lighting_elevation_deg`/`lighting_source` (`--lighting-dir`), 2 new tests; quickstart §1a C# `lighting-match` + §2 operator-owned retrain command. Verified: `pytest tests/v318` 21/21, ruff clean. No training run (operator-owned), no depth regeneration, no viewer proof. Next: operator-owned corpus build + 30M ONNX retrain (T040).
- 2026-12-16 · **Spec 318 Phase A — real lighting provenance wired.** [Receipt](../specs/318-wdl-refiner-v7/evidence/lighting-provenance-wired-2026-12-16.md) · [note](../specs/318-wdl-refiner-v7/evidence/lighting-provenance-note-2026-12-16.md). New C# `inspect adt lighting-match --input <adt> --minimap <png> --out <json>` (`AdtLightingMatchSupport.cs`) calls `MinimapShadingMatch.Evaluate` (0.5.3.3368-only, so a 3.3.5 tile is `not_evaluated`) and `MinimapShadingMatch.SweepSolarAzimuth` (not build-gated) and writes `status`/`hour`/`confidence`/`azimuth_deg`/`elevation_deg`/`lighting_source`/sweep. New `harvester.v318.lighting.load_lighting_match(json)` + 3 tests; `v318_invert.py --lighting-json` overrides `--infer-lighting`. Tile 1_1 (MCCV, fan 0.02, 300 iters): coarse grid 225°/65° photo 0.0473 lap 1.89; real lighting JSON 225°/24.25° photo 0.0673 lap 1.62. Azimuth agrees; the traced 20–37° elevation band fits slightly worse photometrically but is smoother; still not viewer-ready. Verified: tool build 0 errors, `pytest tests/v318` 19/19, ruff clean. No training, no depth regeneration, no viewer proof. Next: Phase B bounded 8-tile proof.
- 2026-12-16 - Spec 318 deterministic inversion path landed on branch 318-wdl-refiner-v7; next fresh chat handoff at memory-bank/handoff-2026-12-16-spec318-inversion.md. Photometric inversion + lighting grid search + WDL-fan attraction + MCCV albedo division + inspect adt mccv-dump. Honest state: photo MAE 0.03-0.08 converged but height not viewer-ready (Laplacian 1.3-3.2 vs Museum ~0.42); earlier MCCV breakthrough retracted as flat-target artifact. Next: real lighting provenance from C# MinimapShadingMatch, then bounded 8-tile proof; train 30M ONNX refiner only if that fails. No depth regeneration, no training run. Verified: pytest 16/16, ruff clean, tool build 0 errors.
- 2026-12-15 - Spec 318 (WDL-to-ADT refiner, v7 successor) source/evidence level landed on branch 318-wdl-refiner-v7. Spec + bounded proof + clean corpus builder + v7-lineage U-Net + inference NPZ + development-refiner-apply writer with donor height/textures + evaluation gates. Verified: pytest 12/12, ruff clean, tool build 0 errors, focused dotnet 4/4. No real model trained (operator-owned GPU); no real inference/rebuild/validate proof, no viewer verdict. Depth prior optional; no depth maps regenerated.
- 2026-12-15 · **Spec 317 Amendment A5b — operator rejected the bumpy A5 output; residual filter strengthened.** [Receipt](../specs/317-development-map-rebuild/evidence/museum-anchored-2026-12-15.md). Operator viewer verdict on `v317-lk-museum-merged/`: "too excited, bumpy, not at all sane", "nothing is filtered from the pixel based bullshit". Measured on the dumped lattices: the raw residual `H_v317 − H_museum` is dominated by 1–2 chunk-scale depth noise (FFT power peaks at 16–32 cells) plus the 66 yd WDL offset on `56_21..56_24`; the old `highpass(8)+blur(2)` removed the broad error but kept the chunk noise (roughness ratio 3.49×). Fix: `highpass(SigmaLowCells=8)` → `DetrendPlane` → `GaussianBlur(SigmaCells=12)` with `HaloCells=48` (passband ~3–4 chunks). `development-rebuild` exposes `--residual-sigma/--residual-sigma-low/--residual-weight/--residual-halo`; `development-ab` gained `--dump-dir`; `evaluate_ab`'s `ab_boundary` gate is now relative to the Museum's own boundary ratio. Whole corpus `v317-lk-museum-smooth` + `development-merge` → `v317-lk-museum-smooth-merged`: 1,337 tiles, 0 failed, `adt validate` 1,337/1,337, determinism 1,337/1,337, all 14 evaluate checks pass; rebuilt group MAE **0.55 yd** (old 3.89), roughness ratio **1.15** (old 3.49), seams 2.26 yd (Museum 2.20), detail agreement **0.921** (old 0.663), anchor 0.0000. `pytest tests/v317` 126/126, focused `dotnet test` 19/19, ruff clean. **Open:** operator viewer verdict (T042) on the smooth merged output.

- 2026-12-15 · **Spec 317 atlas regenerated from the merged output.** `inspect development-atlas` re-rendered the three whole-map atlases under `output/exports/atlas/v317-lk/` from `v317-lk-museum-merged`: colour `tiles=1337 drawn=1109 missing=228`, height `tiles=1337 drawn=1337 missing=0` (−1217.72…1177.05 yd), minimap `minimaps=2132 drawn=2132`. Receipt: [minimap-pm4-wl-merge-2026-12-15.md](../specs/317-development-map-rebuild/evidence/minimap-pm4-wl-merge-2026-12-15.md).

- 2026-12-15 · **Spec 317 Amendment A6 — minimap + PM4 + WL* + objects merge (T049–T053).** [Receipt](../specs/317-development-map-rebuild/evidence/minimap-pm4-wl-merge-2026-12-15.md). New `MinimapMergeService` + `development-merge` verb: the A5 Museum-anchored terrain is the base; the merge adds the objects (base + Museum placements, deduplicated, MMDX/MWMO names merged, unique IDs re-keyed per tile, MCRF recomputed), copies the PM4 data (616 `.pm4` files) and the WL* liquid files (70 `.wlw`/`.wlm`/`.wll`), fills missing MH2O from the PM4 (25 tiles), and verifies the low-res data (WDL 17×17 anchors, MPRR 512×512 quadtree, minimap 256×256, MCCV). Whole corpus: **1,337 tiles, 0 failed**, `adt validate` 1,337/1,337 `FAILED=0`, determinism 1,337/1,337 identical, all 14 evaluate checks pass, A/B identical to A5 (rebuilt MAE 3.89 yd, seams 2.21, roughness ratio 3.49, anchor 0.0000). Counts: 75,278 MDDF / 3,366 MODF, 176,284 MPRL / 16,868,832 MPRR, 476 tiles with PM4, 476/476 MPRR full 512×512 coverage, 1,109 tiles with MCCV. Fixed the gate that failed 118 preserved tiles with `museum_anchor_mismatch` (preserved tiles are checked against the base, rebuilt against the Museum) and the unique-ID collision above 2,048 models (per-tile 65,536-ID block). New `MinimapMergeServiceTests` 3/3. **Divergences:** MPRL is a ground-contact stream (no model name) so it is carried as the PM4 file + MH2O + counts, not MDDF/MODF; the merge is a direct dedup rather than the manifest-driven `UnifiedMergeService`. **Open:** operator viewer verdict (T042) on `output/exports/development-rebuild/v317-lk-museum-merged/`.

- 2026-12-15 · **Spec 317 Amendment A5 — Museum-anchored smooth residual rebuild (T044–T048).** [Receipt](../specs/317-development-map-rebuild/evidence/museum-anchored-2026-12-15.md) · [A/B receipt](../specs/317-development-map-rebuild/evidence/museum-ab-2026-12-15.md). The per-chunk donor paste and 8-cell perimeter blend are removed from the output path: the Museum ADT terrain is the base and the v317 height field is a smooth high-pass residual (`museum + weight * blur(highpass(target − museum))`, `SigmaLowCells=8`, `SigmaCells=2`, `HaloCells=24`) with cross-tile shared-edge continuity (world coordinate `tileX*256+x`) and the Museum's 545 anchors restored. New `MuseumResidualField.cs` + `MuseumResidualContext`, `ContiguousRegionWriter` uses it when `--museum-dir` is set, `development-ab` A/B harness, `evaluate_ab` + `evaluate --ab/--ab-baseline`. Whole corpus: **1,337 tiles (264 preserved + 1,073 rebuilt), `adt validate` 1,337/1,337 `FAILED=0`, determinism 1,337/1,337 identical, all 14 evaluate checks pass**; rebuilt group MAE **3.89 yd** (old 7.15, SC-003 8 yd), seams **2.21 yd** (old 16.23, Museum 2.20), roughness ratio **3.49** (old 6.52), anchor max error **0.0000**. `pytest tests/v317` 126/126, focused `dotnet test` 15/15, ruff clean. **Divergence:** anchor restore is to the Museum's anchors, not the WDL's (the WDL overview is 66 yd off the Museum on the worst tiles). **Amendment A6 (operator directive):** merge the minimap method with the PM4/WL*/objects reconstruction — all objects, a copy of the PM4 and WL* data, low-res verification (WDL 17×17, PM4 MPRR, minimap 256×256), terrain stays the A5 smooth residual; tasks T049–T053, awaiting approval. **Open:** operator viewer verdict (T042) on `output/exports/development-rebuild/v317-lk-museum/`.

- 2026-12-15 · **Spec 317 minimap orientation fix + corrected whole-corpus rebuild + depth cache.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md). Operator saw the rebuilt tiles' MCCV showing another tile's minimap. Root cause: `extract-minimap-tiles` tried `map<y>_<x>.blp` first, so every extracted `development_<x>_<y>.png` held tile `(y,x)`'s image. Orientation probe on real ADT terrain: tile `x_y` correlates with client `map<x>_<y>.blp` at rot0 (r 0.63–0.97) and with the swapped name at r 0.07–0.28; WDL anchors are correctly oriented (r 0.63–0.81). Fix: `ExtractMinimapTilesCommand` resolves `map<x>_<y>.blp` first, swapped order only as a counted/warned fallback (30 tiles). Re-extracted 2,132 minimaps (`minimaps-fixed`) and re-ran the pipeline: pairing 362 paired → WDL stage 1,489 ok / 7 failed (MAE 33.41 yd mean / 350.10 max) → height 1,444 ok / 52 failed (`anchor_max_error 0.0`) → curate 1,337 accepted / 107 rejected → detail 2,132 tiles → plan 1,337 tiles, 342,272 assignments, 64,988 donor / 209,700 estimate / 67,584 preserved, 6 patches → rebuild **1,337 tiles (264 preserved + 1,073 rebuilt, 0 failures)** → `adt validate files=1337 passed=1337 FAILED=0` → two-run determinism 1,337/1,337 identical → all 10 evaluate checks pass. Also added a **depth cache** (`ComfyClient(cache_dir=...)`, keyed by minimap bytes + ckpt + resolution + workflow; `estimate` uses `<out>/depth-cache`) and batched the WDL stage (`workers`), so the GPU runs once per minimap and re-runs are free. Verified: `pytest tests/v317` 123/123, ruff clean. Honest limits: WDL MAE 33.41 yd is far above the 8 yd SC-003 threshold; 52 stage failures + 107 curation rejections are named; 30 minimap tiles used the swapped-name fallback; no viewer proof yet.

- 2026-12-14 · **Spec 317 T028 whole-corpus rebuild with valid LK ADT output (format fix).** [Receipt](../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md). Root cause of the invalid outputs: the real `original_development` base is a **Cataclysm split family** (root = terrain only, no `MCIN`; `_tex0` = MTEX/MCLY/MCAL/MCSH in **headerless** MCNKs; `_obj0` = objects), and `WriteTile` patched the split root in place and copied siblings — so every output was split-format, not LK. Fix: `ContiguousRegionWriter.WriteTile` now calls `TryConvertSplitBaseToLk` → `CataclysmSplitToLkConverter.Convert` → `LkAdtWriter.Build(..., LkAdtV18)` for a split base **before** terrain patching/MCCV, emits no split siblings (`DeleteSplitSiblings`), records the LK-normalised base SHA, and `IsMonolithicLk` detects monolithic by `MCIN`. `CataclysmSplitToLkConverter` gained `HasHeaderlessMcnk` and skips the raw `_tex0` merge into `LkAdtReader` for headerless `_tex0` (which crashed on real `development_1_0` with an int-overflow offset in `ReadMcnkChunk`); alpha/shadow still come from `AdtTextureReader` (Cataclysm400). `Mcnk.IsHeaderlessSubchunkStream` is now `internal` (visibility only). New tests `SplitBaseIsConvertedToMonolithicLkBeforeWriting` + `MonolithicLkBaseIsNotConverted`. Whole-corpus run on the real base: inventory 1,610 tiles (1,496 with WDL) → pairing 362 paired / 1,770 minimap-only → WDL stage 1,489 ok / 7 failed (MAE 33.24 yd mean / 355.58 max) → height 1,489 ok (`anchor_max_error 0.0`) → curate 1,444 accepted / 45 rejected → detail 2,132 tiles / 545,792 chunks → plan 1,444 tiles, 369,664 assignments, 72,348 donor / 227,940 estimate / 69,376 preserved, 6 patches → rebuild **1,444 tiles (271 preserved + 1,173 rebuilt, 0 failures)** → **1,444/1,444 outputs carry `MCIN`, 0 split siblings**, `development_1_0.adt` top-level `MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MH2O MTXF` → **`adt validate files=1444 passed=1444 FAILED=0`** → all 10 evaluate checks `ok:true`, **two-run determinism 1,444/1,444 identical**. Verified: `pytest tests/v317` 122/122, ruff clean, focused `dotnet test` 28/28, tool build 0 errors. Honest limits: WDL MAE 33.24 yd is far above the 8 yd SC-003 threshold (a real measurement, not a pass); 7 stage failures + 45 curation rejections are named; preserved tiles are byte-identical to the LK-normalised base (no MCCV); one real donor tile; no viewer proof.

- 2026-12-14 · **Spec 317 T028 whole-corpus real-data pipeline on `test_data/original_development`.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md). Base is the real **`wow-viewer/test_data/original_development/World/Maps/development`** map (466 root ADTs, 352 with WDL, 271 real terrain). 2,132 real minimaps extracted from the 3.3.5 client MPQ → real pairing 362 paired → **whole-corpus live ComfyUI depth** (349 tiles, 345 ok / 4 failed, WDL MAE **34.76 yd mean / 308.79 max**) → whole-corpus height (349/349 ok, `anchor_max_error 0.0`) → curation 342 accepted / 7 rejected → detail 2,132 tiles → real archive donor `0_5_3_3368/Azeroth/0_0` → plan 342 tiles / 4,951 donor / 13,225 estimate / 69,376 preserved / 6 patches → rebuild 342 tiles (271 preserved + 71 rebuilt, 0 failures) → **`adt validate files=342 passed=342 FAILED=0`** → all 10 evaluate checks pass, **two-run determinism 342/342 identical**. Fixed the preserved-tile MCCV measurement (`HasMccv`) and scoped the colour gate to rebuilt tiles (preserved tiles are byte-identical to the base, which has no MCCV). `pytest tests/v317` 122/122, ruff clean. Honest limits: WDL MAE 34.76 yd is far above the 8 yd SC-003 threshold (a real measurement, not a pass); 4 WDL failures + 7 curation rejections are named; one real donor tile; no viewer proof.

- 2026-12-14 · **Spec 317 T028 real-data pipeline on `test_data/original_development` (correct paths).** [Receipt](../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md). Base is the real **`wow-viewer/test_data/original_development/World/Maps/development`** map (466 root ADTs, 352 with WDL, 271 real terrain), not the derived `output/exports` copy. 2,132 real minimaps extracted from the 3.3.5 client MPQ → real pairing 362 paired → live ComfyUI depth WDL MAE **15.11 yd mean / 24.72 max** on 2 real terrain tiles → real height `anchor_max_error 0.0` → real detail 2,132 tiles → real archive donor `0_5_3_3368/Azeroth/0_0` → real plan 43 donor / 469 estimate / 6 patches → real rebuild of `50_19`/`50_20` (`chunks=256 missing=0 mccv=True`) → `adt validate passed=1 FAILED=0` (`MVER MHDR MH2O MFBO`, 256 MCNK) → all 10 evaluate checks pass → two-run SHA-256 identical (`50_19 e94fa979…0bfab1`, `50_20 420f74f8…0abc03`). `pytest tests/v317` 122/122, ruff clean. Honest limits: WDL MAE 15.11 yd is above the 8 yd SC-003 threshold (a real measurement, not a pass); bounded to 2 real blank + 2 real terrain tiles; one real donor tile; no viewer proof.

- 2026-12-14 · **Spec 317 T028 full real-data pipeline — real minimaps, live depth, real donor, real ADT.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md). Extracted **2,132 real development minimaps** from the 3.3.5 client MPQ (`extract-minimap-tiles`, with a loose-WDT fallback added to the converter). Real inventory 1,496 tiles / 1,496 with WDL / 976 real terrain → real pairing 1,489 paired → live ComfyUI depth (`DepthAnythingV2Preprocessor`, vitl, 512) WDL MAE **15.16 yd mean / 24.74 max** on 2 real terrain tiles → real height `anchor_max_error 0.0` → real detail 2,132 tiles / 545,792 chunks → real archive donor `0_5_3_3368/Azeroth/0_0` → real plan 207 donor / 49 estimate / 6 patches → real rebuild `chunks=256 missing=0 mccv=True` → `adt validate passed=1 FAILED=0` → all 10 evaluate checks pass → two-run SHA-256 identical (`82c7b72c…1ec262`). `pytest tests/v317` 122/122, ruff clean. Honest limits: WDL MAE 15.16 yd is above the 8 yd SC-003 threshold (a real measurement, not a pass); bounded to 2 real terrain + 2 blank tiles; one real donor tile; no viewer proof.

- 2026-12-14 · **Spec 317 T028 real-donor proof — real Spec 316 archive donor, not a synthetic self-donor.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-us3-bounded-2026-12-14.md). New `detail_from_height` (per-chunk detail class from a real 257×257 height field) and `scripts/v317_real_donor_ledger.py` (reads a real donor tile's `height_257` from the Spec 316 archive's plain-file Zarr v3 store). Real donor `0_5_3_3368/Azeroth/0_0` (rev `01M9Q6PN7KG4SZ52Q2EQY2XEXE`): height −19.23…106.95 yd, detail histogram `[38, 24, 107, 87]`. Pipeline: `plan-regions` 223 donor / 33 estimate / 6 patches → `development-rebuild --donors donors-real.json` `chunks=256 missing=0 mccv=True` → `adt validate passed=1 FAILED=0` (256 MCNK) → `evaluate` all 10 checks `ok:true`; second run SHA-256 identical (`12ad4cb1…5d7257`). Verified: `pytest tests/v317` **122/122**, ruff clean. Honest limits: the target height field still uses synthetic WDL anchors; the C# provider reads the JSON ledger, not the archive directly; no viewer proof.

- 2026-12-14 · **Spec 317 Polish (T038–T041, T043) — determinism, quickstart, frozen check, visual gate.** [Receipt](../specs/317-development-map-rebuild/evidence/polish-2026-12-14.md). `_check_determinism` now compares the full manifest row signature (not just `adt_sha256`); the quickstart §1/§4/§5/§6/§7 is corrected to the actual CLI (`--inventory`, `--height-index`/`--height-dir`, `detail` + `plan-regions` with `--detail`/`--pairing`/`--donors`, `--plan-json`, `evaluate` with `--assignments`/`--patches`/`--curation`/`--pairing`); the frozen check is clean (no `Lk`/`Alpha`/`Archive` diff, no `WorldScene`/`ViewerApp` change, max file 501 lines, no machine-local paths); the visual gate (`ssim`/`gradient_correlation`/`visual_gate`/`evaluate_visual`) is wired into `evaluate --render-dir/--minimap-dir/--vlm-verdicts`. Verified: `pytest tests/v317` **122/122** (was 116; +6), ruff clean. Honest limits: the visual gate is unit-tested on synthetic images only (no real `inspect adt render` or live VLM verdict); the quickstart was corrected but not run end to end on the full corpus; T042 (full-map rebuild + viewer acceptance) remains operator-owned.

- 2026-12-14 · **Spec 317 T028 + US3 (T029–T033) — bounded real proof + curation gates.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-us3-bounded-2026-12-14.md). Bounded real pipeline on a real LK base (`development-whole-tile-full-2026-12-14/development_0_0.adt`) + a synthetic self-donor ledger (target detail grid, height +20 yd): `detail` 256 chunks (16/17/193/30 class histogram) → `curate` 1 accepted → `plan-regions` 223 donor / 33 estimate / 2 patches → `development-rebuild --donors` `chunks=256 missing=0 mccv=True` → `adt validate passed=1 FAILED=0` (256 MCNK) → `evaluate` all 10 checks `ok:true`; second run SHA-256 identical (`45cd5c04…e87712`). US3: `curate_donors` + `curate-donors` verb, `_check_no_silent_drop` + `evaluate_manifest(curation_rows=, pairing_rows=)`, and the C# `DevelopmentRebuildManifest` now writes `missing_chunks`/`donor_chunks`/`estimate_chunks`/`prior_chunks` (the Python validator requires them); `--donors` wired into `development-rebuild` via `DonorHeightProvider`. Verified: `pytest tests/v317` **115/115** (was 111; +4), ruff clean, tool + test builds 0 errors, focused `dotnet test` 13/13. Honest limits: synthetic WDL anchors and a synthetic self-donor (not a Spec 316 archive tile); the archive reader is still not wired into the provider; no viewer proof; `seam_max_error_yd` is 0.0 because the lattice is continuous.

- 2026-12-14 · **Spec 317 T025/T026 — per-chunk paste + perimeter blend, coverage/patch gates.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-writer-blend-gates-2026-12-14.md). `ContiguousRegionWriter` now builds a per-chunk 257×257 lattice: the target estimate is the base, each donor chunk's 17×17 window is pasted over it with its D4 transform and per-chunk Z fit (`BuildChunkLattice`, `DonorHeightProvider` hook), then `ApplyPerimeterBlend` ramps the last 8 cells of each chunk edge toward the shared edge (F4 option B) before the proven `PatchTileTerrainFromHeight257` writes MCVT/MCNR. `evaluate.py` gained `evaluate_region_plan` (`assignment_coverage` 256/tile, `patch_extent` ≥4×4, `detail_agreement`), wired into the `evaluate` verb via `--assignments`/`--patches`. Verified: `pytest tests/v317` **111/111** (was 105; +6), ruff clean, focused `dotnet test` **13/13** (6 RegionPlan + 7 writer), test-project build 0 errors, tool build 0 errors. Honest limits: `DonorHeightProvider` is a hook the `development-rebuild` CLI does not supply yet, so a real run still writes the target estimate into every chunk; no real-tile run (T028 operator-owned), no ADT written in the new tests, no viewer proof; `seam_max_error_yd` is 0.0 because the lattice is continuous.

- 2026-12-14 · **Spec 317 T023/T024 — detail classification + chunk assignment / donor patches.** [Receipt](../specs/317-development-map-rebuild/evidence/us2-detail-regions-2026-12-14.md). New `detail.py`: per-chunk `detail_class` 0–3 from the shadow-stripped albedo minimap (16×16-px chunk luminance std; thresholds 2/8/20) plus optional MCAL/MCLY/MPRR evidence (`DetailEvidence`), `detail_grid`/`detail_rows`, `detail.parquet` IO, and a `detail` CLI verb. New `regions.py`: `DonorTile`/`DonorPatch`/`ChunkAssignment`; `discover_patches` finds 4-connected same-detail components with a ≥4×4 bounding box; `assign_tile` gives every one of 256 chunks a source (`donor`/`estimate`/`prior`/`preserved`) with a per-chunk least-squares Z fit; `build_region_plan` writes `assignments.parquet` + `patches.parquet` + `region-plan.json` (the C# mirror) and the `plan-regions` verb is wired (`--pairing`, `--donors`, `--run-id`). Verified: `pytest tests/v317` **105/105** (was 87; +18), ruff clean, CLI `detail`/`plan-regions` help parse. Honest limits: synthetic 16×16 detail grids and a synthetic 257×257 height field only; no donor-archive wiring (`--donors` reads a JSON ledger); no perimeter blend / per-chunk paste (T025), no coverage/patch gate (T026), no ADT written, no viewer proof. `cli.md` still names `regions.parquet`; the newer `region-plan.md` (A3) names `assignments.parquet` + `patches.parquet` + `region-plan.json`, which is what this slice writes (divergence recorded for T041).

- 2026-12-14 · **Spec 317 T021/T022 — US1 tests + bounded real pipeline proof.** [Receipt](../specs/317-development-map-rebuild/evidence/us1-bounded-2026-12-14.md). US1 tests landed across the slices (`pytest tests/v317` **87/87**, focused `dotnet test` **14/14**). Bounded real pipeline on a real tile (`output/tmp/v317-us1-bounded/`): `development-tile-inventory` 2 tiles / 2 with WDL → `pair` 2/2 → `estimate --stage wdl` `mae_mean 15.17 yd` / `mae_max 24.77` → `estimate --stage height` (qwen-image-2.1 inpaint on tile 0_0, `masked_fraction 0.25`) `ok 2 / anchor_max_error 0.0` → `curate` 2 accepted → `development-rebuild` `0_0: rebuilt chunks=256 missing=0 mccv=True` → `adt validate passed=1 FAILED=0` (256 MCNK); preserved run `adt_sha256 == base_sha256` (`C2150F95…D91AB5`). Manifest row `action=rebuilt`, `adt_sha256 f766…769d` ≠ `base_sha256 c215…1ab5`. Honest limits: the minimap is synthesized, so the `0_0` MAE (24.77 yd) is not a real-tile accuracy claim and exceeds the 8 yd SC-003 threshold; the blank-tile case is unit-proven (`BlankAdtFactory.CreateBlank`), not in this real run; no viewer proof.

- 2026-12-14 · **Spec 317 T020 — `development-rebuild` end to end (WDT/WDL + run.json + manifest.parquet).** [Receipt](../specs/317-development-map-rebuild/evidence/t020-manifest-2026-12-14.md). New `DevelopmentRebuildManifest` (`RebuildRunHeader`, `RebuildManifestRow`, ULID `NewRunId`, `DirectoryFingerprint` = sorted relative file list + sizes, `WriteRunJson`, `WriteManifestParquet` with the contract §3 columns via Parquet.Net). `DevelopmentRebuildSupport` now collects `TileWriteResult`s, copies `development.wdt`/`development.wdl` from the base dir, and writes `run.json` + `manifest.parquet`; `--model-key` added. Verified: focused `dotnet test` **14/14** (6 `RegionPlan` + 4 `ContiguousRegionWriter` + 4 `DevelopmentRebuildManifest`), tool build **0 errors**; bounded real run output has `development_0_0.adt`, `development.wdt`, `development.wdl`, `manifest.parquet`, `run.json`; manifest read-back `rows 1`, `action=rebuilt`, `source=depth`, `chunks_written=256`, `mccv=True`. Honest limits: `curation_verdict=accepted`/`object_mask=unavailable` are defaults until the curation/mask ledgers are wired; `counts.paired/estimated/curated` = tile count; `code_version` is the assembly version; no determinism gate (T038), no viewer proof.

- 2026-12-14 · **Spec 317 T018/T019 — C# whole-tile writer + MCCV/preservation landed.** [Receipt](../specs/317-development-map-rebuild/evidence/t018-t019-writer-2026-12-14.md). New `HeightNpzReader` reads the Python `height_257` NPZ (ZIP + NPY; canonical little-endian float32, C-order, `(257,257)`, fails closed otherwise). `ContiguousRegionWriter.WriteTile` implemented: a tile whose 256 assignments are all `Preserved` is byte-copied (`adt_sha256 == base_sha256`); otherwise it reads `height/<x>_<y>.npz`, writes all 256 chunks through `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` (MCVT + MCNR), then bakes MCCV at `MccvBrightnessMode.Full` (falls back to the terrain-only file when the minimap PNG is missing). `RebuildWriteOptions.HeightDir` + `development-rebuild --height-dir` added. Verified: focused `dotnet test` **10/10** (6 `RegionPlan` + 4 `ContiguousRegionWriter`), tool build **0 errors**; bounded real run on a real LK base + the live-smoke height NPZ: `0_0: rebuilt chunks=256 missing=0 mccv=True`, `adt validate passed=1 FAILED=0` (256 MCNK). Honest limits: no perimeter blend (T025), no donor textures (T025), no WDT/WDL (T020), no viewer proof; the height field used synthetic anchors so this is a writer-path proof, not real-tile accuracy.

- 2026-12-14 · **Spec 317 live smoke — qwen-image-2.1 inpaint + end-to-end height stage on a real minimap.** [Receipt](../specs/317-development-map-rebuild/evidence/t016-t017-mask-consumption-2026-12-14.md). `scripts/v317_inpaint_smoke.py` on `output/casc_minimap_smoke/tiles/development_00_00_synthesized.png` (256×256, centered 25% mask) returned `path: comfyui`, `shape [256,256,3]`, `min 0.0`, `max 170.0`; composite diff inside the mask **8.276** vs outside **0.652** (feather bleed), max 49.333. `scripts/v317_height_smoke.py` ran pairing → WDL stage → mask → qwen-image-2.1 inpaint → depth → calibration → prior → npz: `tiles 1 / ok 1 / failed 0`, `anchor_max_error_max 0.0`, `height_257 (257,257)` range `-26.32…171.59` yd, `calibration_kind anchors`, `anchor_max_error 0.0`, `masked_fraction 0.25`. Artifacts under `output/tmp/v317-inpaint-smoke/` and `output/tmp/v317-height-smoke/`. No ADT written; no quality/MAE verdict; full-corpus run operator-owned.

- 2026-12-14 · **Spec 317 T016/T017 partial — object-mask IO/gate + mask consumption + qwen-image-2.1 inpaint landed.** [Receipt](../specs/317-development-map-rebuild/evidence/t016-t017-mask-consumption-2026-12-14.md). New `objects.py` (`ObjectMask`, `masked_fraction` = fraction of cells `> 0.5`, `is_implausible` at `> 0.5`, `load_object_mask` missing → `None`, `write_object_mask` with `mask_256`/`status`/`sam_path`/`concept_prompts`/`system_prompt_sha256`), `inpaint.py` (`inpaint_image` for 2-D depth or 3-D RGB: ComfyUI callable → `multiscale_laplacian_inpaint` fallback; `make_comfy_inpaint` saves image + mask and calls `ComfyClient.inpaint`), and `workflows/qwen_image_2_1_inpaint.json` — **qwen-image-2.1** (`UNETLoader` `qwen_image_2.1_int8_convrot` + `CLIPLoader` `qwen3vl_8b_int8_convrot` + `VAELoader` `qwen_image_2.1_vae_bf16` + `TextEncodeQwenImage21` with the source image in `images.image_1` + `QwenImage21Cache` + `KSampler` + `VAEDecode` + `ImageCompositeMasked`), **not qwen-image-edit**. `estimate.run_height_stage(..., object_masks_dir=..., inpaint_workflow=..., inpaint_prompt=...)` rejects `mask_implausible`, inpaints the minimap before the depth estimate, writes the real `mask_256` into the npz, records `masked_fraction`; CLI passes `--object-masks`/`--inpaint-workflow`/`--inpaint-prompt`. Verified: `pytest tests/v317` **87/87**, ruff clean, `/object_info/TextEncodeQwenImage21` confirms the `images.image_1` autogrow key. Honest limits: `vlm.py` two-stage prompting and SAM 3.1 text-prompted segmentation remain operator-owned; the first live GPU inpaint is operator-owned; no real-tile mask/MAE, no ADT written. No runtime/visual claim.

- 2026-12-14 · **Spec 317 T013b + T014 + T015 — height stage, per-tile calibration, prior fusion landed.** [Receipt](../specs/317-development-map-rebuild/evidence/t013b-t014-t015-height-stage-2026-12-14.md). New `calibration.py` (`Calibration`, `anchor_coords`/`anchor_values` for the 545 WDL anchors, `fit_calibration` least-squares `z = a·d + b` with a `profile` fallback when the anchor span < 1 yd or the depth is flat), `prior.py` (`build_prior` = `refine_heightmap` → optional `donor_residual`/`compose_transfer` → exact `restore_anchors`, `anchor_max_error`), and `estimate.py` (`run_height_stage` writes `height/<x>_<y>.npz` + `height-index.parquet`, refuses a height run without `wdl-estimate.parquet`, records `depth_unavailable` instead of fabricating). `depth_model.estimate_tile` now fits + applies the per-tile affine calibration before the prior fusion; `fuse_height` carries the calibration record. CLI `estimate --stage height` wired (`HeightStageError` → exit 2). Verified: `pytest tests/v317` **71/71** (was 56; +15), ruff clean, CLI parse smoke `height depth_anything_v2_vitl.pth`. Honest limits: no real-tile MAE (T022 operator-owned), no live ComfyUI run in this slice, `mask_256` written as zeros (mask consumption is T017), donor residual unit-tested only, no ADT written. No runtime/visual claim.

- 2026-12-14 · **Spec 317 T013 ComfyUI client + Phase 2a WDL helper + fused estimator landed.** [Receipt](../specs/317-development-map-rebuild/evidence/t013-comfy-wdl-helper-2026-12-14.md). New `comfy.py` (`ComfyClient` over `ComfyUIOrchestrator`: health, typed `{{placeholder}}` substitution, upload, prompt, history, image fetch; failures → `ComfyUnavailableError`), `workflows/depthanything_v2.json` (`LoadImage` → `DepthAnythingV2Preprocessor` → `SaveImage`), `wdl_helper.py` (block-mean 17×17 downsample, affine fit against the real anchors, MAE score, `wdl-estimate.parquet`), `depth_model.py` (`depth_prior_257`, `minimap_normals_257`, `anchor_points`, `fuse_height` via v60 `refine_heightmap` + `solve_native_height`, `estimate_tile`). CLI `estimate --stage wdl` wired. Verified: `pytest tests/v317` **56/56**, ruff clean, and a **live ComfyUI run** on a synthetic minimap returned `depth (512, 512) float32 0.0 1.0` (ComfyUI 0.48.0). Honest limits: no real-tile MAE yet (T022 operator-owned), `--stage height` CLI loop is T013b, light direction still the fixed v60 proxy, confidence is a residual proxy. No runtime/visual claim.

- 2026-12-14 · **Spec 317 T012 pairing ledger landed.** [Receipt](../specs/317-development-map-rebuild/evidence/t012-pairing-2026-12-14.md). New C# `development-tile-inventory` verb (`DevelopmentTileInventorySupport.cs`): reads each development ADT with `MuseumPm4MapMerger.ReadDevelopmentAdtHeight257`, measures `terrainSpanYd`, hashes the file, joins the WDL 545 anchors via `WdlSummaryReader`, writes `tile-inventory.json`. New Python `pairing.py`: enumerates `development_<x>_<y>.png`, joins the inventory, emits `pairing.parquet` + `pairing-summary.json` with `paired`/`minimap_only`/`adt_only`, a named reason on every unmatched row, and `has_real_terrain` derived from the measured span (≥ 1 yd). CLI `pair` wired (`--minimap-dir`, `--inventory`, `--out`, `--apply`); contract updated so no ADT/WDL parsing is duplicated in Python. Verified: `pytest tests/v317` **41/41**, ruff clean, tool build **0 errors**. Synthetic fixtures only; the first real pairing run is operator-owned. No runtime/visual claim.

- 2026-12-14 · **Spec 317 Phase 1 foundations landed (T001–T011).** [Receipt](../specs/317-development-map-rebuild/evidence/phase1-foundations-2026-12-14.md). New `harvester.v317` package: `heightio.py` (canonical little-endian float32 NPZ + stable SHA-256 + `height-index.parquet`), `model_identity.py` (`model@revision#finetune_run`, ComfyUI families require `workflow_sha256` + `node_class`, fine-tunes require dataset/hyperparameters/adapter), `manifest.py` (`run.json` + `manifest.parquet` with the A3 chunk columns; named failures for missing chunks, chunk-source sum, silent drop, preserved hash, missing MCCV; path-independent directory fingerprint), `curation.py` (required gates finite/denormal/world-bounds always run; optional height-normal and has-flag gates run when their input exists; named reasons; silent-drop guard; relief classes), `evaluate.py` (SC-001…SC-005 harness with JSON + Markdown report), `cli.py` (7 verbs, dry-run default, `--comfyui-url`/`--vlm-url` defaults) and `scripts/v317_rebuild.py`. C#: `RegionPlan.cs` (chunk assignment + donor patch, JSON mirror), `ContiguousRegionWriter.cs` (`ValidatePlan` enforces 256-chunk coverage, ≥4×4 patches, detail-class match; `WriteTile` declared for T025), `DevelopmentRebuildSupport.cs` + one `Program.cs` dispatch case. Verified: `pytest tests/v317` **36/36**, ruff clean, tool build **0 errors**, `RegionPlan` **6/6**. No runtime/visual claim; the writer's `--apply` path exits 2 until T025.

- 2026-12-14 · **Spec 317 Amendment A4 — local VLM two-stage prompting, SAM 3.1 text encoder, VLM visual gate (grilling round 3).** [ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) · [research R16](../specs/317-development-map-rebuild/research.md) · [contract](../specs/317-development-map-rebuild/contracts/objects.md). Operator: "use our local vlm to do visual analysis… interrogate the model first, to have it give us the optimal system prompt for the task, and then use the system prompt it generates… make sure you target SAM31's text encoder and any prompt guidance." Verified: VLM live at `http://localhost:8090/v1` (OpenAI-compatible, `qwen4-35b-a3b-deckard-q4-k-m`); no ComfyUI node exposes SAM3 text prompting (no `SAM3TextPrompt`/`SAM3Segment`; `ImpactSAM3VideoDetectorSEGS` needs a `BBOX_DETECTOR` and no Ultralytics/GroundingDINO provider is installed). Design: **D15** two-stage VLM prompting with a cached, hashed system prompt; **D16** Python-side SAM 3.1 text encoder driven by the VLM's concept prompts, ComfyUI `SAMDetectorCombined` as the recorded fallback; **F8** visual gate = `inspect adt render` SSIM/gradient correlation + VLM `visual_qa` verdict. Added `contracts/objects.md`, `vlm.py` to the structure, `ObjectMask.sam_path`/`concept_prompts`/`system_prompt_sha256`, `ModelIdentity` families `sam-3.1-text`/`vlm-qwen4`, tasks T001/T016 and new T043, quickstart §0/§2, glossary. No implementation yet; no runtime/visual claim.

- 2026-12-14 · **Spec 317 Amendment A3 — full chunk coverage, per-chunk paste, detail-guided donor patches (grilling round 2).** [ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) · [research R15](../specs/317-development-map-rebuild/research.md) · [contract](../specs/317-development-map-rebuild/contracts/region-plan.md). Operator corrected the contiguity model: "I expect one chunk for every chunk, no missing chunks… we currently lose a ton of data because you copy and paste not a single chunk at a time, but 9… I don't think I said 4x4, I meant that we need to identify patches of 4x4 or more… guided by MCAL/MCLY mask image data… use minimap processed via albedo… or use the MPRR to guide us to these detail areas." So: **D12** every rebuilt tile writes all 256 chunks (`missing_chunks == 0`); **D13** the writer pastes per chunk, and a donor is accepted only as a ≥4×4-chunk patch; **D14** `detail_class` (0–3) from MCAL/MCLY mask imagery, albedo-stripped minimap variance and MPRR. F4 resolved as option B (blend the last 8 cells of each chunk edge toward the neighbour). Replaced `RegionPlan` with `ChunkAssignment` (256 rows/tile) + `DonorPatch` in `data-model.md` §7, rewrote `contracts/region-plan.md`, updated plan Summary/Phase 3/4/Amendment A3/FR-003, tasks T023–T028 and the US2 goal, and the glossary. Still open: F5 (SAM prompt source), F8 (visual gate). No implementation yet; no runtime/visual claim.

- 2026-12-14 · **Spec 317 Amendment A2 — fused estimator, minimap→WDL helper first, ComfyUI-first image ops (grilling round 1).** [ADR 317](../docs/architecture/adr-317-development-rebuild-2026-12-14.md) · [glossary](../docs/architecture/glossary-317-development-rebuild-2026-12-14.md) · [research R14](../specs/317-development-map-rebuild/research.md). Operator resolved two forks: **F1** the development minimaps are the authored record ("our only full record of what exists in that map"), so the MAE gate is honest; **F2** option **C**, a fused estimator — analytic shape-from-shading normals (`minimap_lighting_solver`) as the primary signal, DepthAnything-v2 via ComfyUI as the low-frequency prior, integrated with `wdl_normal_refiner.solve_native_height` and anchor-restored. Operator also asked for the **minimap→17×17 WDL helper first** (Phase 2a, scored against the real WDL on the 976 real tiles) before the 257×257 field (Phase 2b), and for ComfyUI tooling wherever it helps. Verified node set for mask grow/feather/composite/inpaint: `GrowMask`, `MaskToImage`, `ImageToMask`, `ImageCompositeMasked`, `ImageBlur`, `ImageSharpen`, `ImageScale`, `ImagePadForOutpaint`, `ImageInvert`, `ImageBlend`, `ImageBatch`, `ImageCrop`, `ImageStitch`, `ImageGrid`, `SolidMask`, `ImageColorToMask`, `ImageQuantize`, `VAEEncodeForInpaint`, `InpaintModelConditioning`, `SetLatentNoiseMask`, `KSampler`, `DifferentialDiffusion`. Updated plan (Summary, Phase 2 split, structure, Amendment A2), research R1/R14, `contracts/height-estimate.md` (`--stage wdl|height`), quickstart §2a, tasks T013/T017 and the US1 goal. ADR 317 records D9–D11 and the remaining forks F3–F8. No implementation yet; no runtime/visual claim.

- 2026-12-14 · **Spec 317 depth + segmentation lanes moved onto the local ComfyUI server (operator directive).** Verified live: `http://localhost:8199`, ComfyUI `0.48.0`, RTX 4070 Ti SUPER, models root `J:\fresh\models`. `/object_info` confirms `DepthAnythingV2Preprocessor` (comfyui_controlnet_aux; `ckpt_name` ∈ `depth_anything_v2_vitg/vitl/vitb/vits.pth`, default `vitl`; `resolution` default 512; output `IMAGE`) and `SAMLoader` + `SAMDetectorCombined` (Impact Pack; `model_name` includes `sam3.1\sam3.1_multiplex_fp16.safetensors`, and the node loads any `sam3*` file as SAM3). Updated research R1/R13, plan (technical context, structure, Phase 2, A1), `contracts/height-estimate.md`, `data-model.md` §10 (`ModelIdentity.workflow_sha256`/`node_class`, ComfyUI families), `quickstart.md` §0/§2/§3, and tasks T001/T013/T016. Depth is now a **relative** map from ComfyUI, so the per-tile affine calibration is mandatory. Reuse `ComfyUIOrchestrator`; no new HTTP client. No implementation yet; no runtime/visual claim.

- 2026-12-14 · **Spec 317 tasks generated (speckit-tasks).** [Tasks](../specs/317-development-map-rebuild/tasks.md) T001–T042 across 7 phases: Setup (T001–T005), Foundational (T006–T011: `heightio`, `model_identity`, `manifest`, `curation`, `evaluate`), US1 MVP (T012–T022: pairing → DepthAnything estimate → WDL-anchor calibration → prior fusion → SAM 3.1 masks → whole-tile `ContiguousRegionWriter` → MCCV/preservation → manifest → bounded proof), US2 (T023–T028: ≥4×4 4-connected region planner, swaths, Coons seam feather, isolation gate), US3 (T029–T033: donor-side curation, 0-silent-drop gate, manifest curation columns), US4 P3 (T034–T037: brush library + visual minimap model), Polish (T038–T042: determinism gate, quickstart validation, frozen-file check, spec-sync, operator proof). Every task cites `data-model.md` `Entity.field` for constrained fields and names an exact file path. No implementation yet; no runtime/visual claim.

- 2026-12-14 · **Spec 317 development map rebuild — plan artifact set landed (speckit-plan).** [Plan](../specs/317-development-map-rebuild/plan.md) · [research](../specs/317-development-map-rebuild/research.md) · [data-model](../specs/317-development-map-rebuild/data-model.md) · [contracts](../specs/317-development-map-rebuild/contracts/) · [quickstart](../specs/317-development-map-rebuild/quickstart.md). Ran `setup-plan.ps1` for `317-development-map-rebuild` (feature.json still pins 316; used `SPECIFY_FEATURE_DIRECTORY`), then authored the full plan set. Design: DepthAnything-v2 **metric** checkpoints (`j:\fresh\models\depthanything`, runtime arg) → 257×257 height; per-tile affine calibration `z = a·d + b` against the 545 WDL anchors with a per-build profile fallback; prior fusion reuses Spec 314 `refine_heightmap` → `donor_residual`/`compose_transfer` → `restore_anchors` (anchor max error 0); curation wraps `mismatch_detector`, `v16_curation`, `v50/verify_v18`, `v25` buckets with named reasons; contiguous ≥4×4-chunk region planner + new `ContiguousRegionWriter` (whole-region write, Coons seam feather, byte-preserved non-written chunks, MCCV `Full`); manifest + two-run SHA-256 determinism gate. **Amendment A1 (operator directive):** SAM 3.1 object-occlusion masks (reuse `SamMinimapSieve`/`ComfyUIOrchestrator`) mask objects out of the depth fit, inpaint the ground, and emit a basic object detector (instance list). Recorded tension: v50 `direct_geometry_model` forbids DepthAnything-family; exception scoped to `harvester.v317`, v50 guard untouched. Rejected lanes (`development-whole-tile-reconstruct`, `development-swath-reconstruct`) are not extended. No code written; no runtime/visual claim. Next: `speckit-tasks` for 317.

- 2026-12-14 · **Donor brush writer — full corpus run + blank/data proof + `adt render`.** [Receipt](../specs/315-donor-brush-matcher/evidence/neighbour-feather-and-texture-2026-12-14.md). Full `brush-apply --from-datastore` on the 1,496-tile ledger (rev `01M9QRGXMW9T126DWCSXC910ZB`, `--accept-all --blank-missing`): 24,053 matches → **18,466 written / 16,059 textured / 5,587 edge conflicts**, validate 1,496/1,496, `nonFinite=0`, `newInnerZero=16`, **`spikeTiles=0`**, determinism 1,498/1,498. Blank-vs-data pair: `36_20` (no base ADT) 239 written / 256 non-flat, `39_16` (real non-flat base) 10 written / 256 non-flat; both validate, `newInnerZero=0`, `spikeTiles=0`. The 17 dark chunks on `36_20` are ledger rows the matcher left `flat` (no donor payload), not a writer defect (`brush-fill` reports `absent=0`). New `adt render` command (height mode) renders a loose ADT to a hillshaded PNG; renders at `output/exports/donor-brush-matcher/neighbour-feather-full-2026-12-14/render_2_0.png` and `render_43_14.png`, and `neighbour-feather-blank-and-data-2026-12-14/render_36_20.png` / `render_39_16.png`. No visual/client-load claim; operator owns viewer proof.

- 2026-12-14 · **Donor brush writer: neighbour feather + donor texturing.** [Receipt](../specs/315-donor-brush-matcher/evidence/neighbour-feather-and-texture-2026-12-14.md). Operator found the cause of the "chunk spike" output: `DonorBrushTransfer` writes each chunk into the shared 257×257 lattice, so a written chunk's perimeter is also its eight neighbours' perimeter; `PatchTileTerrainFromHeight257` then rewrote each neighbour with the donor edge and its base interior — a one-chunk cliff. The old test skipped chunks `1,16,17` and never checked normals. Fix: `FeatherNeighbourRing` keeps written chunks fixed and rebuilds each non-written ring chunk's interior as a Coons patch of its four edge deltas (shared edge = donor, far edge = base, smooth interior, no cascade). New `DonorBrushTextureTransfer` rebuilds written chunks with the donor's MCLY/MCAL/MTEX (the terrain writer preserves non-mesh bytes, so written chunks were keeping the base's absent textures and rendering gray); wired into `brush-apply --from-datastore` and `brush-fill --from-datastore` with a determinism-gate re-apply. New tests: `ApplyFeathersEveryNeighbourAndKeepsSeamsManifold` (all 8 neighbours, heights + normals, far-edge stability) and `TextureTransferRebuildsWrittenChunkWithDonorLayers`. Verified: focused `DonorBrush` **45/45**, tool build **0 errors**, full solution build **0 errors** after the viewer closed. Bounded real run `brush-apply --from-datastore` on `0_0,1_0` (rev `01M9QRGXMW9T126DWCSXC910ZB`): 27 matches → **12 written / 12 textured / 15 edge conflicts**, validate 2/2, `newInnerZero=0`, `spikeTiles=0`, determinism 4/4; output ADTs 304 KB → 392 KB (textures added). No visual/client-load claim; operator owns viewer proof.

- 2026-12-14 · **ALL development reconstruction attempts rejected — handoff written.** [Handoff](../memory-bank/handoff-2026-12-14-reconstruction-failures.md). Operator rejected five approaches: `brush-fill --same-tile`, `brush-apply --from-datastore`, LK-era whole-tile copy, preserve+0.5.3 Azeroth+Z-fit+minimap MCCV, and preserve+3.0.1 whole-tile+Z-fit+MCCV. Every output passed `adt validate` but was visually wrong; structural validity is not coherence. Final operator statement: the target is a prior ADT mesh patched with donor data and smoothed/anchor-restored back onto the WDL lattice, ultimately a learned minimap→ADT converter over the Zarr archive; contiguous meshes, 3.0.1 builds, not chunk pastes. Code left compiling (tool build 0 errors, focused C# 8/8, `pytest tests/v316` 149/149) but the `development-whole-tile-reconstruct` verb is the wrong abstraction — do not extend it. Spec 314 `wdl_mesh_refiner.py` has the prior/residual/anchor math; the mesh catalog at `output/zarr/wdl-mesh-catalog` does not exist yet. Training/GPU is operator-owned. No output is accepted; do not use any as a base.

- 2026-12-14 · **Corrected development reconstruction: preserve real tiles, fill blanks from 0.5.3 Azeroth, Z-fit + minimap MCCV.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/development-corrected-reconstruction-2026-12-14.md). Operator rejected the LK-era whole-tile output: it replaced 976 tiles that had real terrain with donors sunk to −500…−1200 yd, used no 0.5.3 data, copied alpha MCAL raw, and did not fit Z or paint MCCV. The prior whole-tile receipt is superseded in place. Corrected `development-whole-tile-reconstruct` now: (1) byte-copies base ADTs with terrain span ≥1 yd (976 tiles, `source_build=development-base (LK)`); (2) matches blank tiles' WDL shape against 0.5.3 Azeroth (`01M9Q6PN7KG4SZ52Q2EQY2XEXE`, build `0_5_3_3368`); (3) rebuilds complete LK ADTs through `AlphaToLkConverter` with converted MCAL (256² archive grid → 64² big-alpha, MCLY `0x100`), MCNR, placements, liquid; (4) adds `targetWdlMean − donorWdlMean` to donor heights so tiles fit the target WDL lattice; (5) bakes target development-minimap MCCV in the proven `Halved` mode. New `AlphaDonorTransferSupport.cs`; `DevelopmentWholeTileReconstructSupport.cs` rewritten; three parsers in `DonorArchiveTransferSupport.cs` made `internal`. Bounded 16 (8 preserved / 8 reconstructed): MAE 0.0073 yd, Z offset +1.996 yd, spans −0.782…75.607 yd, `nonFinite=0`, `wildSpans=0`, `adt validate` 16/16. Full: **976 preserved / 520 reconstructed / 0 failed**, MAE max 0.0073 yd, MCCV 519/520 (tile `49_60` has no minimap PNG — flagged, not fabricated), MCAL 520/520, `adt validate` **1,496/1,496 `FAILED=0`**, provenance 1,496 rows + `build-manifest.json` with per-build counts. Verified: tool build 0 errors, focused C# 8/8, `pytest tests/v316` 149/149. No visual/FPS/audio/client-load claim — operator judges coherence. All 520 flat tiles selected the same low-relief Azeroth donor `35_24`; per-tile target-minimap MCCV differentiates them. Preferred delegate model unavailable (`new_task` interrupted); primary-agent fallback. Unrelated dirty changes preserved; no staging or broad reset.

- 2026-12-14 · **Whole-tile development reconstruction replaced both rejected chunk-patch lines.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/development-whole-tile-reconstruction-2026-12-13.md). Operator rejected `brush-fill --same-tile` and `brush-apply --from-datastore` as "cheese grater" terrain; both receipts are marked superseded in place (originals retained), and neither output was used as a base. New `development-whole-tile-reconstruct` verb (`DevelopmentWholeTileReconstructSupport.cs`, registered in `Program.cs`) matches each development tile's 545-value mean-centred WDL shape (17×17 outer + 16×16 inner) against every whole tile in the three LK-era archive revisions (`2_0_0_5610`, `3_0_1_8303`, `3_0_1_8334`), then rebuilds a COMPLETE donor ADT by reusing `DonorArchiveTransferSupport.TransferTile` (made `internal`; terrain/normals/MCCV/MCLY/MCAL/MDDF/MODF/MTEX/liquid). No alpha→LK conversion, no chunk patches, no new ADT writer. Bounded spread 16: 16/16, MAE 0.0037–78.56, `adt validate` 16/16; 7 flat dev tiles correctly got flat donors. Bounded non-flat 16: 16/16, MAE 2.88–202.69, all non-flat spans, `nonFinite=0`, no spike tiles, `adt validate` 16/16. Full map: **1,496/1,496 succeeded, 0 failed**, 748,556 ms; MAE min 0 / median 1.82 / p90 33.11 / max 202.69 (676 tiles <1 yd, 55 ≥50 yd); donor revs 1,063/400/33, top maps Azeroth 630 / Expansion01 248 / Kalimdor 159 / Northrend 108; signal presence MCLY 1,496, texture names 1,398, placements 392, MCCV 132, liquid 0 (archive has no `mccv_rgb` for most maps and no liquid for selected donors — not fabricated); provenance 1,496 rows / 1,496 unique targets; WDT+WDL copied from clean base; `adt validate` **1,496/1,496 `FAILED=0`**; 16-tile `mcvt-dump` sample `nonFinite=0`. Verified: tool build 0 errors, focused C# 8/8, `pytest tests/v316` 149/149. No visual/FPS/audio/client-load claim — operator judges coherence in the viewer. Preferred delegate model unavailable in this harness (`new_task` interrupted); primary-agent fallback noted in the receipt. Unrelated dirty changes preserved; no staging or broad reset.

- 2026-12-14 · **`brush-apply --from-datastore` rebuilt the development map from the ledger's real donor matches.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/development-reconstruction-datastore-2026-12-13.md). Operator rejected the earlier `brush-fill --same-tile` output as visual chaos (scattered squares); that receipt is now marked superseded in place. New flags `--from-datastore <archive> --rev-id <rev>` are mutually exclusive with `--inventory`; the MPQ path is unchanged. `Resolve` reads each candidate's real donor map/tile/chunk from the Spec 316 archive via shared `TryResolveArchiveMesh`, applies the ledger's D4 transform + ZScale/ZOffset, caches by `CellCandidate`, and fails closed per cell with a named reason (`missing-mcvt`, `missing-base_height`, …) recorded in the report. Bounded 12-tile run: 2,614 matches, 2,604 written, 10 edge conflicts, 0 resolution skips, `adt validate` 12/12 `FAILED=0`, MCVT `nonFinite 0 / newInnerZero 0 / spikeTiles 0`, determinism 14/14. Full map: 24,053 matches, 18,469 written, 5,584 edge conflicts, 0 resolution skips, 847 tiles changed / 649 copied, 3,392 non-identity matches, `adt validate` 1,496/1,496 `FAILED=0`, MCVT `nonFinite 0 / newInnerZero 0 / spikeTiles 0`, determinism 1,498/1,498. Output WDL is SHA-256 identical to base (WDL preserved, not thrown out); regression test asserts non-zero WDL heights. Verified: tool build 0 errors, focused `DonorBrush` 43/43, `pytest tests/v316` 149/149. Solution build blocked by the operator's running viewer (PID 35332) holding viewer DLLs — 12 `MSB3027`/`MSB3021` copy-lock errors, 0 `CS` errors; viewer not killed. No visual/FPS/audio/client-load claim; operator to judge coherence in the viewer. Preferred delegate model unavailable in this harness; primary-agent fallback noted in the receipt.

- 2026-12-13 · **Development map reconstructed from the donor datastore.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/development-reconstruction-2026-12-13.md). `brush-fill --from-datastore` on rev `01M9QRGXMW9T126DWCSXC910ZB` (3.0.1.8303), donor map Kalimdor `--same-tile`: 43,784/43,784 absent cells filled, 43,566 written, 218 conflicts, 241.62 chunks/s; output `output/exports/donor-brush-matcher/development-reconstruction-2026-12-13/` has 1,496 ADTs + WDT + WDL, `adt validate` 1,496/1,496 `FAILED=0`, determinism 1,498/1,498. MCVT quality gate flags 3 spike tiles (first `development_1_2.adt`) — donor quality, not structural. Two defects fixed en route: `AssertNoAbsentReason` no longer blocks a whole revision for 3 denormal chunks out of 1.2M (per-cell resolvers stay fail-closed), and `VerifyMeshReadBack` tolerance is now magnitude-aware (one float32 ULP at ~1,251 yd is 0.000122 yd). No visual/client-load claim; operator to open the folder in the viewer.

- 2026-12-13 · **Reconstruction from the partial full-corpus harvest succeeded.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/reconstruction-from-partial-harvest-2026-12-13.md). The operator stopped the seven-revision harvest during the final build; five revisions were already `complete` (0_5_3_3368 1,473,885 objects; 2_0_0_5610 5,262,134; 3_0_1_8303 7,379,809; 3_0_1_8334 build complete but verify interrupted; plus the bounded 3_3_5 T054 slice), each verified revision with `source_reads 0` and `required_gaps 0`. Rebuilt 16 real Kalimdor tiles from rev `01M9QRGXMW9T126DWCSXC910ZB` through `donor-archive-transfer`: 16/16 succeeded, 5,768,466 bytes, 1.748 tiles/s, every tile `validation.valid true`; independent `adt validate` 16/16 `FAILED=0`. One tile carried MCAL + 83 MDDF / 2 MODF placements. No visual/client-load claim. Remaining builds (3_0_1_8391, full 3_3_5, 4_0_1_11927) and the full verification sweep stay operator-owned.

- 2026-12-13 · **Spec 316 zstd is now the default Zarr v3 chunk codec.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/ingest-performance-2026-12-13.md). Operator directive: a fast modern codec, not gzip and not uncompressed. `DonorArchiveStore` defaults to `compression="zstd"` level 3; `build --codec zstd|gzip|none` defaults to `zstd`, with gzip level 4 and none accepted for backward compatibility. Both readers extended: Python `plainfile.py` via 3.14 `compression.zstd`, C# `DonorZarrArray` via `ZstdSharp.Port` 0.8.7 (new central `PackageVersion` + `PackageReference` in `WowViewer.Core.IO`); public API and archive layout unchanged. Three-codec real 2-tile benchmark (3,106 objects): zstd 6,768 ms / 1,387,095 B / 1,586 ms read; gzip 6,767 ms / 1,404,039 B / 1,252 ms; none 8,832 ms / 3,514,173 B / 1,141 ms — zstd is smallest, ingest at gzip parity. Real zstd archive `01M9Q6213J2W8E3324BGB1CD7H`: build/finalize/verify `source_reads 0`, `donor-archive-transfer` 2/2 valid (842,648 B), `adt validate` FAILED=0. Verified: `pytest tests/v316` 149/149, ruff clean, C# `DonorArchive` 32/32, solution build 0 errors. Runbook §1 updated. No visual/FPS/audio/client-load claim; full harvest operator-owned. Preferred delegate model unavailable in this harness; primary-agent fallback noted in the receipt.

- 2026-12-13 · **Spec 316 ingest performance — bottleneck was sequential TensorStore writes, not compression.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/ingest-performance-2026-12-13.md). Profile: 3,126 frames decode in 0.039 s; 32.9 s ingest was ~10 ms per sequential `.write().result()`. Batched writes (256-future drain, `flush_writes()` on close) cut ingest 32,864 → 6,638 ms (5.0×). Compression made opt-in: `build --codec none|gzip`, default `none` per operator directive; digest dedup unchanged; both Python and C# readers already handle either codec. Measured tradeoff on 2 real tiles: gzip 6.6 s / 1.4 MB / 1.52 s read; none 9.5 s / 3.5 MB / 1.23 s read. Verified: `pytest tests/v316` 145/145, ruff clean, C# transfer 2/2 + `adt validate` 1/1 on the uncompressed archive. Runbook §1 updated.

- 2026-12-13 · **Spec 315 T022/T023/T027 `brush-fill --from-datastore` landed.** [Receipt](../specs/315-donor-brush-matcher/evidence/datastore-fill-2026-12-13.md). Closed the last agent-implementable datastore-backed map-regeneration gap using the working Spec 316 `DonorArchiveReader` (gzip Zarr v3 plain-file reader), **not** the obsolete Blosc+Zstd `ZarrTileDatasetLoader`. New `DonorBrushFillSupport.cs` registers `brush-fill` with `--from-datastore <archive> --rev-id <rev> --map <map>` plus a test-only loose-ADT `--file-fallback`; it fills only `absent` ledger rows, labels every row `corpus-fill`, fails closed when the archive records a required signal absent-with-reason, and reuses the brush-apply validate/non-finite/inner-zero/determinism gates (made `internal`; determinism now compares only the current run's map files). Bounded real run on `donor-archive-multitile-2026-12-13` rev `01M9Q1T2X2Z618MXHT8K6KT0GF` (Kalimdor 3.3.5 `0_0`, `1_0`): 126 `absent` cells filled (96 + 30), validate 2/2, mcvt nonFinite=0, determinism 4/4; datastore 210.00 chunks/s vs loose-file 398.73 chunks/s on the same cells. WDL-shape matching found no donors because the archive's two tiles are low-relief ocean-edge terrain, so the run used the explicit `--same-tile` cross-era same-coordinate resolution (real archive data, recorded in the report). Verified: solution build 0 errors, focused `DonorBrushFill` 7/7, `pytest tests/v316` 142/142. No alpha→LK conversion; no visual/FPS/audio/client-load claim. Preferred delegate model unavailable in this harness; primary-agent fallback noted in the receipt. Open: operator G5 viewer proof, MCLY decode, corpus-level S4 replay.

- 2026-12-13 · **Spec 316 T057 multi-tile datastore-backed transfer landed.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/multi-tile-transfer-2026-12-13.md). `donor-archive-transfer` gained `--tiles x_y,x_y,...` + `--out-dir <dir>` (mutually exclusive with the original `--tile`/`--out`, documented in usage), a pure `ParseArguments`, a reusable `TransferTile` per-tile body and one batch summary with counts, bytes, elapsed, tiles/s and MB/s. The single-tile path keeps its exact summary shape and exit codes — re-run on `donor-archive-t054` reproduced the T054 values (421,324 bytes, 256 chunks, valid). Fresh bounded real 3.3.5 archive `donor-archive-multitile-2026-12-13` rev `01M9Q1T2X2Z618MXHT8K6KT0GF` (`Kalimdor_0_0`, `Kalimdor_1_0`): export 3,126 frames / 20 absent → build 3,106 written / 0 failed → finalize complete → verify 3,106/3,106 zero source reads → batch 2/2 valid, 842,648 bytes / 1,172 ms = **1.706 tiles/s, 0.686 MB/s** → `adt validate` 2/2 `FAILED=0`. Verified: solution build 0 errors, C# `DonorArchive` 31/31 (7 new), `pytest tests/v316` 142/142. No alpha→LK conversion; no visual/FPS/audio/client-load claim. Preferred delegate model unavailable in this harness (no model-pinning sub-agent tool); primary-agent fallback noted in the receipt. Open: T016 full harvest, GPU/artwork lanes and viewer proof operator-owned.

- 2026-12-13 · **Spec 316 T054 real-tile proof landed.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/t054-real-tile-2026-12-13.md). Bounded real 3.3.5 `Kalimdor_0_0` through `--kinds required` export → build → finalize → `verify --no-source-reads` → coverage: 1563 frames, 1553 written / 0 failed / 10 absent-with-reason, verify 1553/1553 with `source_reads 0`, coverage `deferred 26` / `required_gaps 0` / `not_harvested 0`. The first run exposed two defects, both fixed: the exporter silently skipped four required kinds (`height_257`, `pm4_provenance`, `raw_wdl`, `raw_wdt`) instead of recording absent-with-reason (A12 §7.2), and `validate_header` called `payload_shape` on BLOB/TABLE forms. Added `RecordUnwrittenRequired` + `RequiredKindLayout` in `DonorArchiveExportSupport.cs`, restricted dense-shape validation to `GRID`/`CHUNKGRID` in `stream.py`, and 3 regression tests. Verified: `pytest tests/v316` 142/142, C# `DonorArchive` 24/24, ruff clean, tool build 0 errors. Cross-era check same day: real alpha `Azeroth_0_0` required-set chain 798 frames → 786 written / 0 failed / 12 absent, verify 786/786 zero source reads, coverage 26 deferred / 0 required gaps — the absent-kind fill works for both era families with no further code change (addendum in the same receipt). Open: T016 full harvest, GPU/artwork lanes and viewer proof operator-owned; `minimap_rgb` recorded `minimap_blp_missing` on this tile (fail-closed, not fabricated).

- 2026-12-13 · **Spec 316 CLI dispatch test landed (changeset-audit gap closed).** Added [`test_v316_dataset.py`](../data-harvester/tests/v316/test_v316_dataset.py) with 10 tests covering all 24 CLI verbs, required args, dry-run defaults, choice constraints, `main` dispatch and error-code mapping. Verified: focused 10/10, `pytest tests/v316` 140/140, ruff clean. Re-ran the changeset-scoped `codebase-audit`: gap count 3 → 2, tests 4 → 5, modules 9 → 10; the two remaining gaps are naming-heuristic false positives with named owners ([report](../output/tmp/codebase-audit-changeset-report.json)). No runtime/visual claim.

- 2026-12-13 · **Spec 316 Phase 11 A12 signal right-sizing — LANDED at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase11-a12-signal-rightsizing-2026-12-13.md). T050–T053/T055/T056: `contracts.py` gained `REQUIRED_KINDS` (33) / `DERIVED_OPTIONAL_KINDS` (6) / `DEFERRED_KINDS` (26), `SignalSpec.required` and an import-time disjointness guard; `coverage.py` reports `present` / `recorded-absent` / `deferred` / `derived-optional` / `not-harvested` with the required set as the only gap baseline; the C# exporter defaults to `--kinds required` with `raw_adt` on (whole-WDT custody opt-in) and records `kind_set` + sorted `kinds` in the summary; a real authored-minimap lane decodes the client BLP via `BlpRgbReader` into `minimap_rgb` (missing/undecodable recorded absent) with a `minimap-real` CLI verb for decoded RGB import; LK/Cata MCNR now decodes into `normal_xyz` with `normal_mask`/`mcnr_mask_257` validity masks. Verified: `pytest tests/v316` 130/130, focused C# 3/3, solution build 0 errors. Open: T054 operator real-tile proof; real authored BLPs absent from synthetic fixtures; T016 full harvest operator-owned.

- 2026-12-13 · **Spec 316 A12 signal right-sizing — PLANNED.** [Contract](../specs/316-multi-era-donor-harvest/contracts/signal-requirements.md) · [plan Phase 11](../specs/316-multi-era-donor-harvest/plan.md) · [audit](../specs/316-multi-era-donor-harvest/evidence/audit-2026-12-13.md). Operator directive: the v50/v60 catalogs were built for large-corpus ML training; the current donor-tile restoration work needs far less data. Evidence from the actual consumers: transfer reads 17 kinds, correlation 6, atlas 2, PM4 fallback 3. Binding split: **33 required** (`mcvt`, `base_height`, `mcnr`, `height_257`, `normal_xyz`, `mcnk_flags_16`, `hole_mask_16`, `area_id_16`, `wdt_flags`, `mfbo_flight_bounds`, `mcrf`, `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`, `mccv_rgb`, `mtex_texture_paths`, `mmdx`, `mwmo`, `liquid_present`, `liquid_height`, `liquid_type_256`, `liquid_instances`, `wdl_outer_17`, `wdl_inner_16`, `minimap_rgb`, `mddf`, `modf`, `pm4_mprr`, `pm4_mprl`, `pm4_provenance`, `raw_adt`, `raw_wdl`, `raw_wdt`), **6 derived-optional** (`mcly_tileset_ids`, `mddf_mask`, `modf_mask`, `object_mask`, `normal_mask`, `mcnr_mask_257`), **26 deferred** (loss/weight masks, object-occlusion chain, object-sieve rows, minimap extras, `texture_png`, WDL presence grids, `mcsh`, `raw_chunk`, `shadow_mask`). **Normals are required for every era:** `mcnr` raw plus the decoded `normal_xyz` grid; the LK/Cata exporter currently emits only raw `mcnr`, so T056 adds the decode and the validity masks. Plan artifacts: `spec.md` A12, `plan.md` Phase 11, `research.md` R17, `data-model.md` §13.10, `contracts/signal-requirements.md`, `quickstart.md` §12, `tasks.md` T050–T056. **Not implemented yet:** registry classification, `coverage` `deferred` state, `--kinds required` default + `raw_adt` default-on, real `minimap_rgb` lane, LK `normal_xyz` decode, operator real-tile proof.

- 2026-12-13 · **Spec 316 T048/T049 signal completeness + raw custody + derived lanes — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-signal-completeness-2026-12-13.md). Closed the handoff §4 gaps. New signal kinds: `mfbo_flight_bounds` (grid `(2,3,3)` int32), `mcrf` (256 variable rows: doodad/WMO counts + refs), `liquid_instances` (multi-layer MH2O/MCLQ rows: chunk row/col, offsets, size, type, min height, heights), `pm4_mprr`/`pm4_mprl` (4/24-byte rows parsed from the client `.pm4` via `Pm4ResearchReader`), and opt-in `raw_adt`/`raw_wdl`/`raw_wdt` blob custody (`raw/<map>/<kind>/<y>_<x>.bin`). The exporter emits all of them for LK and alpha; `store.py` gained a BLOB writer and `verify.py` a BLOB structural check + archive re-read. New derived lanes: [`object_masks.py`](../data-harvester/src/harvester/v316/object_masks.py) rasterizes `mddf`/`modf` into `mddf_mask`/`modf_mask`/`object_mask` (257×257) under `derived/object_masks/`; [`tilesets.py`](../data-harvester/src/harvester/v316/tilesets.py) resolves `mcly_texture_ids` through `metadata/<build>/tileset_map.parquet` and fails closed with `tileset_map_missing`. CLI gained `object-masks`, `tileset-ids`. Verified: tool build 0 errors; `pytest tests/v316` 125/125; ruff clean; synthetic loose-root e2e (MFBO/MTEX/MDDF/MODF/MCRF fixture) 1556 frames → **1294 written / 0 failed / 262 absent**, `verify --no-source-reads` 1294/1294, `object-masks` 26 cells, raw custody 1 written + verify ok (189,737-byte blob). Data read-back: MFBO `[-4..1]`, MCRF first row `(1 doodad, 0 WMO)`, MDDF position `(15033.333, 0, 6500)`. **Finding:** `LkAdtReader` reads MCRF at the payload while `LkAdtWriter` records the FourCC position (frozen code, recorded not changed). Open: PM4/liquid rows are 0 on the synthetic tile (no `.pm4`/MH2O) and recorded absent, not fabricated; real-client tiles operator-owned.

- 2026-12-13 · **Spec 316 T047 DBC-resolved metadata lane — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-metadata-lane-2026-12-13.md). Implements handoff §3/§5 item 3: the archive now resolves names from its own DBC lane instead of the 2012-era `area_crosswalk.csv`. New [`metadata.py`](../data-harvester/src/harvester/v316/metadata.py): `build_name_tables` writes `metadata/<build>/area_names.parquet` + `map_names.parquet` from `dbc/<build>/*.parquet`; `build_area_crosswalk` writes a **derived, labelled** `derived/area_crosswalk/<src>__<dst>.parquet` (exact name → normalized name → parent-name tie-break; `match_kind`/`confidence`/`candidate_count` per row; unmatched recorded as `dst_area_id=-1`, never guessed) plus a summary JSON; `resolve_tile_areas` maps a tile's `area_id_16` (catalog fallback) to names. `dbc.py` gained an additive `map_id` column (AreaTable field 1 = ContinentID; other tables `-1`). CLI gained `names`, `area-crosswalk`, `area-resolve`. Verified: `pytest tests/v316` 120/120 (114 + 6 new), ruff clean; CLI smoke on a synthetic two-build archive → `exact_name 2 / normalized_name 1`, `ambiguous 1`, `unmatched 0`, rows `1 Icecrown→10`, `2 Northrend→11`, `3 Ice Crown→10 normalized_name`. Open: real-client DBC coverage per build is operator-owned (`dbc` must run first); `mcly_tileset_ids` still needs the C# DBC loader (3.3.5 `TextureFileData` is a DB2); `liquid_instances`/`mfbo_flight_bounds`/`mcrf`/raw custody remain the other "harvest once" gaps.

- 2026-12-13 · **Spec 316 handoff + Alpha→LK directive + AreaID crosswalk note.** [Handoff](handoff-2026-12-13-spec316-harvest.md). Operator directive: **do not convert Alpha 0.5.3 to LK** — terrain encoding differs, normals may be inverted, and `AlphaToLkConverter` is a best-effort bridge based on Mjollna's 2012 program. Alpha revisions are stored/consumed natively; `donor-archive-transfer` stays LK-only. The AreaID crosswalk lives at [`src/core/WowViewer.Core.IO/Resources/area_crosswalk.csv`](../src/core/WowViewer.Core.IO/Resources/area_crosswalk.csv) (490 rows, `src_mapId,src_areaId,src_parentId,src_isZone,src_name,match_count,matches`) and is embedded by `AreaIdMapper`; the preferred direction is to cross-reference the actual inputs + DBC files on the fly into the archive metadata/arrays, keeping the CSV only as a labelled fallback. The handoff carries the "harvest once" checklist (missing: `liquid_instances`, `mfbo_flight_bounds`, `mcrf` refs, `mcly_tileset_ids`, per-revision area/map name tables, raw custody) and the next bounded steps before the full seven-revision run.

- 2026-12-13 · **Spec 316 Alpha 0.5.3 full-signal harvest — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-alpha-0_5_3-2026-12-13.md). Operator directive: harvest all useful signals/metadata/artwork and make the Alpha decoder/encoder proper for 0.5.3. 0.5.3 stores tiles inside the WDT, so the exporter now enumerates the WDT MAIN table (`AlphaWdtReader.ReadExistingTiles`) instead of probing loose ADTs. Alpha now emits the full set: `height_257`, `normal_xyz`, `shadow_mask`, `mcnk_flags_16`, `hole_mask_16`, `area_id_16`, `wdt_flags`, `mcly_texture_ids`, `mcly_layer_mask`, `alpha_256`, `mtex_texture_paths`, `mmdx`, `mwmo`, `mddf`, `modf`, `liquid_present/height/type` (MCLQ, 81 cells), `wdl_*`. LK also emits `mcly_layer_mask`. `--kinds all` now means all supported kinds (raw custody is opt-in; an alpha WDT is ~750 MB and exceeds the frame cap). Alpha MCLQ `float.MaxValue` sentinels are sanitized. Real run (`Azeroth_0_0`, `Azeroth_1_0`): 1570 frames → **1570 written / 0 failed / 0 absent / no unavailable signals**, `verify --no-source-reads` 1570/1570. Verified: `pytest tests/v316` 114/114, solution build 0 errors. Open: alpha→LK transfer (`AlphaToLkConverter` lane) not exercised; minimap/texture artwork lanes not run on this slice; full harvest operator-owned.

- 2026-12-13 · **Spec 316 MCCV lane on real 3.3.5 Northrend — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-mccv-northrend-2026-12-13.md). Operator directive: MCSH is not a signal we use (dropped from the default harvest); Northrend/ExteriorTest are the MCCV test maps. **MCCV was never harvested** — `mccv_rgb` was absent from the exporter entirely. Added `BuildMccv257` (257×257 RGB grid, outer vertices even / inner odd, matching the transfer's `SliceMccv`) and put `mccv_rgb` in the default kinds. Also fixed the alpha grid resolution: the tile grid is 256×256 (16×16 per chunk), so the exporter downsamples each 64×64 MCAL block 4× and `LkAdtAlphaEncoder` upsamples it back. Real run (`Northrend_20_20`, `ExteriorTest_30_25`): export 4657 frames (`mccv_rgb 3`, `alpha_256 3`, `mcly_texture_ids 3`, `mddf 3`, `modf 3`) → build 4648 written / 0 failed / 9 absent → finalize → `verify --no-source-reads` 4648/4648 → transfer `Northrend_20_20` (2,696,839 bytes, 256 chunks, **`mccv=true`**, `mcal=true`, `placements=true` 757 MDDF / 1 MODF, `adt validate` 1/1) → A2 gate 1548 written / 0 failed / 3 absent-with-reason, `verify` 1548/1548. Verified: `pytest tests/v316` 114/114, solution build 0 errors, focused C# 10/10. Open: `mccv_rgb` per-kind reporting is coarser than per-tile presence; no live viewer proof.

- 2026-12-13 · **Spec 316 bounded real 3.3.5 Kalimdor slice — COMPLETE at source/evidence level (operator-authorized).** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-real-slice-3_3_5-kalimdor-2026-12-13.md). Real client `H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft`, `--source mpq` (the loose `World\Maps` only has `development`/`parp2026`; Azeroth ADTs are absent from this client's MPQs, Kalimdor is present). Two tiles (`Kalimdor_0_0`, `Kalimdor_1_0`): export 3614 frames → build 3096 written / 0 failed / 518 absent-with-reason → finalize → `verify --no-source-reads` 3096/3096 → transfer `Kalimdor_0_0` (421,324 bytes, 256 chunks, MCLY + liquid + texture names, `adt validate` 1/1) → A2 gate 1546 written / 0 failed / 260 absent-with-reason, `verify` 1546/1546. Real-slice audit: 256 chunks, 0 mismatches vs the archive arrays, terrain span 2.837 yd. Defects fixed en route: `--source auto|loose|mpq`; map-level raw frames (`tile_x=-1`) accepted; unsupported kinds recorded absent (`unsupported_kind`); per-chunk MCNK position formula (`origin − row/col × 33.333`) fixed in the A2 gate and the transfer. Open: `mcsh_size_504` on this client (recorded absent, not fabricated); tile `0_0` has no MCCV/MCAL/placements; 0.5.3 run and full harvest remain operator-owned.

- 2026-12-13 · **Spec 316 T036 PM4/MPRR wiring — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-t036-pm4-wiring-2026-12-13.md). `donor-archive-transfer --pm4 <dir>` falls back to `Pm4AdtTerrainExporter` when the archive has no `mcvt`, overlays the archive's non-terrain signals, and emits a `pm4` provenance block + sidecar; `pm4-provenance --from-transfer` records it in `pm4/<build>/provenance.parquet`. Five defects fixed en route: the `base_height` signal (MCNK `+0x70`) is now carried (the transfer wrote 0); `DonorArchiveReader.ReadChunkSignal` slices one chunk out of the whole-tile Zarr chunk (per-chunk reads previously returned the whole tile); ragged frames now ingest through the stream (`validate_header` rejected them); liquid heights are finite (NaN failed the A2 gate); a missing MCNR falls back to the neutral up-normal. **Zarr chunks are now gzip level 4** (operator directive): the store writes `[bytes, gzip(4)]`, and both the Python plain-file reader and the C# reader decode it (a synthetic `mcvt` chunk is 8,581 bytes on disk vs 148,480 uncompressed). Verified: `pytest tests/v316` 112/112, solution build 0 errors, focused C# 62/62; PM4-sourced tile `0_0` valid (308,372 bytes, 256 chunks) with a provenance row; archive tile `0_1` preserves base heights `0/3/6` and distinct chunk heights. **Independent audit passed** (PM4 terrain == exporter output, archive terrain == archive arrays, provenance row == sidecar == PM4 digest). **A2 gate passed**: 3092 written / 0 failed / 518 absent-with-reason, `verify --no-source-reads` `ok:true`. Open: MCCV/MCLY/MCAL/placement lanes carried but not yet gate-proven on a textured tile; real-archive CLI parity and live viewer proof operator-owned.

- 2026-12-13 · **Spec 316 A9 liquid lane — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a9-liquid-2026-12-13.md). `liquid_present`, `liquid_height`, `liquid_type_256` are emitted per chunk (81 cells) from MH2O/MCLQ; `donor-archive-transfer` rebuilds `AdtLiquidChunk`. Verified: solution build 0 errors; `LkAdt` + `DonorArchiveReader` 29/29; `pytest tests/v316` 108/108. Open: multi-layer liquid flattened to one full-chunk layer; `liquid_instances` unwritten; real-archive CLI parity operator-owned.

- 2026-12-13 · **Spec 316 A8 ragged lanes — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a8-ragged-2026-12-13.md). `mddf`, `modf`, `mmdx`, `mwmo`, `mtex_texture_paths` are written as per-tile plain files (`row_count`/`row_bytes` header) with a presence grid; `verify_archive` reads them; `DonorArchiveReader.ReadRagged` and `donor-archive-transfer` carry MTEX names, model names and placements into the rebuilt ADT. Verified: `pytest tests/v316` 108/108, ruff clean, solution build 0 errors, `DonorArchiveReader` 4/4. Open: real-archive CLI parity (operator), `liquid_instances`/`pm4_*` ragged writers.

- 2026-12-13 · **Spec 316 A4–A7 — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase10-a4-a7-2026-12-13.md). A4: `area_id_16` + `wdt_flags` signal kinds, emitted by the exporter for LK and alpha. A5: `development_3_3_5` self-donor registry entry for the loose `original_development` corpus. A6: [`pastes.py`](../data-harvester/src/harvester/v316/pastes.py) groups MCVT+MCNR+MCLY chunk patterns and grows 4-connected paste blocks; CLI `pastes`. A7: [`minimap_atlas.py`](../data-harvester/src/harvester/v316/minimap_atlas.py) groups tiles into `tileset_id` signatures; CLI `minimap-atlas`. Verified: `pytest tests/v316` 107/107, ruff clean, solution build 0 errors, `LkAdt` 25/25. Open: exact-match paste detection (no tolerance/embedding merge yet), DBC tileset naming, operator long runs.

- 2026-12-13 · **Spec 316 T035 MCAL alpha — COMPLETE at source/evidence level.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase8-us5-mcal-alpha-2026-12-13.md). New [`LkAdtAlphaEncoder.cs`](../src/core/WowViewer.Core.IO/Maps/LkAdtAlphaEncoder.cs) slices a 256×256×4 tile alpha grid into 64×64 big-alpha blocks and builds MCLY entries with flag `0x100` + cumulative `AlphaOffset`; `DonorArchiveExportSupport` now emits `alpha_256` for LK (decoded per chunk via `AdtMcalDecoder`), and `DonorArchiveTransferSupport` writes MCAL into the rebuilt ADT. Verified: `dotnet build WowViewer.slnx` 0 errors; focused tests 7/7 (`LkAdtAlphaEncoder` 4 + `DonorArchiveReader` 3). Open: T035 ragged lanes (`mddf`/`modf`/`mtex_texture_paths`), T036 PM4/MPRR archive wiring, real-archive CLI parity operator-owned.

- 2026-12-13 · **Spec 316 Phase 8 T037 + Phase 9 — COMPLETE.** [T037 receipt](../specs/316-multi-era-donor-harvest/evidence/phase8-us5-partial-receipt-2026-12-13.md) · [final audit](../specs/316-multi-era-donor-harvest/evidence/phase9-final-audit-2026-12-13.md). New `completeness.py` audits terrain/MCCV/textures/placements and names missing groups; CLI `completeness`. Operator runbook at `docs/donor-archive-runbook.md`. Final audit: 33 `[x]` tasks with 33 receipt links, 0 C# TensorStore references, FR01–FR10 + A1/A2/A3 traceable. Verified: `pytest tests/v316` 97/97, ruff clean, solution + tool builds succeeded. Open: T035/T036 (C# archive reader + transfer/PM4 wiring), T015/T016/T024 and real-client proof operator-owned.

- 2026-12-13 · **Spec 316 Phase 7 US4 (T028–T034) — COMPLETE.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase7-us4-receipt-2026-12-13.md). New `coverage.py` (FR07 baseline + present/recorded-absent/not-harvested report), `dbc.py` (WDBC → `dbc/<build>/<table>.parquet`), `textures.py` (content-addressed PNG + measured `has_alpha`), `minimaps.py` (hillshade synthesis in the labeled derived layer), `control.py` (labeled control corpus), `masks.py` (object/liquid mask rasterizers); CLI gained `coverage`, `dbc`, `texture`, `minimap`, `control`. Verified: `pytest tests/v316` 95/95, ruff clean; coverage report 58 baseline kinds (3 present, 55 not-harvested, 0 silent); control corpus 4 entries. Next: Phase 8 US5 (T035–T037).

- 2026-12-13 · **Spec 316 Phase 6 US3 (T026–T027) — COMPLETE.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase6-us3-receipt-2026-12-13.md). New `replay.py` (`reconstruct_tile`, `reconstruct_map`, `compare_payloads`, `source_reads` guard) and CLI `replay` verb. Verified: `pytest tests/v316` 88/88, ruff clean; CLI replay of `MapA` reconstructed 258 signals with `source_reads=0`; byte parity against the source frames is exact. Real-client ADT parity and the Spec 315 gates remain operator-owned. Next: Phase 7 US4 (T028–T034).

- 2026-12-13 · **Spec 316 Phase 5 US2b (T022–T025) — COMPLETE.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase5-us2b-receipt-2026-12-13.md). `embed.py` implements the Zarr v3 vector index + `index.parquet` + `meta.json`, L2-normalized exact brute-force search, and a `benchmark` gate; `addressing.py` runs the embedding stage without suppressing exact matches; CLI gained `embed` and `query --similar-to`; `v316_finetune_embedding.py` prepares the operator-owned unsloth lane. Verified: `pytest tests/v316` 83/83, ruff clean; CLI built a 2-row index and returned suggestions with `authority:"suggestion"` while the exact address stayed first; p95 gate test < 1 s and cold-restart identical. Next: Phase 6 US3 (T026–T027); T024 operator-owned GPU.

- 2026-12-13 · **Spec 316 Phase 4 US2 (T017–T021) — COMPLETE.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase4-us2-receipt-2026-12-13.md). `correlate.py` implements D4 transforms + MCVT→17×17 grid + Z-scale fit, WDL/minimap signatures, candidate generation, per-chunk verification with AreaID/flag evidence, and PasteBlock aggregation that splits on transform/scale mismatch (315 A1). `addressing.py` gained the single request object (`query`); CLI gained real `correlate`, `correlate-query`, `query` verbs. Verified: `pytest tests/v316` 76/76, ruff clean; CLI run on a two-map synthetic archive: 1 candidate → 256 chunk matches → 1 block (`transform_id=0`, `z_scale=1.0`, `coverage=1.0`, `provenance=exact`); `correlate-query` and `query` returned the expected rows. Next: Phase 5 US2b (T022–T025); T024 operator-owned GPU.

- 2026-12-12 · **Spec 316 Phase 3 US1 (T011–T014) — COMPLETE.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase3-us1-receipt-2026-12-12.md). New `inventory.py` (loose-root map/WDT/ADT/WDL/minimap/PM4 inventory, absent-with-reason rows, Parquet ledger); `store.py` writes `manifest/sources.parquet`, `tiles.parquet`, `chunks.parquet`, `verification-report.json/.parquet` and resume reconstructs rows/counters; `verify.py` gained `summarize_verification`. New C# `DonorArchiveExportSupport.cs` (`donor-archive-export`, registered in `Program.cs`) decodes LK/Cata via `LkAdtReader`, alpha via `AlphaWdtReader`, WDL via `WdlSummaryReader`, and writes `D316` frames. Verified: `pytest tests/v316` 65/65, ruff clean, tool build succeeded; end-to-end on a synthetic loose root: exporter 771 frames (256 mcvt + 256 mcnr + 256 mcsh + 3 tile-level), store wrote 259 / recorded 512 absent with named reasons, `verify --no-source-reads` 259/259. Next: Phase 4 US2 (T017–T021); T015/T016 operator-owned.

- 2026-12-12 · **Spec 316 Phase 1 + Phase 2 (T001–T010) — COMPLETE.** [Receipt](../specs/316-multi-era-donor-harvest/evidence/phase1-2-receipt-2026-12-12.md). New `harvester/v316/` package: `contracts.py` (seven-revision registry, FR07 signal registry, dense shapes), `stream.py` (`donor-stream-v1` frames), `store.py` (TensorStore Zarr v3 writer, staging/finalize, `catalog.parquet` + `revisions.parquet`, resume), `verify.py` (A2 gate: structural/round-trip/plausibility/cross-signal + `verify_archive`), `addressing.py` (grammar, O(1) index, `fetch`), `plainfile.py` (dependency-free Zarr v3 reader), `correlate.py`/`embed.py` stubs. CLI `scripts/v316_dataset.py` (build/finalize/verify/fetch/correlate/embed/query, dry-run default). C# `DonorArchiveAddress` mirror + 14 tests. `tensorstore==0.1.87` added to the manifest (v60 already imported it). Verified: `pytest tests/v316` 58/58, ruff clean, `dotnet build WowViewer.slnx` succeeded, `DonorArchiveAddress` 14/14. T010 gate on a synthetic LK tile: 257 objects written/finalized, `fetch` byte-identical, `verify --no-source-reads` 257/257, corrupted denormal fixture rejected with `plausibility.denormal`, resume skipped 10/257. Deviations recorded in the receipt (per-object `catalog.parquet` + `revisions.parquet`; additive `absent_reason`/metadata columns; additive optional header fields; MCVT↔WDL corner rule; later-phase forms fail closed). Next: Phase 3 US1 (T011–T016); T015/T016 remain operator-owned.

- 2026-12-12 · **PM4 Terrain Weak-Signal Z-Band Amplifier (`±2.778` / `5.333` / `5.4` floor/ocean band).** Added opt-in real-time GPU Z-band amplification and live tile telemetry on `Pm4TerrainOverlayService` / `Pm4TerrainOverlayRenderer` (zero new `WorldScene`/`ViewerApp` members, framed as unproven experiment apparatus per [`scaled-band-erasure-hypothesis-2026-12-06.md`](../docs/research/scaled-band-erasure-hypothesis-2026-12-06.md)). New [`Pm4TerrainWeakSignalAmplifier.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainWeakSignalAmplifier.cs) provides anchor modes (`TileMinZ`, `SeaLevelZero`, `LiquidMedianZ`, `ManualZ`), band placement (`CenteredAroundAnchor`, `AboveAnchorFloor`), `±2.778` / `5.333` / `5.4` presets, C0-continuous piecewise / isolated / whole-tile Z transforms, and height/liquid/MPRL band telemetry; [`Pm4TerrainTileMesh.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainTileMesh.cs) caches `HeightStats` & `MprlContacts`; [`Pm4TerrainOverlayRenderer.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4TerrainOverlayRenderer.cs) amplifies vertices in the shader + optionally highlights or masks the band footprint; [`Pm4OverlayMeshRenderer.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4OverlayMeshRenderer.cs) syncs MPRL pin Z via `TransformPointZ`; [`Pm4TerrainWeakSignalPanel.cs`](../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4TerrainWeakSignalPanel.cs) exposes gain (`1x`–`512x`, `33.334x`/`100x`/`192x` presets) and per-tile band coverage stats in [`Pm4WorkbenchSidebarService.cs`](../src/viewer/WoWViewer/Terrain/Pm4/UI/Pm4WorkbenchSidebarService.cs). Verified with [`Pm4TerrainWeakSignalAmplifierTests.cs`](../tests/WowViewer.Core.Tests/Pm4TerrainWeakSignalAmplifierTests.cs): `WoWViewer.csproj` & `WowViewer.Core.Tests.csproj` build (`0` errors with `-p:SkipUiReferenceCheck=true`), focused filter `13/13` pass, full `FullyQualifiedName~Pm4` filter `86/86` pass. Live visual proof in viewer remains operator-owned.

- 2026-12-12 · **PM4 Object Identity, UI cleanup, and MPRR/MSUR leaf-class hierarchy tree.** Removed obsolete PM4 sidecar loader (`Pm4GeneratedPlacements.cs`), Placement Z plane markers (`_showPm4PlacementZPlane`, removing its `WorldScene` member), PM4 centroid pins (`_showPm4ObjectCentroids`, keeping Spec 295 Shape-Match centroid calibration untouched), legacy `_showPm4Type40/80/Other` filters, dead `Split Object Z by MSUR.0x18`, and stale scene graph/glossary stubs (`0x10..0x15` height strata, `MSLK.0x04 == MPRL.0x04`, 4B/768x768 `MPRR`, `m2-top`/`ext-solid`/`portal-int`). Added authoritative `Pm4SemanticLabels.cs`, `Pm4ObjectIdentityBuilder.cs` (`TryGetSelectedPm4IdentitySnapshot` aggregating `MSUR._0x00`/`_0x1C`, `MSLK` flags, `MPRL` interior vs edge contacts via `TouchedMsurIndex`, destructible `MDSF`/`MDOS`/`MDBF`, compound/asset matching, and `MSHD`), updated `InspectorPayloadsService.cs` & `Pm4WorkbenchService.cs`, upgraded MPRR terrain overlay (`Pm4TerrainTileMesh.cs`, `Pm4TerrainOverlayRenderer.cs`, `Pm4TerrainOverlayService.cs`) to 6 distinct leaf colors (`0x03`, `0x05`, `0x09`, `0x11`, `0x19`, `0x29`) with per-class mask & leaf highlight border, and added `Pm4HierarchyTreeService.cs` (`MPRR Terrain Leaves` + `MSUR Object Classes` tabs). Build (`-p:SkipUiReferenceCheck=true`): `WoWViewer.csproj` 0 errors, `WowViewer.Core.Tests.csproj` 0 errors (`VerifyUiReference` pwsh OneDrive config warning blocks sandboxed `pwsh`, verified edited files sit outside `Get-UiControlInventory.ps1` covered roots). Tests: `Pm4IdentityAndLeafTree|Mprr` 10/10, `FullyQualifiedName~Pm4` 83/83. Live viewer visual/rendering proof remains operator-owned.

- 2026-12-12 · **Spec 316 full lifecycle + MCNK header regression fix + output cleanup.** [Handoff](handoff-2026-12-12-spec316.md). (1) `de622cf3`'s "standard LK layout" (posZ 0x64) reverted against Blizzard ground truth (3.3.5 retail DeadminesInstance + 3.0.1 beta Azeroth donors: posX 0x68, posY 0x6C, posZ 0x70, size bookkeeping 0x58/0x60) — commit `8ca39743`; focused tests 241/241, full corpus recovered exactly (written 18,469 / conflicts 5,584, all gates green). (2) Output cleanup 40 GB → 6.15 GB (I: free 73 → 127.3 GB), keeping the corpus ledgers, `donor-restored-full` (1,494 tiles) and `donor-restored-v3-cohesive` (2,252 tiles). (3) Spec 316 authored via speckit-specify, planned via speckit-plan (plan/research/data-model/contracts/quickstart, `5a1eca1e`), tasked via speckit-tasks (40 tasks / 9 phases, `ee4b4962`). Operator directives recorded as binding amendments: 315 A1–A4 (macro-paste output, full-field tiles, MPRR lane, minimap-first block discovery) and 316 A1–A3 (texture-PNG lane, verified-data-only fail-closed ingest gate, synthesized minimaps for WDT-hidden tiles + control corpus). Python owns TensorStore/Zarr v3 (FR09, no C# plugin); seven revisions in one archive (0.5.3, 2.0.1, 8303, 8334, 8391, 3.3.5, 4.0.1). Gitignored a2-test-output evidence untracked (`6264cb16`). Next: Spec 316 Phase 1+2 (T001–T010).

- 2026-12-12 · **Spec 315 MCNK header layout revert — de622cf3 regression fixed.** [Ground-truth evidence](../specs/315-donor-brush-matcher/evidence/mcnk-header-layout-ground-truth-2026-12-12.md). `de622cf3`'s "standard LK layout" (posZ 0x64) was a misdiagnosis. Byte dumps of Blizzard files prove the tail layout: 3.3.5 retail `DeadminesInstance_30_30` (extracted from H:\CLIENTS\WoW335 via `converter extract-map`) and 3.0.1 beta `Azeroth_26_50` both carry posX@0x68 = exactly (32−tileY)·533.33, posY@0x6C = exactly (32−tileX)·533.33, **posZ/base height@0x70**, declaredSize@0x58, payloadSize@0x60, small int@0x64; MCVT is relative. The corpus inventory had already proved base@0x70 (ADT-derived heights match native WDLs exactly, nativeMaxDeltaYd=0). Operator confirmed `original_development` is Cataclysm split ADTs with the same tail. The wrong layout made `LkAdtReader` read baseHeight ≈ 0, collapsing donor meshes (full-corpus written 18,469 → 4,145, conflicts 5,584 → 19,908) and put the MCCV offset integer into the writer's posZ slot (a real client would read terrain Z ≈ 0). Reverted `LkAdtWriter`/`LkAdtReader`/viewer `Mcnk.ReadHeader` to the measured layout; the viewer position block was also corrected (pre-fix it read X/Y from 0x74/0x78 — the MCCV/MCLV slots). Kept: MHDR offset fix, neutral MCCV in blanks, MCSE overflow guard, stack-trace error output. Commit `8ca39743`. Focused tests 241/241 (`MeshPreviewCopiesTwoSourceAdtsIntoAdjacentChunksInsideTarget` fails on de622cf3, passes here; the 19 other full-suite failures are pre-existing environment/data failures, identical under stash). Full corpus re-run: **written=18,469 / conflicts=5,584 — exact recovery of the pre-regression numbers**, validate 1496/1496, spikeTiles=0, determinism 1498/1498; output `full-corpus-transfer-lk2`, provenance `full-corpus-provenance-lk2.csv` (18,469 rows). Output ADT spot check: 465,091 bytes, MCNK 1,792, 0x58=1792, 0x5C=0, 0x70=0, 0x74=1204. Real-client G5 load proof remains operator-owned and is now the first G5 priority.

- 2026-12-12 · **Spec 315 full donor corpus with per-chunk provenance.** [P5c receipt](../specs/315-donor-brush-matcher/evidence/p5c-full-corpus-provenance-2026-12-12.md). Whole 1,496-tile map rebuilt from donor terrain on a uniform LK base. `brush-apply` gained `--blank-all` (blank LK base for every tile) and `--provenance <csv>` (one row per written chunk: target tile/chunk, donor map/tile/chunk, transform, zScale, zOffset, MAE). Run: 24,053 matches, **18,469 written**, 5,584 edge-conflict skips, **3,392 non-identity** across all 8 D4 transforms; `adt validate` 1496/1496; `spikeTiles=0`; determinism 1498/1498; output **1,496 LK / 0 Alpha**, 0 zero-byte, WDT+WDL present. Donors: Northrend 4,599, Azeroth 2,435, PVPZone03 2,140, PVPZone04 1,999, PVPZone01 1,609, EmeraldDream 1,577, NorthrendBG 1,389, Kalimdor 1,158, Expansion01 1,022. Three corrections: `--accept-all` skipped unique matches (14,568 → 18,469); staging copied the real Alpha base so the map was mixed-format (now uniform LK); the MCVT gate flagged legitimate donor bowls and steep chunks (now fails on spike tiles, >half the chunks wild). Operator G5 viewer proof owed.

- 2026-12-12 · **Viewer load fixes: MHDR offsets, map-folder pollution, full-tree scan, loose-folder regression.** Operator reported the viewer hangs at the loading bar on the no-ADT transfer output, and that loading a random folder is a regression. Four fixes: (1) `LkAdtWriter` wrote MH2O/MFBO/MTXF MHDR offsets 8 bytes too large (`ofsMTXF` 314539 vs the real chunk at 314551, so a reader seeking there read size 1,296,257,861) — fixed, guarded by `LkAdtWriterMhdrOffsetTests` 2/2; (2) `--blank-missing` staged blank ADTs inside the map folder (`<out>/_blank-base/`), duplicating every tile coordinate in a nested directory with no WDT — now a sibling; (3) `StandardTerrainAdapter.EnumerateIndexedMapTiles` called `GetFileList(".adt")`, which walks the whole data-source root (exports = 60,037 files / 28,961 ADTs, measured 2,004 ms) inside the constructor while the loading screen is up — replaced with a bounded 64×64 `TileHasBackingFiles` probe; (4) the loose-map-folder action was gated on `_dataSource is MpqDataSource` in both the menu handler and `AttachLooseMapOverlay`, and `LooseFileDataSource` was never instantiated anywhere — the action now opens a standalone `LooseFileDataSource` when no client is loaded. Build 0 errors; core regression filter 160/160. The hang is not yet proven fixed: the MHDR defect does not touch this viewer's terrain path, and the enumeration stall was ~2 s, not infinite. Next diagnostic if it persists: run with `--verbose` and read the last `[Terrain]` line.

- 2026-12-12 · **Viewer-hang correction on the no-ADT transfer output.** Operator reported the viewer hangs loading `us2b-no-adt-transfer/`. Two real defects fixed: (1) `LkAdtWriter` wrote MH2O/MFBO/MTXF MHDR offsets 8 bytes too large — `ofsMTXF` was 314539 while the MTXF chunk header sat at 314551, so a reader seeking by offset read size 1,296,257,861; fixed in `Build`, guarded by new `LkAdtWriterMhdrOffsetTests` 2/2; (2) `--blank-missing` staged generated blank ADTs inside the map folder (`<out>/_blank-base/`), duplicating every tile coordinate in a nested directory with no WDT — now a sibling `us2b-no-adt-transfer_blank-base`. Output regenerated: identical counts (2,196 written, 26 skips, spans 279.278–1188.212 yd), `adt validate` 10/10, `newInnerZero=0`, determinism 12/12; broader regression filter 160/160. The MHDR defect is not proven to be the hang cause (this viewer reads those chunks by scan and the ADT has no MH2O/MFBO). Known but not fixed: `PatchMcnkHeader` writes `BaseHeight` at 0x70 (`ofsMCCV`) instead of 0x64 (`position[0]`), self-consistent with `LkAdtReader` and harmless here because `BaseHeight = 0`.

- 2026-12-12 · **Spec 315 US2 P5b no-ADT transfer proof — COMPLETE.** [P5b receipt](../specs/315-donor-brush-matcher/evidence/p5b-no-adt-transfer-2026-12-12.md) · [T030 checklist](../specs/315-donor-brush-matcher/evidence/t030-operator-g5-checklist-2026-12-12.md). The US2 8-tile run used tiles that all already had real ADTs; this is the first transfer where the donor supplies terrain that did not exist. `brush-apply` gained `--tiles` and `--blank-missing` (blank LK base via `BlankAdtFactory.CreateBlank` + `LkAdtWriter.Build`, staged under `<out>/_blank-base/`, printed per tile and recorded in the report; without the flag a missing/zero-byte base is skipped and reported). 10 tiles with **no base ADT at all** (`36_20,38_42,15_38,22_20,35_20,41_41,26_36,27_36,35_43,36_19`; 2,169 unique / 16 non-identity matches): 25 brushes / 2,206 members / 59 disambiguated; **2,196 matches written**, 26 edge-conflict skips; every tile non-flat (span 279.278–1188.212 yd, blank baseline 0.000 yd); 3 written non-identity (`flipx` 2, `rot90` 1); `adt validate` 10/10; mcvt newInnerZero=0 (gate extended to check only written chunks on a blank base); two-run SHA-256 10/10 identical. The 85 null-field rows in the US2 grouped ledger resolve 85/85 through brush identity — no grouper fix needed. Build 0 errors; focused tests 68/68 (66 baseline + 2 new). T030 checklist points G5 at `us2b-no-adt-transfer/`, demotes `us2-transfer/` to a writer/gate fixture, and carries the operator-owned full-corpus commands (group 1,496 tiles → transfer 1,144 no-ADT tiles). No runtime/visual claim; operator G5 proof owed.

- 2026-12-12 · **Spec 315 US3 P7 fractal lane (T024–T026) — COMPLETE.** [P7 receipt](../specs/315-donor-brush-matcher/evidence/p7-fractal-2026-12-12.md). New `DonorFractalFitter` (fbm/ridged/domainwarp-fbm, fixed 13-candidate grid, least-squares `a·field + b + c·u + d·v` fit, WDL-anchor MAE + ImageSharp minimap luminance proxy, `minimapAvailable:false` when the PNG is absent) and `brush-fractal` CLI emitting `fractal-candidates.json` only. Bounded run on `32_24,41_23,62_63,36_22` (highest-`absent` tiles with a base ADT): 52 candidates, 0 accepted / 52 rejected at 8 yd (best 31.168 yd on `62_63`), 13/39 at 40 yd; two-run SHA-256 identical (`6D74FA05…DAE8F7`); zero `.adt` written; base ADT hashes unchanged. Build 0 errors; `DonorFractal` 8/8; US2 filter 58/58. T022/T023 remain blocked on Spec 313's C# Zarr reader (no Zstd decoder; `ZarrTileDatasetLoader.LoadTile` throws). No runtime/visual claim; operator G5 proof owed.

- 2026-12-12 · **Spec 315 US2 Step 2 (T018–T021) — COMPLETE.** [P5 receipt](../specs/315-donor-brush-matcher/evidence/p5-transfer-2026-12-12.md). The paused handoff's single failing test was a fixture defect (per-chunk lattices whose shared edges disagreed), not a production defect; rebuilt from one consistent global lattice. Bounded 8-tile run: 32 brushes / 949 members / 85 disambiguated; 945 matches written, 4 edge-conflict skips; `adt validate` 8/8; mcvt nonFinite 0 / newInnerZero 0 (62 pre-existing base inner-zero preserved); determinism 10/10 identical; 5/8 tiles changed. Build 0 errors; focused tests 58/58 (re-verified 2026-12-12). Operator G5 viewer proof of `us2-transfer/` owed.

- 2026-12-12 · [311 Ghost spike-terrain fix](../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md) Operator-reported donor tiles rendering as spikes root-caused and fixed: the ghost Coons neighbour field read never-written mixed-parity dense cells as 0, so `WriteGhostTile` stored `0 − baseHeight` into all 64 inner MCVT vertices of every chunk (250/256 chunks >200 yd span on 31_20). Fix: NaN-initialised `BuildCoarseField(nanUnwritten)` + `FillMixedParityEdgeSamples` in `EdgeOf`; `BuildNeighbourField` internal + `InternalsVisibleTo`; regression tests `GhostCoonsMixedParityTests` 2/2, focused suites 14/14; fresh producer run `ghost_portal_adt_mcvt-fix-check2` 44 rebuilt / 0 problems, 31_20 wild spans 250→0. New `inspect adt mcvt-dump` diagnostic. Operator owns regeneration of the stale `original-wdl-donors/*` folders + viewer proof.

- 2026-12-11 · [311 T014a](../specs/311-epic-donor-map-corpus-regeneration/evidence/original-wdl-cells-2026-12-11.md) Original 1,496-grid WDL replay in yards, 16,831 verified cell meshes in main and separate ghost previews. 43 tests passed, 3,051 reproducible files. Operator review pending.

- 2026-12-11 · [311 T014](../specs/311-epic-donor-map-corpus-regeneration/evidence/all-client-tiles-2026-12-11.md) C# all-map MPQ donor inventory and matching added. First run used native WDL for all 4,745 donors. Corrected to derive every grid from ADT and report native differences and ties. 25 focused tests passed. Operator rerun outstanding.

Newest first, one compact entry per phase. Older detail:
[`archive/2026-12-05-pre-harness-consolidation-progress.md`](archive/2026-12-05-pre-harness-consolidation-progress.md)
and earlier dated files in `archive/`.

## 2026-12-12 — Spec 315 US2: brush grouping + bounded transfer proof landed

T015–T021 complete. [P5 receipt](../specs/315-donor-brush-matcher/evidence/p5-transfer-2026-12-12.md).

- `brush-match` gained `--tiles` and `--emit-candidates`; new `DonorBrushGrouper` (4-neighbour adjacency, donor-identity agreement, 0.0001 yd edge continuity, ≥2-chunk promotion, neighbour-agreement disambiguation) and `brush-group` CLI.
- Bounded 8-tile run (`50_14,26_35,28_38,35_21,2_0,41_46,36_21,27_50`): 931 unique / 550 ambiguous → 32 brushes / 949 members / 85 disambiguated.
- New `OriginalDonorReview.Resolve(CellCandidate)` (D4 + `zScale·donor+zOffset`), `DonorBrushTransfer` (reuses `PatchTileTerrainFromHeight257`), `brush-apply` CLI with `--accept`/`--accept-all` and automatic gates.
- Transfer: 945 matches written, 4 edge-conflict skips; validate 8/8; mcvt nonFinite=0, newInnerZero=0; determinism 10/10 identical; 5/8 tiles changed (3 byte-identical self-donor).
- Corrections: transfer test fixture rebuilt from one consistent global lattice (per-chunk fixture made shared edges disagree); MCVT gate now compares output against the base and fails only on new inner-zero chunks (62 pre-existing base chunks preserved, verified base=62/out=62).
- Build 0 errors; focused tests 58/58. Open: US3 fill/fractal, MCLY decode, Spec 313 datastore, corpus-level S4 replay, prefab-family alignment, operator G5 proof. No visual/runtime claim.

## 2026-12-12 — Spec 315 US1 MVP: transform-aware donor sweep landed

T001–T014 complete. [S1 receipt](../specs/315-donor-brush-matcher/evidence/p0-mirror-pair-2026-12-12.md) · [S2 receipt](../specs/315-donor-brush-matcher/evidence/full-corpus-sweep-2026-12-12.md).

- Three delegated slices (foundations, MVP core, integration) with local verification after each: build exit 0, focused tests 23/23 then 40/40.
- New C# surface: `DonorSignalResolver` seam, `DonorBrushMatcher.FitZScale`, `DonorSectionMatcher` (half/quarter windows), `DonorTextureSignal` (Jaccard + flag agreement), `brush-match` CLI + `cell-matches.json` / `transform-histogram.json`.
- Full 1,496-tile sweep: 24,053 unique (1.36× T014a's 17,711; 7,918 non-identity), 235,533 flat, 79,606 ambiguous, 43,784 absent. Two-run SHA-256 identical on both ledger and histogram.
- S1: flipx MAE 0–0.45 yd (mean 0.0226) vs identity 0–0.44 (mean 0.0017); 158 flipx→Azeroth + 327 flipx→Kalimdor; zScale values 0.5/0.997/1/2/3 observed.
- Two corrections: 1/8-quantised shape key made the sweep CPU-bound (>6 min, killed) → exact GCD-canonicalised key; extended lane initially regressed exact matches to 13,145 → exact whole-cell matches made authoritative, restoring 18,744 baseline + 5,309 new.
- Open: US2 transfer/brush library, US3 fill/fractal, MCLY decode, Spec 313 datastore flag, operator G5 proof. No ADT written, no runtime/visual claim.

## 2026-12-12 — Donor terrain copy (first priors) proven via C# tooling

Operator directive: the first set of priors is the **donor terrain copy** (match WDL → donor, copy
donor terrain → target); WDL refinement is the second set and can only follow. The C# pipeline
already does this: `inspect pm4-investigation donor-adt-transfer` reads the cell ledger (match),
resolves donor ADTs from the client MPQs via the native `MpqArchiveCatalog`, and copies terrain
through `PatchTileTerrainFromHeight257`.

- **Root cause of the first failure:** wrong client root. The ledger's `clientRoot` is
  `H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft` (the `World of
  Warcraft` subfolder), not its parent. With the correct root the donor ADTs resolve from
  `Data/expansion.MPQ`.
- **Real run (8 tiles):** `rows selected=8 real-donor-bytes=8 rejected=0 tiles written=8`. Tiles
  `0_3,0_62,0_63,1_3,1_62,1_63,2_3,3_2` matched `Expansion01` (`Expansion01_48_15.adt`) with
  `wdlDeltaYd 0.0`, `exact: true`, `ssd: 0`. Output `wow-viewer/output/donor-restored/World/Maps/
  development/` (8 ADTs + WDT); `adt validate` passes (266 chunks, 0 odd, 256 MCNK).
- **AGENTS.md updated:** added the binding rule that the data tooling is C# — use
  `WowViewer.Tool.Inspect`/`Converter`/`WdlRead` and the native `MpqArchiveCatalog`; do not build
  Python for data operations.
- **Full run (whole map):** `rows selected=1495 real-donor-bytes=1495 rejected=0 tiles written=1494`.
  Output `wow-viewer/output/donor-restored-full/World/Maps/development/` = **1,494 ADTs + WDT**,
  1,495 provenance rows, `adt validate` passes (266 chunks, 0 odd, 256 MCNK). Two honest gaps:
  base map has no `development.wdl` (non-fatal), and `49_60` has no base ADT (skipped).
- **First priors are now complete for the whole map.** Next: the WDL refinement (second priors),
  which can only be built once these donor-copied priors exist.

## 2026-12-11 — Spec 314 Phase 7 fix: compact mesh catalog + chain re-proof (S6)

The T011 catalog's first layout stored 768 per-chunk Zarr arrays per tile and wrote **12.2 GB for 5
tiles** (~2.4 GB/tile), filling the I: drive (0 GB free) and making full-corpus ingest impossible
(~2.8 TB projected). Root cause measured with a probe: per-array OCDBT metadata + copy-on-write node
rewrites grow with key count (26.5 → 51.8 KB/array from 1 to 2 tiles); the three full arrays add only
~1.3 MB.

- **Fix:** `wdl_mesh_catalog.py` now stores three per-tile arrays with a chunk axis — `mcvt`
  f32[256,145], `mcnr` i8[256,145,3], `base_height` f32[256] — instead of 768 per-chunk arrays.
  `read_tile` slices `[chunk_index]`; `verify` counts per-tile arrays; refiner-facing helpers
  (`descriptor_key_for_tile`, `full_key`, `index_key`, `read_array`, `read_record`, `centered_mae`,
  `chunk_vertices`, `descriptor_from_height`) unchanged.
- **Measured:** 16-tile Alpha catalog = **24.35 MB (1.52 MB/tile)**, ~1,600× smaller; projected
  1,187-tile corpus = **1.76 GB**. Tests 9 passed in 41 s (was 8 in 506 s). Replay `written: 0`.
- **Chain re-proved on the compact catalog:** rank `30_26` → donor `30_28` (centered MAE 20.85 yd);
  transfer anchors/perimeter 0.0, two runs identical; `wdl-donor-patch --propose` wrote 0 ADTs;
  `--apply --accept` changed 256/256 chunks, non-mesh identity true, `adt validate` 1/1, two-run
  SHA-256 identical.
- Receipts updated: `mesh-catalog-2026-12-11.md` (correction section), `mesh-refiner-2026-12-11.md`
  and `adt-donor-patch-2026-12-11.md` (re-proof notes).

## 2026-12-11 — Spec 314 Phase 7: WDL↔ADT↔MCNR chain (T010–T014)

Five delegated slices, primary-integrated and verified. Delivered the full identify→match→patch chain.

- **S1 relationship map** `evidence/wdl-adt-mcnr-relationship-map-2026-12-11.md`: exact WDL
  outer/inner → 257×257 → MCNK chunk/sample → MCNR byte transforms with file:line citations;
  MCVT/MCNR layout facts; Alpha `alpha-xzy` vs standard `standard-xyz` frames; donor-residual
  equations; proposed datastore layout; implemented-vs-missing table; 5 ranked open questions.
- **S2 T011 mesh catalog** `data-harvester/src/harvester/v60/wdl_mesh_catalog.py` + CLI + 8 tests:
  TensorStore Zarr v3/OCDBT catalog of 545-value WDL descriptors and per-chunk `mcvt`/`mcnr`/
  `base_height` rows. Real ingest 4 Alpha + 1 Wrath tiles (1,280 chunk rows); replay `written: 0`;
  `rank` centered-MAE; `read` byte-identical to source; explicit `normal_frame` (resolves Q1).
  Full corpus (1,187 tiles) is capacity work at ~35–52 s/tile.
- **S3 T010 normal refiner** `data-harvester/src/harvester/v60/wdl_normal_refiner.py` + 16 tests:
  native-graph least squares with 545 WDL anchors + perimeter hard constraints. Plane 1.26e-6 yd,
  curvature 0.0125 vs fan 0.2453 yd. Holdout: Alpha MCNR 0.8547 vs fan 2.6614 MAE (slope 0.079 vs
  0.284); Wrath 1.6182 vs 2.3253 (slope 0.144 vs 0.268). All 12 tiles improve; anchors/perimeter/
  shared edges exact. **Correction:** Wrath v16 stored `normal_xyz` is renderer-frame `(-ny,-nx,nz)`,
  not grid-frame; `stored_frame` added.
- **S4 T012 donor transfer** `data-harvester/src/harvester/v60/wdl_mesh_refiner.py` + CLI + 22 tests:
  `R_D = H_D − fan(W_D)`, D4 warp, cosine taper, compose, hard-restore 545 anchors, recompute
  normals, `(16,145)` pack. Real transfer 3.360 vs raw-copy 28.046 yd MAE; anchors/perimeter 0.0;
  0 yd added seam; recomputed normals 0.961 mean |dot| vs donor 0.794; two-run identical. v1
  contract (8 D4, integer offsets, 16-cell cosine taper, centered-MAE ≤ 28.0 yd) flagged for
  ratification.
- **S5 T014 ADT applier** `src/core/WowViewer.Core.IO/PM4Terrain/WdlDonorAdtPatchSupport.cs` +
  `tools/converter/.../WdlDonorPatchCommand.cs` + 7 tests: reuses `PatchTileTerrainFromHeight257`,
  patches only MCVT/MCNR, propose/apply review gate. Real apply on `development_30_26.adt`: 256
  chunks changed, non-mesh identity true, `adt validate` 1/1, two-run SHA-256 identical.
- Build 0 errors; focused tests 8/16/22/7 pass. Receipts in `specs/314-wdl-heightmap-refiner/evidence/`.
  **Open:** full-corpus ingest, Stage 2 pair audit, operator viewer proof, v1 contract ratification.

## 2026-12-11 — Spec 314 native WDL refiner

Landed the CPU four-triangle refiner, exact TileKey lookup and donor comparison in the harvester.
OCDBT round-tripped 56 Alpha and 1,131 Wrath WDL tiles. Evidence covers 26 native and 26 derived
comparisons, 208 repeated hashes and 54 tests. Stage 2 design is ready for a pair audit.
Operator viewer import review is open. [Receipt](../specs/314-wdl-heightmap-refiner/evidence/native-wdl-donor-benchmark-2026-12-11.md)

## 2026-12-11 — Epic 311 T042: Cataclysm split→LK donor conversion (MCAL/MCCV/texture/objects fix)

Operator directive: convert the Cataclysm split donor ADTs to LK **before** harvest reads them. Root
cause: the harvest lanes read raw split files, decoded alpha with the `Cataclysm400` profile, and
carried the stale raw MCLY alpha offsets into the rebuilt LK MCAL → interlaced / `\` alpha, missing
MCCV/texturing/objects.

- New `CataclysmSplitToLkConverter.cs` (262 lines): `Convert` builds a complete `LkAdtData` from
  root + `_tex0` + `_obj0` reusing `LkAdtReader`/`AdtTextureReader`/`AdtPlacementReader`/
  `BlankAdtFactory`/`LkAdtWriter`. Alpha rebuilt as row-major 64×64 big-alpha, MCLY flag 0x100 +
  cumulative offsets, layer 0 appends nothing (mirrors `AlphaToLkConverter.BuildChunkData`).
  `ResolveLkPath` shim converts split families to `output/tmp/split-to-lk-converted/` and returns the
  LK path.
- `FieldHarvestSource.Resolve` routes original + donor paths through the converter (prefixes
  `orig-`/`donor-` to avoid collisions) and nulls raw split companions on conversion so the lanes
  cannot pick them over the LK output. `FieldHarvestResolution` shape unchanged.
- 4 focused tests (`CataclysmSplitToLkConverterTests`): cumulative offsets + flag 0x100, row-major
  no-diagonal guard, stale-offset regression discriminator, monolithic round-trip. 4/4 pass.
- Real full-corpus re-harvest + apply: 12 ADTs; texture payload hashes changed on all 3 textured
  tiles; decoded alpha `encoding=BigAlpha` aligned 0.5750 > shifted 0.5545 (no diagonal); MCCV=256
  on all 12 incl. the 4 blank-based tiles; MCAL on textured tiles, MDDF on 5 object tiles. Cohesive
  `cohesive-311-cat2lk/` 470 ADTs + WDT + WDL, `adt validate` 470/470, WDT 470 == ADT 470; lineage
  13,160 rows; **G3/G3s/G4/G4r PASS**; two-run SHA-256 identical 12/12.
- Receipt: `specs/311-epic-donor-map-corpus-regeneration/evidence/cataclysm-split-to-lk-donor-fix-2026-12-11.md`
  (includes the 64×64 decoded-alpha grid dump). Open: T036 operator viewer proof; T014 operator-owned.

## 2026-12-11 — Epic 311 T041: complete per-MCNK sub-chunk set via LkAdtRebuild

The full-corpus output ADTs were structurally incomplete (flat-header base: only MCVT/MCNR/MCSE per
MCNK; MCLY/MCAL/MCSH/MCLQ/MH2O/MCRF absent; texture stage deferred the per-MCNK rewrite). This slice
closes that gap with a rebuild path.

- New `LkAdtRebuildService.cs` (422 lines): reads the staged (post-MCCV) ADT via `LkAdtReader`,
  overlays per-MCNK MCLY/MCAL/MCSH from the TX16 texture payload and MCRF refs derived from the OB18
  objects payload by placement position per chunk, preserves structural fields + MFBO, and writes via
  `LkAdtWriter.Build`. Honors the 28-field precedence (`AcceptedFields` gate). Never clears HoleMask.
- Wired `ApplyRebuildStage` into `UnifiedMergeService.Apply` as the final stage (fixed order terrain →
  liquid → texture → objects → mccv → rebuild). `AdtStructuralValidator` gained a `rebuildApplied`
  contract (accepts MCLY/MCAL/MCSH/MCRF + MTXF + matching NLayers while still preserving
  flags/AreaId/HoleMask/positions/MCSE/MCLV/MFBO/skyboxes). `verify-g3` derives rebuild status from the
  accepted reviews so the gate applies the rebuild contract only to rebuilt tiles.
- Fix: MFBO was dropped because `LkAdtReader` reads only the direct `"MFBO"` tag while files store the
  reversed `"OBFM"`; the rebuild now preserves MFBO from the staged bytes directly (frozen reader
  untouched).
- Full-corpus re-apply: 12 ADTs, G3s PASS 12/12, two-run SHA-256 identical 12/12. Per-MCNK inventory
  on `0_0`: MCLY=256 MCAL=203 MCRF=19 MCSH=174 MCCV=256 MCSE=256 (MCLQ/MH2O=0 — all 12 tiles have no
  liquid signal, never fabricated). Textured tiles grew from ~455–517 KB to 3.3 MB. Cohesive folder
  rebuilt (`cohesive-311-rebuild-t038/`, 470 ADTs + WDT + WDL), `adt validate` 470/470, WDT 470 == ADT
  470; lineage 13,160 rows. Gates **G3 PASS** and **G4/G4r PASS**. Unit tests 11/11 (rebuild +
  structural validator). Build exit 0.
- Receipt:
  `specs/311-epic-donor-map-corpus-regeneration/evidence/lkadt-rebuild-complete-mcnk-2026-12-11.md`.
- **Open:** T036 operator live-viewer proof (G5); MCLQ/MH2O stay 0 on the 12 sampled tiles (no liquid
  signal); T014 89-map donor batch is operator-owned.

## 2026-12-10 — Epic 311 T021–T024: unified merge service (US2 safe crossing)

Three delegated slices (service + schema, propose, CLI), primary-integrated and verified.

- New `UnifiedMergeService.cs` (938 lines): 28-field precedence table, manifest-driven winner
  resolution, byte-level `ReplaceTopLevelChunk`, and fixed apply order terrain → liquid →
  texture → objects → MCCV last. Reuses `PatchTileTerrainFromHeight257`, `FillMissingMh2oFromPm4`
  and `MccvMinimapBaker.BakeTileFile`; no writer fork, no reader/writer round-trip.
- `ThreeWayProposal` allowed-value arrays expanded to supersets (old review files still validate);
  `ThreeWayMergeEngine.ProposeUnified` emits one 28-field review file per tile with zero ADTs;
  new `merge-unified --propose|--apply` CLI with runtime-only path arguments.
- Integration fixes: terrain lattices resolved from the terrain manifest's own directory (US1
  wrote them to a sibling root); PM4 matching by parsed coordinates so `development_00_00.pm4`
  matches tile `0_0` without matching `10_0`; MCCV falls back to the proven baker when the base
  has no equal-length MCCV subchunk.
- Real 12-tile propose: 12 review files, 336 proposals, 0 ADTs. Bounded 2-tile apply: 22 accepted
  → 2 ADTs, 34 skipped → 0 writes; `adt validate` 2/2; non-target identity 0 diffs (256/256 MCNK
  structural headers and 256/256 non-target subchunk sets per tile); two-run SHA-256 identical.
- Build exit 0 (0 errors); focused tests 27/27. Receipt:
  `specs/311-epic-donor-map-corpus-regeneration/evidence/unified-merge-service-2026-12-10.md`.
- **Open:** MCLY/MCAL/MCSH per-MCNK rewrite deferred to the texture lane; no grounded PM4 liquid
  on sampled tiles (MH2O kept from base); T025–T027 and US3 remain open; operator visual proof owed.

## 2026-12-10 — Epic 311 T004–T006: Phase 0 minimap quick filter + PM4 object mask

Two delegated slices (Python quick filter; C# PM4 mask builder), primary-verified.

- New `data-harvester/scripts/phase0_quick_filter.py` (529 lines) wires the existing
  `multi_era_donor_matcher` primitives, the unchanged `teacher_prior` mask chain and
  `asset_matcher` as two discriminators. No primitive modified; no new matcher.
- Bounded real run (24 tiles, real dev + 736/988 donor minimaps, 37 v60 object-mask zarr stores,
  5,841-asset library with 512 captures materialised): **easy=0, hard=24, total=24,
  rowCountCheck=PASS**. 16/24 clear the 0.90 minimap threshold; 11 have a real object mask;
  max agreement 0.4118 < 0.50 floor. Hard reasons: minimap 8, missing mask 13, agreement 11
  (rows may carry two). No threshold lowered; hard tiles recorded, not dropped.
- `AdtPm4MaskBuilder.cs` 324→427 lines: `TryBuildWithObjects` adds a 257×257 object-footprint
  mask from MSUR surfaces grouped by `Pm4ObjectSegmentBuilder` identity; `TryBuild` delegates
  with `out _` so legacy masks/return are unchanged. New focused test 1/1 (shape, determinism,
  tile-boundedness, object⊆building, legacy equality).
- Build `dotnet build wow-viewer/WowViewer.slnx -c Debug` exit 0, 0 errors, 18 pre-existing warnings.
- Required Titi PM4 upstream check: 72,665 bytes vs 19,889 snapshot, 823 insertions/215 deletions;
  delta at `specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-10.md`. No naming or
  semantics change affecting T005.
- Receipt: `specs/311-epic-donor-map-corpus-regeneration/evidence/phase0-quick-filter-and-pm4-object-mask-2026-12-10.md`.
- **Open:** no 3.3.5/development-native object mask; cross-era asset scores may be conservative;
  operator decides agreement floor or supplies masks, then re-run. No runtime/visual proof.

## 2026-12-10 — Epic 311 unified pipeline T001–T035: from donor index to cohesive 466-tile folder

The full Spec Kit chain (`spec.md` → `plan.md` → `tasks.md`) was executed in delegated slices. Delivered:

- **Foundational**: self-donor anchor fix (T007–T009, non-vacuous proof on `16_40`), 2-based sub-ADT WDL matcher with shuffled/wrong-map controls (T010–T011), minimap quick filter + PM4 object mask (T004–T006), ghost reconstruction as low-res terrain source (T012–T013).
- **US1 harvest lanes**: terrain (T015), texture/alpha, MCCV, objects, liquids (T016–T019), G2 verification gate with negative control (T020).
- **US2 safe crossing**: `UnifiedMergeService` with 28-field precedence (T021–T024), structural validity + era-specific MCLQ/MH2O + G3/G3s gates (T025–T027).
- **US3 output**: cohesive 466-tile viewer-openable folder + per-field lineage 13,048 rows (T028–T029), report set (T030–T034), G4/G4r verification (T035).
- **Gates**: GQ/G0/G1/G2/G3/G3s/G4/G4r all PASS at source/evidence level. `adt validate` 466/466; WDT 466 == ADT 466; WDL byte-identical; two-run determinism.
- **Operator-owned remaining**: T014 full 89-map batch, T036 G5 live-viewer proof of `output/exports/cohesive-311-t028/`.
- Receipts in `specs/311-epic-donor-map-corpus-regeneration/evidence/` (12 new). Reports at `output/exports/reports/`.

## 2026-12-10 — Epic 311 Slice D2: terrain (MCVT/MCNR) donor transfer proof + WRONG-TURN correction on texture direction

**The true goal of the week's Epic 311 restoration:** merge from `original_development` + PM4 MPRR data +
on-disk approved clients into a **single set of LK ADTs** (root `Adt`, 128-byte-header MCNK). We restore to
one LK ADT set. We do **NOT** write split `_tex0`/`_obj0`/`_obj1` companion files, and we do **NOT** write
Cataclysm-format ADTs. This session briefly went down the wrong direction of flow; it is fully reverted and
corrected here so a fresh chat resumes from the right intent.

**What the terrain slice delivered (LK-only, intact, verified):** `DonorAdtTransferSupport.RunDonorAdtTransfer`
(`--ledger --client-root --base --out [--tile ...] [--accept]`) resolves real approved-client donor ADT bytes
through `ApprovedClientAdtAdapter` (MPQ for Expansion01, loose original-development for self-donors, full
archive/virtual-path provenance, throws on a missing anchor — no stand-ins), stages them, and writes only
MCVT/MCNR through the unchanged byte-level `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` via the three-way
propose/apply review gate. Registered in `Pm4InvestigationCommandSupport`; no `Program.cs` change. **7-tile proof**
already run + recorded in `specs/311-epic-donor-map-corpus-regeneration/evidence/donor-adt-transfer-2026-12-10.md`:
`output/exports/donor-mesh-transfer-full/` (7 ADTs: `0_0`,`0_1`,`13_28..13_32`) + run2 determinism copy; `adt validate`
7/7, non-mesh identity 7/7, edge continuity passed=7/0, two runs byte-identical, `ApprovedClientAdtAdapter` tests 10/10.

**WRONG-TURN (fully reverted):** a task brief this session was framed as a "texture-transfer extension" writing a
byte-level per-MCNK MTEX/MCLY/MCAL transfer **into a `_tex0.adt`** (headerless split MCNK, Cataclysm400 profile). That
is the wrong direction — it is split-file/Cataclysm writing, which we do not do. I implemented it, then reverted it in
full on operator direction: deleted `DonorTextureTransfer.cs` and `DonorTextureTransferTests.cs`, restored
`DonorAdtTransferSupport.cs` to its LK-only state (removed `--texture`/`--texture-donor`, the `texture` manifest field,
and the `_tex0` copy/transfer block). Verified: build exit 0, zero texture references remain, 19 LK-related tests pass.
The LK merge path was never touched.

**What the operator actually wants next (correct direction):** harvest texture and alpha-mask layer data (MTEX names +
per-MCNK MCLY layers + MCAL alpha) **from `original_development`** and fold it into the **single merged LK ADT set** —
i.e. apply original_development texturing onto the LK root ADTs we are already producing. This mirrors the existing
in-core precedent `Pm4AdtTerrainExporter` Museum-texture overlay (MTEX/MCLY/MCAL via `LkAdtReader`→`LkAdtWriter` on a
generated LK ADT), and the Slice H `--museum-textures` overlay — but the source must be `original_development`, and the
output must stay a single LK ADT, never a split `_tex0`/`_obj0`. **No new work has been done on this texture-from-
original_development path in this session** (it was mis-scoped and reverted). A fresh chat should start there.
Operator-owned and NOT yet done: running the full tile set / real-client run, runtime/visual/FPS proof.

**Open items carried forward from the 7-tile proof:** transform-direction rule is derived, not empirically proven
(identity rows only); non-aligned self-donor windows (`1_0`) shift terrain and were excluded; runtime/visual/real-client
proof is operator-owned.

## 2026-12-10 — Epic 311 Slice H follow-up: across-tile edge continuity

The original Slice H fix (interleaved MCVT snap, Museum MCCV copy, texture overlay) was already
landed. A delegated slice closed the remaining gap: across-tile ADT boundaries were not continuous.

- Added `Pm4AdtEdgeContinuityVerifier` + `pm4-investigation verify-adt-edge-continuity` (X, Y and
  across-tile shared edges; dense 17×17 MCVT reconstruction; nonzero exit on failure).
- Wired and corrected the previously untracked `Pm4TileBoundaryStitcher` via
  `pm4-investigation stitch-tile-boundaries` (dry-run default, `--apply` writes). Fixed its
  chunk-aware change key and chunk-walk alignment; byte-level MCVT patch only.
- BEFORE: 51/222 generated tiles passed, across-tile `exact=13,212/44,784 max|dZ|=821.0`.
  AFTER: 222/222 passed, `failMax|dZ|=0.000061`; 44,784 edges / 695 corners stitched. 11
  authored-corner disagreements and 10 neighbour-less tiles are warned, not failed.
- A non-idempotence defect (71 generated ADTs changed on re-apply) was traced to float round-trip
  through `BaseHeight`, not the suspected corner cycle. Fixed with 1e-4 yd height-grid snapping and
  bit-exact change detection; proof folder re-stitched and is now a fixed point (second apply changes
  0 bytes, `IDENTICAL=688 DIFFERENT=0`).
- Seam tests 5/5 (Y axis, verifier/stitch, idempotence); `adt validate` 688/688; two stitched
  copies SHA-256 identical 688/688. Proof folder patched in place.
- Texture/BLP: 190/222 generated tiles carry Museum MTEX+MCLY+MCAL. 0 loose BLPs in the export is
  correct — the viewer resolves terrain BLPs from the client archive or a configured loose-overlay
  root; no approved loose terrain BLP source exists, so none were copied.
- Receipt follow-up section:
  `specs/311-epic-donor-map-corpus-regeneration/evidence/generated-adt-fixes-2026-12-09.md`.
- Operator-owned: live viewer confirmation; manifest `Sha256` fields stale for the 222 stitched
  ADTs (no current consumer; left unchanged so export→stitch stays reproducible).

## 2026-12-09 — Epic 311 Slice H: generated-ADT chunk joins, Museum MCCV, texture/alpha

Operator reported three defects on the 222 MPRR-generated tiles in `mccv_minimap_proof_full`: chunks
not joining (`[_/` pattern), missing textures/alpha, and muddy MCCV. Delivered:

- **Root cause of seam**: `Pm4AdtTerrainExporter.SnapChunkEdges` used grouped `row*9+col` on an
  interleaved MCVT array (outer vertex R,C is at `R*17+C`). Fixed to stride 17; regenerated the stale
  `specs/305/.../a2-output` folder. Before-fix committed folder failed `seam=28.5` at row 1; after-fix
  seam tests 3/3 pass. Heights untouched (dense WDL+MPRL field unchanged).
- **MCCV**: added byte-faithful Museum copy (`MccvMinimapBaker.CopyMccvFromFile`, `Copy` brightness
  mode preserving BGRA+alpha) behind new `--museum-mccv` CLI flag; default `mccvFilter` now null
  (muddy sharpen dropped). Regenerated proof folder: 222 generated, **195 Museum-copied MCCV**,
  26 minimap-fallback (no sharpen), 1 (`49_60`) with neither (no PNG, not fabricated), 190 texture
  overlays. New byte-fidelity test; focused tests 9/9 pass.
- **Verification**: two-run determinism `IDENTICAL=222 DIFFERENT=0`; `adt validate` 688/688 passed.
- Receipt: `specs/311-epic-donor-map-corpus-regeneration/evidence/generated-adt-fixes-2026-12-09.md`.
- **Spec Kit 312** (`312-mesh-library-harvest`) created this session for the operator's harvested
  mesh-library idea; per operator directive the minimap-identification model is deferred (recorded in
  that spec). It does not supersede this Slice H work.
- Operator-owned: live viewer confirmation of coherent mesh and Museum MCCV appearance.

## 2026-12-09 — Epic 311 Slice F: PM4-only ADT coverage + MCCV bake + Museum texture transfer

Operator asked "are all PM4-derived tiles in there?" — no: 394/616 base ADTs, 222 pm4-only with no
ADT. Delivered:

- New CLI `inspect pm4-investigation export-pm4-only-adts --pm4-src --base --out [--map]
  [--bake-minimap] [--bake-tiles] [--wdl] [--wdt] [--museum-textures] [--mccv-sharpen]` reusing
  `Pm4AdtTerrainExporter` (one generator, not forked) via new `Pm4OnlyAdtCoverageExporter`.
- Proof set `output/exports/mccv_minimap_proof_full/` (new folder, not in-place): 466 base ADTs +
  222 generated ADTs = 688, WDT declaring 688, minimap PNGs. `adt validate` 688/688. Two runs
  SHA-256 identical on all 222 generated ADTs + WDT.
- MCCV baked on a deterministic mini-sample of 5 pm4-only tiles (0_2, 1_2, 13_36, 13_50, 13_51) —
  none of the 17 seeded review-sample tiles fall in the 222, so the mini-sample was added and stated.
  49_60 has no minimap PNG → no MCCV, reported, never fabricated.
- **Dated amendment (operator 2026-12-09):** MCCV bake quality + Museum texturing. (1) Opt-in
  sharpen/contrast filter `--mccv-sharpen` (`MccvBakeFilter`/`MccvBakeFilters.MuseumStyle`); default
  null keeps the Slice E byte contract (existing `MccvMinimapBakerTests` unchanged, still pass).
  (2) `--museum-textures` transfers Museum MTEX/MCLY/MCAL onto generated tiles at write time
  (190/222; Museum approved as an input for this amendment only).
- Atlas `three_way_merge_provenance.json` updated: pm4-only rows carry `generatedAdt`;
  `notes.generatedAdtCoverage` (count 222, baked 5, textureOverlayTiles 190, mccvFilter,
  missingMinimap ['49_60']). `verify_three_way_atlas.py` extended and ALL CHECKS PASSED; generator
  gained `--coverage-manifest`.
- Focused tests 5/5 new (`Pm4OnlyAdtCoverageExporterTests`); exporter/baker regression set 23/23;
  `dotnet build wow-viewer/WowViewer.slnx -c Debug` 0 errors.
- Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/pm4-only-adt-coverage-2026-12-09.md`.

## 2026-12-09 — Epic 311 E-05 all-maps donor ledger + expanded targets + WDL gate (Slice D1)

Operator directives: all 3.0.1-8303 maps as donors; targets = base + ghost + PM4-only tiles; WDL
gate as a candidate filter (tolerance amended 533 → 100 → **133 yd** final); **the original
development map itself donates to other parts of itself** (self-donor). Delivered:

- `data-harvester/scripts/build_all_maps_donor_ledger.py` — resumable loop over every WDL map in
  the client root (89 in 8303): `WdlRead` → NPZ → corrected fast matcher → union ledger
  `output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json` (1,496 chosen rows + 8,976
  candidate rows, every row with `donorMap`/`donorBuild`/`wdlDeltaYd`). 5-map validation
  (Kalimdor/Expansion01/Northrend/Azeroth/EmeraldDream + self-donor): self-donor best for 1,095
  tiles, Expansion01 best for 401 tiles **all exact**.
- **Matcher defect fixed** in `wdl_cell_matcher_fast.py`: reversed-patch FFT correlation produced
  meaningless SSDs (~24k spurious exact zeros/tile, transform labels off by rot180) and
  `antiTranspose` duplicated `transpose` (7/8 dihedral coverage). Brute-force validated to 4e-6.
- CLI `merge-three-way --propose` gained `--tolerance` (default 133 yd): over-tolerance rows are
  skipped with a warning, never silently dropped. Build 0 errors, 6/6 ThreeWay tests.
- Atlas regenerated (OVERWRITTEN in place): 741 tiles = donor-proposed 346 + ghost-rebuilt 44 +
  ghost-no-geometry 15 + base-only 114 + pm4-only 222; ghost 44/15 unchanged; over-tolerance rows
  listed in `notes.overToleranceRows` (1 row: `22_49`, 133.75 yd). Sample seed 3018303, population
  352, 17 tiles incl `0_0`; donor ADTs: 1 real self-donor tile (`0_0` ← `development_0_1.adt`) +
  16 stand-ins. 17 real `--propose` review files (two donor-group invocations), zero ADTs, all
  pending; `wdlDeltaYd` now populated. Verifier ALL CHECKS PASSED.
- Receipt `specs/311-epic-donor-map-corpus-regeneration/evidence/all-maps-donor-ledger-2026-12-09.md`
  includes the operator-owned full 89-map batch commands (~10 min/map, resumable).

## 2026-12-09 — Epic 311 E-05 all-maps donor ledger (D1) + minimap→MCCV bake (E)

Operator: all 3.0.1 maps as donors; targets = original_development + ghost + PM4-only; WDL gate
loosened (amended 533→100→133 yd, review file remains the real gate); ignore Museum maps; bake
minimap imagery into MCCV so terrain is legible in the viewer.

- **D1** (`build_all_maps_donor_ledger.py`): resumable loop over 3.0.1-8303 WDL maps → union ledger
  `output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json`: 1,496 chosen + 8,976 candidates,
  `donorMap`/`donorBuild` per row. Original development WDL is the self-donor (byte-identical to the
  PM4 base, own window masked) and wins 1,095/1,496; Expansion01 matches 401 tiles bit-exactly;
  506 exact SSD=0. **Matcher defect found and fixed** in `wdl_cell_matcher_fast.py`: the reversed
  patch sat in FFT padding (spurious ~24k zeros per tile, transform labels off by rot180,
  `antiTranspose` duplicated `transpose` — only 7/8 dihedral elements searched); fixed and
  brute-force validated (max err 4e-6). Atlas regenerated in place: 741 tiles = donor-proposed 346 +
  ghost-rebuilt 44 + ghost-no-geometry 15 + base-only 114 + pm4-only 222. 17 seeded review files
  (seed 3018303), zero ADTs. Receipt `evidence/all-maps-donor-ledger-2026-12-09.md` carries the
  operator-owned full 89-map batch commands (~10 min/map, resumable).
- **E** (`MccvMinimapBaker.cs` + `Pm4MccvBakeSupport.cs`): byte-level MCCV bake of minimap PNGs
  (`test_data/original_development/World/Textures/Minimap`) into ADT vertex colours — overwrite in
  place when MCCV exists, otherwise insert sub-chunk + MCNK flag 0x40 + MCIN/MHDR/MCNK offset
  fixes; both FourCC orientations (development files store `KNCM`/`RDHM`); refuse-to-corrupt on
  walk failure. Phase 0: 10,550/90,112 MCNKs already carry MCCV (51 ADTs), so both paths exercised.
  Brightness: `stored = png >> 1` so the viewer's rgb*2 multiply reconstructs the minimap colour.
  Proposal type `MCCV`/`minimap` wired through the review gate (old review files still parse). CLI
  `inspect pm4-investigation bake-minimap-mccv --probe|--propose|--apply|--verify`. Proof set
  `output/exports/mccv_minimap_proof/`: WDT + 466 root ADTs + 2,252 minimaps, 17 seeded tiles
  baked. Independent check: build 0 errors, 16/16 focused tests, `adt validate` 466/466, masked
  non-MCCV identity 17/17, two-run SHA-256 identical 17/17. Receipt
  `evidence/minimap-mccv-bake-2026-12-09.md`. **Open:** operator viewer visual proof; approved-client
  ADT height adapter (D2); full 89-map batch; corpus-wide bake.

## 2026-12-09 — Epic 311 E-05 provenance atlas + sampled reviews (Slice C)

Operator: "I want to see an atlas of all the tiles we patched, where they came from, where they are
on the development map... proof in the pudding", plus "use a random selection of tiles we
regenerated, too" (not just `0_0`). Delivered:

- `output/exports/atlas/three_way_merge_provenance.png` + `.json` — 64×64 development grid over the
  minimap, legend, caption "proposal-level provenance; nothing applied". 519 tiles: donor-proposed
  290, ghost-rebuilt 44, ghost-no-geometry 15, base-only 163, no-PM4 7. Every row carries
  tile/x/y/status/donorBuild/donorMap/donorTile/window/transform/cellSsd/ghostStatus/pm4File/
  baseAdt/decision. Ghost 44/15 reproduced exactly and cross-checked against `clean_development`.
- `output/tmp/three-way-real/sampled-reviews/` — 17 real `--propose` review files (seed 3018303,
  16 random + `0_0` forced), zero ADTs, all `decision: pending`.
- Script `data-harvester/scripts/three_way_provenance_atlas.py` (+ verifier) reuses the existing
  atlas convention; no forked format. Receipt
  `specs/311-epic-donor-map-corpus-regeneration/evidence/three-way-provenance-atlas-2026-12-09.md`.
- Corpus facts surfaced: 1,261 ledger rows = 295 on base tiles + 46 on ghost tiles + 966 with no
  base ADT (not patchable); 6 ghost tiles also carry base ADTs; 222 PM4-only tiles.
- Independent check: PNG/JSON/counts/fields verified, 17 reviews pending, 0 ADTs. Atlas is
  proposal-level provenance; nothing applied. No status promotion.

## 2026-12-09 — Epic 311 E-05 review-gated three-way merge (Slices A+B)

Operator: PM4 + donor-cell data must land on new ADTs for viewer exploration, merged with the
base corpus, but neither donor nor base auto-wins — dry-run proposals first, operator accepts.
Diagnosis: no 3-way merge existed; four disconnected 2-way paths, PM4 terrain leg disabled
(`MaxMprrRelief = 0f`), donor cell ledger orphaned. Amendment recorded in
`specs/311-epic-donor-map-corpus-regeneration/spec.md`; data scope restricted to the two approved
3.3.5/3.0.1 clients (+8334/8391/Cata beta 11927 for dungeons), `original_development` and PM4.

- Slice A (read-only): `evidence/donor-extraction-and-proposal-schema-2026-12-09.md`. Corrected
  premise — no approved client ships a `development` map; donors are whole client map corpora
  (EmeraldDream 256 tiles in all five roots, Northrend, …). Defined review-file JSON schema and
  cell-ledger regeneration commands from approved-client WDL NPZs (never the Museum WDL).
- Slice B (implementation): `ThreeWayProposal.cs`, `ThreeWayMergeEngine.cs`,
  `Pm4ThreeWayMergeSupport.cs` + CLI registration + 6 tests; one additive public
  `FillMissingMh2oFromPm4` on `MuseumPm4MapMerger` (no writer fork). Receipt
  `evidence/three-way-merge-cli-2026-12-09.md`. Independent check: build 0 errors, 6/6 tests,
  propose 0 ADTs, apply 1 ADT, `adt validate` 1/1, non-terrain SHA-256 identical, deterministic.
- **Open:** approved-client ADT format adapter (bounded proof used a real-byte stand-in), donor
  selection policy across the whole corpus, `wdlDeltaYd` from the fast matcher, PM4 ghost/anchor
  byte-level writers. Viewer smoke/visual proof operator-owned. No status promotion.

## 2026-12-08 — Spec 310 corpus-wide tile regeneration authored

Operator: index a folder of game clients better than the listfile, match every tile visually across
the whole corpus, selectively regenerate terrain/normals/textures/layers-alpha/liquid from donors,
and let the viewer switch data sources between clients. Spec/plan/tasks/checklist at
`specs/310-corpus-tile-regeneration/`. Starting tooling: `multi_era_donor_matcher.py`,
`wdl_cell_matcher_fast.py`, `donor_restoration_probe.py`. Supporting numbers: fast 3.0.1 cell
matcher **861 exact** matches; `donor_restoration_probe.py` on that ledger gives **742 fill-missing**,
122 skip-exists, 632 skip-poor-match; the 3.0.1 store carries `height_257`, `normal_xyz`,
`mcly_texture_ids`, `mcly_layer_mask`, `alpha_256` for every matched tile. Phase 0 (corpus index)
queued.

## 2026-12-08 — Spec 309 map lineage forensics (water-band probe)

Operator: ADTs carry a perimeter water band (Designer Island, DeadminesInstance) that fingerprints
lineage and may hold stuffed erased terrain; build a lineage tool from chunk flags + MPRR leaf
types. `adt_water_band_probe.py` Phase 0: development corpus 352 tiles, **no perimeter-only band**
(49 perimeter-water tiles are fully-water ocean), development MCNK flag reads `0x8000` so the
split-format flag layout is unpinned, and the dungeon maps are still in client MPQs. Spec/plan/tasks
at `specs/309-map-lineage-forensics/`; receipt `evidence/water-band-probe-2026-12-08.md`.
**Next:** pin the flag layout, extract DeadminesInstance/Designer Island, re-run.

## 2026-12-08 — Spec 308 weak-signal atlas + Spec 307 fast whole-field matcher

Operator asked to farm erased/flattened tiles, mark them on the atlas, and derive a rehydration
level from adjacent terrain. `weak_signal_atlas_probe.py` classifies every clean-map tile with the
v60 signal-class rule: **1,304 weak, 898 strong, 101 other**; each weak tile gets `ownMedian`,
`adjacentMedian` (four-neighbour median) and `rehydrationOffset` (e.g. `0_3` flat 0.0, adjacent
15.586). Atlas `output/exports/atlas/development_weak_signal.png` + `.json`; receipt
`specs/308-clean-development-map-rebuild/evidence/weak-signal-atlas-2026-12-08.md`.

Operator also asked for ML/Python acceleration and whole-tile comparison not bounded by ADT
boundaries. `wdl_cell_matcher_fast.py`: FFT SSD over the whole 1025×1025 donor field, 8 dihedral
transforms, donor-coverage mask so zero padding cannot match, `--donor-npz`/`--dev-divisor` for the
3.0.1 Northrend WDL. **Open:** repeated identical WDL windows make the exact-match location
ambiguous without the minimap guess.

## 2026-12-08 — Spec 308 WL* terrain prior

Operator correction: User Story 2 missed the `WL*` signals and the ±2.7 yd terrain band around the
water plane. Spec now has FR-009–FR-011 + SC-006 and a plan section. `wl_terrain_prior_probe.py`:
70 `WL*` files, 76 tiles with a body, 61 with a real development ADT, **15 prior-only** (no dev
ADT), 3 `WLW` at ~0 sea level (`17_15..17_18` 0.133, `17_19`/`17_20`/`18_20` −0.002), deep bodies
`19_18` −96.3 and `19_19` −163.7, high `34_48` 78.8. Manifest
`output/exports/atlas/wl_terrain_prior.json`; receipt
`specs/308-clean-development-map-rebuild/evidence/wl-terrain-prior-2026-12-08.md`.
**Open:** whether the clean map writes the flat prior for the 15 prior-only tiles or keeps Museum
terrain; the prior is the input for the future minimap model.

## 2026-12-08 — Spec 307 per-tile WDL cell matching (rotation + mirror)

Operator correction: the global WDL gate was the wrong test; each tile must be matched separately
against the donor WDL field, including terrain cells and rotation/mirror. `wdl_terrain_cell_matcher.py`
now runs all 1,496 development WDL tiles with all 8 dihedral transforms plus translation: **612
exact 17×17 matches** (609 identity, 2 `rot270`, 1 `rot90`), 645 within 1 yd, 651 within SSD 256,
median SSD 12,945. Per-tile ledger `output/wdl_cell_matches.json`
(`windowY`/`windowX`/`ssd`/`transform`). The global gate had rejected all 1,184 evaluable matches.
Receipt `specs/307-hybrid-donor-map-restoration/evidence/per-tile-cell-match-2026-12-08.md`.
**Next:** map each exact-match window to the donor `height_257` and patch MCVT/MCNR only.

## 2026-12-08 — Spec 308 provenance atlas + Arathi object shift

`tile_provenance_atlas.py` renders `output/exports/atlas/development_tile_provenance.png` + `.json`
(dev-adt 466, museum 1,821, ghost-rebuilt 37, ghost-no-geometry 15, arathi-basin 16,
corrupt-padding 9). All 16 Arathi tiles are Museum-only (no dev ADT); 9 have PM4.
`arathi_shift_fit_probe.py` fits a per-tile translation by matching PM4 `MSUR` placement-Z to
Museum placement heights: `40_41` (540,-300), `41_41` (110,160), `41_42` (590,-290) yd, hit rates
4.5–8.1%. New `pm4-investigation arathi-object-shift` applies the shift via `AdtPlacementEditor`
to 2,618 MDDF + 15 MODF rows on 3 tiles; output `output/exports/clean_development_arathi`,
`adt validate` 2,303/2,303, re-fit returns `dx=0 dy=0`. Receipts
`evidence/tile-provenance-atlas-and-arathi-shift-2026-12-08.md`,
`evidence/arathi-object-shift-2026-12-08.md`. **Visual confirmation operator-owned.**

## 2026-12-08 — Spec 308 clean development map rebuild

Operator suspected the Museum base was fake. `map_source_audit_probe.py` refuted that: 352 tiles,
13,066,240 chunk-vertex comparisons, 98.13% within 0.1 yd, 330/352 faithful, 9 bad tiles
(`25_34`, `15_34`, `18_34`, `26_34`, `48_17`, `25_35`, `18_37`, `18_36`, `18_35`). Built
`inspect pm4-investigation clean-development-map` (`MuseumPm4MapMerger.MergeWithDevelopmentTerrain`):
Museum base, MCVT/MCNR replaced from the real development ADTs on all 352 overlapping tiles, ghost
tiles, MH2O fill, trailing-zero trim. **Format correction:** the development root ADT's MCVT is
interleaved and relative to the MCNK base height (not grouped/absolute); `ofsHeight` points at the
data. Also fixed the interleaved `McvtToDense`/`EncodeNormals` order in the merger. Output
`output/exports/clean_development`: 2,303 tiles, 405 patched, 1,898 Museum-only, 37 ghost rebuilt,
22 without geometry, 616 PM4 files, WDT 2,297. `adt validate` 2,303/2,303; terrain
13,066,240/13,066,240 within 0.01 yd (mean 0.000000, max 0.000061); non-mesh identity 2,302/2,303
(one `MHDR.ofsMH2O` pointer); two runs byte-identical (2,994 files). 71/71 PM4/MPRR/HybridTerrain/
CleanDevelopmentMap tests pass. Receipt
`specs/308-clean-development-map-rebuild/evidence/clean-development-rebuild-2026-12-08.md`.
**Live visual confirmation operator-owned.**

## 2026-12-08 — Steep↔shadow measured; Museum+PM4 merge rebuilt as "against the Museum"

Operator corrections: (a) the steep↔minimap-shadow correlation was never actually measured;
(b) the merge replaced Museum tiles instead of merging; (c) the Museum terrain is WDL-regenerated,
so the merge must be **against** it, not a union; (d) tile `0_0` is a Rosetta stone.

- **Steep↔shadow measured** (`mprr_steep_shadow_probe.py`, 207 joined tiles): `corr(steep, luminance)
  = -0.1104` vs shuffled `+0.0001` / wrong-tile `-0.0125`; steep cells `0.3997` luminance vs
  `0.4924` non-steep (19% darker); `143/207` tiles darker; `corr(steep, luminance gradient) =
  +0.2056`. Real but weak. Receipt `evidence/mprr-steep-shadow-correlation-2026-12-08.md`.
- **Museum completeness** (`museum_tile_completeness_probe.py`): 2,364 ADTs, all 605,184 chunks
  carry MCVT, 0 holes; 4,075 MDDF + 3,405 MODF across 1,700 tiles; the 616 PM4 tiles carry **zero**
  objects. All 59 ghost tiles are present in the Museum; the development corpus (466 ADTs) is the
  one missing tiles.
- **Rosetta calibration** (`inspect pm4-investigation rosetta-calibrate`, tile `0_0`): real ADT
  `0..15.2` yd vs WDL tile `-12..106` yd, `r = 0.0000` under every flip/transpose, no WDL tile above
  `|r| = 0.0003`, MPRL points land outside the dense grid. **The WDL+MPRL fallback frame is
  misaligned** (`FromFallback` mixes `worldX` in the raw band with `worldY` in the `MapOrigin - rawX`
  band). Fallback cannot be a terrain base.
- **Merge rebuilt** (`MuseumPm4MapMerger` + `inspect pm4-investigation merge-museum-pm4`): Museum is
  the base; per chunk only MCVT is replaced with `Museum coarse + clamp(MPRR relief, ±1.5 yd)`.
  Output `output/exports/merged_development_pm4terrain`: 2,364 ADTs, 616 PM4 files, WDT 2,364.
  Verified: MTEX/MDDF/MODF/MCLY preserved 616/616, 1,748 Museum-only tiles byte-identical, `|dZ|`
  mean 0.61 yd / max 1.50 yd, 264 tiles changed (114 empty MPRR + 76 no-steep + 162 flat-gradient
  unchanged). `inspect adt validate` passes. Receipt
  `evidence/museum-pm4-terrain-merge-2026-12-08.md`.
- **Follow-up (same day):** T017 fixed the `FromFallback` frame (both axes now ADT placement space;
  MPRL in-bounds `meanAbs` 0.000 -> 12.975). T018 rebuilt **44 of 59** ghost tiles as ADTs from the
  MSLK->MSPI->MSPV portal quads (IDW surface, Museum textures/layers/objects kept); 15 have no link
  geometry and stay byte-identical. T019 recomputes MCNR normals from the refined heights. Verified:
  ghost 44 rebuilt / 15 identical / 0 problems, PM4 tiles MTEX/MDDF/MODF/MCLY 616/616, `|dZ|` mean
  0.61 / max 1.50 yd, `adt validate` passes, 70/70 PM4/MPRR/HybridTerrain tests.
- **Ghost portal Z vs WDL** (`inspect pm4-investigation ghost-portal-wdl`): 44/59 ghost tiles have
  portal geometry. Per-sample mean within 5 yd `7/44`, `r >= 0.5` `11/44`, but tile-level
  `|portalMin - wdlMin| <= 5 yd` on **13/44 (30%)**. The portal polygons are vertical walls, so
  their mean/max are wall tops; the minimum is the ground contact and corroborates the WDL on those
  13 tiles (e.g. `35_40` minDelta 0.05, `50_28` 0.11, `31_20` 0.41). On the other 31 the portal
  minimum is far from the WDL (up to 258 yd on `34_42`), so the portal points alone cannot decide
  the tile Z. Receipt `evidence/ghost-portal-wdl-2026-12-08.md`.
- **Ghost tiles from neighbours + minimap height measured (2026-12-08).** Ghost-tile terrain now
  comes from the four neighbours' shared edges (exact boundary copy + weighted interior blend), so
  the tile is seamless; fallbacks are the tile's own `MH2O` liquid surface (terrain within ~2.7 yd of
  liquid), then a `WL*` body, then the portal IDW. 44 of 59 ghost tiles rebuild, 15 have no geometry.
  `wl_liquid_grounding_probe.py`: 70 WL* files cover 118 tiles but only 4 ghost tiles. Separately,
  `minimap_height_predictor_probe.py` shows a deterministic least-squares minimap→height model is
  **not usable**: `r = 0.2017`, mean error `104.75` yd vs a `105.73` yd mean-height baseline (0.97 yd
  improvement). The minimap is a residual signal, not a standalone height source. Receipts
  `evidence/minimap-height-predictor-2026-12-08.md`.
- **Relief removed + liquid grounded (2026-12-08).** Operator saw a `\` artifact and wonky chunks on
  every patched tile. Cause: the MPRR refiner's per-vertex relief is a step at every steep/non-steep
  leaf boundary, and MPRR carries no ground Z, so it cannot be a real improvement. `MaxMprrRelief`
  is now `0` and the merger skips the write when nothing changes, so the Museum terrain is preserved
  exactly and only the 44 ghost tiles are rebuilt. Separately, `mprr_liquid_height_probe.py` shows
  the MPRR liquid-leaf height at `+0x04` is **already grounded**: it matches the ADT's `MH2O` surface
  within 0.25 yd on `53,359/54,065` comparisons (`98.7%`), median miss `0.049` yd. `WL*` is not
  needed to ground it; the remaining use is the 26 tiles with liquid leaves and no `MH2O`. Receipt
  `evidence/mprr-liquid-height-2026-12-08.md`.
- **Byte-level patch fix (2026-12-08).** The first per-chunk merge re-serialised through
  `LkAdtReader`/`LkAdtWriter`, which **drops MH2O and MFBO** and can reorder chunks — the merged
  tiles lost liquid and flight bounds. The merger now copies the Museum ADT verbatim and overwrites
  only the 145 MCVT floats and 448 MCNR bytes per MCNK, based on the Museum's own MCVT so the output
  is provably Museum terrain ±1.5 yd. Verified: top-level chunk set preserved 555/555, MTEX/MDDF/
  MODF/MCLY 555/555, `|dZ|` mean 1.16 / max 1.50 yd, `adt validate` passes with MH2O+MFBO present.
- **Docs + patch set:** all three managed PM4 docs (`pm4-format-reference` §4.14, `pm4-pd4-draft` §6,
  `pm4-data-relationships` §7.1) now carry the 2026-12-08 findings, the ADT placement band and the
  Spec 306 reproduction commands; `pm4 research docs --check` reports all three `current`.
  `make_patched_adt_set.py` emits `output/exports/patched_development` with only the ADTs that
  differ from the Museum (593 refined + 44 ghost), plus WDT and 616 PM4 files.
- **Open:** the 15 geometry-less ghost tiles stay Museum terrain; WDL/MPRL still do not reproduce the
  real `0_0` ADT (`r ~ 0`), so the fallback is not a usable terrain base.

## 2026-12-08 — Spec 306 Phase 1/2: full-corpus MPRR completeness + hidden-byte probe

Operator asked to run `mprr-leaf-shape` on **all** PM4 tiles, not a sample ("weird tiles"). Ran all
616 files:
- **114 are empty stubs** (`blocks=0`, `maxDepth=-1`), not parser gaps.
- **All 502 tiles with data partition exactly** (0 gaps, 0 overlaps, all square power-of-two leaves).
- **Depth varies by tile:** 288 reach 1×1 (depth 5), 127 depth 4 (2×2 min), 11 depth 3 (4×4 min),
  76 flat depth 0 (all 32×32). The format supports 1×1; not every tile uses it. This corrects the
  earlier 5-tile sample, which happened to pick only depth-5 tiles.
- Receipt: `specs/306-pm4-mprr-signal-completeness/evidence/mprr-subdivision-depth-full-corpus-2026-12-08.md`.

Hidden-byte probe on all 616 files (`mprr_hidden_byte_probe.py`): **+0x06/+0x07 are constant zero
across 4,287,660 blocks**; every other byte maps to a known field (MPRL index/count, type, liquid
height, bounds). Receipt: `specs/306-pm4-mprr-signal-completeness/evidence/mprr-hidden-byte-probe-2026-12-08.md`.

Operator correction: PM4 "non-values" are often indexes/sentinels/windows, not padding. Added
`mprr_index_sentinel_probe.py` (all 616 files): the MPRR leaf's `+0x00`/`+0x02` is a **validated
in-bounds window into MPRL** — 133,482 non-empty windows, **0 out-of-bounds**, lengths 1–22; the
3,114,391 count-0 leaves are valid empty windows. MPRL sentinels confirmed: 48,887/178,588 records
carry the `+0x16 == 0x3FFF` interior marker. `+0x06` is constant 0 across 3,247,873 leaves — never a
non-zero sentinel; either padding or an always-"none" sentinel this corpus cannot distinguish.
Receipt: `specs/306-pm4-mprr-signal-completeness/evidence/mprr-index-sentinel-probe-2026-12-08.md`.

Operator follow-ups: (a) hidden low-signal bands, (b) dead data / absent tiles. Two more probes:
- **Absent-tile reconstruction** (`pm4_absent_tile_reconstruction_probe.py`, all 616): 1,114
  cross-tile links point to **59 absent tiles**; each absent tile's existence, adjacency and a
  surface-count lower bound are recoverable from the links (e.g. `29_47` ≥2,799 surfaces from 158
  links; `47_16` ≥3,621). Receipt `evidence/pm4-absent-tile-reconstruction-2026-12-08.md`.
- **Rare-bit probe** (`pm4_rare_bit_probe.py`, all 616): every rare-but-non-zero bit in MPRR/MPRL/
  MSLK maps to a known field's value range (large child indices, float mantissa, known flags) — **no
  unexplained hidden bit band**. Receipt `evidence/pm4-rare-bit-probe-2026-12-08.md`.
- **Headless PM4→GLB export** (`pm4_glb_export.py`): pure-Python glTF 2.0 writer (no external lib).
  Real tile `14_50` → 3,166 collision triangles across 3 classes, valid 153,972-byte GLB; ghost mode
  → 59 absent tiles as diagnostic quads, valid 13,544-byte GLB. Viewer already has `Pm4GlbExporter`
  (live-world path); this is the headless proof path. Receipt `evidence/pm4-glb-export-2026-12-08.md`.
- **Ghost-tile reconstruction from PM4 links (2026-12-08).** Operator rejected using the WoWMuseum
  335-dev ADTs (untrusted). Reconstructed the absent tiles' **portal boundaries** from the PM4
  cross-tile links: each link's `MspiFirstIndex`/`MspiIndexCount` window selects MSPI→MSPV portal
  quads in the source tile; transformed to world space they are the absent tile's boundary. Result:
  **44 of 59 absent tiles** have recoverable portal geometry (571 polygons); the GLB also carries a
  centre marker for **all 59** absent tiles. Valid 111,216-byte GLB, 45 primitives, at
  `wow-viewer/output/exports/pm4_glb/ghost_portals.glb` (viewer export convention, not temp). 15
  tiles are anchor-only links (no portal quad). Real PM4-link data, not a third-party ADT. Receipt
  `evidence/ghost-portal-reconstruction-2026-12-08.md`.
- **Merged Museum + PM4-restored development map (2026-12-08).** `inspect pm4-investigation
  export-folder` generated 616 PM4-derived LK ADTs (all inferred, no donor). `merge_museum_pm4_map.py`
  copied the Museum map folder (2,303 ADTs), overlaid the 616 PM4 ADTs, copied the 616 PM4 files
  (SHA-256 intact), and merged the WDTs (union 2,361 tiles). Output
  `wow-viewer/output/exports/merged_development/`: 2,364 ADTs, 616 PM4 files, valid LK WDT
  (MVER/MPHD/MAIN/MWMO/MODF). Sample PM4 ADT passes `inspect adt validate` (267 chunks, 256 MCNKs).
  **Tradeoff:** PM4 ADTs are terrain-only, so the 552 overlapping Museum ADTs lose their MDDF/MODF
  objects; 1,751 Museum-only tiles keep theirs. Receipt `evidence/merged-museum-pm4-map-2026-12-08.md`.

No production code, training, GPU or status promotion.

## 2026-12-08 — Spec 306 authored: PM4/MPRR signal completeness + missing-ADT input

Operator asked to add PM4 as an input signal for tiles lacking ADTs in the original development
corpus (2021 WoWMuseum restoration context), and to determine whether MPRR is fully decoded, whether
hidden signals remain, and whether the 512×512 grid is subdivided as deeply as intended. Used Spec
Kit: authored `specs/306-pm4-mprr-signal-completeness/{spec,plan,tasks}.md` and registered it in
`specs/STATUS.md`. Four read-only phases: join manifest, MPRR completeness, hidden-signal probes,
PM4 input contract.

Ran the automated probe harness (`pm4 research status|next`) and the existing `mprr-leaf-shape` probe
on 5 real tiles. **Subdivision-depth question answered:** maxDepth=5 (32→16→8→4→2→1) reaching 1×1
leaves on every non-flat tile, exact partition (area 262,144, 0 gaps, 0 overlaps). The 512×512 grid
is subdivided to the finest possible 1×1 cell; no hidden deeper leaves exist. `13_28` is a flat stub
(maxDepth 0). Receipt: `specs/306-pm4-mprr-signal-completeness/evidence/mprr-subdivision-depth-2026-12-08.md`.
Harness `next` recommends `P3 nodes` (path-node sub-unknowns) as the next ranked question. Full
616-file corpus run (T005) and hidden-byte probes (Phase 2) remain queued. No production code,
training, GPU or status promotion.

## 2026-12-08 — PM4↔minimap↔terrain correlation on real harvested data

Corrected the prior discovery pass: the real data is the harvested corpora, not the stub
`test_data` WDTs. Joined `development_elevation_corpus.npz` + `residual_elevation_corpus.npz`
(230 train + 40 val tiles, `rgb` 256², `z`/`z_gt`/`z_init` 257²) to 616 real PM4 files by stem:
**211/270 tiles join**. v60 zarr has `height_257`/`minimap_rgb`/`wdl_*`/object masks but no PM4
(TBC-era); PM4 lives only in the development map.

Two new read-only probes under `data-harvester/scripts/`:
- `pm4_minimap_correlation_probe.py` (100 tiles): PM4 collision mask overlaps high-lum-gradient
  minimap pixels at 0.1804 vs shuffled 0.1603 / wrong-tile 0.1574 (+0.02 lift, weak but real);
  excluding it does **not** improve lum↔height correlation (+0.0002); PM4 footprints do **not**
  sit on flat ground (Q3 below shuffled). "Omit PM4 objects from minimap" not supported as a
  height lever.
- `pm4_residual_refinement_probe.py` (120 tiles): MPRR steep fraction does **not** predict residual
  (+0.0025, below shuffled +0.1472) but **does** correlate with ground-truth relief (+0.2891) and
  the prior's relief underestimate (+0.1914), above shuffled (+0.1423). Residual is dominated by
  relief (`corr(residual, relief)=+0.6380`); the WDL prior underestimates relief by ~196 yd mean
  (median 151). **Dominant refinement target is relief compression, not object contamination.**

Receipt: `specs/279-decode-pm4-format/evidence/pm4-minimap-terrain-correlation-real-data-2026-12-08.md`.
Next bounded phases (operator chooses): P1 MPRR-conditioned relief restoration vs bilinear against
`z_gt` with shuffled/wrong-tile controls; P2 per-pixel MPRR steep ↔ height-gradient; P3 WDL-prior
relief calibration baseline. No training/GPU/harvest; no runtime/visual proof; no status promoted.

## 2026-12-08 — Minimap/PM4 terrain-correlation discovery (read-only)

Operator asked how to use PM4 + minimap data for deterministic full-res terrain reconstruction, and
whether PM4↔WMO matching can omit WMOs from minimaps. Three premise corrections before probing:
MPRR is a 512² classification quadtree (not a WDL-like heightmap); minimap-alone→height is already
refuted (V24 L1 190.31 vs 1.31 baseline; Spec 264 land-only r=0.3345/MAE 31.74 yd); PM4↔WMO
matching is partly built. Mandatory Titi upstream re-check: byte-identical to the 03:40 fetch.

Delegated two disjoint read-only surveys (verified against source/receipts by the lead):
`output/tmp/handoffs/2026-12-08-survey-A-minimap-height.md` and `...survey-B-pm4-wmo-masks.md`.
Ran two existing zero-code CLI probes:
- **steep↔shadow (MPRR↔minimap shading): BLOCKED** — both WDTs (source and Spec 305 A2 regenerated)
  are stubs with no embedded tile data, so `AlphaWdtReader.TryReadTile` skips `14_50`/`13_28`. No
  correlation claim; survey A's "14_50 has a WDT entry" assumption corrected.
- **m2-terrain-footprint: REPRODUCED** — micro recall 0.6191 vs 0.1035 shuffled-placement /
  0.2956 shuffled-label on 10 real tiles, bit-for-bit matching Spec 279 phase 2f. Union-level
  placement/scale signal, not per-object identity (Q16 unchanged).

Receipt: `specs/279-decode-pm4-format/evidence/minimap-pm4-terrain-correlation-discovery-2026-12-08.md`.
Next bounded phases (operator chooses, no code written): P1 obtain a WDT with embedded Alpha tile
data then re-run steep↔shadow; P2 MPRR-conditioned refinement vs bilinear against `height_257` with
shuffled/flipped/wrong-tile controls; P3 split footprint probe into M2-only vs WMO-only overlap
against `ObjectRoofMask256`/`ObjectContaminationMask256` with measured 512²→256² alignment.
No training/GPU/harvest/capture; no runtime/visual proof; no local status promoted.

## 2026-12-08 — Sidebar wrapping, in-app Manual, Titi credit, PM4 upstream delta

- **Horizontal scroll fixed in both docks.** `ViewerUiManager.DrawLeftDock`/`DrawRightDock` now wrap
  all text to the dock width with `PushTextWrapPos(0f)`/`PopTextWrapPos()`. This complements the
  earlier `SharedUiWidgets.DrawLabeledValue` measured-width wrap: unwrapped `ImGui.Text` calls in any
  panel no longer widen the child content region and force shift+horizontal scrolling.
- **Help moved out of the PM4 sidebar.** New `Help > Manual` popup (`ManualPopupId`, 760x600) holds
  the PM4 format reference (surfaces, links, terrain/quadtree, coordinates) that used to be a
  collapsed glossary section in `Pm4WorkbenchService`. The sidebar now carries a one-line pointer.
  Registry entry `manual` added to `eng/ui/ui-controls.json`; `UI-REFERENCE.md` regenerated with
  `Update-UiReference.ps1 -Write` (the build check rejects hand-edited docs).
- **About box credits Titi** for PM4/PD4 decoding research and documentation, with the wowdecomp
  repo link and the naming-authority note.
- **PM4 sidebar text streamlined:** four verbose tips/blurbs shortened to one line each.
- **Titi upstream check (mandatory at every PM4 task).** Fetched 72,665-byte PM4.md vs 42,112-byte
  12-07 fetch (388 insertions / 59 deletions). New `Ruled out: do not retry` negative-results
  register, `What is left` floor-miss breakdown and current scores, expanded Editor support.
  Receipt: `specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-08.md`. External claims
  only; no local status promoted, no probe run.
- Full solution `0` errors. `UiControlDocumentationTests` 4/5 pass; the one failure is the
  pre-existing `Reconstruction` vs `Weak Signal` icon-label drift, unrelated to this pass.
  Live visual confirmation of wrapping and the Manual window operator-owned.

## 2026-12-08 — PM4 UI refactor continuation (semantic labels, object identity, MPRR leaf-class filter)

Repaired and completed the operator's in-flight, uncommitted PM4 UI refactor. New
[`Pm4SemanticLabels.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Pm4SemanticLabels.cs) (Titi-derived MSUR/MPRR/MSLK
descriptions + `BuildMprrTerrainClassification` with 6 leaf-type shader classes) and
[`Pm4ObjectIdentityBuilder.cs`](../src/viewer/WoWViewer/Terrain/Pm4/Services/Pm4ObjectIdentityBuilder.cs)
(`Pm4ObjectIdentitySnapshot` feeding the Inspector + workbench) were left mid-flight and did not compile.

- **Build repairs (5 files):** added the missing `using WoWViewer.Terrain.Pm4;` in `Pm4OverlayScene.Selection.cs`,
  `InspectorPayloadsService.cs`, `Pm4WorkbenchService.cs`, `Pm4WorkbenchService.SceneGraph.cs`; made
  `Pm4ObjectIdentitySnapshot` `public` (matches sibling `Pm4ObjectDebugInfo`); used the `Pm4File` alias for
  `Pm4ResearchDocument`; scoped `ViewerApp.ExportDir`. Full solution `0` errors (UI-reference check passes).
- **Wired the previously-orphaned MPRR leaf-class backend:** `Pm4WorkbenchSidebarService` gained a
  "PM4 Terrain Leaf Classes (MPRR)" section exposing `TerrainOverlay.IsLeafClassVisible` /
  `SetLeafClassVisible` (classes 1–6 via `Pm4SemanticLabels`) plus Show-all/Hide-all. The class-mask +
  leaf-highlight shader/backend in `Pm4TerrainOverlay{Service,Renderer}` was unused by any UI.
- **Fixed the PM4 terrain test** (`Pm4AdtTerrainExportTests.ViewerTerrainOverlay_MatchesRealAdtSurfaceAndFullMprrClassification`)
  which asserted the old 4-class cell-only contract; it now mirrors the new leaf-type classification.
  PM4 suite `7/7` pass.
- **Unrelated failures unchanged:** `22` Core.Tests failures remain across Adt/Lit/Wc3/Wmo/Mccv/TerrainHole etc.
  (real-client-data dependent) and one pre-existing `UiControlDocumentationTests` panel-label drift
  (`Reconstruction` vs `Weak Signal`); none touch PM4.
- Deprecated features removed by the refactor (already committed/untracked): `Pm4GeneratedPlacements`,
  `ShowPm4PlacementZ*`, `ShowPm4ObjectCentroids`, `ShowPm4Type40/80/Other`, `Pm4SplitCk24ByMscnRef`.

Uncommitted. Live visual confirmation of the new leaf-class filter operator-owned.

## 2026-12-08 — Inspector readout wrapping (PM4 flag rows)

Operator reported that PM4/ADT flag rows in the Context inspector (e.g. `MCNK Flags: 0x... (HasMccv, FixedAlpha)`)
required shift+horizontal-scroll to read in the narrow sidebar. Root cause: `SharedUiWidgets.DrawLabeledValue`
only wrapped when `value.Length > 96`, so shorter-but-still-overflowing flag lists rendered as one clipped line.
Changed the wrap decision to measured width (`ImGui.CalcTextSize(fullText).X > ImGui.GetContentRegionAvail().X`),
reusing the existing prefix + `SameLine` + `TextWrapped` path. Applies to every `StatusReadout` row, not just PM4.
Full solution `0` errors. Live visual confirmation operator-owned.

## 2026-12-07 — `wl-draft.md` liquid renderer rules + all-3-doc PM4 auto-sync

- **Liquid renderer alignment (`wl-draft.md` §5.4):** added `WlDisplayProcessor.ComputeVertexNormals` (area-weighted
  upward `+Z`) and `WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage` (`MH2O`/`MCLQ > WL*` per-tile XY overlap)
  in `WowViewer.Core.IO`; updated `LiquidRenderer.cs` (no `WorldScene`/`ViewerApp` members) to upload per-vertex normals,
  suppress wave/caustic animation on `Magma`, enforce baked-over-`WL*` overlap arbitration (`ArbitrateWlAgainstBakedLiquids = true`),
  and sort transparent liquid meshes back-to-front per frame. Updated `wl-draft.md` §7. `WoWViewer.csproj` + `Core.Tests`
  build `0` errors (`VerifyUiReference` pass); `14/14` `WlDisplayProcessor|LiquidConvergence` tests pass. **Live visual
  confirmation remains operator-owned.**
- **Auto-sync all 3 PM4 docs:** extended `Pm4DocFactsUpdater.ManagedDocs` to `pm4-format-reference.md`,
  `pm4-pd4-draft.md`, and `pm4-data-relationships.md` (marker-delimited section only; prose outside markers preserved),
  added `T021` and `2D residuals` findings to both wiki drafts, and updated `research-harness-README.md` +
  `Pm4DocFactsUpdaterTests.cs`. `31/31` `DocFactsUpdater|ResearchHarness|ResearchDrive` tests pass; `pm4 research docs --check`
  reports all 3 docs `current`.

## 2026-12-07 — `2D residuals` probe + live driver run (Spec 279)

Implemented `Pm4SteepnessGeneralityProbe` (`pm4 2d-residuals-whole-map-steepness-generality-mcnr`, `0ffd8186`) and
ran `pm4 research drive --max-iterations 5 --stop-on-failure` live (driver outputs committed `81486368`, then
emitted `probe-spec.json` for **`P3 nodes`**). Across `502` MPRR tiles (`280` with companion root ADTs, `222` without;
`33_38`/`42_49` confirmed absent): **whole-map steepness generality confirmed** — `201/207` subdivided steep tiles have
`small > large` (`187` at ratio ≥ `2×`), corpus small-leaf (`1x1`+`2x2`) steep rate `664,218/2,583,904 = 0.2571` vs
large-leaf (`16x16`+`32x32`) `1,472,622/58,650,368 = 0.0251` (`10.24×` enrichment; `14_50` reproduces `57.98×`;
all 6 controls pass). **`MVER`/`MCNR` conflict resolved:** across `280/280` companion ADTs (`71,680` `MCNK`s,
`3,512,320` interior samples), `MVER` chunk size at `+4` is `4` (misread in Phase 2D) while `MVER` payload at `+8` is
`18`, and `MCVT` heightfield finite-difference `nz` matches `MCNR` byte `+2` at `MAE = 0.0152` (vs `0.8663`/`0.8660`
for `+0`/`+1`). Receipt stub `research-drive-2D_residuals-2026-12-07.md`; build `0` errors; `36/36` focused tests pass;
`pm4 research docs --check` `current`; `status` `0` drift. No runtime/visual proof.

## 2026-12-07 — Harness `research-question` unlock + T021 live driver run (Spec 279)

Extended `Pm4ResearchHarnessSupport` and `Pm4ResearchDriveSupport` (`IsAnalyzableKind`) so `next`/`spec`/`drive`
accept both `format-question` and `research-question` rows while continuing to exclude bookkeeping/operator `task` and
`residual` rows. Reclassified the 6 concrete read-only research rows (`T021`, `2D residuals`, `P3 nodes`, `2A roles`,
`Absent targets`, `P1-H2/H3`) as `research-question`, wired existing `Pm4PointReferenceProbe` via
`Pm4PointReferenceSupport` (`pm4 t021-point-reference`), and ran `pm4 research drive --max-iterations 5 --stop-on-failure --no-commit`
live (`22s`, exit `0`). `[1] T021` ran across `502` files (`1,273,335` window links, `1,114` missing-target, `0` invalid):
**`source-zero-based` subtype edge ordinal strongly confirmed** (`OtherBnd=674,013`, `AuxEdge=143,325`, `AuxPlane=536,142`
vs `source-shift-1-control` `137` / `71` / `3,120` and `source-one-based` `96` / `9` / `641`), while all 12 `GroupObjectId`
point-index candidates stay near zero or below `source-MSCN-hashed-control` (`source-MSCN` `Both=1` vs hashed `209`;
`source-MPRL-raw` `0`; `source-MPRL-ZXY` `10`). Driver wrote stub `research-drive-T021-2026-12-07.md`, set `T021`
`probed=true`, and `[2]` emitted `probe-spec.json` for **`2D residuals`** (`2d-residuals-whole-map-steepness-generality-mcnr`).
Build `0` errors; `39/39` focused tests pass (`DocFactsUpdater|ResearchHarness|ResearchDrive|PointReference`);
`pm4 research docs --check` `current`; `pm4 research status` `0` drift. No runtime/visual proof; uncommitted.

## 2026-12-07 — PM4 research doc-facts automation (Spec 279)

Uncommitted in working tree (`Pm4DocFactsUpdater.cs`, `Pm4DocFactsUpdaterTests.cs`, `Pm4ResearchDriveSupport.cs`,
`Pm4ResearchHarnessSupport.cs`, `Program.cs`, `research-harness-README.md`, `CLI-TOOLS.md`, receipt
`research-doc-facts-automation-2026-12-07.md`; managed section in `pm4-format-reference.md` committed in `f2da322a`).
New `pm4 research docs [--dry-run|--check]` command regenerates the marker-delimited per-chunk "Measured facts" table
in `wow-viewer/docs/research/pm4-format-reference.md` (16 chunks, 15 rows with findings, 0 missing receipts;
hand-curated wiki drafts never written), and `pm4 research drive` calls the updater automatically unless `--no-docs`.
**All analyzable Q-rows (`Q01`–`Q20`) are now probed:** `drive --dry-run --max-iterations 2` stops with
`no unprobed question remains; next recommendation Q02 is already probed`, `docs --check` reports `current`,
`status` reports `0` drift, and `28/28` `DocFactsUpdater|ResearchHarness|ResearchDrive` tests pass. No runtime/visual proof.

## 2026-12-07 — Q14 MDOS/MDSF association probe + live driver run (Spec 279)

Implemented `Pm4MdosMdsfAssociationProbe` (`pm4 q14-mdos-mdsf-association-rules`, `c14f048f`) and ran
`pm4 research drive` live (`ad5bceec`). On tile `00_00` (`2,684` MDSF, `526` MDOS): `MDSF.word0` is in range and
addresses a destructible `MSUR` class (`0x10..0x15`) in `2,684/2,684 = 1.0000` cases (`max/target 1`); `MDSF.word1`
is in range and addresses an `MDOS.word0` placement uniqueId (`3x3` `MDBI` pool) in `2,684/2,684 = 1.0000` cases (`24/526`
MDOS records absorb all references). Legacy `MDOS.word0 < MDBH.count` reading is refuted (`1/526 = 0.0019`), and
wrong-target (`0/2,684`) + random-state (`676/2,684 = 0.2519`) controls separate; however, shuffled-label and
random-index controls stay near `1.0000` due to homogeneous populations and placement-pool proxy, so Q14 stays
`Partially answered`. Receipt `phase-3a-mdos-mdsf-association-2026-12-07.md`; driver stub `research-drive-Q14-2026-12-07.md`.
Build 0 errors; 10/10 focused tests. No runtime/visual proof.

## 2026-12-07 — Q13 MDBH/MDBI/MDBF payload probe + live driver run (Spec 279)

Implemented `Pm4MdbhPayloadProbe` (`pm4 q13-mdbh-mdbi-mdbf-payloads`, `417c035d`) and ran `pm4 research drive`
live (`33f3d349`). On the single populated tile (`00_00`, `MDBH=10`): `10/10 = 1.0000` `MDBI` records match a companion
`_obj0.adt` `MODF` uniqueId (shuffled and wrong-tile controls `0/10 = 0.0000`), `24/24 = 1.0000` non-empty `MDOS.word0`
match `MDBI`, and `16/16` non-empty `MDBF` payloads are valid WMO paths (`8/16` exact MODF paths, `8/16` destruction-state
variants), refuting "other raw payload encoding". Single-tile denominator and inferred alternate-state role keep Q13
`Partially answered`. Receipt `phase-2z-mdbh-payloads-2026-12-07.md`; driver stub `research-drive-Q13-2026-12-07.md`.
No runtime/visual proof.

## 2026-12-07 — Q08 MSLK._0x0c upper-half probe + live driver run (Spec 279)

Implemented `Pm4MslkUpperHalfProbe` (`pm4 q08-mslk-0x0c-upper-half`, `2fc48ec5`) and ran `pm4 research drive`
live (`b9c7b0be`). Across `1,273,335/1,273,335` records (`1,272,221/1,272,221` present-target, `1,114/1,114` absent-target,
out-of-range empty), the upper half is constant `0xFFFF` with `0.0000` spread/chi-square and `0.0000` shuffled-address
and wrong-target deltas, refuting a presence-varying bit field while leaving the `0xFFFF` marker's semantic role
unestablished (Q08 stays `Partially answered`). Reconciled reference §4.2 and §4.13. Receipt
`phase-2y-mslk-upper-half-2026-12-07.md`; driver stub `research-drive-Q08-2026-12-07.md`. No runtime/visual proof.

## 2026-12-07 — Q03 MSUR._0x00 finer-class probe + live driver run (Spec 279)

Implemented `Pm4MsurClassProbe` (`pm4 q03-msur-0x00-finer-classes-beyond-0x03-0x10-0x1`, `99fd0dac`) and ran
`pm4 research drive` live (`e1032ccf`). Across `518,092` surfaces and `1,272,221` resolved links, addressed-topology
same-class rate is `0.9902` vs `0.2717` shuffled-label and `0.5649` wrong-target across all 7 classes (`0x03`, `0x10`–`0x15`,
including `0x14` at `0.8442` and `0x15` at `0.9060`). Placement MODF/MDDF linkage is sparse (`7,433/518,092 = 0.0143`) and
mixed, so placement category is not supported as a fine partition; Q03 stays `Partially answered`. Receipt
`phase-2x-msur-finer-classes-2026-12-07.md`; driver stub `research-drive-Q03-2026-12-07.md`. No runtime/visual proof.

## 2026-12-07 — Q20 MSUR terrain-height-source probe + live driver run (Spec 279)

Implemented `Pm4MsurTerrainHeightSourceProbe` (`pm4 q20-whether-msur-floor-surfaces-are-a-further-te`, `fdcce718`),
ran `pm4 research drive` live (`9bb4ca0c`), and fixed `next` ranking (`9f9f3418`) so unprobed questions rank ahead of
probed ones regardless of priority. On `123` companion ADT tiles (`184,356` class-`0x03` surfaces / `366,632` vertices;
`178,588` MPRL contacts): MSUR floor median residual is `53.3060` yd (`129/108,785 = 0.0012` within 0.1 yd; shuffled `130.4717`),
MPRL median is `24.7246` yd (`1,450/69,652 = 0.0208` within 0.1 yd; shuffled `57.7735`), and MPRR has no terrain Z. Neither
is usable at 0.1 yd; Q20 stays `Partially answered`. Receipt `phase-2w-msur-terrain-height-source-2026-12-07.md`; driver stub
`research-drive-Q20-2026-12-07.md`. Build 0 errors; 9/9 focused tests. No runtime/visual proof.

## 2026-12-07 — Q18 stretched-surface vertical-extent probe + third live driver run (Spec 279)

Implemented the probe the driver emitted (`Pm4StretchedSurfaceVerticalExtentProbe` +
`pm4 q18-what-sets-the-vertical-extent-of-stretched-0`), registered it, and ran
`pm4 research drive --max-iterations 5 --stop-on-failure` live: Q18 ran (exit 0), receipt stub written,
manifest `probed=true`, committed (`6f0b32a5`), then the driver hit Q20 (no probe) and emitted its spec.
**Neither named rival explains the vertex Z:** on 100,920 stretched `_0x1c == 0` surfaces (352,219
vertices), ground (MCVT) median residual `42.10` yd / within-0.1 rate `0.0009`; water (MH2O) median
`18.82` yd / within-0.1 rate `0.0055`. Water is the better rival but both are far above tolerance, so
the result supports the "other vertical extent source" rival. Controls separate (shuffled ground
`+65.18`, shuffled water `+82.42`, wrong-tile `+5.72`/`+9.14`); missing companion does not crash. Q18
stays `Partially answered`. Receipt `phase-2v-stretched-surface-vertical-extent-2026-12-07.md`; driver
stub `research-drive-Q18-2026-12-07.md`. Build 0 errors; 10/10 focused tests. No runtime/visual proof.

## 2026-12-07 — Q09 MSPV/MSPI path-kind probe + second live driver run (Spec 279)

Implemented the probe the driver emitted (`Pm4MspvMspiPathKindProbe` + `pm4 q09-mspv-mspi-path-kinds`),
registered it, and ran `pm4 research drive --max-iterations 5 --stop-on-failure` live: Q09 ran (exit 0),
receipt stub written, manifest `probed=true`, committed (`846fb561`), then the driver hit Q18 (no probe)
and emitted its spec. **Verticality confirmed** (99.98–100% vertical wall quads); **portal-centre rival
reproduced exactly** (`447,759/824,318 = 0.5432`, complement `0.4568`); strict bottom-on-source/
top-on-target contact **not supported** (`0.0001` for 4-index) but secondary any-edge metrics show ~half
the quads touch both boundaries. Drops/jumps/portals/traversability roles remain unlabeled, so Q09 stays
`Partially answered`. Controls: positive `0.5432` pass, shuffled `0.0000` pass, wrong-target `0.0000`
pass. Receipt `phase-2u-mspv-mspi-path-kinds-2026-12-07.md`; driver stub
`research-drive-Q09-2026-12-07.md`. Build 0 errors; 11/11 focused tests. No runtime/visual proof.

## 2026-12-07 — Q07 MSLK flag-bit probe + first live driver run (Spec 279)

Implemented the probe the driver emitted (`Pm4MslkFlagBitProbe` + `pm4 q07-remaining-mslk-0x00-bits`),
registered it, and ran `pm4 research drive --max-iterations 1` live: Q07 ran (exit 0), a receipt stub
was written, the manifest `probed` flag set, and the driver committed (`f6841725`). **Geometry rivals
resolved:** flag `0x01` fully shared edge (`669,956/669,956 = 1.0000` on-target and collinear, zero
separation), flag `0x04` non-collinear (`0.27%` collinear), bit `0x08` higher target (`95.92%` higher,
mean `+1.08` yd). Flag `0x02` partly supported (`54.25%` collinear vs `0.27%` for `0x04`). Bit `0x10`
locality untested, so Q07 stays `Partially answered`. Positive control `673,910/673,910 = 1.0000`;
shuffled-label separation `0.3445` (absolute `<0.50` arm not met because the corpus base rate is
`65.56%`). Receipt `phase-2t-mslk-flag-bits-2026-12-07.md`; driver stub
`research-drive-Q07-2026-12-07.md`. Build 0 errors; 9/9 focused tests. No runtime/visual proof.

## 2026-12-07 — Research driver + probe-spec emitter (Spec 279)

New `pm4 research drive` and `pm4 research spec` orchestration layer (`Pm4ResearchDriveSupport.cs`).
`drive` loops `next` -> run the registered probe -> write a §9.2 receipt stub -> set the manifest
`probed` flag -> optional git commit, with `--max-iterations`, `--stop-on-failure`, `--dry-run`,
`--no-commit`; if the next question has no probe it emits a structured `probe-spec.json` and stops.
`spec` emits that JSON (question, rivals, controls, expected output, suggested probe name,
ready-to-paste manifest registration). The harness stays report/recommend-only; the driver never
promotes a status. Real dry-run: `[1] Q07 emit-spec` (Q07 has no registered probe). Build 0 errors;
10/10 ResearchDrive tests + 10/10 ResearchHarness tests. Receipt `research-driver-receipt-2026-12-07.md`.
**Still hand-guided:** implementing a probe for a question that has none, reading the numbers and
authoring the real disposition, promoting a status, and all operator-owned proof.

## 2026-12-07 — Stage-1 cut-remainder refinement (Spec 279 phase-2s)

Follow-up to phase-2r. Added two guards to the cut branch: two-way area ratio `min/max >= 0.1` and
boundary contact (a reconstructed corner within 0.05 yd of the PM4 ring boundary). **The cut bucket
was inflated:** 6,917 (24.61%) splits into **718 genuine cut remainders (2.55%)** and **6,199
containment artifacts (22.06%)**. Two-way guard fails 4,577/6,917 (66.2%), boundary guard fails 5,496
(79.5%); only 718 (10.4%) pass both. Over-merge, under-merge, stage-2 and unclassified are unchanged,
so the attributed total stays 12,043 (42.85%). Cut separation improves 2.13× → 5.30×; containment
artifact is only 1.99× (weak residual). Receipt `phase-2s-stage1-cut-refinement-2026-12-07.md`. Build
0 errors; 61/61 focused tests. No runtime/visual proof.

## 2026-12-07 — Stage-1 matched-pair shape audit (Spec 279 phase-2q)

Follow-up to phase-2p. New `Pm4Stage1ShapeAudit.cs` classifies the 28,105 non-matching exact-rule
rings by nearest-centroid pairing: **over-merge 3,998 (14.23%)**, **under-merge 3,087 (10.98%)**,
**cut remainder 266 (0.95%)**, **stage-2 alteration 2,516 (8.95%)**, **unclassified 18,238
(64.89%)**. All four attributed classes separate from the shuffled control (real/shuffled
2.80×/2.35×/36.6×/15.3×); matching control is 0 in every non-match bucket. **Over-merge is the
largest attributed cause; cut remainder is negligible.** The dominant outcome is unclassified, so the
classifier does not close the gap. Receipt `phase-2q-stage1-shape-audit-2026-12-07.md`. Build 0
errors; 47/47 focused tests. No runtime/visual proof.

## 2026-12-07 — Stage-1 exact face rule + transform fit (Spec 279 phase-2p)

Follow-up to phase-2o. Implemented Titi's exact collidable predicate `0x08 OR (0x20 AND NOT 0x04)`
plus the separate walkable filter (unit normal z ≥ 0.6), and added a per-model translation/yaw fit.
**The exact rule is a real correction:** 60,904 faces (current 290,331; phase-2o authority 12,314),
30,934 rings vs 34,453 PM4 (0.90×), near-match `2,829/30,934 = 0.0915` (5.3× the current 0.0173),
histograms aligned (sub-0.01 yd² fragments 11,910 → 109). **The transform is ruled out as a per-model
translation:** offset spread 37.96 yd (not constant) and applying the fitted translation drops near
matches 2,829 → 0; a yaw fit also gives 0. Remaining gap is shape/selection (merge/cut/stage-2), not a
rigid transform. New `Pm4Stage1ReconstructionWmoSource.cs` keeps the probe at 1,662 lines. Receipt
`phase-2p-stage1-face-rule-transform-2026-12-07.md`. Build 0 errors; 38/38 focused tests. No
runtime/visual proof.

## 2026-12-07 — Stage-1 controlled fixture: cut vs transform vs face rule (Spec 279 phase-2o)

Follow-up to phase-2n. Added `--no-cut`/`--cut none`, `--single-placement`, `--face-rule
current|authority`, a single-placement MODF filter, corner/area histograms, centroid offset, a
model→placement→model round-trip residual and a current-vs-authority transform delta. New
`Pm4Stage1ReconstructionDiagnostics.cs` keeps the probe at 1,964 lines. **92 single-placement
models** (≥5 floor). Cut ON vs OFF: near `2,243/129,841 = 0.0173` vs `2,857/154,603 = 0.0185`
(+0.12 pp), exact `0.0099` vs `0.0109`, centroid offset `11.45` vs `10.58` yd — **the cut is not the
primary cause**. Constants audit: current face rule selects `290,331` faces vs authority `12,314`
(23.6×); current-vs-authority transform max delta `139.85` yd; round-trip residual `0.0033` yd.
Authority-rule arm: near `177/6,218 = 0.0285`, but only 6,218 rings vs 34,453 PM4 rings (under-selects).
Evidence points to **(a) the transform plus the source-face rule**, not (b) the cut; stage-2 is not
needed to explain the gap. Receipt `phase-2o-stage1-controlled-fixture-2026-12-07.md`. Build 0 errors;
33/33 focused tests. No runtime/visual proof.

## 2026-12-07 — Stage-1 performance + ring-identity fix (Spec 279 phase-2n)

Follow-up to phase-2m. `Pm4Stage1ReconstructionProbe` now uses an adjacency-indexed merge
(edge→polygon map keyed by welded directed endpoints; `MergeLegacy` retained as the equivalence
oracle), a spatially indexed cut (cutter data computed once, uniform XY grid, scratch buffers;
`CutLegacy` retained), a canonical ring key + canonical matcher, and a centroid-cell ring index.
Self-match short-circuits true; degenerate/duplicate-corner rings are excluded from the primary
denominator and reported as `degenerate-rings`. New `Pm4Stage1ReconstructionIndexes.cs` holds
`VertexWelder`/`CutterGrid`/`RingMatchIndex` so the probe stays at 1,817 lines. **Uncapped run now
completes in 266.8 s** (phase 2M: >26 min, did not finish): 1,059,943 triangles in, 505,990 rings
out, 70,184 degenerate excluded, denominator 435,806; near `4,288/435,806 = 0.0098`, exact
`2,908/435,806 = 0.0067`, baseline `1,862/435,806 = 0.0043`, shuffled `0`, **positive-self
`435,806/435,806 = 1.0000` (fixed)**. Diagnostics: `merge-pair-checks=2,096,536`,
`cutter-tests=60,677,688`, `match-comparisons=9,058`. Claim still `partially-answered` (0.98% is
~2.3× baseline, far below 0.5). Receipt `phase-2n-stage1-performance-2026-12-07.md`. Build 0 errors;
26/26 focused tests. No runtime/visual proof.

## 2026-12-07 — Direct stage-1 reconstruction probe (Spec 279 phase-2l/2m)

Built `inspect pm4 stage1-reconstruct`: reads WMO MOPY/MOVI/MOVT source triangles, applies Titi's
directed merge + own-floor cut + step-group removal in model coordinates, compares reconstructed
rings to PM4 model-space rings. Phase 2L hit a coverage blocker (0/251 models had loose WMO source;
the client stores WMOs inside MPQs). Phase 2M added an MPQ-backed source resolver via the existing
`MpqArchiveCatalog` (delegate adapter so PM4 does not reference IO) and fixed two probe-local reader
bugs (chunk data offset off-by-8; byte-reversed chunk tags `REVM`/`PGOM`/...). **Coverage resolved:
251/251 models via MPQ; claim not established.** Bounded-sample run (`--max-triangles-per-group 150`,
848 groups truncated): 142,010 triangles in, 78,139 rings out; near-match `737/78,139 = 0.0094` vs
unmerged baseline `379/78,139 = 0.0049` and shuffled `0`; **positive-self control failed**
(`69,726/78,139 = 0.8923`), so the ring metric is not clean. Receipts
`phase-2l-stage1-reconstruction-2026-12-07.md` (blocker) and
`phase-2m-stage1-mpq-coverage-2026-12-07.md` (coverage + result). Build 0 errors; 20/20 focused
tests. No runtime/visual proof.

## 2026-12-07 — Titi upstream delta + stage-1 generator probe (Spec 279)

Operator-relayed Titi quotes reframed the research toward pre-M2/WMO mesh export optimization.
Re-fetched the authority doc: 42,112 bytes vs prior 101,885 (469 insertions / 1,050 deletions);
new `How the generator was built` section (L313–355) states a two-stage reconstruction — stage 1
per model in model coordinates (WMOs only, shared by every placement), stage 2 per placement in
float32 world coordinates. Delta receipt `titi-upstream-delta-2026-12-07.md`. Delegated a read-only
`Pm4GeneratorStageProbe` + `inspect pm4 generator-stage` CLI + 9 focused tests: inverse MODF transform
maps MSUR rings to model coordinates, grouped by resolved model, with self/different-model/shuffled
controls. **Partially answered**: real per-model signal `3,236/36,442 = 0.0888` vs 0/1,815
different-model and 0/22,335 shuffled; too low to confirm stage 1 as stated. 50.5% polygons
unmatched, 39% of matched rings ambiguous, 88 models excluded by caps; PM4 stores only post-stage-2
rings. Receipt `phase-2k-generator-stage-2026-12-07.md`; manifest row added (`rowId: null`);
register unchanged. Build 0 errors; 9/9 focused tests. No runtime/visual proof. An unrequested
About-box credit line added by the delegated slice was reverted.

## 2026-12-07 — Ground-effects perf regression fix (Spec 259)

Operator A/B: ground effects ON → sub-1 FPS, OFF → 60 FPS on `Azeroth.wdt` tile `34_24`. Ranked code
diagnosis: (1) per-instance `RenderInstance` GL churn — thousands of admitted instances at 120 yd /
density 1.0, ~10 GL state calls each plus `RenderGeosets`, not GPU instancing; (2) `GetMdx` forced
synchronous archive read + CPU decode + GL upload on the render thread for uncached detail-doodad
models, bypassing the Spec 275 off-thread worker and upload budget — the world scene itself uses
`TryGetLoadedMdx`; (3) per-frame dictionary/list allocations; (4) `SyncState()` negligible. Fixed in
`GroundEffectSceneService.cs` only: use the existing `IGpuInstancedModelRenderer` contract (same
pattern as `WmoDoodadController`, guarded by `SupportsGpuInstancedOpaque` with CPU fallback, fade
preserved via `QueueGpuInstance(matrix, fade)`); `TryGetLoadedMdx` + `QueueMdxLoad` instead of `GetMdx`;
persistent batch scratch cleared per frame. No density/distance/placement/fade/default change, no
instance cap, no `WorldScene`/`ViewerApp` member, no renderer/reader/tint/UI change. File 616 lines.
Build `dotnet build wow-viewer/WowViewer.slnx -c Debug` exit 0, 0 errors (555 pre-existing warnings).
Receipt `specs/259-ground-effects-and-wmo-detail-doodads/evidence/perf-regression-fix-2026-12-07.md`.
Runtime/FPS/visual proof operator-owned; A/B re-test steps in receipt.

## 2026-12-06 — Harness `next` fix + Q05 placement-Z probe (Spec 279)

Continued research work. Re-fetched upstream Titi PM4.md (byte-identical). Fixed a harness ranking flaw: `next` kept surfacing Q02 because it was Partially answered with an implemented probe; added a `probed` flag to manifest rows (Q02/Q10/Q11/Q12/Q19 marked true), ranked unprobed first at equal priority, added a focused test and README docs. `next` then recommended Q05 (`MSUR._0x1c` when it is not a placement Z). Delegated a read-only `Pm4MsurPlacementZProbe` + `inspect pm4 msur-placement-z` CLI + 6 focused tests. Corpus premise correction: PM4 names are zero-padded while ADT names are not; a first run resolving 0 ADTs was discarded, corrected run resolves 263 companion ADTs / 64,388 placement rows. **Partially answered**: placement Z strongly supported (`1052/1066 = 0.9869` bit-exact placement-object arm vs external `1057/1061 = 0.9962` not exactly reproduced; `920/993 = 0.9265` grouped; shuffled control `1/993 = 0.0010`, 50× MAE increase); scaled counterexample unchanged, equal-elevation `453/509 = 0.8900`; bit-0x04 class-20/21 liquid-height reading supported on a small population (0/2 placement matches, 6/10 near named heights). Build-drift rival untested (operator-owned); 56 residuals unclassified; no MLIQ/MH2O bytes read. Receipt `phase-2j-msur-placement-z-2026-12-06.md`; T030D added; register Q05 + reference §7 Q05 + manifest updated; harness dispatch extended. Build 0 errors; 6/6 focused tests. No runtime/visual proof claimed.

## 2026-12-06 — Research program run + Q02 stored-vs-computed follow-up (Spec 279)

Operator said "run the research program". Ran all four harness commands: `status` 0 drift; `validate` 37 receipts / 0 hard errors / 166 soft warnings; `run` 10 passed / 0 failed / 32 skipped; `next` → Q02 stored-vs-computed rectangle discrimination. Re-fetched upstream Titi PM4.md at task start (byte-identical). Delegated the Q02 follow-up: new read-only `Pm4MshdRectangleOriginProbe` + `inspect pm4 mshd-rectangle-origin` CLI + 8 focused tests. First run resolved 0 companion ADTs because development ADTs use reversed fourCC tags and no MHDR; corrected reader resolves 218 ADTs. **Partially answered, leaning COMPUTED**: STORED refuted in three tested forms (tile-alignment `100/254=0.3937`, discrete endpoints `72` distinct over `127`, same-`b` constancy `2/6=0.3333`); COMPUTED supported for MSVT/MSCN/ADT-MODF (`r=0.9776/0.9776/0.8471`, wrong-group MAE separation 3.3–13×, shuffled-label 1.8–5×, `223/242=0.9215` margins within one tile span, median `+28.53 yd` reproducing upstream `+28 yd`). Three cross-axis correlations reconciled as group-level shared-geometry effects (each collapses under wrong-group). Exact origin still U; 19 margin outliers and 2 geometry sources inconclusive; no byte-level rectangle object located. Receipt `phase-2i-mshd-rectangle-origin-2026-12-06.md`; T030C added; register Q02 + reference §7 Q21 + manifest updated; harness dispatch extended to run the new probe. Build 0 errors; 8/8 focused tests. No runtime/visual proof claimed.

## 2026-12-06 — PM4 research harness + Q11 drift fix (Spec 279)

Operator asked for an automatic testing harness to dig through PM4 further. Built `inspect pm4 research status|validate|run|next` over a 37-row manifest (`specs/279-decode-pm4-format/evidence/research-manifest.json`, seed 20261206, 10 registered probes). Report/recommend-only by design: no hypothesis generation, no status auto-promotion, no operator-blocked resolution, no runtime/visual proof. First `status` run found real drift: Q11 register row said Partially answered while `phase-2e-mprl-0x14-2026-12-06.md:75` disposition is Resolved; register + manifest synced to Resolved, counts now Resolved 4 / Refuted 3 / Partially answered 16 / Open 11 / Operator-blocked 3. Added a `kind` field (20 format-question, 17 task) so `next` recommends a concrete format question (Q02) instead of a High-priority bookkeeping task (T024). `run` 10 passed / 0 failed / 32 skipped; `validate` 37 receipts / 0 hard errors / 166 soft warnings; `next` Q02. Build 0 errors; 9/9 harness tests. Receipt `research-harness-receipt-2026-12-06.md`; README `research-harness-README.md`. Committed Q02/Q19 findings earlier as `803fa453`.

## 2026-12-06 — Q19 MSLK adjacency-component probe (Spec 279)

Rank-3 test, the only Q-row previously Open. Re-fetched upstream Titi PM4.md at task start: byte-identical to the earlier fetch, no new delta. Delegated a read-only `Pm4MslkAdjacencyComponentProbe` + `inspect pm4 mslk-adjacency` CLI + 6 focused tests. Six explicit adjacency-component metrics defined (target-presence, C_all tautology, C_flag1, C_reciprocal, C_strictCrossTile, polygon-unlinked) with union-find over 518,092 surfaces and 1,273,335 MSLK records. **34.4% claim Refuted** under all six metrics (closest C_flag1 0.4383, 9.43 pp away; all `match=False` at ±0.005); upstream L1087 retracts it. Plausible origin located as per-tile polygon-level unlinked share (corpus 48,348/518,092 = 9.33%, 6/276 tiles ≥34.4%, max 20/21 = 95.24%, matching upstream L899–901). One-way 1,417 = 1,114 absent-target + 301 metric-definition + 2 genuine asymmetry. Positive controls 0.9793/1.0000; negatives 0.0000 absent-target, 0.0090 shuffled, 0.1274 random pairs (relative criterion; absolute <0.10 missed, retained as limitation). Receipt `phase-2h-mslk-adjacency-component-2026-12-06.md`; T032A added; register Q19 + reference §7 Q19 updated; register now 0 Open Q-rows (11 Open across all 37 rows). Build 0 errors; 6/6 focused tests (independently re-verified). No runtime/visual proof claimed.

## 2026-12-06 — Titi upstream check + Q02 MSHD rectangle probe (Spec 279)

Fetched current Titi PM4.md (101,885 bytes) vs local snapshot (19,889): 942 insertions / 82 deletions; new "Community update of 2026-12 (parp-tools d0d86151, spec 304)" section, expanded generation recipe, 16 open questions and an operator WowEdit walkthrough. Delta receipt `specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-06.md`; corrected an `a`/`c` paraphrase in it after the probe found the fetched authority L499 has `a=209` constant and the varying series in `c`. Delegated the rank-2 Q02 test: new read-only `Pm4MshdRectangleProbe` + `inspect pm4 mshd-rectangle` CLI + 10 focused tests. All three documented positive groups reproduce bit-exactly; fit `340/377=0.9019` MAE 17.60 vs shuffled-group `510/692=0.7370` MAE 65.48 and random-rectangle `327/657=0.4977` MAE 111.63; `b=1` arm 140/140 zero-surface tiles; MSVT-span arm `r=0.7242`/`0.7298` (n=309); rival (c) Mdbh-count refuted under that metric (`|r|<0.03`, nonzero in 1/502 files). Disposition **Partially answered** — rectangle description supported, rival (b) clamped geometry spans not excluded, 55/227 groups non-contiguous, exact origin U. Receipt `phase-2g-mshd-rectangle-2026-12-06.md`; T030B added; register Q02 + reference §7 Q21 updated. Build 0 errors; 10/10 focused tests (independently re-verified). No runtime/visual proof claimed.

## 2026-12-06 — M2 footprint axis-convention fix (Spec 279 phase-2f)

The phase-2f probe's axis discrepancy was resolved: Titi's MPRR cell axes (cell x along world −Y, cell y along world −X, cell (0,0) at the tile's largest-world corner) require grid x from the placement's Y — `PlacementAlignmentService.ProjectFootprintCells` and the probe's WMO projection had the swap. Fixed both and added a convention-pinning test (`ProjectFootprintCellsFollowsMprrAxisConvention`). Probe re-run on the same 10 tiles: micro recall 0.6191 (pre-fix as-is 0.2862; equals the pre-fix transposed diagnostic exactly), precision 0.2264, walkable-in-footprint 0.1942 vs 0.2220 shuffled-placement control; 7/10 tiles recall > 0.6. Disposition: SUPPORTED as a coarse placement/scale constraint signal; Q16 unchanged. Receipt correction section, Spec 305 US3 amendment and reference §7 follow-up updated. Build 0 errors; PM4 tests 236/236; Core footprint tests 5/5.

## 2026-12-06 — PM4 core integration (Titi naming)

Operator directed new knowledge into code with Titi's names. Renamed `Pm4MprlEntry` fields to `TileId`/`TouchedMsurIndex`/`PolygonEdgeIndex`/`InteriorMarker` (24-byte layout unchanged) across all call sites; added Titi-named `MprrLeaf`/`MprrInnerNode`, `Leaves`, `InnerNodes`, `LeafSizeHistogram`, `MaxDepth`, `LeafAt(x,y)` to `MprrTerrainGrid` additively; corrected stale Unk14 semantics in research analyzers. 15 focused tests pass, full PM4 suite 236/236, build 0 errors. No rendering change; visual proof operator-owned.

## 2026-12-06 — PM4 coverage-gap program

Read-only register of 37 questions (`specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md`): 3 Resolved, 2 Refuted, 17 Partial, 12 Open, 3 operator-blocked; SC-005 full-comprehension claim withheld. Rank-1 test Q11 resolved `MPRL._0x14` as polygon edge ordinal with `−1`/`0x3FFF` interior sentinel (88.10% vs 26.16% shuffled; 2,406/2,406 interior markers; rivals at chance) — receipt `phase-2e-mprl-0x14-2026-12-06.md`, new read-only `inspect pm4 mprl-0x14` probe, build 0 errors. Rewrote `docs/research/pm4-format-reference.md` §2/§3.12/§4.2/§4.7/§4.13/§7/§9 to lead with the verified 16-byte MPRR quadtree; refuted 4-byte framing retained as history. No runtime/visual proof claimed.

## 2026-12-06 — PM4 Terrain overlay X-Ray fix

Operator reported the PM4 Terrain overlay looked x-ray-like. `Pm4TerrainOverlayRenderer` had ignored the `xRay` flag since Spec 305 A1 (depth test always disabled). Restored `xRay` gating with polygon offset (-1,-1) for the non-X-Ray path; A1's low alpha retained. `dotnet build wow-viewer/WowViewer.slnx -c Debug` exit 0, 0 errors. Live visual confirmation operator-owned (§9.2).

## 2026-12-06 — Documentation reality pass

Audited 36 docs against current code/specs/receipts; 25 findings (14 High / 9 Med / 2 Low) registered in `docs/audits/2026-12-06-doc-reality-audit.md`. Remediated 8 `docs/wowdev-wiki/` claims (WL* consolidation, weld/unweld shipped, PM4 viewer gaps, class 0x04/0x14/0x15, extra-steep), 4 UI-control counts (194→198), refuted MPRR 4-byte framing in `docs/architecture/pm4-chunk-semantics.md`, and stale status headers in Specs 286/304. Historical release snapshots left intact. Doc-only; no runtime proof claimed.

## 2026-12-05 — Spec 279 T022 MPRR adaptive quadtree

Added read-only `inspect pm4 mprr-leaf-shape` probe; measured four fixtures: variable-size square leaves (1..32), 256-root quadtree forest with depth↔size mapping, exact 512x512 partition (262,144 cells, 0 gaps/overlaps). On 14_50, small-leaf steep fraction 0.1325 vs large 0.0023 (57.98x; shuffled control −0.0001); 13_28 flat control; no companion ADT for 33_38/42_49. Build 0 errors. Receipt: `specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md`. No runtime/visual proof claimed.

## 2026-12-05 — Harness consolidation

Rewrote root `AGENTS.md` as a lean router with OpenRouter DeepSeek sub-agent defaults; added detail docs under `docs/agent/`; archived 31 completed specs; adopted weekly reconciliation. No runtime proof claimed.

## 2026-12-05 — Spec 305 A3 / A2 fixes

Titi-derived MPRL contact refinement (±1.6 yd) re-exported `a2-output/`; 6/6 focused tests. Fixed A2 chunk positions (256/256 match donor within 0.01 yd) and chunk seams (2 seam regressions, 2,160 seams each). Receipts: `amendment-a3-receipt.md`, `amendment-a2-chunk-position-fix.md`, `amendment-a2-seam-fix.md`.

## 2026-12-05 — Spec 305 A2 / A1 / US1–US3

PM4 → LK ADT/WDT/WDL folder exporter (4 real tiles, 2 patched/2 inferred); translucent overlay + deterministic MPRR refiner; source/topology, field hypotheses and M2 footprint services with real fixtures. Focused tests 11/11, 3/3, 4/4; builds 0 errors. Receipts in `specs/305-pm4-investigation-regeneration/evidence/`.

## 2026-12-05 — Spec 304 Phase 4E / 4D / 4C follow-ups

Independent PM4 Terrain load/draw pass (37,120 ADT vertex heights matched); Scene Maintenance hitch moved to load worker (2.21 ms publish); memory-leak and terrain-path regressions fixed; WL* world-alignment regression fixed; MPRR terrain reconstruction + complete ADT export (280/280 tiles). Builds 0 errors; focused suites pass. T073 live proof still owed. Receipts in `specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/`.

## 2026-12-05 — Spec 304 Phases 0–3

Read-only PM4/WL* forensic probes (616 PM4, 70 WL*); gate MET (M2 containment 98.37%/100%, W1 100% vs 5.77% shuffled). Phase 1: `MprrBlock16` quadtree parser, canonical `WlFileDocument`, byte-exact `WlFileWriter` (70/70), LIT v2 fixes. Phase 2: PD4 routing, MSLK/MPRL joins, wall geometry isolation. Phase 3: WoW-aligned WL*, weld/unweld editor, 51/60 ADT overlap. Receipts in the spec's `evidence/`.

## 2026-12-04 — Documentation sync

Rewrote `docs/wowdev-wiki/` drafts with wowdev.wiki citations and standalone rendering pipelines; synced READMEs, CLI docs, USERGUIDE and `specs/STATUS.md` to v0.7.1.

## 2026-11-30 — v0.7.1 hotfix

Fixed standalone startup `STATUS_STACK_OVERFLOW` in `SqlSpawnStreamingService` ↔ `EnsureDatasetRootConfigured` recursion; 11/11 regression tests; isolated-directory launch verified; release published.

## 2026-11-28 — Spec 275 CASC/streaming

Two-lane prefetch, in-flight read coalescing, O(1) MAID continent resolution, off-thread M2/WMO decode and shared DXT WMO materials. 27/27 focused tests; receipt in spec evidence.

## 2026-11-27 — v0.7.0 UI refactor + Spec 286 U3/U4

Action-rail/workspace routing restored; `Esc`/`I`/`P` fixes; contextual selection header and shared category palette; gossip/quest flavor restored; UI reference 194/194. Receipt in `specs/286-view-controls-userguide/evidence/`.

## 2026-11-05 to 2026-11-09 — Specs 292–303

PM4 shape library, pairing harvester, telemetry/GLB export, map-wide propagation, whole-object assembly, cross-tile MSCN/MSPV stitching, semantic colors and null-safety fix. All complete with receipts; specs archived 2026-12-05.
