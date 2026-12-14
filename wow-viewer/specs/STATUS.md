# Spec Status Router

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
`(512, 512) float32 0.0 1.0`. Next: T013b (`estimate --stage height` per-tile loop), then T014/T015.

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

`eng/Version.props` = `0.7.2` (release prepared 2026-12-07, awaiting operator tag/push; notes at
[`../docs/releases/v0.7.2.md`](../docs/releases/v0.7.2.md); CI publishes 4 viewer ZIPs + 4 ten-tool
CLI ZIPs). Previous stable: `v0.7.1` (2026-11-30), `v0.7.0` (2026-11-27).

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
