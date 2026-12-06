# Progress — wow-viewer

Newest first, one compact entry per phase. Older detail:
[`archive/2026-12-05-pre-harness-consolidation-progress.md`](archive/2026-12-05-pre-harness-consolidation-progress.md)
and earlier dated files in `archive/`.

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
