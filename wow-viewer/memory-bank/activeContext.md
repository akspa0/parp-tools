# Active Context — wow-viewer

**Updated 2026-12-05.** Registry: [`specs/STATUS.md`](../specs/STATUS.md). Release: `v0.7.1`.
Full pre-consolidation detail: [`archive/2026-12-05-pre-harness-consolidation-active-context.md`](archive/2026-12-05-pre-harness-consolidation-active-context.md).

## Live lanes

- **Spec 305 — PM4 investigation / terrain regeneration.** US1–US3 complete (T001–T026). Amendment A1: translucent PM4 overlay, deterministic MPRR refiner baseline, steep↔shadow hypothesis. A2: `Pm4TerrainFolderExporter` regenerates LK ADT/WDT/WDL folders; real run exported 4 tiles (2 patched, 2 inferred), including `33_38`/`42_49` absent from the source WDT. A3: Titi-derived MPRL contact refinement (±1.6 yd step residual). **Open:** US4–US5, trained refiner, A1.3 steep↔shadow probe re-pointed at the regenerated WDT. Receipts in `specs/305-pm4-investigation-regeneration/evidence/`.
- **Spec 304 — PM4/WL*/LIT forensics.** Phases 0–3, 4D and 4E source work landed. **Open:** T073 live visual proof, Phase 4 LIT rendering (T032–T040), Phase 4C weak-signal UI (T059–T060). REA/Ghidra T044–T053 **deferred by operator**.
- **Spec 275 — asset streaming.** Phases 0/1/3/4/5 + CASC-2 landed. **Open:** Phase 2 MPQ lookahead, operator flight captures T020/T027.
- **Spec 279 — PM4 format comprehension.** T022 closed by a read-only MPRR leaf-shape probe: leaves are variable-size power-of-two squares (1..32) in a 256-root quadtree forest; all four fixtures partition 512x512 exactly once; small leaves correlate with steep donor normals on 14_50 (57.98x, shuffled control −0.0001). Receipt: `specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md`. No production rendering change; T021/T023/T024 remain open.
- **Documentation reality pass (2026-12-06).** Audit at `docs/audits/2026-12-06-doc-reality-audit.md`: 25 findings (14 High / 9 Med / 2 Low) across 36 docs. Remediated: 8 `docs/wowdev-wiki/` claims, 4 UI-control counts (194→198), refuted MPRR 4-byte framing in `docs/architecture/pm4-chunk-semantics.md`, and stale status headers in Specs 286/304. Historical release snapshots (194 controls) left intact. No code/tasks/memory-bank changes beyond this handoff.
- **PM4 Terrain overlay X-Ray fix (2026-12-06).** Operator reported the overlay looks x-ray-like. `Pm4TerrainOverlayRenderer` ignored the `xRay` flag (A1 regression) and always disabled depth test. Restored `xRay` gating: X-Ray off → depth test + polygon offset (-1,-1) so the overlay sits on the surface; X-Ray on → draw on top. A1's low alpha retained. Build 0 errors; **live visual confirmation operator-owned**.
- **PM4 coverage-gap program (2026-12-06).** Register `specs/279-decode-pm4-format/evidence/coverage-gap-register-2026-12-06.md`: 37 questions, 3 Resolved / 2 Refuted / 17 Partial / 12 Open / 3 operator-blocked; SC-005 full-comprehension claim explicitly withheld. Rank-1 test Q11 (`MPRL._0x14`) **Resolved**: polygon edge ordinal with `−1`/`0x3FFF` interior sentinel, 88.10% vs 26.16% shuffled, 2,406/2,406 interior markers; rivals refuted. Receipt `phase-2e-mprl-0x14-2026-12-06.md`. Reference §2/§3.12/§4.2/§4.7/§4.13/§7/§9 rewritten to lead with the verified 16-byte MPRR quadtree; refuted 4-byte framing retained as history. Next ranked tests: Q02 MSHD rectangle, Q19 adjacency-component metric.
- **PM4 core integration with Titi's naming (2026-12-06).** Operator directed that new knowledge enter code, not just docs, and that Titi's names win. `Pm4MprlEntry` fields renamed to Titi's `TileId`/`TouchedMsurIndex`/`PolygonEdgeIndex`/`InteriorMarker` (byte layout unchanged); `MprrTerrainGrid` now exposes Titi-named `MprrLeaf`/`MprrInnerNode`, `Leaves`, `InnerNodes`, `LeafSizeHistogram`, `MaxDepth`, `LeafAt(x,y)` while preserving all existing behavior. 15 focused tests pass; full PM4 suite 236/236; build 0 errors. Naming authority: Titi's PM4.md URL. No rendering change; visual proof operator-owned.
- **M2 footprint axis-convention fix (2026-12-06, Spec 279 phase-2f).** `PlacementAlignmentService.ProjectFootprintCells` had grid X/Y swapped relative to Titi's MPRR cell axes (cell x along world −Y, cell y along world −X); fixed (grid x from placement Y), the probe's WMO projection aligned to the same convention, and a convention-pinning test added. Probe re-run on the same 10 tiles: micro recall 0.6191 vs 0.1035 shuffled-placement / 0.2956 shuffled-label controls; walkable-in-footprint 0.1942 vs 0.2220. Disposition SUPPORTED as a placement/scale constraint signal; Q16 unchanged. Receipts: `phase-2f-m2-terrain-footprint-2026-12-06.md` correction section, Spec 305 US3 amendment, reference §7 follow-up.

## Next bounded action

Run Spec 304 **T073** on the rebuilt viewer: confirm PM4 Terrain at viewer tile `(50,14)` with PM4 Objects and debug bounds off, then X-Ray, both layer toggles and camera travel. Repeat the hitch route and capture `[Scene Maintenance]` substep timings if a stall recurs.

## Proof owner

Operator owns all live viewer smoke tests, screenshots, FPS/audio proof, release ZIP verification and tag pushes. Builds and unit tests are not runtime proof (§9.2).

## Gaps

- No live visual confirmation for PM4 Terrain, WL* weld editing or the v0.7.0 UI refactor.
- Release ZIP must be checked to contain `data/population/{0.5.3,3.3.5a}/dialogue_flavor.json`.
- Fully baked GLB tile sets through the export workbench need a separate §9.1 amendment.

## Constraints

Preserve working format readers and `AlphaWdtWriter`; keep core libraries UI-free and Alpha/Standard terrain adapters separate. No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines. `[x]` requires a full §9.2 receipt.

**Worktree note:** `.gitignore` and `imgui.ini` were dirty before this session — preserve, do not commit blindly. Spec 305 research/spec/receipt and `HybridTerrainHeightResolver.cs` also carry uncommitted operator work.
