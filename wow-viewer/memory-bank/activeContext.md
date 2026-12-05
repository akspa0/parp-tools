# Active Context — wow-viewer

**Updated 2026-12-05.** Registry: [`specs/STATUS.md`](../specs/STATUS.md). Release: `v0.7.1`.
Full pre-consolidation detail: [`archive/2026-12-05-pre-harness-consolidation-active-context.md`](archive/2026-12-05-pre-harness-consolidation-active-context.md).

## Live lanes

- **Spec 305 — PM4 investigation / terrain regeneration.** US1–US3 complete (T001–T026). Amendment A1: translucent PM4 overlay, deterministic MPRR refiner baseline, steep↔shadow hypothesis. A2: `Pm4TerrainFolderExporter` regenerates LK ADT/WDT/WDL folders; real run exported 4 tiles (2 patched, 2 inferred), including `33_38`/`42_49` absent from the source WDT. A3: Titi-derived MPRL contact refinement (±1.6 yd step residual). **Open:** US4–US5, trained refiner, A1.3 steep↔shadow probe re-pointed at the regenerated WDT. Receipts in `specs/305-pm4-investigation-regeneration/evidence/`.
- **Spec 304 — PM4/WL*/LIT forensics.** Phases 0–3, 4D and 4E source work landed. **Open:** T073 live visual proof, Phase 4 LIT rendering (T032–T040), Phase 4C weak-signal UI (T059–T060). REA/Ghidra T044–T053 **deferred by operator**.
- **Spec 275 — asset streaming.** Phases 0/1/3/4/5 + CASC-2 landed. **Open:** Phase 2 MPQ lookahead, operator flight captures T020/T027.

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
