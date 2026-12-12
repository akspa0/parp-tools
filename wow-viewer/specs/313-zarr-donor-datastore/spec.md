# Spec 313 — TensorStore/Zarr v3 donor cell replay

**2026-12-11 · Planned · Implementation pending.** [Plan](plan.md) · [Tasks](tasks.md) · [Reference run](../311-epic-donor-map-corpus-regeneration/evidence/donor-pipelines-2026-12-11.md)

**Match a WDL cell anywhere in the donor client. Copy its corresponding MCNK mesh to the independently located target cell.** ADT boundaries describe file storage. Neighboring target cells can come from different donor ADTs, maps or orientations. The performance goal is to reuse the published donor data across runs while producing the same terrain and decisions as the measured C# replay.

This replaces the [initial design](archive/2026-12-11-before-cell-replay/spec.md) for implementation. The earlier six-map sample, one winner per target ADT, /8 scaling, region-first filtering, and mixed-base comparison cannot establish success here. The broader signal, search and mixed-base requirements remain separate follow-ups.

## User scenarios and testing

### US1 · P1 · Build once from the complete donor client

The operator selects a client build. Account for every map and root ADT, including maps without native WDL. Retain the independent target source. Reopening an unchanged revision must require no reharvest. An interrupted refresh leaves the last complete revision usable.

**Test** a changed ADT, a changed WDL, a removed tile, an empty map and a missing native grid. Each discrepancy must be traceable to the source. Missing coverage must never be presented as a complete replay.

### US2 · P1 · Find the same donor cells without scanning source files

An operator replays the original development WDL with donor archives inaccessible. Search every eligible location and orientation. Keep flat, absent, ambiguous and conflicting cells distinguishable. A match on a shared map name, coordinate, region or embedding alone has no authority to copy terrain.

**Test** a target across an ADT seam, two identical locations on different maps and a symmetric cell. An exact match must have one location and one orientation. Query results must survive a cold process restart.

### US4 · P1 · Reconstruct and inspect the resulting terrain

Generate the low-resolution target from original samples before donor transfer. Leave ghosts in separate inspection folders. Preview only supported mesh copies and retain evidence for every decision. Operator review precedes any application to a production map.

**Test** PVPZone01 tile 32_31 chunk (15,0) and tile 33_31 chunk (0,0) must reach development 36_20 chunks (8,0) and (9,0). All 290 heights must match the source within 0.0001 yd and differ from the low-resolution frame. Repeat with a rotated fixture and a shared-edge conflict.

### US3 · P2 · Explore unresolved patterns later

Retain AreaID, flags, liquid, normals, region metadata and embeddinggemma-2 search for follow-up work. Preserve the prior self-retrieval requirement of 100 patterns and under one second per query. Suggestions cannot suppress an exact match, break an ambiguity or authorize a write. Original terrain transfer comes before Spec 314 refinement.

## Requirements

- **FR01** Use TensorStore's Zarr v3 driver for the published read and write path. The active consumer is the original WDL cell replay. Include source and revision identity in every report.
- **FR02** Preserve all root ADT addresses, native WDL samples, mesh vertices and source digests. Distinguish native WDL from ADT-derived diagnostic grids. Keep mesh data available for donors without WDL and report the gap explicitly.
- **FR03** Read only the untouched original development WDL as target evidence. Preserve all 545 signed samples per grid in yards for this build. Index all five heights per cell under eight orientations with exact multiplicity across the full client. Never use a tile winner or a same-position join between maps.
- **FR04** Preserve the reference transform direction, conflict handling, shared edges, regenerated normals, WDT and WDL. Keep main, ghost WDL, and prior portal exports distinct. No production replacement or automatic acceptance.
- **FR05** Report ingest, index publication, matching, mesh fetch, changed geometry, output validation and acceptance separately. A cache miss or partial store must be explicit. Never silently fall back to a raw scan during a timed replay.
- **FR06** Protect the existing reader and writer boundaries. The operator owns client harvests, model work, long runs and live appearance checks.

## Success criteria

1. Reproduce the [full baseline](contracts/verify.md), including the target and donor population, every cell outcome and the crossing above. Verify actual output heights, independent of file counts.
2. On an unchanged revision, rewrite at most 1% of signal bytes and decode no unchanged meshes. On replay, perform zero donor MPQ, loose ADT or raw donor WDL reads. Record first publication cost separately.
3. Demonstrate lower median end-to-end warm replay time **and** lower median match plus mesh-fetch time than the current direct C# path on the same machine, inputs and output obligations. Publish absolute times, ratios, cold costs and repeat count. No speed claim until both pass.
4. Reproduce deterministic payloads after restart and prove the previous revision survives interruption. No stale binding, mixed revision or changed ghost membership may pass unnoticed.

## Assumptions and scope

The 8303 corpus is the first parity fixture. Other builds require their own unit and source evidence. A unique five-height match is a candidate for inspection, not proof of historical origin. The backend may change storage and scheduling only. Material, placement, liquid transfer, learned refinement, final artwork and live acceptance remain outside this slice.
