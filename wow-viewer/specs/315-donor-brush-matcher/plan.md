# Implementation Plan: 315 — Donor Brush / Prefab Terrain Matcher

**Branch**: `315-donor-brush-matcher` | **Date**: 2026-12-12 | **Spec**: [`spec.md`](spec.md)

**Input**: Feature specification from `/specs/315-donor-brush-matcher/spec.md` (operator directives
2026-12-12, verbatim fragments preserved in the Operator Intent Check).

## Summary

Extend the Epic 311 donor pipeline from identity-orientation, whole-cell matching to a
**transform-aware, scale-aware, brush-level matcher**. The existing per-tile 8-transform cell search
(`WdlCellMatcher`, 612 exact 17×17 matches at 0.90 in Spec 307) becomes the inner loop of a larger
C# pipeline that (1) matches WDL cells and ADT cell sections under all 8 D4 symmetries with a
per-match **Z-scale factor**, (2) groups adjacent matches that share one source region + transform
into **brush instances** spanning chunk/tile boundaries, (3) adds **MCAL/MCLY texture-layer
agreement** to the ranking, (4) fills unmatched blanks from the 0.5.3 zarr corpus through the Spec
313 C# datastore reads, and (5) runs a bounded, opt-in **fractal seed discovery** lane for regions
no donor covers. All donor signal reads go through C#; Python stays ML-only. Every transfer reuses
the review-gated writers fixed in the 2026-12-12 spike-terrain repair and is gated by `adt validate`
+ `adt mcvt-dump` (no inner-zero signature) + two-run SHA-256 determinism.

## Operator Intent Check

**Operator binding (2026-12-12, verbatim intent):**

- "all matches have to be handled on 90 degree rotations of all the terrain position verts …
  mirroring N/S, E/W, or any combination, sometimes splitting up a chunk into multiple rotated
  sections copied from a single existing section" — D4 coverage is per **section**, not per tile;
  fan-out (one source section → several rotated target sections) is a first-class case.
- "Sometimes the Z is scaled differently, too" — Z scale is a per-match property to detect, report
  and apply.
- "We need to literally sample the terrain cells, or else we won't get the right macro shapes" —
  cell-level sampling is the matching granularity; whole-tile matching is rejected (T014a already
  superseded it).
- "a lot of things are fractals, and if we can unwind the fractal patterns … we can re-create the
  fractals and regenerate the terrain via seed discovery" — fractal unwinding is a required lane,
  bounded and opt-in, never a silent fabrication.
- "use the 0.5.3 zarr dataset corpus to fill in the missing blanks" — corpus fill-in precedes
  synthetic generation.
- "maybe the MCAL/MCLY data plays a big role in choosing the right data from the donor tiles" —
  texture-layer signals join the ranking (operator-configurable weight).
- "the whole digital canvas is literally digital brush strokes … prefabs … pre-fabricated
  fractal-based mountains, 3D brushes" — brush instances are the durable artifact; the library is
  reusable across maps.
- "use speckit. don't miss out on all these proper ideas" — this plan/tasks pair is the speckit
  artifact set; every directive above appears as a tracked task.

**Post-design re-check:** all bindings hold — D4×section matching, Z scale, brush library,
MCAL/MCLY signals, zarr fill-in before fractal generation, C#-only data path. No intent drift.

## Technical Context

**Language/Version**: C# / .NET 10 (`WowViewer.Core.IO`, thin CLI in
`tools/inspect/WowViewer.Tool.Inspect`, tests in `WowViewer.Core.Tests`). Python only under
`data-harvester/` if the fractal lane needs ML inference (opt-in, later phase).

**Primary Dependencies** (all existing, reuse-not-fork):

- [`DonorHeight257Sampler`](../../src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs) —
  already implements the 8 D4 transforms (`TransformDensePoint`, `ApplyTransform`), the interleaved
  MCVT↔dense mapping and the sampling kernels. The matcher consumes it; no transform re-implementation.
- [`WdlCellMatcher`](../../src/core/WowViewer.Core.IO/Maps/WdlCellMatcher.cs) — existing 5-height
  (4 corners + center) cell index with 8-orientation search; extended, not replaced.
- [`WdlCellTransfer`](../../src/core/WowViewer.Core.IO/Maps/WdlCellTransfer.cs) +
  [`AdtTerrainWriter`](../../src/core/WowViewer.Core.IO/Maps/AdtTerrainWriter.cs) — the proven
  transfer path (0 defect signatures across 1,437 preview tiles, verified 2026-12-12).
- [`MuseumPm4MapMerger.PatchTileTerrainFromHeight257`](../../src/core/WowViewer.Core.IO/PM4Terrain/MuseumPm4MapMerger.cs)
  — byte-level MCVT/MCNR writer for lattice-based transfer (post spike-fix).
- Spec 313 datastore C# reader — donor signal reads (R7). **Blocking dependency**: 313's plan/tasks
  exist ([`../313-zarr-donor-datastore/plan.md`](../313-zarr-donor-datastore/plan.md)); until its C#
  reader lands, phases run against the file/MPQ resolvers already proven in T014/T014a and switch to
  the datastore behind a flag.
- `LkAdtReader` / `AdtTextureChunkReader` — MCAL/MCLY decoding for the texture-signal lane.

**Storage**: match ledger + brush library as JSON/Parquet under
`wow-viewer/output/exports/donor-brush-matcher/` (write containment per AGENTS §5). Ledger schema
is an extension of the T014a `cell-transfers.json` contract (same field names where they overlap).

**Gates** (every phase): `dotnet build` + focused `dotnet test`; transfer phases additionally run
`inspect adt validate` and `inspect adt mcvt-dump` (zero inner-zero signatures, zero non-finite) and
the two-run SHA-256 determinism check. Runtime/visual claims stay operator-owned (§9.2).

**Target Platform**: Windows 11 Pro workstation, local SSD, single operator.

## Phases

- **P0 — Proof harness on the known mirror pair (S1).** Bounded, no pipeline changes: index the
  Wetlands/Grim Batol region of the Azeroth-donor corpus and the Stonetalon region of Kalimdor;
  run the existing 8-transform cell search across the pair; produce a per-cell transform map that
  must come out dominantly `FlipX` (E/W mirror) with ≤1 yd WDL-anchor MAE. This validates the D4
  machinery on real data before anything is built on top. Receipt + transform histogram.
- **P1 — Z-scale-aware cell matching at corpus scale.** Extend `WdlCellMatcher` candidates with a
  Z-scale fit: for each (cell, transform) candidate, estimate scale from the anchor-height ratios
  (least squares over the 5 anchors, reject fits with residual > threshold); rank by scaled error.
  Run over the full corpus via the T014 inventory; emit the extended ledger (R1, R3). Baseline
  comparator: T014a's 17,711 unique main matches — S2 requires a measured increase with
  per-transform counts.
- **P2 — Section matching + fan-out.** Sub-cell sections (half- and quarter-cell windows over the
  257 lattice, same-parity vertices only) matched under D4 with the same Z-scale fit; detect one
  source section reused by several rotated target sections (fan-out groups) and record them (R2).
  Withhold ambiguous/flat sections exactly like the cell lane.
- **P3 — Brush discovery + library.** Connected-component grouping over accepted cell/section
  matches that agree in (source region, transform, Z scale) within tolerance; a group spanning
  ≥2 chunks becomes a `BrushInstance` row. Library persisted and reloadable; re-application of a
  brush to a clean target must reproduce the target heights within the match band (S4, R4).
- **P4 — MCAL/MCLY texture-layer signals.** Per-chunk layer composition (layer count, texture ids,
  alpha flags) decoded via the existing readers; composition similarity (Jaccard over texture ids +
  flag agreement) joins the ranking with an operator-configurable weight (R5). Texture transfer
  itself stays out of scope (Spec 310 defers it); signals only.
- **P5 — Review-gated transfer + gates.** Accepted matches transfer through
  `WdlCellTransfer`/`PatchTileTerrainFromHeight257` with the Z-scale applied; every output ADT
  passes `adt validate` + `adt mcvt-dump` + two-run SHA-256 (R8); provenance rows extend the
  lineage/atlas surfaces (R9).
- **P6 — Zarr-corpus fill-in.** Unmatched blanks resolve against the 0.5.3 zarr corpus (Spec 313
  C# reads) at cell granularity, provenance level `corpus-fill`, before any synthetic lane runs
  (R6 precondition).
- **P7 — Fractal seed discovery (bounded, opt-in).** For regions with no donor and no corpus fill:
  fit a small family of parametric generators (fBm/ridged noise with seed, domain-warp variants) to
  the region's WDL anchors + minimap luminance proxy; report reconstruction error; candidates above
  the operator-set threshold are rejected, never fabricated (R6). Heights only — no liquid, objects
  or textures.

## Risks / open questions

- Z-scale and D4 together create a 4× larger candidate space than T014a; P1 must keep the
  datastore-first query path (313) or the sweep regresses to hours. Mitigation: anchor-hash
  prefilter (5 quantized heights) before any transform search, as T014a does.
- Fan-out detection can over-group coincidental matches; P3 requires edge-continuity evidence, not
  just adjacency.
- MCAL/MCLY on split (Cataclysm) donors needs the T042 conversion first; the lane consumes only
  converted monolithic LK donors.
- Fractal lane is research-grade; it ships behind `--fractal` and never writes without review.

## Outputs of this planning pass

[`research.md`](research.md) · [`data-model.md`](data-model.md) ·
[`contracts/cli.md`](contracts/cli.md) · [`quickstart.md`](quickstart.md)

## A5 plan — U2a, target-relative paste

The old batch path put every corner into a shared height field, so the tile writer could
change eight unselected MCNKs. A generated zero base amplified the problem. Keep the target
MCNK base and mask both MCVT and MCNR writes to selected physical samples in the existing
terrain writer. In a selection of adjacent chunks, edit a vertex only if all its owners
are accepted. Preserve the target WDL when preparing missing bases and withhold empty priors.

For one selection, read a target ADT and a candidate donor tile (archive or ADT), compare
at full terrain precision using D4 and an affine height fit, and report the best placement.
Use the four corners to fit a single quad so its center can carry donor relief. Permit explicit
source, transform and height adjustments. Preserve exterior vertices at every scale. Write
only the accepted ADT to a new path and verify the fitted interior and out-of-scope bytes.
Use existing validation and deterministic replay on bounded files. No whole-map reconstruction.
