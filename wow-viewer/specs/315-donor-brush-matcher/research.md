# Research: 315 — Donor Brush / Prefab Terrain Matcher

Decisions made during planning; each with rationale and alternatives considered.

## 1 · Transform machinery — reuse `DonorHeight257Sampler` D4

**Decision**: the 8 symmetries come from the existing `TransformDensePoint`/`ApplyTransform` in
[`DonorHeight257Sampler.cs`](../../src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs),
which were proven by the Spec 314 chain (exact anchors, 0 yd added seam) and by the T014a cell
replay (15,896 verified meshes).

**Rationale**: re-implementing D4 on the interleaved MCVT order is exactly how the T012-era
block-order `McvtToDense` bug happened (see
[`../311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md`](../311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md)).
One mapping, one implementation, one test surface.

**Alternatives**: per-section independent transforms on raw MCVT arrays (rejected — duplicates the
interleaved-order hazard); matrix library (rejected — no new dependency needed for 8 fixed maps).

## 2 · Z-scale detection — least-squares over the 5 WDL anchors

**Decision**: for a (target cell, donor cell, transform) candidate, fit `target ≈ s·donor + t` over
the 5 anchor heights (4 corners + center) by least squares; accept when residual ≤ 0.5 yd and
`s ∈ [0.25, 4]`; report `(s, t)` with the match.

**Rationale**: the operator confirmed copies exist with different Z scale; 5 anchors over-determine
the 2-parameter fit, so a bad candidate is rejected by residual, and a true scaled copy is
identified by a stable `s` across neighbouring cells (brush-level consistency check in P3).

**Alternatives**: per-vertex scale search (too slow); scale from WDL tile means only (too coarse
for section-level fan-out).

## 3 · Section granularity — half- and quarter-cell windows on the 257 lattice

**Decision**: sections are square windows of 8 or 4 half-steps (128×128 or 64×64 yd) aligned to the
chunk grid, sampled at same-parity vertices only; mixed-parity positions are never match evidence
(they are derived, not stored — the same invariant the spike fix restored for the ghost writer).

**Rationale**: the operator's "splitting up a chunk into multiple rotated sections" case needs
sub-chunk windows; same-parity-only keeps every section comparable to a stored MCVT/MCNR payload.

**Alternatives**: arbitrary-pixel windows (rejected — cannot map back to MCVT vertices cleanly);
chunk-only sections (rejected — cannot express intra-chunk splits).

## 4 · Brush grouping — connected components with edge-continuity evidence

**Decision**: a brush instance is a maximal connected set of accepted matches whose (source region,
transform, Z scale) agree within tolerance AND whose shared section edges agree within 0.0001 yd
(the T014a edge-conflict rule, reused). Groups < 2 chunks are not promoted to brushes.

**Rationale**: adjacency alone over-groups coincidental matches (e.g., flat ocean cells match
everything); edge continuity is the same evidence that made T014a transfers verifiable.

**Alternatives**: template correlation over whole regions (deferred — expensive, P3 evidence is
cheaper and sufficient for v1).

## 5 · Texture-layer signals — Jaccard over decoded MCLY texture ids + flag agreement

**Decision**: per chunk, decode MCLY via the existing readers (converted monolithic LK donors
only, per T042); signal = Jaccard(texture id sets) weighted with MCAL alpha-mode flag agreement;
combined score = `w_h·heightScore + w_t·textureScore`, `w_t` operator-configurable (default 0.25).

**Rationale**: the operator flagged MCAL/MCLY as likely donor-selection evidence ("World of
Copy/Paste-craft"); texture ids survive re-texturing only partially, so a soft weight, not a gate.

**Alternatives**: exact texture-id equality gate (rejected — re-textured copies like Stonetalon
would fail); pixel-level alpha correlation (deferred to a later amendment if P4 evidence shows need).

## 6 · Corpus fill-in ordering — zarr before fractal

**Decision**: P6 (0.5.3 zarr corpus fill via Spec 313 C# reads) runs before P7 (fractal seeds);
fractal candidates are generated only for regions with no donor and no corpus match, behind
`--fractal`, review-gated, heights-only.

**Rationale**: operator directive "use the 0.5.3 zarr dataset corpus to fill in the missing
blanks"; synthetic generation is the last resort and must never be mistaken for provenance.

**Alternatives**: fractal-first (rejected — fabricates when real data likely exists).

## 7 · Datastore dependency — file/MPQ resolvers now, 313 reader behind a flag

**Decision**: P0–P5 run against the proven T014 inventory + MPQ resolvers; the 313 C# Zarr reader
becomes the read path behind `--from-datastore` as soon as 313's reader lands (its plan/tasks
already exist). R7 is satisfied at the 313 milestone, not before.

**Rationale**: unblocks the matcher immediately; avoids duplicating 313's ingest work; the switch
is one resolver implementation behind an interface designed in P1.

**Alternatives**: block all 315 work on 313 (rejected — P0/P1 need no datastore).

## 8 · Known mirror pair as the S1 acceptance harness

**Decision**: Stonetalon (Kalimdor) ↔ Wetlands/Grim Batol (Azeroth) E/W mirror, with the reversed
"HELP" texture lettering as the operator's ground truth, is the P0 acceptance case; the transform
histogram must be dominated by `FlipX` with ≤1 yd WDL-anchor MAE.

**Rationale**: a real, operator-attested copy with known transform beats synthetic fixtures for
proving the D4 machinery end to end.

**Alternatives**: synthetic rotated fixtures only (kept as unit tests, insufficient as acceptance).
