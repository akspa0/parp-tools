# ADR 315 — Donor brush matching: prefilter, precedence, and brush-level disambiguation

**Status:** Proposed (2026-12-12). **Owner:** Spec 315. **Supersedes:** nothing. **Related:** [`full-map-fractal-brush-library-2026-06-23.md`](full-map-fractal-brush-library-2026-06-23.md), Spec 307 (hybrid donor restoration), Spec 311 (donor corpus), Spec 313 (Zarr datastore), Spec 314 (WDL refiner).

## Context

Spec 315 US1 MVP landed 2026-12-12: a transform- and Z-scale-aware donor sweep over the 1,496-tile development WDL against the 4,745-donor 3.0.1.8303 corpus. Real result: 24,053 unique matches (1.36× the T014a 17,711 baseline; 7,918 under non-identity D4 transforms), 235,533 flat, 79,606 ambiguous, 43,784 absent. S1 proved the Stonetalon↔Wetlands/Grim Batol E/W mirror under `flipx` (MAE 0–0.45 yd vs identity 0–0.44). No ADT has been written yet.

The operator's goal is **reconstructed terrain**, not a match ledger. This ADR records the decisions that got us here and the forks that decide the next step.

## Decisions

### D1 — Exact GCD-canonicalised shape key is the prefilter

The scale/offset/D4-invariant shape key is the four corner deviations from the centre, sorted (D4 permutes corners) and divided by their GCD. This is exact under any integer Z scale and offset, with no quantisation collisions. A 1/8-normalised key was tried first and made the full sweep CPU-bound (>6 min, 355 s CPU, killed) because tens of thousands of unrelated cells shared a bucket. **Consequence:** non-integer Z scales that round differently between donor and target can miss the prefilter; that is accepted for now and is the main recall risk.

### D2 — Exact whole-cell matches are authoritative

When the T014a exact 5-height search returns a unique match, that match wins even if the scale-invariant shape bucket also holds affine-equivalent donors. Without this, the extended lane regressed exact coverage from 18,744 to 13,145 unique. **Consequence:** the extended lane adds transform/scale matches on top of the baseline instead of replacing it.

### D3 — Ambiguity is resolved by brush grouping, not withheld forever

79,606 cells are ambiguous because several donors are affine-equivalent at the single-cell level. The operator's model is that terrain is brush strokes: a cell's true donor is constrained by its neighbours. Brush grouping (connected components over agreeing source region + transform + Z scale, with edge continuity) is therefore the disambiguation mechanism, not a cosmetic post-step. **Consequence:** US2 grouping is a coverage lever, not just a library builder.

### D4 — `BrushInstance` aligns with the existing terrain-art prefab model

The repo already defines a **terrain-art prefab** as a reusable primitive family with many placement identities that may be translated, mirrored, rotated, or retextured ([`full-map-fractal-brush-library-2026-06-23.md`](full-map-fractal-brush-library-2026-06-23.md)). Spec 315's `BrushInstance` (source region, transform, Z scale, target region) is a placement of such a prefab. **Consequence:** 315 must not create a second, incompatible brush library. It should emit placements that reference the existing prefab family identity, and keep recovered evidence, model proposal, and operator revision as separate provenance states.

### D5 — Success metric shifts from match counts to validated ADTs

S2 counts unique matches; the operator cares about reconstructed terrain quality. The next milestone is "N tiles reconstructed, `adt validate` 100%, `adt mcvt-dump` zero inner-zero/non-finite, two-run SHA-256 identical", not "M matches found". **Consequence:** US2 transfer is the value-delivering phase; further matching polish is deferred until a real ADT exists.

## Open forks (need operator decision)

1. **Next step:** brush grouping + bounded transfer proof (recommended) vs MCLY texture decode first vs full-corpus transfer vs fractal/corpus fill first.
2. **Brush library format:** extend the existing terrain-art prefab library vs a 315-local `brush-library.json` that references prefab family ids.
3. **Ambiguity policy:** resolve by neighbour agreement only, or also require texture agreement before transfer.
4. **Flat cells (61.5%):** confirm they are out of scope for donor matching and belong to the corpus-fill / fractal lanes.

## Glossary

- **CellMatch** — one target WDL cell (4 corners + centre) matched to a donor cell under a D4 transform with a fitted Z scale/offset and residual MAE.
- **D4 transform** — one of the 8 dihedral symmetries: identity, rot90/180/270, flipx, flipy, transpose, antitranspose.
- **Z scale / Z offset** — per-match affine map `target = zScale·donor + zOffset`, fitted by least squares over the 5 anchors; `zScale ∈ [0.25, 4]`.
- **Shape key** — D4- and scale/offset-invariant signature of a cell: sorted corner deviations from centre, divided by their GCD.
- **Status** — `unique` (one candidate), `ambiguous` (several), `flat` (all 5 anchors equal), `absent` (no candidate).
- **BrushInstance** — a group of adjacent CellMatches sharing one source region + transform + Z scale, spanning ≥2 chunks; a placement of a terrain-art prefab.
- **Terrain-art prefab** — the existing canonical reusable primitive family (see linked doc); many placements per family.
- **Provenance level** — `donor` (real donor bytes), `corpus-fill` (0.5.3 zarr corpus), `fractal` (synthetic seed), `operator` (hand edit). Never conflate generated with verified historical original.
