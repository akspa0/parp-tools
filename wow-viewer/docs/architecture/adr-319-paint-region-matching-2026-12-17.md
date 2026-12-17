# ADR 319: Paint-region matching — a fresh method for matching and patching the pre-alpha Northrend remix

**Date**: 2026-12-17
**Status**: Proposed (awaiting operator approval)
**Spec**: 319-northrend-prealpha-remix (Amendment A6)
**Supersedes**: A2–A5 matchers as placement authorities (they remain as evidence artifacts)

## Context

The A2–A5 matchers are a pile of shit. The diagnosis is in
[`fresh-eyes-diagnosis-2026-12-17.md`](../../specs/319-northrend-prealpha-remix/evidence/fresh-eyes-diagnosis-2026-12-17.md).
The short version:

- The dev paint is sparse (57 of 466 tiles, 6,926 of 119,296 chunks) and is **not** byte-identical
  to the donor paint (exact chunk-signature overlap = 1 generic blanket).
- The A5 canvas matcher scores MAE over the whole 256×256 canvas, so it matches **absence**
  (shared zeros), not presence. Its top candidate is 15/16 empty chunks.
- The A4 swath matcher only finds the generic all-0/all-255 blanket.
- The matcher indexes 20 donor tiles (0.4% of the 3.0.1 `alpha_256` corpus); the 0.5.3 archive is
  not dumped at all.
- The US1 exact-hash ledger is dominated by generic signatures (92% of scored rows → one donor
  tile, Azeroth `25_56`).
- The patching pastes per-chunk donor chunks into a flat lattice and copies whole donor tiles on
  the "byte-copy fast path" — the whole-tile copy the operator rejected.

## Decision

Replace the canvas-MAE / exact-hash matcher with **paint-region matching** and **region paste**.

### 1. The unit is the painted region (swath)

- A chunk is **painted** when any layer has graded alpha (`0 < v < 255`) above a threshold
  (default: ≥ 1% of the chunk's pixels) or any nonzero alpha above a threshold.
- A **painted region** is a 4-connected component of painted chunks. The dev map has 92 such
  regions across 57 tiles (sizes 1…256 chunks).
- Each region has a **bounding box** (in chunks), a **paint mask** (the union of pixels with
  alpha > threshold across layers, at native 64×64), and a **paint field** (the max alpha across
  layers, or the per-layer alpha).
- The region is the "paste" — the thing to match and place. A region of 1 chunk is a valid
  stamp; a region of 256 chunks is a whole tile.

### 2. The descriptor is masked, layer-agnostic, native-resolution

- **Masked**: only the painted pixels contribute. The similarity is computed over the union of
  painted pixels, never over the whole canvas. This eliminates the shared-zeros problem.
- **Layer-agnostic**: compare the union/max over layers (or the sorted per-layer alpha), not
  layer_index by layer_index. Layer order differs across builds.
- **Native-resolution**: 64×64 MCAL alpha, no downsampling (A3).
- **Perceptual**: normalized cross-correlation of the alpha field and its gradient, plus a
  gradient orientation histogram (HOG) for shape. Not byte-exact equality.
- **Invariant**: translation (constant chunk offset), rotation/flip (D4), scale (resize the
  region's paint field to a fixed grid, e.g. 32×32).
- **Density gate**: require the region's painted density (painted pixels / bbox pixels) to be
  ≥ 20% and the region size to be ≥ 1 chunk. A 1.7%-graded canvas is not a candidate.

### 3. The index is the whole corpus, coarse-to-fine

- **Coarse index**: the zarr `alpha_256` (16×16×4 downsampled) for the whole corpus — 3.0.1
  (3,218 tiles, 736 Northrend), 0.5.3 (1,214 tiles), 2.0.0 (2,292 tiles). Compute a compact
  per-chunk descriptor (16×16 max-over-layers, normalized) and index it in a vector index
  (FAISS or a numpy matrix). This is fast and covers the whole corpus.
- **Fine verification**: for the shortlist, load the native 64×64 paint (C# `adt native-paint-dump`
  from the client MPQs, or the existing dumps) and compute the masked similarity.
- **Era**: the 0.5.3 archive is the closest era to the pre-alpha dev map; the 3.0.1 archive is the
  operator's standing donor for terrain. Use both for matching evidence; terrain comes from 3.0.1
  unless the operator says otherwise.

### 4. Matching is coarse-to-fine, translation-invariant, multi-signal

For each dev region:

1. Query the coarse index for the top-K donor chunks with similar descriptors.
2. For each candidate donor chunk, compute the **offset** that aligns the region's bbox with the
   donor tile (donor chunk position − region anchor chunk).
3. Assemble the donor region's canvas at that offset and compute the **masked similarity**:
   - `masked_mae`: mean absolute difference over the union of painted pixels.
   - `masked_corr`: normalized cross-correlation over the painted pixels.
   - `mask_iou`: IoU of the painted footprints.
   - `density_ratio`: donor density / dev density.
4. Require: `mask_iou ≥ 0.5`, `masked_corr ≥ 0.7`, `density_ratio ∈ [0.5, 2.0]`.
5. **Corroborate** (score components, not hard gates):
   - `height_corr`: correlation of the MCVT height shape after Z-fit.
   - `minimap_corr`: correlation of the minimap crop (if available, non-water).
   - `wdl_corr`: correlation of the WDL 17×17 shape.
6. Rank by a weighted combination of the scores. No hard minimap gate (A3): water tiles match on
   paint alone; the minimap is corroboration.

**Aggregation**: a region matches a donor tile at offset O when enough of its stamps match the
same donor tile at offset O (RANSAC-like consensus). The region match score is the sum of the
stamp match scores.

### 5. Patching is region paste, not whole-tile copy

For each matched region, create a **patch**:

- `target_tile`: the dev tile.
- `target_chunks`: the region's chunks.
- `donor`: (map, tile, chunk) for each target chunk.
- `z_fit`: affine (a, b) fitted to the dev tile's WDL/chunk-dump anchors.
- `feather`: the seam blend width (default 8 cells).

The C# writer composes the target tile:

- **Base**: the dev tile's existing terrain (if real) or flat at the WDL anchor (if blank). The
  dev tile's existing terrain is the base; the matched region replaces the corresponding chunks.
- **Patch**: for each patched chunk, copy the donor chunk's height (Z-fit), normals, alpha,
  textures, objects.
- **Feather**: blend the seam with the neighbour ring (`FeatherNeighbourRing` / Coons patch).
- **Write**: the ADT through the existing `LkAdtWriter` stack; rewrite the MCNK header positions
  to the target tile (ADR 319 MCNK relocation).
- **Provenance**: record the donor map/tile/chunk, offset, score, and the region's mask in the
  manifest.

The existing `DevelopmentChunkStitchSupport` writer already does per-chunk donor terrain from the
zarr archive, Z-anchored to the dev chunk-dump base, with the neighbour ring feathered. The fresh
method reuses it with three changes: (1) the plan is region-based (a region's chunks share one
donor tile + offset), (2) the base is the dev tile's existing terrain for real-terrain tiles, and
(3) the plan carries the region mask and the match scores.

### 6. Assembly is the existing map folder

- `northrend_prealpha` map folder: WDT, WDL, ADTs, minimaps.
- Place the tiles at their evidence-derived relative positions (constant-offset regions preserved
  exactly).
- Gaps: holes (default) or corpus fill, recorded in the manifest.

### 7. Two lanes: painted tiles and blank tiles

- **Painted tiles (57)**: paint-region matching (sections 1–5). The dev paint is the authored
  record; the matched region is pasted into the dev tile.
- **Blank tiles (195)**: no paint, no terrain. The Spec 318 minimap match already identifies 266
  blank tiles (28 verified at full resolution) and the whole-tile transfer handles them. The
  minimap is the primary signal for the blank tiles; the paint matcher does not apply.
- The two lanes share the same writer, manifest and assembly.

## Alternatives considered

- **Keep the A5 canvas MAE and add more gates**: rejected — the shared-zeros problem is structural;
  the top candidate is 15/16 empty chunks. Masked scoring is the fix.
- **Keep byte-exact chunk matching and widen the donor dump**: rejected — the dev paint is not
  byte-identical to the donor paint (exact overlap = 1 generic blanket). Widening the dump would
  find more generic blankets, not real brush patterns.
- **Use the minimap as the primary signal**: rejected as the *only* signal — the operator's A3
  directive says water tiles have no minimap signal. The minimap is a corroboration component, not
  a hard gate.
- **Whole-tile copy for the blank tiles**: the Spec 318 minimap match + whole-tile transfer already
  handles the blank tiles (28 verified tiles). The fresh method is for the painted tiles and the
  swath-level placement the operator asked for.

## Consequences

- New Python module `harvester/v319/paint_regions.py` (region discovery, descriptor, coarse index,
  masked matching, aggregation) + CLIs `v319_paint_region_match.py` and
  `v319_paint_region_contact.py`.
- New C# `adt native-paint-dump` coverage for the whole corpus (or at least the candidate donor
  maps: 3.0.1 Northrend + 0.5.3 + 2.0.0). This is an operator-owned MPQ read job; prepare the
  exact command.
- The stitch plan contract gains a region-based mode (or a new `region-paste` plan) with the
  region mask and match scores; the existing `chunk-stitch` mode stays for compatibility.
- The A2–A5 matchers are demoted to evidence artifacts; their ledgers stay on disk.
- The first bounded proof: the 57 painted dev tiles vs the 3.0.1 Northrend + 0.5.3 corpus, with a
  contact sheet for the operator to eye-review.
- No training, no GPU, no depth regeneration. Operator owns viewer verdicts and client roots.
