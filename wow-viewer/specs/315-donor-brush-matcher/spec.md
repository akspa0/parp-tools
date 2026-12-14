# Spec 315 — Donor Brush / Prefab Terrain Matcher

**Created 2026-12-12** via speckit-specify from operator directives. Status: specified; plan/tasks
queued. Depends on Spec 313 (Zarr v3 donor datastore, C# reads) and extends Spec 307 (hybrid
donor-map restoration) and Spec 314 (WDL refiner).

## Why

The development map is not authored vertex-by-vertex: the original designers sculpted it with a
library of pre-fabricated, fractal-based "brushes" (mountains, cliffs, terrain details), copied,
mirrored, rotated, re-scaled and re-textured across the canvas — sometimes splitting one source
section into several rotated copies. Proven example: the Stonetalon Mountains region of Kalimdor is
a direct east–west mirror of the Wetlands/Grim Batol region of Azeroth, down to reversed texture
lettering ("HELP" reads backwards on the mirrored copy). The current matcher only finds donors at
identity orientation and whole-cell granularity, so it misses a large fraction of the true
provenance and cannot reconstruct terrain where no same-orientation donor exists.

## What

A C# donor-matching and terrain-reconstruction pipeline that treats the whole map canvas as brush
strokes:

1. **Transform-aware cell matching.** Match WDL cells and ADT cell sections under all 8 D4
   symmetries (identity, rot90/180/270, mirror N/S, mirror E/W, and combinations), per cell and per
   sub-cell section — including one source section copied into several rotated target sections.
2. **Z-scale-aware matching.** Donor height fields may be copied with a vertical scale factor;
   matching must detect and report per-match Z scale, and transfer must apply it.
3. **Macro-structure (brush) discovery.** Beyond single cells, detect large copied structures that
   span many chunks or whole ADT tiles, and record them as brush instances (source region,
   transform, Z scale, target region) in a reusable library.
4. **Texture-layer signals.** Use MCAL/MCLY layer compositions and alpha masks as additional
   match evidence and donor-selection criteria, not just heights.
5. **Fractal unwinding / seed discovery.** Where no real donor exists, attempt to recover the
   generative pattern (fractal parameters/seed) from heightmap, minimap and alpha-mask layers so
   terrain can be regenerated synthetically.
6. **Corpus fill-in.** Fill unmatched blanks from the 0.5.3 zarr dataset corpus (Spec 310/313
   datasets) before any synthetic generation.
7. **Datastore reads.** All donor-signal reads go through the donor datastore (Spec 313/316).
   **Superseded 2026-12-12 (Spec 316 FR09, operator directive):** TensorStore and its Zarr v3
   driver run in **Python** under `data-harvester/` — no C# TensorStore plugin. C# reads the
   Zarr v3 archive through a plain-file reader; C# frozen readers decode client formats and
   stream records to the Python store writer.

## User scenarios

- **U1 — Operator runs a corpus match sweep.** The operator invokes the matcher over the donor
  corpus; the output is a match ledger (target cell/section → donor, transform, Z scale, evidence
  scores, texture-layer agreement) with ambiguous and flat cells withheld, mirroring the T014a
  ledger contract.
- **U2 — Operator reviews and accepts matches.** Accepted matches transfer donor terrain through
  the existing review-gated writers (post Spec-311 spike fix), producing valid LK ADTs whose meshes
  pass `adt mcvt-dump` (no inner-zero signature) and `adt validate`.
- **U3 — Operator reconstructs a no-donor region.** For tiles with no corpus match, the pipeline
  proposes either a zarr-corpus fill or a fractal-seed regeneration candidate, clearly labelled by
  provenance level, for operator acceptance.

## Functional requirements

- R1: Cell matching evaluates all 8 D4 transforms per candidate and reports the winning transform
  with its five-height (4 corners + center) error; ties are withheld as ambiguous.
- R2: Section matching supports sub-cell sections (quarter-cell or finer) and detects one source
  section fanned out to multiple rotated target sections.
- R3: Each match records an optional Z scale factor; transfer multiplies donor heights by it.
- R4: Brush discovery groups adjacent cell matches that share one source region + transform into
  brush instances spanning chunk/tile boundaries; the ledger stores them as first-class rows.
- R5: MCAL/MCLY composition similarity is computed per candidate and combined with height error in
  the ranking; the weight is operator-configurable.
- R6: Fractal seed discovery produces candidate parameters plus a reconstruction error metric
  against the real region; candidates above the error threshold are rejected, never fabricated.
- R7: All donor signal reads (heights, normals, texture layers, WDL) come from the C# TensorStore
  datastore; a plain-file fallback may exist but Python is never in the data path.
- R8: Every output ADT passes structural validation and the MCVT health check (no inner-layer
  zeros, no non-finite heights); two-run output is byte-identical (determinism gate).
- R9: Provenance (donor identity, transform, Z scale, brush instance, provenance level) is written
  to the lineage/atlas surfaces used by Specs 308/311.

## Success criteria

- S1: On the known Stonetalon↔Wetlands/Grim Batol mirror pair, the matcher reports the E/W mirror
  match with height error within the same band as identity-orientation matches (≤ 1 yd MAE on WDL
  anchors) — proving transform-aware matching works end to end.
- S2: Corpus sweep increases unique exact cell matches vs the T014a baseline (17,711 main) by a
  measurable factor, with per-transform counts reported.
- S3: Transferred tiles pass `adt validate` 100% and `adt mcvt-dump` shows zero inner-zero
  signatures; two-run SHA-256 identical.
- S4: Brush instances reproduce their source region: re-applying a discovered brush to a clean
  target reproduces the original target heights within the match error band.
- S5: A datastore query for a tile's donor signals returns in under a second warm (Spec 313 A2
  contract), and the full sweep avoids hours-long WDL scans.

## Key entities

- **CellMatch**: target cell, donor cell, D4 transform, Z scale, height error, texture-layer score,
  evidence hashes, status (unique/ambiguous/flat/absent).
- **BrushInstance**: source region (tile/chunk span), transform, Z scale, target region, member
  CellMatches, provenance level.
- **FractalCandidate**: parameters/seed, reconstruction error, covered region, status.
- **DonorSignalRecord**: per tile/chunk/cell signals in the C# TensorStore datastore (Spec 313).

## Assumptions

- The 8 D4 symmetries cover the observed copies; arbitrary rotations are out of scope.
- Z scaling is a single per-match scalar factor (detectable via anchor-height ratios).
- The 0.5.3 zarr corpus is admissible as a donor source of equal rank with real donors, always
  recorded in provenance.
- Fractal regeneration is a last-resort lane and never fabricates liquid, objects or textures.

## Dependencies

- Spec 313 datastore (C# TensorStore reads) — plan/tasks queued; this spec's R7 blocks on it.
- Spec 311 writers (post spike-fix) for all terrain transfer.
- Spec 314 relationship map for WDL↔ADT↔MCNR transforms.
- Spec 316 multi-era donor harvest — the archive raises whole-tile donor coverage across eras.

## Amendment A1 (2026-12-12, operator directive): outputs must reproduce the artists' macro pastes

Operator review of `full-corpus-transfer-lk2` in the viewer rejected its output: splotches of
chunks that fit and chunks that do not fit is not the deliverable. The pipeline must **'see'
the macro pastes the artists made**, from the collected chunk/terrain-cell data:

- **Signal-guided paste detection.** Use AreaIDs and MCNK chunk flags to determine whatever
  they can determine; use the minimap as a guide for where things may or may not be copy/pastes
  from other maps — potentially full ADT tiles pasted with rotation or mirroring.
- **Coherent region output.** A written region corresponds to a detected macro paste:
  contiguous tiles/chunks from one paste event (one transform), never a mixture of fitted and
  unfitted chunks inside the same region. Cell-level matches (US1–US3) compose into paste
  regions; they are the evidence, not the output unit.
- Whole-tile pastes are a special case of a macro paste (a full ADT tile, possibly
  transformed). The whole-tile maps on hand — `donor-restored-full` (1,494 tiles) and
  `donor-restored-v3-cohesive` (2,252 tiles) — are whole-tile special cases, not the general
  shape of the deliverable.
- `full-corpus-transfer-lk` / `-lk2` remain on disk solely as matcher-evidence fixtures; the
  MCNK header ground-truth revert (commit `8ca39743`) applies to every future output.

## Amendment A2 (2026-12-12, operator directive): complete tiles carry MCCV, textures and placements

The whole-tile terrain transfer writes MCVT/MCNR/base only, so cohesive tiles render white/gray
with no vertex colour, no texture layers and no objects. Directive: an accepted complete ADT
tile must carry **MCCV, MCLY/MCAL texture layers and MDDF/MODF placements** from the donor, not
terrain alone. The Spec 311 T042 donor-conversion path (row-major MCAL, MCCV/texture/objects
transfer) and the unified-merge 28-field precedence are the existing proven tooling for this;
the whole-tile lane must adopt it so a complete tile is complete in every terrain-attached field.

## Amendment A3 (2026-12-12, operator directive): revive the PM4/MPRR terrain-regeneration lane

Directive: "bring back the MPRR terrain regeneration tooling, as that seemed to actually work."
MPRR data was thought to be problematic, but the problem was **entirely our ADT writer**, which
is now fixed (MCNK header ground-truth revert, commit `8ca39743`). The `pm4 terrain-recovery`
lane (Spec 306: PM4/MPRR signal completeness, terrain where no ADT exists) is therefore trusted
again and reinstated as a donor source — including for tiles the ADT corpora cannot supply
(`22_49` and one more). Its output must satisfy the same completeness rule as A1/A2 and record
PM4 provenance per tile.

## Amendment A4 (2026-12-12, operator directive): tile-block copy-paste discovery, minimap-first

Matching must find **entire sets of tiles that are literally copy-pasted** — contiguous tile
blocks, not just cells or chunks. Known provenance the current cell matcher under-detects:

- **Emerald Dream → Development**: large parts of the Emerald Dream map were pasted onto the
  development map as terrain for placeholder test zones (Icecrown placeholders and the nerubian
  structures later seen in Wrath of the Lich King).
- **Development → Drak'Theron Keep**: bits and pieces of the development map are hidden inside
  the DrakTheronKeep dungeon map and must be ported back.

Method: a **minimap-first block sweep** — compare development minimap tiles against every
donor map's minimaps (per-era clients) to identify large copied swaths, then confirm each block
against terrain and transfer at block granularity (A1 coherent regions). AreaID and MCNK flag
correlation strengthen the block evidence (matching area assignments and flag bands are the
fingerprint of a paste). Minimap comparison is the cheap whole-tile signal that finds data the
cell matcher misses; it complements, never replaces, terrain-level verification. All of this
runs over the Spec 316 Zarr store — MPQ reading is doggedly slow, so the data is harvested
multi-threaded into Zarr first and every discovery pass reads the store, not the archives.

## Amendment A5 — Target-relative terrain paste (2026-12-13, operator correction)

The operator wants to “match and adjust the match against the target map” and paste “just that
cell/chunk/tile”. This corrects U2 for an explicitly selected terrain edit. A1/A2 still govern
reconstruction and complete donor imports. This edit keeps the target's textures, placements,
colour, liquid and other non-terrain data.

- **U2a.** Select a target terrain quad (one of 8×8 in a chunk), chunk (one WDL cell) or tile.
  Match a donor at that scale independently of the target address. Review orientation, height
  scale, offset and fit error, adjust the selection or fit, then accept a separate patched ADT.
- **R10.** Only selected interior heights and their normals can change. Shared exterior
  edges and corners stay on the target. Selected chunks may share internal edges. No neighboring
  tile or chunk may be rewritten to accommodate the paste.
- **R11.** Use a real target. A missing target in the existing opt-in WDL workflow needs its
  actual terrain prior. Never surround sparse matches with fabricated zero terrain. Missing or
  invalid input, ambiguous automatic choices and unaccepted previews cannot publish a paste.
- **S6.** Verify the output against the target bytes, including all eight neighbors of an
  interior chunk, edge and corner cases, an isolated quad and a whole tile. Read back adjusted
  elevations and prove repeatability on files. Viewer acceptance stays with the operator.
