# Implementation Plan: Corpus-Wide Tile Regeneration

**Spec**: [spec.md](spec.md) · **Branch**: `310-corpus-tile-regeneration` · **Created**: 2026-12-08

**Operator correction 2026-12-09:** no client MPQ is read or indexed. The corpus is the data already
on hand (v60 zarr stores and loose ADT folders). Scope is terrain only for now.

## What already exists (measured 2026-12-08)

- `multi_era_donor_matcher.py`: 32×32 minimap embedding, 0.90 gate, 1,894 donors across 3.0.1 and
  3.3.5.
- `wdl_cell_matcher_fast.py`: FFT SSD over the whole donor WDL field, 8 dihedral transforms,
  coverage mask; 861 exact 3.0.1 matches, 612 exact 3.3.5 matches.
- `donor_restoration_probe.py`: transactional lineage manifest; 742 fill-missing tiles for the
  3.0.1 arm, 122 skip-exists, 632 skip-poor-match.
- v60 zarr stores carry `height_257`, `normal_xyz`, `mcly_texture_ids`, `mcly_layer_mask`,
  `alpha_256`, `minimap_rgb` per build/map/tile.
- The viewer already loads a map from a data-source root and has a data-source session service.

## Gaps

1. No corpus index that enumerates builds → maps → tiles → terrain data from the datasets on hand.
2. The matcher is per-era and per-map, not corpus-wide per tile.
3. No selective terrain transfer that replaces only missing/selected fields.

## Technical approach

### Corpus index (data on hand)

1. Walk the operator's dataset folder; for each build, enumerate the maps and tiles present in the
   v60 zarr stores and loose ADT folders.
2. Record per tile the terrain data available (height lattice, normals, minimap).
3. Write a queryable index (manifest + per-tile lookup) so a tile query returns every dataset that
   carries it.
4. Do not read client MPQs or listfiles; a dataset that lacks a listfile is irrelevant because the
   index is built from the dataset contents.

### Visual matching

1. Embed each tile minimap (colour + gradient, L2-normalised) as today.
2. For each source tile, rank every indexed donor tile per build; apply the era-preference rule.
3. For the chosen donor, refine with the FFT whole-field cell matcher (8 transforms + translation)
   to get the sub-tile offset.
4. Controls: shuffled donor labels and wrong-map donors.

### Selective terrain regeneration

1. Option: `terrain` (MCVT/MCNR). Textures, layers-alpha and liquid are deferred.
2. For each accepted (tile, donor, transform), copy only the terrain fields where the target is
   missing or the operator forced a replacement.
3. Preserve every non-terrain field byte-identically.
4. Emit a transactional lineage manifest per run.

## Phases

- **Phase 0** — Corpus index probe over an operator dataset folder (read-only manifest).
- **Phase 1** — Corpus-wide matcher (per-tile best donor across builds) + ledger.
- **Phase 2** — Selective terrain transfer with lineage receipts.
- **Phase 3** — Whole-corpus terrain run + receipt.

## Validation

- Index covers every dataset/tile; a two-dataset tile query returns both.
- A known cross-era donor ranks first above the gate.
- Terrain-only run leaves every non-terrain byte identical.
- Lineage manifest names source and changed fields for every touched tile.

## Risks

- Minimap similarity is a candidate generator, not proof; the cell/WDL gate is mandatory.
- Datasets without minimaps cannot be visually matched.
- Selective transfer must not drop MH2O/MFBO (use the byte-level writer, not a round-trip).
