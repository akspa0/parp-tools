# Implementation Plan: Corpus-Wide Tile Regeneration

**Spec**: [spec.md](spec.md) · **Branch**: `310-corpus-tile-regeneration` · **Created**: 2026-12-08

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

1. No corpus index that enumerates builds → maps → tiles → data kinds from a client folder.
2. The matcher is per-era and per-map, not corpus-wide per tile.
3. No selective transfer that replaces only missing/selected fields.
4. No viewer control to switch the loaded map's data source between clients.

## Technical approach

### Corpus index

1. Walk the operator's client folder; for each build, enumerate the maps and tiles present.
2. Record per tile the data kinds available (minimap, terrain, textures, layers, alpha, liquid).
3. Write a queryable index (manifest + per-tile lookup) so a tile query returns every client that
   carries it.
4. Prefer content fingerprints over the listfile; a client that lacks a listfile still indexes.

### Visual matching

1. Embed each tile minimap (colour + gradient, L2-normalised) as today.
2. For each source tile, rank every indexed donor tile per build; apply the era-preference rule.
3. For the chosen donor, refine with the FFT whole-field cell matcher (8 transforms + translation)
   to get the sub-tile offset.
4. Controls: shuffled donor labels and wrong-map donors.

### Selective regeneration

1. Options: `terrain`, `textures`, `layers-alpha`, `liquid`, and combinations.
2. For each accepted (tile, donor, transform), copy only the selected fields where the target is
   missing or the operator forced a replacement.
3. Preserve every unselected field byte-identically.
4. Emit a transactional lineage manifest per run.

### Viewer data-source switch

1. Add a client-folder root to the data-source session.
2. Switching re-resolves the loaded map against the chosen client and redraws.
3. Regeneration actions reuse the same pipeline with the current map as the target.

## Phases

- **Phase 0** — Corpus index probe over an operator folder (read-only manifest).
- **Phase 1** — Corpus-wide matcher (per-tile best donor across builds) + ledger.
- **Phase 2** — Selective transfer with lineage receipts (start with terrain+normals).
- **Phase 3** — Textures, layer masks/alpha, liquid transfer.
- **Phase 4** — Viewer data-source switch + regeneration buttons.
- **Phase 5** — Whole-corpus run + receipt.

## Validation

- Index covers every client/tile; a two-client tile query returns both.
- A known cross-era donor ranks first above the gate.
- Terrain-only run leaves texture/layer bytes identical; texture-only run leaves terrain identical.
- Lineage manifest names source and changed fields for every touched tile.

## Risks

- Minimap similarity is a candidate generator, not proof; the cell/WDL gate is mandatory.
- Clients without minimaps cannot be visually matched.
- Selective transfer must not drop MH2O/MFBO (use the byte-level writer, not a round-trip).