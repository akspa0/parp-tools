# Paste ↔ minimap route — bite-sized plan (2026-12-16)

**Operator directive**: "build the correlation between pastes and minimaps then use minmaps to
drive terrain pastes, no?" — the minimap is the authored visual record; the pastes are the terrain
patterns. Correlate the two, then use the target's minimap to select the donor terrain.

**What we know so far**

- The exact-hash alpha atlas (quantise 0.25) only matched flat paint regions; the `cc0eb189`
  "macro piece" was a quantisation artifact (a gradient 0.15–0.28 and a flat 0.267 collapsed into
  one bucket). Retracted.
- Per-layer correlation search: `development_0_0/0_1/1_0/2_0` match 0.5.3 Azeroth same-coordinate
  tiles at detail 0.71–0.75 with all layers 0.88–1.0 (real multi-layer matches, verified visually
  on `1_0`). Weaker matches: 50_29 → 3.0.1 Azeroth 43_28 (0.418), 50_14 → Northrend 22_21 (0.375).
- The 3.3.5 donor minimap PNGs (`minimaps-donor/`) cover Azeroth 24_53–44_30 and many are dark or
  empty; the earlier minimap "matches" (mae<1) were black-to-black. Not usable as-is.
- Only the 0.5.3 revision carries both `alpha_256` (the paste) and `minimap_rgb` (the rendered
  terrain) — that pair is the training data for the paste↔minimap correlation.

## Pieces

1. **[done] Verify the minimap signals.** 0.5.3 `minimap_rgb` ≠ 3.3.5 donor PNGs (different eras);
   3.3.5 archive has no `alpha_256`/`minimap_rgb`; donor PNG coverage is partial and dark.
2. **Paste ↔ minimap correlation on 0.5.3.** For each 0.5.3 Azeroth tile, read `alpha_256` +
   `minimap_rgb`; per chunk compute the alpha signature and a minimap descriptor (4×4×3
   downsample); aggregate per pattern → the pattern's mean minimap appearance. Output:
   `paste-minimap.parquet`.
3. **Minimap → paste query.** For each development tile's minimap, per chunk compute the same
   descriptor and find the pattern whose mean minimap appearance correlates best (correlation is
   invariant to the era colour shift). Output: per-chunk paste assignment + donor tile.
4. **Donor terrain for the matched paste.** For each matched chunk, take the donor's
   `height_257`/`normal_xyz` (Z-fit to the target's WDL anchors) and write the 257×257 field.
5. **Apply + validate.** Write the ADTs, `adt validate`, determinism, evaluate. Operator owns the
   viewer verdict.

## Constraints

- No depth regeneration. No training without operator approval.
- C# owns ADT parsing; Python never reads ADT binaries.
- One concern per step; validate after each step.
