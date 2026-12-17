# Fresh-eyes diagnosis — why the current matcher is a pile of shit (2026-12-17)

**Operator**: "our current matcher is a pile of shit, please for the love of christ, just look at
this with fresh eyes, look at the data and its structure and come up with a fresh method of
patching and matching and everything else."

This is a read-only probe of the real data on disk (`output/tmp/v319/`, `output/zarr/donor-archive/`)
plus the landed A2–A5 matchers. No code was changed. The fresh method is in
[ADR 319 paint-region matching](../../../docs/architecture/adr-319-paint-region-matching-2026-12-17.md)
and spec Amendment A6.

## 1. What the data actually is

### 1.1 The development map

| Fact | Value |
|---|---|
| Dev tiles (root ADTs) | 466 |
| Real-terrain tiles | 271 |
| Blank tiles | 195 |
| Tiles with **any** alpha paint | **57** (all real-terrain; 0 blank) |
| Painted chunks | 6,926 / 119,296 (5.8%) |
| Graded chunks (`0 < v < 255`) | 6,252 |
| Unique painted chunk signatures | 5,825 |
| Painted-chunk connected components | 92 (sizes 1…256) |
| Chunk layer-count histogram | 0: 101,994 · 1: 10,302 · 2: 4,128 · 3: 1,237 · 4: 1,635 |
| Painted-chunk layer counts | 2: 4,062 · 3: 1,235 · 4: 1,629 |
| Painted alpha bytes | graded 16,855,050 · binary 255: 2,545,592 |

The paint is **fractal brush work** (roads, rivers, fields, towns), not flat blankets. Rendered
max-over-layers canvases (`output/tmp/v319/probe_renders/`):

- `dev_50_14_alpha.png` — dense, detailed authored terrain paint (a copied shipping tile).
- `dev_48_24_alpha.png` — sparse soft blobs with bright streaks (pre-alpha sketch paint).
- `dev_53_41_alpha.png` — bright brush strokes (river/road).

### 1.2 The donor corpus (zarr archive, present tiles)

| Build | `alpha_256` | `minimap_rgb` | `height_257` | `mcvt`/`mcnr`/`normal_xyz` |
|---|---:|---:|---:|---:|
| `0_5_3_3368` | 1,214 | 1,758 | 1,863 | 0 / 0 / 1,872 |
| `2_0_0_5610` | 2,292 | 0 | 0 | 3,384 |
| `3_0_1_8303` | 3,218 (Northrend 736) | 0 | 0 | 4,745 |
| `3_0_1_8334` | 3,218 (Northrend 736) | 0 | 0 | 4,745 |
| `3_3_5` | 0 | 0 | 0 | 1 |

The current native-paint matcher dumped **20** 3.0.1 tiles (`donor-301-native-wide`) — 0.4% of the
3.0.1 `alpha_256` corpus. The 0.5.3 archive (the closest era to the pre-alpha dev map) is not
dumped at all.

### 1.3 The dev paint is NOT byte-identical to the donor paint

- Donor 3.0.1 native paint (20 tiles): 4,300 painted chunks, 2,892 unique signatures.
- Exact chunk-signature overlap dev↔donor: **1 signature** — the generic all-0/all-255 blanket
  (634 dev chunks).
- The A4 "real cross-build brush pattern" (dev `53_41` → Northrend `32_28`, 7 chunks, alpha MAE
  0.0) is that generic blanket: the ledger signature is all-zeros layer 0 + all-255 layer 1.
- The A5 top candidate (dev `48_24` window (9,8) layer 2 → Northrend `40_20` window (8,6) layer 2,
  canvas MAE 0.00166) is a **false positive**: 15 of 16 chunks have no layer 2 on either side;
  only chunk (3,0) has a real (imperfect) match (max diff 54, 1,635 nonzero diffs). The MAE is
  dominated by shared zeros.

### 1.4 The US1 exact-hash ledger is dominated by generic signatures

- 208,128 rows; 16,510 scored (all exact); 15,106 sourced / 702 contested / 53,568 hole.
- 16,299 / 16,510 scored rows flagged `inconsistent_region`.
- **92% of scored rows go to one donor tile** (Azeroth `25_56`, 15,195 rows) — the generic flat
  height.
- Alpha channel: 1,309 scored, all exact, all score 1.0. Top donor tiles: Azeroth `24_53` (748),
  Northrend `22_17` (458), Azeroth `2_1` (62), Northrend `15_25` (34), Northrend `27_29` (7).
- The real alpha matches: dev `47-49/24-25` → Northrend `22_17` (6 tiles, 458 chunks); dev
  `52-54/40-42` → Azeroth `24_53` (4 tiles, 64 chunks). Dev `15-17/34` → Azeroth `24_53` (681
  chunks) is the generic default alpha `4808d265`.

### 1.5 The dev map is a collage of whole tiles copied from shipping maps

Spec 318 minimap match: 326 strong matches (266 blank, 60 real-terrain), 14 copied regions with
constant offsets. The dev map's real-terrain tiles are copied from shipping maps; the blank tiles
are copied from shipping maps too (the minimap was copied, the terrain was stripped).

## 2. Why the current matcher fails

1. **It matches absence, not presence.** The A5 canvas MAE is computed over the whole 256×256
   canvas. Most chunks have < 3 layers, so the layer-2 canvas is mostly zeros on both sides. The
   MAE is dominated by shared zeros. The "informative" gate (1% graded) is too weak: a 4×4 canvas
   with 1 painted chunk passes (1.7% graded). The mass/IoU gates don't fix it because both sides
   are sparse in the same way. Result: 315,016 windows scanned → 9,752 informative → 11 candidates,
   and the top candidate is 15/16 empty chunks.
2. **It requires byte-exact / near-exact alpha.** The dev paint is pre-alpha; the donor paint is
   later-era. The brush patterns are *similar* but not byte-identical. Exact chunk-signature
   overlap is 1 signature (the generic blanket). The A5 near-exact canvas matches are single-chunk
   coincidences.
3. **It only indexes 20 donor tiles.** 0.4% of the 3.0.1 `alpha_256` corpus; the 0.5.3 archive is
   not dumped at all.
4. **It uses a fixed 4×4 window with a constant chunk offset.** The dev paint is sparse and the
   brush stamps are at arbitrary positions. A 4×4 window requires 16 chunks to align at the same
   offset. The real unit is the painted region (connected component) or the brush stamp.
5. **It matches layer_index by layer_index.** The layer order may differ across builds. The
   matcher should compare layer-agnostic paint (union/max over layers).
6. **It ignores the other signals.** The dev map has height (chunk-dump), normals, minimaps, WDL.
   The donor corpus has height, normals, alpha, minimaps (0.5.3), textures. The matcher only uses
   alpha paint.
7. **The patching is wrong.** The stitch plan places per-chunk donor chunks into the dev tile,
   with holes for unmatched chunks. The "byte-copy fast path" copies the whole donor tile when one
   donor covers 100% of sourced chunks — the whole-tile copy the operator rejected. The dev tile's
   existing terrain is not used as a base; the donor chunks are pasted into a flat lattice.
8. **The "swath" concept is wrong for the data.** The dev paint is sparse: 57 tiles have paint,
   and the paint is mostly single-chunk or small clusters. A "swath" of 4+ identical chunks is
   rare (only the generic blanket). The real unit is the **painted region** (connected component
   of painted chunks) or the **brush stamp** (a single chunk's alpha pattern, or a small cluster).

## 3. What the data supports

- The dev paint is the authored record of the pre-alpha terrain (roads, rivers, fields, towns).
- The dev paint is sparse and the donor paint is dense: the dev paint is a *subset* of the donor
  paint (the dev map only painted the areas that mattered).
- The dev paint's brush patterns are *similar* to the donor paint's brush patterns (same brush
  family, same shape), but not byte-identical.
- The dev map's height/normals/minimaps are available; the donor corpus's height/normals/alpha/
  minimaps are available.
- The dev map is a collage of whole tiles copied from shipping maps (Spec 318 minimap match).

## 4. The fresh method (summary)

**Match the painted region (the brush work), not the whole canvas; score over the painted
footprint, not the whole canvas; index the whole corpus; and patch the matched region into the
target tile.**

1. **Unit**: painted region = 4-connected component of painted chunks (92 in the dev map).
2. **Descriptor**: masked, layer-agnostic, native-resolution alpha field + gradient orientation
   histogram; normalized; translation/rotation/scale-invariant.
3. **Index**: whole corpus (3.0.1 + 0.5.3 + 2.0.0) coarse index from zarr `alpha_256`; fine
   verification from native 64×64 paint.
4. **Matching**: coarse-to-fine, translation-invariant, masked similarity (masked MAE, masked
   correlation, mask IoU, density ratio); corroborate with height/normal/minimap; no hard minimap
   gate.
5. **Patching**: place the matched region (donor chunks) into the target tile; base = dev tile's
   existing terrain (real) or flat at the WDL anchor (blank); Z-fit; feather; provenance.
6. **Assembly**: `northrend_prealpha` map folder (WDT/WDL/ADTs/minimaps).

Full design: [ADR 319 paint-region matching](../../../docs/architecture/adr-319-paint-region-matching-2026-12-17.md).
