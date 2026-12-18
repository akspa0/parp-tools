# Reconstruction approach audit — what was tried, what was not

Companion to [`reconstruction-efforts.md`](reconstruction-efforts.md). That document records
*what happened*; this one audits the **approach space**: every method family that has been tried,
its measured outcome, and the combinations that have **not** been tried.

The target is the `development` map's terrain (1,496 WDT-indexed slots; 352 have an original root
ADT, 1,144 do not). The question is how to recover the 1,144 tiles' height from the game files.

> **Final decision (2026-12-18): the development-map lane uses development-map data only. 0.5.3
> is the pre-alpha restoration lane's data and is out of scope here.** See §4.

---

## 1. The information sources (measured)

| Source | What it carries | What it cannot carry | Evidence |
|---|---|---|---|
| `original_development` root ADT (466; 352 WDT-indexed) | Exact `MCVT`/`MCNR` terrain | Only 352 of 1,496 slots | Spec 308/317 |
| `development.wdl` (17×17 outer + 16×16 inner) | Coarse macro-elevation index | Detail; it is a 17×17 lattice | Spec 314/317 |
| Minimap PNG (2,132) | Authored visual record; **albedo-dominated** | Height detail: luma vs true hillshade 0.20 (0.5.3) / 0.39 (development); luma vs height −0.07 | 2026-12-18 probes |
| PM4 (616) | Placements, liquid heights, portal boundaries | Terrain Z (MPRR r=−0.029 vs MCNR) | Spec 324 |
| `_tex0.adt` (333) | `MCLY`/`MCAL`/`MTEX` texture layers | Height; but texture layers correlate with slope/biome | Spec 264/321 |
| `_obj0.adt` (426) | `MDDF`/`MODF` placements | Height | Spec 321 |
| `WL*` liquid bodies | Liquid planes | Terrain | Spec 317 A6 |
| Donor archive 0.5.3 (1,872 tiles) | Paired `minimap_rgb` + `height_257` + `wdl` + `normal_xyz` (1,749 tiles) | — | catalog audit 2026-12-18 |
| Donor archive 2.0.0 (3,384) | `mcvt` + `base_height` + `normal_xyz` + `wdl` | No `minimap_rgb` in the archive; **minimaps are in the client MPQ** via `md5translate.trs` | catalog audit + MPQ probe |
| Donor archive 3.0.1.8303 / .8334 (4,745 each) | `mcvt` + `base_height` + `normal_xyz` + `wdl` + `mccv_rgb` (752) | No `minimap_rgb` in the archive; **minimaps are in the client MPQ** via `md5translate.trs` | catalog audit + MPQ probe |
| 3.3.5 client | Minimaps in the MPQ (5,286 tiles extracted in T062) + terrain | Extraction directory deleted in the 2026-12-17 cleanup | Spec 318 T062 |
| Museum corpus (`335-dev`) | All 1,496 WDT slots | Source policy says not a source; it is the rebuild base | 2026-12-18 coverage correction |
| `development_synthesized_wdl.npz` | 2,035 development tiles' 17×17 WDL from Northrend 3.0.1.8303 prototype matches | Detail | Spec 266 |

**The paired-supervision fact (corrected 2026-12-18):** the *archive* has only 0.5.3 with
`minimap_rgb` populated (1,749 tiles), but **every client build has minimaps in its MPQs**, indexed
by `md5translate.trs` / `minimap.trs`. Verified: `extract-minimap-tiles` on the 3.0.1.8303 client
for Northrend read `md5translate.trs` (60,074 entries) and extracted **736/736** minimap tiles.
So the paired supervision is available for every build — read the minimap from the MPQ, the height
from the archive (or the MPQ). The "0.5.3 is the only paired revision" claim was an artifact of the
archive harvest, not a property of the builds.

**Data rule (operator 2026-12-18): no new datastores.** Read the client data from the MPQs
directly (C# `MpqArchiveCatalog` + `Md5TranslateResolver`), read the development map's own data
from the loose `original_development` files, and train against that. Do not recompress into a
zarr/v60 store.

---

## 2. The approaches tried

| # | Approach | Signal in | Measured outcome | Verdict | Artifact today |
|---|---|---|---|---|---|
| A1 | Whole-tile donor copy (Spec 308, 318 T061, 321 T013) | Donor ADT | 192/266 transferred, validate 192/192; operator rejected (sunk donors, wrong tiles, "cubism") | **Rejected** | `output/exports/development-rebuild/` |
| A2 | Chunk / paste donation (Spec 315 brush, 316 paste atlas, 319 chunk ledger/stitch) | Donor MCVT/MCNR/MCLY | 47 chunk-stitch tiles, 4,515 sourced / 7,517 hole; operator rejected ("cubism") | **Rejected** | `output/tmp/v319/` |
| A3 | Ghost-tile portal IDW (Spec 306/311) | PM4 `MSLK→MSPI→MSPV` | 44/59 tiles with geometry; 571 polygons; 13/44 portal Z within 5 yd of WDL | Partial | code |
| B1 | WDL normal-guided refiner (Spec 314) | WDL + normals | 0.85 yd Alpha / 1.62 yd Wrath vs WDL anchors | Works vs WDL | code |
| B2 | Donor residual transfer (Spec 314) | WDL + donor residual | 3.36 yd vs 28.05 raw copy | Works vs WDL | code |
| B3 | WDL trestle synthesis from Northrend 3.0.1 (Spec 266) | Minimap match → Northrend WDL | 2,035 development tiles synthesized | Built | `output/development_synthesized_wdl.npz` |
| C1 | Poisson shape-from-shading (Spec 264) | Minimap luma | Land r=0.33, MAE 31.74 yd, max 179.30 yd | **Dead end** | code |
| C2 | Alpha-decoupled shadow + calibrated elevation (Spec 264) | Minimap luma ÷ MCAL alpha | r=0.80, MAE 0.52–6.67 yd on 3 tiles | **Historical, receipt reset** | code |
| C3 | Deterministic photometric inversion (Spec 318) | Minimap luma + WDL fan | 1.24 yd MAE vs Museum, but Laplacian 2.57 vs 0.20 (13× rough); MAE came from the WDL fan | **Failed on roughness** | `inversion.py` |
| D1 | Learned minimap→height (Spec 114/117/121/139/317) | Minimap RGB | Repeated failures on real data | **Rejected** | — |
| D2 | Single-stage U-Net (Spec 264) | Minimap RGB | Relative r=0.90, but regression to the mean (81 yd MAE, 39 yd span vs 312 yd) | **Failed** | code |
| D3 | Two-stage residual (Spec 265) | RGB + Z_initial + normals | Tasks unchecked, no evidence | **Not completed** | code |
| D4 | `TrestleElevationUNet` (Spec 266/269) | **Minimap RGB + WDL trestle + photometric normals → ΔZ** | MAE 4.62–5.20 yd, r=0.88, span ratio 1.05–1.06 | **Best historical result** | code; checkpoints/datasets deleted |
| D5 | DepthAnything-v2 + WDL anchors (Spec 317) | Minimap → depth | WDL MAE 33.24 yd mean / 355.58 max | **Weak** | rebuild output |
| D6 | Minimap→height RGB-only (Spec 318, 2026-12-18) | Minimap RGB | Plateau val 2.10; grad_rel 1.07 (worse than flat); information limit | **Failed** | `models/v318-minimap-to-height/` |
| E1 | Minimap-donor match (Spec 318) | Minimap RGB | 170 strong matches (corr 0.8–0.997); T062 326 matches | **Strong signal** | `output/tmp/v318/` |
| E2 | Paint-region match (Spec 319 A6) | Native PAINT1 / alpha | 18 matched regions | Partial | code |
| E3 | Map lineage forensics (Spec 309) | Minimap + WDL | Lineage ledger | Diagnostic | code |
| F1 | Trellis.2 / Pixel3D generative 3D (Spec 267) | Minimap + WDL | Nodes built (5/5 tests); workflow not run | **Not run** | `comfyui_parp_nodes/` |
| G1 | Scaled-band / erasure hypothesis (Spec 304) | Donor terrain | Not proven | **Open** | research note |
| H1 | PM4 terrain Z (Spec 306/324) | PM4 | Ruled out (MPRR r=−0.029 vs MCNR) | **Ruled out** | receipts |

**Receipt status:** Spec 264/265/266 results are historical (the 2026-11-05 receipt audit reset
them); Spec 269 has a receipt; Spec 274 has a receipt but its training was operator-owned and not
run; Spec 267's nodes are tested but the workflow was never executed.

---

## 3. Where we have NOT tried

Ranked by the strength of the evidence that the gap matters.

### G1 — The WDL-conditioned residual model (pre-alpha lane, not the development map)

The one model that historically worked (D4: MAE 4.62–5.20 yd, r=0.88) used **six channels**:
minimap RGB + WDL trestle + photometric normals, predicting `ΔZ = Z_final − Z_trestle`. The
current Spec 318 model (D6) uses **RGB only** and dropped the WDL and normals. The 0.5.3 archive
has `wdl_outer_17`, `wdl_inner_16` and `normal_xyz` for all 1,749 paired tiles.

**Reclassified 2026-12-18:** this is the **pre-alpha restoration lane** (0.5.3 low-res image →
terrain), not the development map. The development map is not 0.5.3; its own paired supervision is
the 352 root ADTs + minimaps (G2). Do not use 0.5.3 data in the development-map lane.

### G2 — The target-domain training/validation set (the development map's own paired tiles)

The current model trains on 0.5.3 donor minimaps and validates on 0.5.3 tiles. The target is the
development map's own minimaps. Measured 2026-12-18: the development minimaps carry **~2× the
shading signal** of the 0.5.3 minimaps (raw luma vs hillshade 0.386 vs 0.2035; high-pass 0.44 vs
0.21 at k=41). The development map has 352 root ADTs with minimaps (28 non-flat in the first 48
loaded). The model has never been trained or validated on the target domain's own tiles.

**Untried:** train/validate on the development map's own paired tiles (352 root ADTs + minimaps),
with cross-validation. This is the only way to measure the target-domain ceiling.

### G3 — The alpha-mask-decoupled shadow signal as an input

Spec 264 measured that **78–82 % of minimap luminance contrast is driven by texture splat alpha
masks (`MCAL`), not terrain shading** (r=−0.78 to −0.82). `MinimapShadowStripper` removes the
texture splatting component. The current model takes raw RGB and has to learn to ignore the
albedo. The 0.5.3 archive has `alpha_256` (1,214 tiles) and `mcly_layer_mask` (1,872); the
development `_tex0.adt` has `MCAL` for 333 tiles.

**Untried:** feed the shadow-stripped luma (or the alpha-decoupled signal) as an input channel to
the current model.

### G4 — The photometric normals as an input channel

Spec 266 used photometric normals (2 channels) as input. The current model uses RGB only. The
0.5.3 archive has `normal_xyz` for all 1,749 paired tiles; at inference the normals would come
from the minimap shading or the WDL.

**Untried** in the current model.

### G5 — The 3.0.1 / 2.0.0 heights as additional supervision (pre-alpha lane, not the development map)

The 3.0.1 revisions have 4,745 tiles each with `mcvt` + `base_height` + `normal_xyz` + `wdl` in
the archive, and **their minimaps are in the client MPQs** via `md5translate.trs` (verified:
3.0.1.8303 Northrend 736/736 tiles extracted). So a 3.0.1 paired set is available by reading the
minimap from the MPQ and the height from the archive — no datastore needed.

**Reclassified 2026-12-18:** 3.0.1/3.3.5 are not the development map either. This is the
pre-alpha lane's supervision question. The development map's supervision is its own 352 root ADTs
+ minimaps (G2).

### G6 — The development map's own 271 real-terrain tiles as the evaluation set

The current model's val is 0.5.3 tiles. The target metric is the development map's 271
real-terrain tiles. The model was never evaluated there. The Spec 264 receipt claims r=0.80 on
`development_16_33`, but the receipt audit reset it.

**Untried:** evaluate the current checkpoint (and any new model) on the development map's 271
real-terrain tiles (minimap → height vs the real ADT height). This is the honest target-domain
test.

### G7 — The WDL normal-guided refiner (Spec 314) on the development map's own WDL

Spec 314's normal-guided refiner got 0.85 yd Alpha / 1.62 yd Wrath vs WDL anchors. The development
WDL is 17×17 + 16×16. The Spec 317 rebuild's WDL MAE was 33.24 yd. The refiner was applied to
Alpha/Wrath, not to the development map's own WDL.

**Untried:** run the Spec 314 refiner on the development map's own WDL (1,496 tiles) and measure
against the 271 real-terrain tiles. The WDL is coarse, so this is a low-frequency baseline, but it
is deterministic and cheap.

### G8 — The synthesized WDL (`development_synthesized_wdl.npz`, 2,035 tiles) as the macro prior

The file exists on disk (2,035 tiles, 17×17 outer, similarity, origin_tile, source). It was built
in Spec 266 from Northrend 3.0.1.8303 prototype matches. The current Spec 318 model does not use
it. The development map's own WDL is 17×17; the synthesized WDL is from the prototype matches.

**Untried:** use the synthesized WDL as the macro prior for the development map's tiles (the
`TrestleElevationUNet` approach).

### G9 — The scaled-band / erasure-factor hypothesis

The operator's hypothesis that the development map was produced by scaling/erasing bands of donor
terrain. Not proven. The amplifier exists in the Archaeology workbench. If true, the inverse
(un-scale/un-erase) would recover the donor terrain.

**Untried:** test the hypothesis on the 271 real-terrain tiles vs the matched donor tiles (is the
development height a scaled/erased version of the donor height?).

### G10 — The 0.5.3 donor tiles for the matched development tiles, with a Z-fit

The minimap-donor match found 170/326 strong matches. The T061 whole-tile transfer used 3.0.1
donors (192/266) and skipped the 0.5.3 donors ("30 donor-is-0.5.3-zarr"). The 0.5.3 is the Alpha
era; the development map is a Cataclysm-era map. The 0.5.3 donor heights might be the closest to
the development heights.

**Untried:** the 0.5.3 donor tiles for the matched development tiles, with a Z-fit and the
minimap-donor match. (The operator rejected the whole-tile donor lane, but the audit records it as
the one strong signal.)

### G11 — The `_tex0.adt` texture layers as a height proxy

The texture layers (rock on steep slopes, snow on peaks, water at low elevation) correlate with
height. The `_tex0.adt` has `MCAL`/`MCLY` for 333 tiles. The current model does not use the
texture layers.

**Untried:** use the `_tex0.adt` texture layer IDs / alpha as input features (for the 333 tiles
that have them).

---

## 4. Final decision (2026-12-18)

**The development-map lane uses development-map data only. 0.5.3 is the pre-alpha restoration
lane's data and is out of scope here.**

**Why the audit was 0.5.3-heavy (the mistake).** The donor archive has exactly one revision with
paired `minimap_rgb` + `height_257`: 0.5.3 (1,749 tiles). The 2.0.0/3.0.1 revisions have heights
(`mcvt` + `base_height`) but no minimaps. When the minimap→height model needed paired supervision,
0.5.3 was the only paired set in the archive, so the model, the probes and the audit all used it
as the reference domain. That is a data-availability bias, not a property of the development map.
The development map's own minimaps are a different rendering and carry ~2× the shading signal
(raw luma vs hillshade 0.386 vs 0.2035; high-pass 0.44 vs 0.21 at k=41). The development map's own
paired supervision is the 352 root ADTs + minimaps, and it was never used.

**The decision:**

1. The development-map lane's supervision is the development map's own 352 root ADTs + 2,132
   minimaps, the development WDL, the Museum base (all 1,496 slots), the 1,337-tile rebuild, and
   `development_synthesized_wdl.npz` (2,035 tiles).
2. 0.5.3 is parked for the pre-alpha restoration lane. The 0.5.3-based gaps (G1, G5) are
   reclassified as pre-alpha-lane gaps, not development-map gaps.
3. The minimap→height regression is stopped (the information limit).
4. The next bounded step is a read-only target-domain measurement: on the development map's own
   352 root ADTs + minimaps, measure the minimap→height ceiling with the alpha-decoupled shadow
   signal (`MinimapShadowStripper`, Spec 264). If the held-out development-tile correlation is
   useful (r ≥ 0.7), train a target-domain model on the 352 tiles; if not, the development map's
   terrain is the Museum base + the 1,337-tile rebuild and the 1,144 tiles are not recoverable
   from the minimap.
5. No training run is authorized by this decision; the measurement is read-only.

G3 (alpha-decoupled shadow) and G2 (target-domain paired set) are the development-map gaps. G7/G8
(deterministic WDL baselines) are the next tier. G9 is a structural hypothesis that needs a direct
test before any model work. G10 is the donor lane the operator rejected; it is recorded, not
recommended.

---

## 5. Honest limits

- The 2026-12-18 probes use 32–48 tiles; the 166-epoch training curve over all 1,749 tiles agrees
  with them.
- The historical Spec 264/265/266 numbers are not receipt-verified (the 2026-11-05 audit reset
  them); the Spec 269 receipt is the only verified TrestleElevationUNet result.
- The v60 Zarr store, the TrestleElevationUNet checkpoints and the 3.3.5 minimap extraction are
  gone from disk; reproducing D4 or G5 requires re-harvesting.
- No accuracy claim is made for any checkpoint currently on disk.
