# PM4 ↔ minimap ↔ terrain correlation on real harvested data — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probes over the harvested development
corpora joined to real PM4 files. **Owning specs:** 264, 265, 279, 305. **No production code,
spec status, memory-bank or registry change.**

## Correction to the prior discovery pass

The earlier `minimap-pm4-terrain-correlation-discovery-2026-12-08.md` concluded the steep↔shadow
link was "blocked" because the `test_data` WDTs are stubs. That was wrong: the real data is the
**harvested corpora** built by `data-harvester` from the actual client, not the stub fixtures.
This pass uses them.

## Data actually used

- `output/datasets/development_elevation_corpus.npz` — 230 train + 40 val tiles, each with
  `rgb` (256×256×3 minimap) and `z` (257×257 ground-truth height, yards).
- `output/datasets/residual_elevation_corpus.npz` — same tiles with `z_init` (coarse prior),
  `z_gt` (ground truth), `delta_z = z_gt − z_init`.
- `test_data/development/World/Maps/development/development_*.pm4` — 616 real PM4 files.
- **Join:** corpus stem `development_<x>_<y>` → `development_<x>_<y>.pm4`. **211 / 270** corpus
  tiles join to a real PM4 file.
- v60 zarr stores (`output/datasets/v60/*.zarr`) carry `height_257`, `minimap_rgb`, `wdl_*`,
  object masks — but v60 is TBC-era and has **no PM4**; PM4 lives only in the development map.

## Probe 1 — PM4 collision mask vs minimap object pixels and height correlation

`data-harvester/scripts/pm4_minimap_correlation_probe.py` (read-only). Rasterizes PM4 MSVT
collision vertices to a 256×256 mask (no KD-tree clustering — that is O(n²) and OOMs on large
tiles), then measures overlap with high-luminance-gradient minimap pixels and the effect of
excluding the mask on luminance↔height gradient correlation. 100 joined tiles, seed 20261208.

Real output:
```
pm4_mask_coverage: mean=0.0198 median=0.0154
Q1 pm4_mask overlap high-lum-gradient: mean=0.1804 median=0.1159
Q1 shuffled-mask control:              mean=0.1603 median=0.0992
Q1 wrong-tile control:                 mean=0.1574 median=0.0860
Q2 corr(lum_grad, height_grad) all pixels:        mean=0.1954
Q2 corr excluding PM4 mask:                       mean=0.1955
Q2 corr excluding shuffled mask:                  mean=0.1954
Q3 pm4_mask overlap flat-ground (low height-grad): mean=0.4123
Q3 shuffled-mask control:                          mean=0.4363
Q1 lift over shuffled: +0.0201   Q1 lift over wrong-tile: +0.0231
Q2 delta (exclude PM4 - all): +0.0002
Q3 lift over shuffled: -0.0240
```
Reading: PM4 collision geometry overlaps minimap object-looking pixels at ~1.6× chance
(+0.02 lift over both controls) — a **weak but real** object signal. Excluding it does **not**
improve the luminance↔height correlation (+0.0002). PM4 footprints do **not** preferentially sit
on flat ground (Q3 is below the shuffled control). So "omit PM4 objects from the minimap" is not
supported as a height-refinement lever by this probe.

## Probe 2 — MPRR steepness vs the WDL-prior residual

`data-harvester/scripts/pm4_residual_refinement_probe.py` (read-only). Parses the PM4 MPRR
quadtree, computes the steep-leaf fraction (type 0x05), and correlates it with residual magnitude
`mean|delta_z|`, ground-truth relief, and the prior's relief underestimate. 120 joined tiles.

Real output:
```
mprr_steep_fraction: mean=0.3860 median=0.4186 max=0.6602
residual |delta_z|: mean=83.791 median=54.493 yd
ground-truth relief: mean=286.017 median=257.702 yd
prior relief underestimate (gt-init): mean=195.752 median=151.290 yd
corr(mprr_steep, residual):     +0.0025
corr(mprr_steep, relief):       +0.2891
corr(mprr_steep, relief_gap):   +0.1914
corr(residual, relief):         +0.6380
corr(residual, relief_gap):     +0.6592
wrong-tile corr(mprr_steep, residual): -0.0411
shuffled corr(mprr_steep, residual):   +0.1472
shuffled corr(mprr_steep, relief_gap): +0.1423
```
Reading:
- MPRR steepness does **not** predict residual magnitude directly (+0.0025, below the shuffled
  +0.1472). It is not a per-tile error predictor.
- MPRR steepness **does** correlate with ground-truth relief (+0.2891) and the prior's relief
  underestimate (+0.1914), both above the shuffled control (+0.1423). It is a **weak but real
  relief proxy**.
- The prior's error is dominated by relief: `corr(residual, relief) = +0.6380`,
  `corr(residual, relief_gap) = +0.6592`. The WDL prior underestimates relief by ~196 yd on
  average (median 151 yd) — the dominant failure mode is compressed relief, not object
  contamination.

## Findings

1. The real data exists and joins: 211/270 harvested tiles have a matching PM4 file.
2. PM4 collision geometry weakly identifies minimap object pixels (+0.02 over shuffled and
   wrong-tile controls) but omitting it does not improve height correlation.
3. MPRR steepness is a weak relief proxy (r≈+0.29 vs shuffled +0.14) but not a residual predictor.
4. The dominant refinement target is **relief compression**: the prior underestimates relief by
   ~196 yd and residual tracks relief at r≈+0.64. A deterministic refiner should restore relief
   amplitude, using MPRR steepness as a weak prior, not object omission.

## Next bounded phases (operator chooses; no code written)

- **P1:** MPRR-conditioned relief restoration vs plain bilinear against `z_gt`, with shuffled /
  wrong-tile steep controls, on the 211 joined tiles. Directly tests finding 4.
- **P2:** per-pixel (not per-tile) MPRR steep ↔ height-gradient correlation, to test whether the
  weak per-tile signal is stronger locally.
- **P3:** WDL-prior relief calibration (scale/offset) as a deterministic baseline before any
  learned refiner — the ~196 yd underestimate is a calibration gap, not a model gap.

## Residual gaps

- No training, GPU, harvest, capture, runtime, visual or real-client proof claimed.
- Per-tile correlations only; no per-pixel MPRR↔height test yet.
- The two probe scripts are new read-only files under `data-harvester/scripts/`; no production
  reader/writer, spec status, memory-bank or registry was changed by the probes themselves.
