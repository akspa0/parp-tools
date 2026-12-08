# MPRR steep vs minimap terrain shadow — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over the harvested development
elevation corpus joined to real PM4 files. **Owning spec:** 306 (`FR-003`).
**Probe:** `data-harvester/scripts/mprr_steep_shadow_probe.py`.

## Question

The operator asked for the relationship between MPRR "steep" and the minimap tiles' baked terrain
shadow. This is the original, previously-unmeasured request.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/mprr_steep_shadow_probe.py --limit 400
```

Exit 0. For each tile that joins a corpus `rgb` (256x256) to a real PM4 file:

- build the MPRR steep mask (leaf type `0x05`) on the 512x512 grid and downsample 2x2 to 256x256;
- compute minimap luminance (`0.299R + 0.587G + 0.114B`) and its gradient magnitude;
- correlate steep with luminance (negative = steep is darker/shadowed) and with the gradient;
- controls: shuffled steep mask (seed 20261208) and wrong-tile steep mask (previous tile).

## Real output (207 joined tiles)

```
joined tiles: 207 (limit=400, seed=20261208)
mprr_steep_fraction: n=207 mean=+0.1089 median=+0.0690 p10=+0.0068 p90=+0.2581
corr(steep, minimap luminance): n=207 mean=-0.1104 median=-0.0765 p10=-0.4107 p90=+0.1444
corr(steep, minimap luminance gradient): n=207 mean=+0.2056 median=+0.1821 p10=+0.0000 p90=+0.4247
corr(shuffled steep, luminance): n=207 mean=+0.0001 median=+0.0000 p10=-0.0045 p90=+0.0048
corr(wrong-tile steep, luminance): n=206 mean=-0.0125 median=-0.0047 p10=-0.1213 p90=+0.0949
mean luminance on steep cells: n=207 mean=+0.3997 median=+0.3289 p10=+0.1341 p90=+0.7193
mean luminance on non-steep cells: n=207 mean=+0.4924 median=+0.4909 p10=+0.1533 p90=+0.8627
luminance delta (steep - non-steep): n=207 mean=-0.0928 median=-0.0518 p10=-0.3597 p90=+0.0893
lift over shuffled: -0.1105
lift over wrong-tile: -0.0979
tiles where steep is darker: 143/207 (0.691)
```

## Finding

**The correlation is real and negative.** MPRR steep cells are darker on the minimap:

- `corr(steep, luminance) = -0.1104` mean, against `+0.0001` shuffled and `-0.0125` wrong-tile —
  roughly 9x the shuffled control and 9x the wrong-tile control.
- Mean luminance on steep cells `0.3997` vs `0.4924` on non-steep cells: steep is **19% darker**
  in relative terms, a `-0.0928` absolute luminance delta.
- `143/207` tiles (69.1%) have steep darker than non-steep.
- `corr(steep, luminance gradient) = +0.2056`: steep areas also carry stronger shading gradients,
  which is what a baked slope shadow looks like.

So the minimap's terrain shadow is a usable, if weak, independent signal for MPRR steepness, and
MPRR steepness is a usable prior for where the minimap shadow should be.

## What this settles and what it does not

- **Settles:** steep↔shadow is a real negative correlation, not an artifact; both controls are
  near zero.
- **Does not settle:** whether the correlation is strong enough to drive terrain refinement. At
  `r = -0.11` it is a weak per-pixel signal; it is a prior, not a reconstruction.
- **Does not settle:** runtime/visual behaviour. No viewer, GPU or client proof is claimed.

## Residual gaps

- 207 of 270 corpus tiles join; the rest have no PM4 file.
- The probe uses the harvested corpus minimap, not a live client minimap.
