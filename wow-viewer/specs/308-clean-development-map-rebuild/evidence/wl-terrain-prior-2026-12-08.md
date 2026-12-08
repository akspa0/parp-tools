# WL* terrain prior — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 308 (`FR-009`–`FR-011`, `SC-006`).
**Probe:** `data-harvester/scripts/wl_terrain_prior_probe.py`.

## Operator correction

> "in user story 2 for speckit plan 308, you totally missed out on the WL* signals, and the ~+/-
> 2.7 Z height data that usually exists above and below the liquids on any map terrain - there are
> WLW files at 0 sea level, where we have no terrain signals yet, but the WLW that places water at
> that point, implies that terrain exists 2.7 Z units ABOVE the water plane and below it, by
> design, so we literally have a reference for missing terrain data..."

User Story 2 only mentioned PM4 portal links and MPRR liquid. It now also covers the `WL*` plane
as a terrain prior (`FR-009`–`FR-011`, `SC-006`).

## Method

`wl_terrain_prior_probe.py` reads every `WLW`/`WLM`/`WLL` file in the development map folder
(16-byte header, block count at `+8`, 360-byte blocks of 16 vertices), computes each body's mean
plane Z, maps it to a tile, and flags tiles with **no real development ADT** (the Museum ADT is a
reconstruction, not a real signal). The prior band is `planeZ ± 2.7` yd.

```
uv run python scripts/wl_terrain_prior_probe.py
```

## Real output

```
WL* files: 70
tiles with a WL* body: 76
  with a terrain signal: 61
  prior-only (no ADT): 15
    17_15: planeZ=0.133 band=[-2.567, 2.833]
    17_16: planeZ=0.133 band=[-2.567, 2.833]
    17_17: planeZ=0.133 band=[-2.567, 2.833]
    17_18: planeZ=0.133 band=[-2.567, 2.833]
    17_19: planeZ=-0.002 band=[-2.702, 2.698]
    17_20: planeZ=-0.002 band=[-2.702, 2.698]
    18_15: planeZ=0.133 band=[-2.567, 2.833]
    18_16: planeZ=0.234 band=[-2.466, 2.934]
    18_17: planeZ=0.133 band=[-2.567, 2.833]
    18_20: planeZ=-0.002 band=[-2.702, 2.698]
    19_16: planeZ=1.347 band=[-1.353, 4.047]
    19_18: planeZ=-96.325 band=[-99.025, -93.625]
    19_19: planeZ=-163.734 band=[-166.434, -161.034]
    20_16: planeZ=1.347 band=[-1.353, 4.047]
    34_48: planeZ=78.796 band=[76.096, 81.496]
  WLW at ~0 sea level: 3
manifest: output/exports/atlas/wl_terrain_prior.json
```

## What this settles

- **Settles:** 76 tiles carry a `WL*` body; 61 have a real development ADT, **15 are prior-only**.
- **Settles:** the 0-sea-level `WLW` bodies (`17_15..17_18` at `0.133`, `17_19`/`17_20`/`18_20`
  at `-0.002`) give a ±2.7 yd terrain band even where no real terrain signal exists.
- **Settles:** the deep bodies (`19_18` −96.3, `19_19` −163.7) and the high one (`34_48` 78.8)
  give their own bands, not sea level.
- **Does not settle:** writing the flat prior into the clean map. The current clean map keeps the
  Museum terrain for these tiles; the prior is recorded for the future minimap-based model.
- **Does not settle:** the minimap-based deterministic model. It is not designed or built yet.

## Next bounded step

For the 15 prior-only tiles, either (a) write a flat MCVT prior at `planeZ` (marked `prior-only`),
or (b) keep the Museum terrain and carry the prior as model input. The operator decides which the
clean map should carry.