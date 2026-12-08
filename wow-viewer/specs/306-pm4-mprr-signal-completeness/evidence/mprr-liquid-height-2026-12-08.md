# MPRR liquid-leaf height is grounded in Z — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 306 (`FR-003`).
**Probe:** `data-harvester/scripts/mprr_liquid_height_probe.py`.

## Question

The operator asked whether we are ignoring `WL*` data for proper liquid heights — i.e. whether the
MPRR liquid-leaf height needs `WL*` to be grounded in Z.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/mprr_liquid_height_probe.py
```

Exit 0. For every PM4 tile with liquid leaves (MPRR leaf type bit `0x08`), the probe reads the
quarter-yard height at `+0x04`, reads the companion ADT's `MH2O` layer `heightLevel` for the same
chunk, and compares them where the leaf rectangle overlaps the chunk's 32×32 MPRR block.

## Real output

```
tiles with liquid leaves: 100
liquid leaves: 76463
tiles with no companion ADT: 0
tiles with no MH2O: 26
leaf/layer comparisons: 54065
  within 0.25 yd: 53359/54065 (0.987)
  mean |dZ|: 0.658 yd
  median |dZ|: 0.049 yd
  max |dZ|: 305.467 yd
```

## Finding

**The MPRR liquid-leaf height is already grounded in Z.** The quarter-yard value at `+0x04` matches
the ADT's `MH2O` liquid surface within 0.25 yd on **53,359 of 54,065 comparisons (98.7%)**, with a
median miss of **0.049 yd**. The quarter-yard scale is correct and the height is a real liquid
surface, not an arbitrary code.

So `WL*` is **not** needed to ground the MPRR liquid height. The remaining use for `WL*` is the
**26 tiles that have MPRR liquid leaves but no `MH2O`** — there the MPRR height is the only liquid Z
we hold, and `WL*` (or the MPRR height itself) can fill it.

The `max |dZ| = 305 yd` is a small number of mismatched leaf/layer pairs (the probe pairs every leaf
overlapping a chunk with every layer in that chunk, so a chunk with two liquid bodies at different
heights produces a large delta for the non-matching pair). The median and the 98.7% rate are the
meaningful numbers.

## What this settles and what it does not

- **Settles:** the MPRR liquid height is a grounded liquid surface (98.7% within 0.25 yd of MH2O).
- **Settles:** `WL*` is not required to ground it.
- **Does not settle:** the 26 tiles with liquid leaves and no MH2O — those need a fill, and the MPRR
  height is the natural source.
- **Does not settle:** per-vertex liquid heights (the probe uses the flat `heightLevel`, not the
  `MH2O` exists-bitmap per-vertex heights).
- No runtime, visual or client proof is claimed.

## Residual gaps

- The probe does not read `WL*` bodies; it compares against `MH2O` only.
- The 305 yd outliers are pairing artifacts, not a measured error rate.
