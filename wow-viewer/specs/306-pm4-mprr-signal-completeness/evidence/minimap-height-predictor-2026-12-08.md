# Can the minimap predict terrain height? — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 306 (`FR-003`).
**Probe:** `data-harvester/scripts/minimap_height_predictor_probe.py`.

## Question

The operator asked to use the minimap to predict height. This measures what a deterministic
least-squares model can do with the minimap alone.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/minimap_height_predictor_probe.py
```

Exit 0. Loads the harvested development elevation corpus (270 tiles, `rgb` 256×256, `z` 257×257),
builds per-pixel features from the minimap (luminance, luminance gradient, 5×5 local variance, R, G,
B, bias), fits a closed-form ridge least-squares model on an 80% split (seed 20261208), and reports
the error on the held-out 20%.

## Real output

```
tiles: 270 (train 216, test 54)
pixels: train 14155776, test 3538944
weights: [256.2023, 437.9147, -959.5104, -167.3574, 136.9605, -187.2022, 25.6711]
test mean |dZ|: 104.753 yd
test median |dZ|: 63.063 yd
test p90 |dZ|: 214.261 yd
test correlation: 0.2017
mean-height baseline |dZ|: 105.725 yd
improvement over baseline: 0.972 yd
```

## Finding

**The minimap alone does not predict height.** A linear model on luminance, gradient, local
variance and RGB reaches `r = 0.2017` and a mean error of `104.75` yd, against a mean-height
baseline of `105.73` yd — an improvement of **0.97 yd**, i.e. essentially nothing.

The minimap is a top-down shaded texture. It encodes slope shading and object colour, not absolute
elevation. The earlier probes agree: MPRR steep correlates with minimap shadow at `r = -0.11`, and
the height residual is relief-dominated (`r = +0.64` against relief, not against the minimap).

**What would work:** the minimap as a *residual* signal on top of a real base (WDL/MPRL/ADT), not as
a standalone height source. That is a trained model, which is operator-owned.

## What this settles and what it does not

- **Settles:** a deterministic linear minimap→height model is not usable (0.97 yd over baseline).
- **Does not settle:** whether a trained model on the same features could do better. The corpus
  exists; the training is operator-owned.
- **Does not settle:** the ghost tiles — they have no minimap in the development corpus.
- No runtime, visual or client proof is claimed.

## Residual gaps

- The model is linear; a nonlinear or convolutional model is untested.
- The corpus `z` is downsampled 2×2 to match the 256×256 minimap.
