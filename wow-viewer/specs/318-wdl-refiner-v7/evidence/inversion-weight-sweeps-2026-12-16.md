# Receipt — Inversion weight sweeps (2026-12-16)

**Status**: tuning explored; deterministic inversion still not viewer-ready. No training, no depth regeneration.

## Changes

- `inversion.py`: `shape_weight` parameter (scale-invariant shading-pattern loss from v50 `shape_loss`, ignores absolute brightness/albedo).
- `v318_invert.py`: `--shape-weight` flag.

## Sweeps on tile 0_2 (Museum reference, lighting inferred 135°/65°)

### TV × fan weight

| tv | fan | photo MAE | height MAE | Laplacian | converged |
|---:|---:|---:|---:|---:|---|
| 0.002 | 0.02 | 0.056 | 2.56 | 3.21 | yes |
| 0.002 | 0.10 | 0.085 | 2.40 | 2.39 | yes |
| 0.01 | 0.10 | 0.090 | 2.39 | 2.28 | yes |
| 0.05 | 0.02 | 0.191 | 2.34 | 1.02 | no |
| 0.2 | 0.02 | 0.257 | 2.18 | 0.37 | no |

### Shape weight × fan weight (tv=0.002)

| shape | fan | photo MAE | height MAE | Laplacian | converged |
|---:|---:|---:|---:|---:|---|
| 0.0 | 0.02 | 0.056 | 2.56 | 3.21 | yes |
| 0.3 | 0.02 | 0.055 | 2.61 | 3.54 | yes |
| 0.9 | 0.10 | 0.097 | 2.45 | 2.72 | yes |

## Conclusion

The shape term does not help — the affine fit already removes brightness, and the residual error is geometric, not photometric. The TV/fan sweep shows a hard tradeoff: Laplacian below 1.5 requires TV ≥ 0.05, which breaks photometric convergence (MAE > 0.19). Best converged config remains tv=0.002, fan=0.02: photo 0.056, height MAE 2.56 yd, Laplacian 3.21.

**The inverse problem is underdetermined**: many height fields produce the same hillshade. More weight tuning will not fix it. The missing constraint is albedo — the authored minimap is albedo × hillshade, and we are fitting raw luma. The deterministic next step is to divide out the MCCV albedo (available in the donor archive as `mccv_rgb` and in real ADTs) before inversion, leaving pure hillshade. That is the "clean light variant" the amendment called for.

Verified: pytest 16/16, ruff clean. No training, no depth regeneration, no viewer proof.
