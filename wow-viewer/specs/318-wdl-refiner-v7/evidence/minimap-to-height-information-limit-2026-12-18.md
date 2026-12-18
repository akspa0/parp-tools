# Minimap → height: the wall is the input, not the trainer (2026-12-18)

**Status**: the operator killed the 200-epoch run at epoch 164. The model plateaued at
`val_total = 2.1033` from epoch 134. This receipt records the measurements that explain why:
the 0.5.3 minimap does not carry the height gradient at the detail scale, so the plateau is the
optimum, not a training failure.

## The run that plateaued

`models/v318-minimap-to-height` (`config.json`, `training_log.json`): 1,749 paired tiles
(1,567 train / 182 val), `MinimapHeightUNet` base 64 / 4 levels / GroupNorm (21,603,265 params),
batch 24 (autotune: 24 → 9.55 GB, 32 → 12.67 GB > 11.51 GB effective target), bf16, compile,
EMA 0.999, AdamW lr 3e-4, warmup 3 + cosine, loss `l1_abs` 0.25 + `l1_shape` 1.0 + `grad_rel` 1.0
+ `lap_rel` 0.5.

| Epoch | val total | val MAE (yd) | val shape MAE (yd) | val grad corr | val grad_rel | val lap_rel | val l1_abs | val l1_shape |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.017 | 154.9 | 38.7 | 0.007 | 1.550 | 1.385 | 1.549 | 0.387 |
| 11 | 2.285 | 148.5 | 38.4 | 0.035 | 1.021 | 1.017 | 1.485 | 0.384 |
| 51 | 2.180 | 112.4 | 32.9 | 0.130 | 1.050 | 1.040 | 1.124 | 0.329 |
| 101 | 2.131 | 92.7 | 30.3 | 0.141 | 1.070 | 1.052 | 0.927 | 0.303 |
| 134 | **2.103** | 89.3 | 29.4 | 0.152 | 1.069 | 1.044 | 0.893 | 0.294 |
| 164 | 2.114 | 89.6 | 27.6 | 0.166 | 1.088 | 1.052 | 0.896 | 0.276 |

The model learned the absolute elevation prior (`l1_abs` 1.55 → 0.89 = 89 yd) and a little
low-frequency shape (`shape_mae` 38.7 → 27.6 yd). The gradient terms never moved: `grad_rel`
stuck at ~1.07 and `lap_rel` at ~1.05. **A flat prediction (zero gradient) scores `grad_rel = 1.0`
and `lap_rel = 1.0`** — the model's high-frequency output is slightly worse than flat.

## What the model actually predicts

`best.pt` (epoch 134) on 8 validation tiles (`probe_model_prediction.py`):

| Tile | MAE (yd) | shape MAE (yd) | high-pass corr | grad corr | pred high-pass std (yd) | target high-pass std (yd) |
|---|---:|---:|---:|---:|---:|---:|
| Azeroth 24_53 | 35.9 | 34.6 | 0.132 | 0.318 | 0.3 | 1.3 |
| Azeroth 24_55 | 7.3 | 4.4 | 0.386 | 0.324 | 0.2 | 1.0 |
| Azeroth 25_49 | 494.2 | 0.0 | 0.189 | 0.188 | 0.0 | 0.0 |
| Azeroth 26_29 | 477.1 | 6.4 | −0.286 | −0.091 | 0.0 | 3.0 |
| Azeroth 26_30 | 479.9 | 0.6 | −0.105 | 0.049 | 0.0 | 0.5 |
| Azeroth 26_32 | 480.2 | 0.0 | 0.014 | 0.019 | 0.0 | 0.0 |
| Azeroth 27_44 | 494.2 | 0.0 | −0.032 | 0.030 | 0.0 | 0.0 |
| Azeroth 27_54 | 235.1 | 113.1 | 0.034 | 0.067 | 0.1 | 2.9 |

The prediction is a smooth low-frequency field; the high-frequency detail is ~10× too small and
uncorrelated with the target.

## The input does not contain the signal

All probes on the 0.5.3 paired tiles (`minimap_rgb` + `height_257`, 32 tiles, `output/tmp/probe_*.py`):

1. **Minimap luma vs the true hillshade** (`render_hillshade_torch` over a 8×5 azimuth/elevation
   grid): best mean Pearson **0.2035** at azimuth 225° / elevation 60°. The earlier 0.87–0.99
   reading was a zero-padded box-blur border artifact; with replicate padding it is 0.20.
2. **Alignment is correct**: D4 transform k=0 is best (0.2035 vs 0.03 for the other seven; 28/32
   tiles prefer k=0). Best sub-tile shift is (0, −1) at 0.2238 vs (0, 0) at 0.2035.
3. **Multi-scale** (box high-pass, replicate padding):

   | scale k | luma_hp vs shade_hp | luma_hp vs height_hp | luma_lp vs height_lp |
   |---:|---:|---:|---:|
   | 3 | 0.008 | −0.014 | −0.065 |
   | 5 | 0.058 | −0.046 | −0.056 |
   | 9 | 0.141 | −0.047 | −0.061 |
   | 15 | 0.176 | −0.039 | −0.076 |
   | 25 | 0.203 | −0.035 | −0.086 |
   | 41 | 0.213 | −0.037 | −0.112 |

   The shading correlation only appears at large scales (k ≥ 25); at the detail scale (k = 3–9)
   it is 0.01–0.14. The luma is *negatively* correlated with the height at every scale.
4. **Amplitude**: the luma high-pass std is 0.036; the hillshade modulation is
   `cos(elevation) × gradient ≈ 0.5 × 0.003 = 0.0015` — **24× smaller than the albedo texture**.
   The minimap is an albedo map with a weak hillshade overlay; the height gradient is buried in
   the painted texture.
5. **Raw luma vs height**: −0.071 mean (per-tile median 0.0, max 0.76).

## Conclusion

The minimap→height regression cannot learn the terrain detail because the detail is not in the
minimap. The model's plateau (`grad_rel ≈ 1.07`, `grad_corr ≈ 0.16`) is the optimum: it predicts
the low-frequency elevation prior from the albedo/biome and zero detail. No trainer, loss,
architecture or GPU budget changes this. This is consistent with the earlier failures of the
learned minimap→height converter (Spec 114/117/121/139/317) and with the 2026-12-16 Phase B
finding that the deterministic inversion's low height MAE came from the WDL fan, not the minimap
(its own contribution was 13× too rough).

The only minimap→height correlation with a strong signal is **tile identity**: the 2026-12-16
minimap-donor discovery matched 170 development tiles to donor minimaps at corr 0.8–0.997. That
is a lookup against a donor database, not a regression from the image.

## Honest limits

- The probes use 32 tiles (the first 32 sorted paired tiles); the 166-epoch training curve over
  all 1,749 tiles agrees with them.
- The hillshade forward model is the analytic-normal Lambert model in
  `harvester.v50.terrain_lighting_torch`; the client's actual minimap compositor may differ, but
  the measured correlation is low for every light direction in the grid.
- No accuracy claim is made for the checkpoint; it is a prior, not a terrain reconstruction.
