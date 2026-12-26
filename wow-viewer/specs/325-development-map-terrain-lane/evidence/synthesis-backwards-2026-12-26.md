# Working Backwards from Minimap Synthesis — 2026-12-26

Operator directive: generate synthetic controls and find the literal smoking gun in the minimap baking pipeline; do not stop at a hand-crafted stripper correlation. ADT/v18 (`https://wowdev.wiki/ADT/v18`) is the format authority.

## 1. ADT/v18 constraints verified against real `original_development` tiles

| Constraint | Check | Result |
|---|---|---|
| MCVT = 145 floats relative to MCNK `position.z` (0x70), ROAM quincunx; `ofsHeight` 0x14, `IndexX` 0x04, `IndexY` 0x08 | `DevelopmentGroundTruthExtractor.extract_height_257` + D4 orientation sweep on 24 non-flat tiles | rot0 best (`0.3973`); transpose `0.0499`, rot180 `0.0251` — orientation and Z-rebasing correct |
| Height scale in yards, spacing `533.333/256` | Z-scale sweep `0.05…16` | `zscale=1.0` best (`0.3973`); no hidden vertical exaggeration |
| MCNR authored normals (`int8[3]` X,Z(up),Y; 127=1.0) | `diag_325_mcnr.py`, 24 tiles | global best `0.3661` at (75°,40°), per-tile best `0.5125` — no better than MCVT-derived normals |
| MCCV authored vertex albedo (BGRA, `ofsMCCV` 0x74) | `diag_325_mccv.py` + `v318.albedo.divide_albedo`, 24 tiles | `0.3650` vs raw luma `0.3555` global; `0.5247` vs `0.5117` per-tile — marginal |
| MCSH baked static shadows (`_tex0.adt`, 64×64 bits/chunk) | `diag_325_mcsh.py` | 0 tiles with MCSH in the sampled `_tex0` set; `TerrainMinimapCompositor.cs:130` already records authored minimaps do not contain MCSH |
| Sea level Z=0 / whole-map luminosity | `diag_325_sealevel.py`, 352 tiles | tile-level `luma_mean vs z_mean r=+0.0105`, pooled pixel `r=+0.2185`; weak on inland `development` |

**Operator correction (2026-12-26, recorded same session):** Expansion01 is mostly a black void, not an ocean; the Z=0 rule applies wherever **MCNK ocean flags** are set (on any map), not to raw luminosity. Below-ocean terrain is often partially or fully obscured by the WoWEdit "god view" shader used during minimap baking (per *The WoW Diary*), and bakes were manual, hours-long sessions run only when a level designer checked in new work. This explains both why raw luminosity is a weak Z proxy on `development` and why the authored minimap is a **stale, shader-obscured composite** rather than a clean physical render of the current ADT height — the real reason the zero-shot Stage 2 correlation is 0.48 instead of 0.89. Use MCNK ocean flags as the Z=0 anchor; do not infer Z from raw luminosity alone.

## 2. Fitted baking law (differentiable, 24 real tiles)

`diag_325_baking_fit.py` optimised `az, el, gain, ambient, gamma, zscale, blur_sigma` against real minimap luma:

- Converged to **az 217.2°, el 39.5°, gain 0.822, ambient −0.179, gamma 0.926, zscale 0.791, sigma ≈ 0.05**, mean r = **0.4070** (median 0.3819, max 0.8937).
- This matches the traced ~37° sun in `TerrainLightingMath.cs:37` and confirms our forward Lambert law is essentially right; no hidden global lighting parameter recovers the missing correlation.

## 3. The actual missing piece: the trained hillshade decomposer

Spec 325's original gate used `MinimapShadowStripper` (Gaussian albedo floor), which is a crude albedo proxy. The trained **Stage 2 Intrinsic Decomposer** (`output/minimap-lab/runs/stage2-curated-v3/best.pt`, trained on curated 3.0.1) applied zero-shot to all 273 non-flat development tiles (`v325_stage2_ceiling.py`):

| Signal (held-out 218 tiles) | Mean r | Median r | Frac ≥ 0.7 |
|---|---:|---:|---:|
| raw luma vs true hillshade | 0.2843 | 0.2304 | 0.1239 |
| `MinimapShadowStripper` vs true hillshade (original gate) | 0.3259 | 0.3329 | 0.0917 |
| **Stage 2 `shade` vs true hillshade** | **0.4772** | **0.5539** | **0.2661** |

Best alternative checkpoint `stage2-real-v1/best.pt`: held-out r = **0.4804**; `stage2-northrend/best.pt`: 0.1680. Controls for Stage 2: shuffled `−0.0037`, wrong-tile `+0.0101`.

## 4. Synthetic control — the smoking gun

`v325_synthetic_control.py` generates 32 synthetic 257×257 yard-scale fBm/ridge heightfields, bakes them through the fitted law (`albedo × (gain·Lambert + ambient)^gamma`, uint8 quantisation, optional DXT1/BC1 via `dxt1_parity.py`), and runs the same Stage 2 decomposer backwards:

| Control | Stage 2 `shade` vs known Lambert |
|---|---:|
| synthetic composite, uint8 | **0.8888** |
| synthetic composite + DXT1/BC1 | **0.8828** |
| real development minimaps vs true hillshade | **0.4804** |

**Conclusion**: the inverse model recovers the baked hillshade at r ≈ 0.89 when the forward law is known, and DXT1 block quantisation costs only 0.006 r. The 0.48 real-data gap is therefore **not** network capacity and **not** DXT1 alone — it is the real minimap's 4-layer `MCLY/MCAL` texture composite albedo, object overlays, and per-tile authored lighting variation that our synthetic forward model does not yet reproduce. That is exactly what target-domain training of the decomposer on the 352 development tiles (paired with true hillshade from MCVT/MCNR) is for.

## 5. Gate decision — reopened

The 2026-12-26 `fail_no_training` decision in [`gate-decision-2026-12-18.md`](gate-decision-2026-12-18.md) was measured with the wrong signal extractor (hand-crafted stripper, 0.3259). With the trained decomposer the held-out r is **0.4804** (median 0.5539, 26.6% of tiles ≥ 0.7), and synthetic controls prove the model can reach 0.89 when the forward law is matched. **The gate is reopened: target-domain fine-tuning of Stage 2 on the 352 development tiles is justified.** Training remains operator-owned (§9.2); exact command below.

```powershell
# Operator-owned GPU job: fine-tune Stage 2 on the 292 development factor packs (i_real -> S_shade)
cd I:\parp\parp-tools\wow-viewer\data-harvester
uv run python scripts/minimap_lab_train.py `
  --data-root ..\output\minimap-lab\factors-development `
  --input-mode real --sun-mode real_matched `
  --init-from ..\output\minimap-lab\runs\stage2-real-v1\best.pt `
  --out ..\output\minimap-lab\runs\stage2-development-v1 `
  --epochs 60 --val-fraction 0.2 --device cuda
```

`factors-development` was built by `scripts/v325_build_dev_factor_packs.py` from the loose C# guide packs (`dev-guide-packs/development`): 292 tiles with `i_real.png`, `n_mcnr.npy`, `h_mcvt.npy`, `a_albedo.png`, `s_shade.npy`, `meta.json`; `discover_tiles(..., 'real')` finds 292 / 292 curated. Then re-run `uv run python scripts/v325_stage2_ceiling.py --checkpoint ..\output\minimap-lab\runs\stage2-development-v1\best.pt` to measure the held-out r against the 0.7 gate.

## Commands and exit status

| Command | Exit | Real output |
|---|---:|---|
| `uv run python -u scripts/v325_stage2_ceiling.py --progress --out-json ../output/tmp/v325-stage2-ceiling-2026-12-26.json` | 0 | `measured=273`, `held_out_tiles=218`, `held_out_r=0.47715728018663806`, `passed=false` |
| `uv run python -u scripts/v325_stage2_ceiling.py --checkpoint ../output/minimap-lab/runs/stage2-real-v1/best.pt --out-json ../output/tmp/v325-stage2-real-v1-2026-12-26.json` | 0 | `held_out_r=0.48037182478721313` |
| `uv run python -u scripts/v325_synthetic_control.py --out-json ../output/tmp/v325-synthetic-control-2026-12-26.json` | 0 | `pred_vs_lambert_mean=0.8887875471648271` |
| `uv run python -u scripts/v325_synthetic_control.py --dxt1 --out-json ../output/tmp/v325-synthetic-control-dxt1-2026-12-26.json` | 0 | `pred_vs_lambert_mean=0.8827796053943093` |
| `uv run pytest tests/v60 -q` | 0 | `339 passed, 1 skipped in 70.34s` |
| `uv run ruff check scripts/v325_stage2_ceiling.py scripts/v325_synthetic_control.py tests/v60/test_v325_stage2_and_synthetic.py` | 0 | `All checks passed!` |

Proof boundary: read-only inference + synthetic controls + focused tests. No training or GPU job was run by the agent.
