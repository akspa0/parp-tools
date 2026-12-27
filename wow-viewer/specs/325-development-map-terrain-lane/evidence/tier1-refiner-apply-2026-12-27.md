# Spec 325 Amendment A3 — Tier 1 Refiner Apply CLI (2026-12-27)

**Deliverable:** the missing consumer for the 48 PASSing Tier 1 neighbor-continuation trestles.
Applies the landed Trestle Residual refiner (EMA weights, epoch 60) with edge-windowed ΔZ and
T6 `suppress_spikes(6.0, 0.6)`, then writes 257×257 little-endian float32
`<x>_<y>/h_mcvt_pred.npy` folders in the exact layout consumed by `MinimapLab build-wdl`.

## Implementation

- [`tier1_refiner_apply.py`](../../../data-harvester/src/harvester/v60/tier1_refiner_apply.py):
  canonical-corpus-guarded loader (`load_tier1_dataset` + `canonical_source_ok` on every tile
  and neighbor, frozen `no-wdl-v1` splits, exact 48-stem trestle set, `trestle`/`lattice17`
  validation, input edge gate), 6-channel `build_features`, `TrestleElevationUNet` EMA loader,
  `edge_anchor_window`, `predict_windowed_delta`, `refine_tile`, `evaluate_refined`,
  `write_build_wdl_heights`, `check_inputs`.
- [`v325_tier1_apply_refiner.py`](../../../data-harvester/scripts/v325_tier1_apply_refiner.py):
  CLI with `--check`, `--limit`, `--device`, `--trestle-dir`, `--checkpoint`, `--out-dir`,
  `--metrics-out`, `--spike-limit`, `--residual-scale`.
- [`test_v325_tier1_apply_refiner.py`](../../../data-harvester/tests/v60/test_v325_tier1_apply_refiner.py):
  6 focused tests (edge-windowing / pinned edges unchanged after suppression, spike suppression
  integration, output layout/shape/dtype, blank exclusion + canonical guard, gate pass/fail).

**Edge windowing.** `edge_anchor_window()` follows the `wdl17_prior._ANCHOR_WINDOW` separable
`arange(257) % 16` pattern but uses `sin²(πt/16)` so the window vanishes **with zero slope** at
every 17×17 lattice node and all four borders. The windowed residual is identically zero on all
continuation-controlled cardinal edges before `suppress_spikes` runs; zero slope also prevents
`suppress_spikes`' border relaxation from moving pinned edges even under a +50 yd synthetic
residual (covered by a focused test). Interior 17×17 nodes are pinned smoothly, matching T6.

**Roughness diagnostic.** 22 of the 48 harmonic trestles are perfectly flat (constant neighbor
edge profile), so the T6 roughness *ratio* to the trestle has a zero denominator. Absolute
roughness is reported for every tile; the `≤ 1.2` ratio criterion is evaluated over
non-flat-reference tiles only, with both counts recorded explicitly in the metrics JSON.

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_tier1_apply_refiner.py -q` | 0 | `6 passed in 2.03s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/tier1_refiner_apply.py scripts/v325_tier1_apply_refiner.py tests/v60/test_v325_tier1_apply_refiner.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_tier1_apply_refiner.py --check` | 0 | `{"ok": true, "canonical_corpus": "original_development", "trestle_tiles": 48, "blank_excluded": 11, "measured_edges": 51, "refiner_paired_samples": 266, "checkpoint_epoch": 60, "spike_limit": 6.0, "residual_scale": 0.6, "gate_limit_yd": 2.0, "height_filename": "h_mcvt_pred.npy"}` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_tier1_apply_refiner.py --limit 2 --device cpu --out-dir ../output/tmp/tier1-refiner-smoke-2026-12-27 --metrics-out ../output/tmp/tier1-refiner-smoke-2026-12-27.json` | 0 | `evaluated_tiles: 2`, `measured_edges: 4`, `gate_passed: true`, `gate_failures: []`, `tiles_written: 2` (`03_01/h_mcvt_pred.npy`, `12_48/h_mcvt_pred.npy`) |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `383 passed, 1 skipped in 55.47s` |

Raw smoke metrics: [`output/tmp/tier1-refiner-smoke-2026-12-27.json`](../../../output/tmp/tier1-refiner-smoke-2026-12-27.json).
Written smoke heights: `output/tmp/tier1-refiner-smoke-2026-12-27/03_01/h_mcvt_pred.npy` and
`12_48/h_mcvt_pred.npy` — both verified `(257, 257)`, `float32` (`<f4`), C-contiguous, finite.

## Real measured refined-output metrics (2-tile CPU smoke, 4 continuation-controlled edges)

| Metric | Measured on refined output | Threshold | Result |
|---|---:|---:|---|
| Gate ΔZ (continuation-controlled vertices) | **0.0 yd** max / mean / median / p95 / p99 | ≤ 2 yd | PASS |
| Per-tile gate ΔZ | `03_01`: 0.0 yd; `12_48`: 0.0 yd | ≤ 2 yd | PASS |
| Raw ΔZ (all vertices, includes 2 pre-existing `03_01` corpus corner seams) | 60.0 yd max, 15.0 yd mean, 0.0 yd p99 | diagnostic | reported |
| Model-added spike tiles (Laplacian > 25 yd) | **0** (0 spike tiles total) | 0 | PASS |
| Refined `laplacian_max_abs` | 1.0830 yd max, 1.0386 yd mean | ≤ 6.0 clamp / 25 diagnostic | PASS |
| Roughness ratio (non-flat-reference tile `03_01`) | **1.0036** | ≤ 1.2 | PASS |
| Flat-reference tiles (zero trestle roughness denominator) | 1 (`12_48`), absolute roughness 0.0044 yd | diagnostic | reported |
| Absolute roughness (all tiles) | 0.2195 yd max, 0.1120 yd mean | diagnostic | reported |
| Refined ΔZ vs trestle | 0.4513 yd max, 0.3401 yd mean | diagnostic | reported |
| 17×17 anchor MAE vs trestle | **0.0 yd** | exact | PASS |

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| Refined-output edge continuity ΔZ ≤ 2 yd | 0.0 yd max over 4 measured edges / 2 tiles; `gate_failures: []` | PASS |
| T6 spike suppression `suppress_spikes(6.0, 0.6)` | 0 model-added spikes, max Laplacian 1.0830 yd, roughness ratio 1.0036 ≤ 1.2 | PASS |
| 6-channel refiner feature parity | `build_features` from `v325_trestle_residual.py`; EMA epoch 60 from `trestle-residual-dev-v1/last.pt` | PASS |
| Canonical corpus only | `load_tier1_dataset` + `canonical_source_ok`; `--check` ok on 48 trestles, 11 blank excluded, 266 paired refiner samples | PASS |
| `MinimapLab build-wdl` output contract | `<x>_<y>/h_mcvt_pred.npy`, (257, 257) `<f4` C-contiguous finite; `WdlBuilderCommand.SelectHeightmapFileInFolder` + `BareTileNameRegex` verified | PASS |
| Focused tests / lint | 6 passed; `All checks passed!`; full `tests/v60` 383 passed, 1 skipped | PASS |

## Operator-owned next commands (PowerShell 7 — prepared, NOT run)

**(a) Full 48-tile CUDA apply** (operator owns GPU jobs):

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python -u scripts/v325_tier1_apply_refiner.py --device cuda `
  --out-dir ../output/tmp/tier1-refiner-heights-2026-12-27 `
  --metrics-out ../output/tmp/tier1-refiner-apply-2026-12-27.json
```

Expected: 48 folders `<x>_<y>/h_mcvt_pred.npy` under
`wow-viewer/output/tmp/tier1-refiner-heights-2026-12-27`, `gate_passed: true`,
`gate_failures: []`, refined gate ΔZ ≤ 2 yd on all 51 continuation-controlled edges.

**(b) Follow-up `MinimapLab build-wdl`** (C# tool not run by this slice):

```powershell
dotnet run --project I:/parp/parp-tools/wow-viewer/tools/minimap-lab/WowViewer.Tool.MinimapLab/WowViewer.Tool.MinimapLab.csproj -- `
  build-wdl `
  --heights-dir I:/parp/parp-tools/wow-viewer/output/tmp/tier1-refiner-heights-2026-12-27 `
  --out I:/parp/parp-tools/wow-viewer/output/tmp/tier1-refiner-development.wdl
```

## Proof boundary

Canonical-corpus read-only evaluation + focused tests + bounded 2-tile CPU smoke writing NPZs
under `output/tmp/`. No GPU training, MPQ harvest, ADT/WDL write, viewer, visual, FPS, audio, or
real-client proof is claimed. The full 48-tile CUDA apply and the `MinimapLab build-wdl` run
remain operator-owned.
