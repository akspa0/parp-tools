# Spec 325 — Full 1,241-Tile Trestle Residual Refiner Apply (2026-12-27)

**Status:** implementation + bounded CPU smoke **LANDED**; full 1,241-tile CUDA apply and
`MinimapLab build-map` are **prepared, operator-owned, not run**. No GPU training, no `build-map`,
no MPQ harvests, no viewer/real-client proof is claimed here.

**Landed model:** 6-channel `TrestleElevationUNet`, EMA weights from
[`trestle-residual-dev-v1/last.pt`](../../../output/minimap-lab/runs/trestle-residual-dev-v1/last.pt)
(epoch 60, 4,698,387 params), T6 `suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)`
([`trestle_spike_suppression.py`](../../../data-harvester/src/harvester/v60/trestle_spike_suppression.py),
[`t6-spike-suppression-2026-12-27.md`](t6-spike-suppression-2026-12-27.md)).

**Delegation note:** default delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high
reasoning effort was unavailable in this session; this bounded slice ran on fallback
`tencent/hy4.1-flash` in the primary context.

## Files added (disjoint write scope)

- [`trestle_residual_apply.py`](../../../data-harvester/src/harvester/v60/trestle_residual_apply.py):
  canonical-guarded 1,241-tile discovery, exact `v325_trestle_residual.build_features` 6-channel
  parity, EMA loader, batched inference, T6 suppression, `<x>_<y>/h_mcvt_pred.npy` writer with
  sibling factor copy, complete pred-dir copy, and metrics JSON.
- [`v325_apply_refiner_full.py`](../../../data-harvester/scripts/v325_apply_refiner_full.py):
  CLI (`--check`, `--limit 8 --device cpu`, full `--device cuda`, `--guide-root`, `--pred-dir`,
  `--checkpoint`, `--out-dir`, `--metrics-out`).
- [`test_v325_apply_refiner_full.py`](../../../data-harvester/tests/v60/test_v325_apply_refiner_full.py):
  7 focused tests (canonical guard, 1,241 discovery, 6-channel parity, T6 + exact anchors,
  output layout/dtype/sibling copy, metrics, real-corpus preflight).
- This receipt.

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_apply_refiner_full.py -q` | 0 | `7 passed in 6.27s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/trestle_residual_apply.py scripts/v325_apply_refiner_full.py tests/v60/test_v325_apply_refiner_full.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_apply_refiner_full.py --check` | 0 | `ok: true`, `canonical_corpus: original_development`, `wdl_tiles: 1241`, `gt_tiles: 292`, `pred_tile_folders: 1890`, `checkpoint_epoch: 60`, `in_channels: 6`, `parameters: 4698387`, `spike_limit: 6.0`, `residual_scale: 0.6` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_apply_refiner_full.py --limit 8 --device cpu --out-dir ../output/tmp/refiner-smoke-pred --metrics-out ../output/tmp/refiner-smoke-metrics.json --no-copy-unrefined` | 0 | `tile_count: 8`, `gt_tiles: 4`, `sibling_files_copied: 56`, `finite_heights: true`, `mae_mean: 2.6127442717552185`, `r_mean: 0.9652681052684784`, `roughness_ratio_mean: 0.7984249869605431`, `spike_tiles: 0`, `model_added_spike_tiles: 0`, `anchor_mae: 0.0`, `anchor_max_abs: 0.0`, `anchor_exact: true` |
| On-disk smoke verification (`np.load` over 8 output folders) | 0 | 8 `development\<x>_<y>` folders, each with 8 factor files; `h_mcvt_pred.npy` shape `(257, 257)`, dtype `float32`, `np.array_equal(height[::16, ::16], h_wdl_257[::16, ::16]) == True` for all 8 |

**CPU smoke metrics are a wiring check only** (first 8 canonical WDL tiles, 4 with real `h_mcvt`);
they are not the 1,241-tile or 54-held-out benchmark. Full-corpus MAE/r/roughness remain
operator-owned via the CUDA apply below.

| Criterion | Evidence | Result |
|---|---|---|
| Strict `original_development` provenance, 1,241 WDL tiles | `--check` `wdl_tiles: 1241`, `canonical_corpus: original_development`; `test_canonical_guard_rejects_noncanonical_tile`, `test_discover_1241_wdl_tiles` | PASS |
| 6-channel feature parity with landed trainer | `test_six_channel_feature_parity` (`torch.equal` against `v325_trestle_residual.build_features`) | PASS |
| EMA epoch 60 weights + T6 `suppress_spikes(6.0, 0.6)` | `--check` `checkpoint_epoch: 60`; `test_t6_suppression_and_exact_anchors` (exact match to direct `suppress_spikes`) | PASS |
| Exact 17×17 WDL anchors + finite 257×257 float32 heights | smoke `anchor_mae: 0.0`, `anchor_max_abs: 0.0`, `anchor_exact: true`, `finite_heights: true`; on-disk dtype/shape/anchor check | PASS |
| 0 model-added spikes | smoke `spike_tiles: 0`, `wdl_spike_tiles: 0`, `model_added_spike_tiles: 0` | PASS (8 tiles) |
| Complete tile folders for `build-map` | smoke `sibling_files_copied: 56` (7 siblings × 8 tiles); `test_output_layout_shape_dtype_and_sibling_copy` verifies byte-identical siblings + unrefined tile copy | PASS |
| Metrics JSON with real `h_mcvt` comparison | [`refiner-smoke-metrics.json`](../../../output/tmp/refiner-smoke-metrics.json); `test_metrics_json` | PASS |
| Full 1,241-tile CUDA apply + full ADT build | operator-owned commands below | NOT RUN |

## Operator-owned PowerShell 7 commands

### (a) Full 1,241-tile CUDA apply

Writes 1,241 refined `development\<x>_<y>\h_mcvt_pred.npy` plus all 1,890 factor tile folders
(1,241 refined + 649 unrefined copied verbatim) into `$refinedPredDir`, and writes full-corpus
metrics to `$metricsOut`. Expect `tile_count: 1241`, `total_pred_tiles: 1890`, `anchor_exact: true`,
`finite_heights: true`, `model_added_spike_tiles: 0`.

```powershell
$repoRoot       = 'I:\parp\parp-tools'
$harvesterDir   = Join-Path $repoRoot 'wow-viewer\data-harvester'
$refinedPredDir = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-pred-trestle-residual-t6'
$metricsOut     = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-pred-trestle-residual-t6-metrics.json'

Set-Location -LiteralPath $harvesterDir
uv run python -u scripts/v325_apply_refiner_full.py `
  --device cuda `
  --batch-size 8 `
  --out-dir $refinedPredDir `
  --metrics-out $metricsOut
if ($LASTEXITCODE -ne 0) { throw "refiner full apply failed with exit code $LASTEXITCODE" }
```

### (b) Full ADT build from the refined pred-dir

Flags verified in [`Program.cs:561`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:561)–[`596`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/Program.cs:596)
and the Spec 328 proof pack
([`operator-proof-pack-2026-12-27.md`](../../328-donor-area-locks/evidence/operator-proof-pack-2026-12-27.md), §0 and §2).
`MapBuilderCommand.cs:1715` selects `h_mcvt_pred.npy` first, so the refined heights feed terrain
while `n_mcnr_pred.npy`, `a_albedo_pred.png`, `m_obj_pred.png`, donor surfaces, objects and liquid
stay on the base factor pipeline. Real ADTs are preserved by default (`--no-preserve-real-adts`
absent), as are guide overlays, object transfer and surface/texture/liquid transfer.

```powershell
$repoRoot       = 'I:\parp\parp-tools'
$minimapLabProj = Join-Path $repoRoot 'wow-viewer\tools\minimap-lab\WowViewer.Tool.MinimapLab\WowViewer.Tool.MinimapLab.csproj'
$refinedPredDir = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-pred-trestle-residual-t6'
$guideMapDir    = Join-Path $repoRoot 'wow-viewer\test_data\original_development\World\Maps\development'
$donorManifest  = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-donors-guarded.json'
$pm4Placements  = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-pm4-placements.json'
$lockManifest   = Join-Path $repoRoot 'wow-viewer\src\viewer\WoWViewer\bin\Debug\net10.0-windows\output\development.donor-locks.json'
$runOut         = Join-Path $repoRoot 'wow-viewer\output\minimap-lab\dev-map-trestle-residual-t6'
$guideReport    = Join-Path $runOut 'guide-report.json'
$buildLog       = Join-Path $repoRoot 'wow-viewer\specs\325-development-map-terrain-lane\evidence\build-map-trestle-residual-t6-2026-12-27.log'

dotnet run --project $minimapLabProj -c Debug -- `
  build-map --pred-dir $refinedPredDir --map development --out $runOut `
  --guide-map-dir $guideMapDir `
  --donor-manifest $donorManifest `
  --donor-lock-manifest $lockManifest `
  --pm4-placements $pm4Placements `
  --guide-report $guideReport 2>&1 | Tee-Object -FilePath $buildLog
if ($LASTEXITCODE -ne 0) { throw "build-map failed with exit code $LASTEXITCODE" }
```

`--donor-lock-manifest` is optional and authoritative only when the operator has exported a
non-empty lock manifest (Spec 328 §1); omit that line if no locks are authored. Append
`` `--pred-tiles-only `` to skip guide-only tiles if a smaller output is wanted. `$clientRoot`
(`H:\CLIENTS`) is runtime configuration read from the donor manifest's `ClientRoot` fields, never
a `build-map` flag.

**Proof boundary:** code-level tests, read-only preflight, and an 8-tile CPU wiring smoke only.
Full 1,241-tile CUDA metrics, full ADT assembly, visual acceptance, and real-client proof are
operator-owned and not claimed.
