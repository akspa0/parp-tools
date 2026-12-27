# Wayfinder T4 / Q7 — WDL17 Prior Implementation Receipt (2026-12-27)

**Question:** Implement the Tier 2 WDL17 Prior dataset, compact model, and acceptance gate for the
590 zero-neighbor no-WDL development tiles on the frozen `no-wdl-v1` benchmark, plus exact
operator-owned GPU training commands.

**Resolution:** LANDED (implementation + CPU smoke + focused tests only). **No GPU training was
run and no real-corpus accuracy result is claimed.** The gate is wired to fail closed to the
Museum/rebuild fallback; the operator owns the GPU run that decides whether Tier 2 ships.

## Implementation

- [`wdl17_prior.py`](../../../data-harvester/src/harvester/v60/wdl17_prior.py):
  - `load_frozen_benchmark` / `verify_dataset`: strict `original_development` provenance guard on
    every tile's `meta.json`, frozen `no-wdl-v1` version/split-list verification, 4×4 block
    leak-freedom, and exact parity with the 212/54 non-flat `h_mcvt` split anchor (19 val blocks).
  - `assemble_context`: explicit 3×3 tile-neighborhood mosaic `(3, 51, 51)` — luma17,
    sign-invariant gradient magnitude, and a validity mask where out-of-bounds, missing, and
    blank-minimap neighbors are zeroed with mask `0.0`. Blank paired tiles are excluded from
    training/gating by the cross-cutting Blank Minimap Exclusion (962 train / 210 val paired
    non-blank tiles from the 1,241 real paired WDL tiles).
  - `Wdl17PriorNet`: 88,737-parameter CNN over the 51×51 mosaic with a 9-cell global context MLP
    fused at the bottleneck; predicts the normalized 17×17 WDL lattice `h_wdl_257[::16, ::16]`.
    Trainer supports AMP bf16/fp16, EMA, warmup+cosine LR, resume, and deterministic seed 325.
  - `suppress_wdl17_prediction`: corner-aligned bilinear upsample (`align_corners=True`, so
    `[::16, ::16]` maps exactly to the 17×17 lattice), a pre-upsample lattice Laplacian guard
    (`LATTICE_SPIKE_LIMIT = 200.0`), and the landed T6 contract
    `suppress_spikes(pred, wdl, spike_limit=6.0, residual_scale=0.6)`. The predicted residual
    relative to real WDL17 is windowed to vanish at every anchor node before `suppress_spikes`
    so anchor pinning cannot manufacture a discontinuity/spike; exact WDL anchors are preserved.
  - `evaluate_gate`: explicit pass/fail on held-out WDL17 r ≥ 0.7 mean, MAE ≤ 25 yd, 0
    model-added spike tiles (per-tile, 25-yd Laplacian limit), 17×17 roughness ratio ≤ 1.2,
    exact WDL anchors (`anchor_mae == 0.0`), and deranged shuffled + wrong-tile controls
    `|r| ≤ 0.05`. Any failure sets `fail_closed_action = "Museum/rebuild fallback (Tier 2 stopped)"`.
- [`v325_wdl17_prior.py`](../../../data-harvester/scripts/v325_wdl17_prior.py): `--check`,
  bounded CPU smoke (`--epochs 1 --device cpu --limit ...`), `--print-gpu-command`, and the full
  operator GPU command shape (AMP/EMA/resume/cosine, frozen deterministic split).
- [`test_v325_wdl17_prior.py`](../../../data-harvester/tests/v60/test_v325_wdl17_prior.py):
  9 focused tests (canonical guard, split parity/leak-freedom/drift, 3×3 OOB+blank context,
  model shape/size, gate pass/fail, controls, spike suppression + anchor exactness).

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_wdl17_prior.py -q` | 0 | `9 passed in 7.28s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/wdl17_prior.py scripts/v325_wdl17_prior.py tests/v60/test_v325_wdl17_prior.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_wdl17_prior.py --check` | 0 | `{"ok": true, "version": "no-wdl-v1", "canonical_corpus": "original_development", "paired_train_non_blank": 962, "paired_val_non_blank": 210, "tier2_zero_neighbor": 563, "blank_minimap": 107, "val_blocks": 19, "context_shape": [3, 51, 51], "luma_cache_tiles": 1890}` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_wdl17_prior.py --epochs 1 --device cpu --limit 32 --out-json ../output/tmp/wdl17-prior-smoke-2026-12-27.json` | 0 | `1/1 train=0.8854 val=0.5188 r=-0.0179 mae=165.26 gate=FAIL`; JSON metrics written to `output/tmp/wdl17-prior-smoke-2026-12-27.json` (`smoke: true`, `parameters: 88737`, `wdl_anchor_mae: 0.0`, `shuffled_control_r: -0.0194`, `wrong_tile_control_r: 0.0240`, `fail_closed_action: "Museum/rebuild fallback (Tier 2 stopped)"`) |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_wdl17_prior.py --print-gpu-command` | 0 | exact PowerShell 7 operator command below |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `370 passed, 1 skipped in 32.60s` |

The 1-epoch / 32-tile CPU smoke is a wiring check only: it uses real `no-wdl-v1` data and
produces real JSON metrics, but its `r`/MAE/spike values are an untrained model and **are not an
accuracy result**.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| Canonical corpus only, no client-root loose files | `canonical_tile_ok` on all 1,890 `meta.json`; `test_canonical_corpus_guard`, `test_load_frozen_benchmark_rejects_non_canonical_provenance`; `--check` exit 0 | PASS |
| Frozen `no-wdl-v1` 4×4 leak-free split parity | `load_frozen_benchmark` checks version, split lists, `val_blocks` (19), block disjointness, 212/54 `h_mcvt` anchor parity; `test_leak_free_split_parity_and_dataset_verification` | PASS |
| 3×3 context with explicit OOB/blank handling | `assemble_context` `(3, 51, 51)` luma/grad/valid mosaic; `test_context_assembly_3x3_oob_and_blank_handling` (corner valid=4, blank neighbor masked) | PASS |
| Compact minimap→WDL17 model | `Wdl17PriorNet` 88,737 params, `(B, 17, 17)` output; `test_model_forward_shape_and_compact_size` | PASS |
| Gate pass/fail + fail-closed policy | `evaluate_gate` 7 explicit criteria; `test_gate_passes_on_perfect_predictions_with_clean_controls`, `test_gate_fails_closed_on_degraded_predictions` | PASS |
| Shuffled / wrong-tile controls | Deranged shuffled control + cyclic wrong-tile control, `|r| ≤ 0.05`; `test_controls_detect_wrong_tile_prediction_mapping` | PASS |
| Spike suppression integration + exact anchors | `suppress_wdl17_prediction` → `suppress_spikes(6.0, 0.6)`; `test_spike_suppression_integration_and_anchor_exactness` (0 model-added spikes, `wdl_anchor_mae == 0.0`, roughness ≤ 1.2) | PASS |
| Held-out WDL17 r ≥ 0.7 / MAE ≤ 25 yd on real corpus | **Operator-owned GPU run required**; not claimed here | PENDING |

## Exact operator-owned PowerShell 7 GPU command

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester; uv run python -u scripts/v325_wdl17_prior.py --device cuda --epochs 60 --batch-size 16 --lr 3e-4 --amp --ema-decay 0.995 --resume --out-dir ../output/minimap-lab/runs/wdl17-prior-dev-v1 --out-json ../output/tmp/wdl17-prior-gate-2026-12-27.json
```

If `gate_passed` is `false` in `output/tmp/wdl17-prior-gate-2026-12-27.json`, stop Tier 2 and use
the Museum/rebuild fallback for the 563 non-blank zero-neighbor tiles (keeping PM4 Z calibration
on the 19 anchor-rich tiles). No post-hoc gate relaxation.

**Proof boundary:** read-only corpus/benchmark verification, focused tests, and a bounded CPU
smoke. No GPU training, MPQ harvest, viewer acceptance, or real-client proof is claimed.
