# Stage 2 Development Fine-Tune — 2026-12-26

Operator-owned GPU run of the exact command in [`synthesis-backwards-2026-12-26.md`](synthesis-backwards-2026-12-26.md), followed by an agent-run read-only held-out ceiling check.

## Training (operator)

`minimap_lab_train.py --data-root ..\output\minimap-lab\factors-development --input-mode real --sun-mode real_matched --init-from ..\output\minimap-lab\runs\stage2-real-v1\best.pt --out ..\output\minimap-lab\runs\stage2-development-v1 --epochs 60 --val-fraction 0.2 --device cuda`

Final epochs (operator paste; columns `Epoch | LR | TrLoss | ValLoss | AlbPSNR | ShR | ShHPR | AngDeg | RecL1 | Sec`):

```
56/60   8.60e-06    0.1408    0.4040    22.88   0.543   0.452   12.32  0.0979    6.9
57/60   6.59e-06    0.1410    0.4040    22.88   0.543   0.452   12.32  0.0979    7.8
58/60   5.03e-06    0.1408    0.4040    22.88   0.543   0.452   12.32  0.0979    7.7
59/60   3.90e-06    0.1406    0.4040    22.88   0.543   0.452   12.32  0.0979    7.5
60/60   3.23e-06    0.1403    0.4043    22.90   0.542   0.452   12.34  0.0982    8.8
```

`ValLoss` plateaued at `0.4040` from epoch 56; `ShR` plateaued at `0.543`. Checkpoints: `best.pt`, `last.pt`, `epoch_0010..0060.pt`, `metrics.csv`, `metrics.jsonl`, `config.json`.

## Independent held-out ceiling check (agent, read-only)

Command: `cd wow-viewer/data-harvester && uv run python -u scripts/v325_stage2_ceiling.py --checkpoint ../output/minimap-lab/runs/stage2-development-v1/best.pt --out-json ../output/tmp/v325-stage2-development-v1.json` — exit 0.

| Signal (218 held-out tiles) | Mean r | Median r | Frac ≥ 0.7 |
|---|---:|---:|---:|
| raw luma vs true hillshade | 0.2843 | 0.2304 | 0.1239 |
| `MinimapShadowStripper` (original gate) | 0.3259 | 0.3329 | 0.0917 |
| Stage 2 zero-shot (`stage2-real-v1/best.pt`) | 0.4804 | 0.5539 | 0.2661 |
| **Stage 2 fine-tuned (`stage2-development-v1/best.pt`)** | **0.6284** | **0.7259** | **0.5505** |

Controls: shuffled `−0.0044`, wrong-tile `+0.0101`. High-pass `stage2_vs_shade_hp` mean `0.4470` (median `0.5469`). `gate_decision`: `held_out_r = 0.6283755738169675 < 0.7` → `fail_no_training` on the mean gate, but **median 0.7259 and 55.0% of tiles pass**.

## What this means

- Target-domain fine-tuning gained **+0.148 r** over zero-shot (0.4804 → 0.6284) and **+0.302 r** over the original stripper gate (0.3259 → 0.6284). The operator's call to train the hillshade model was right.
- More epochs of the same setup will not close the remaining 0.072 mean gap: `ValLoss` and `ShR` were flat for the last 5 epochs.
- Two known ceilings remain: (1) `a_albedo.png` in `factors-development` is a derived proxy (`i_real / s_shade`), not the true 4-layer `MCLY/MCAL` texture composite albedo from client BLPs; (2) authored minimaps are stale, shader-obscured "god view" bakes (operator 2026-12-26), so a residual component of the minimap is not a function of current ADT height at all.
- **Operator note (2026-12-26):** different parts of a minimap were rendered at different times under different lights — zone lights from DBCs or LIT lights — so there is no single global sun/lighting law across a map. Northrend 3.0.1 minimaps visibly show leftover test lights in the void around the continent (3.0.1 is the alpha/beta of 3.0.2). This spatially varying, time-varying bake patchwork is a hard ceiling on any single-forward-model inversion and explains why a learned per-tile decomposer beats the fitted global law (0.6284 vs 0.4070) yet still cannot reach 0.89 synthetic recovery.
- Next bounded lever (operator-owned MPQ read + GPU): regenerate `a_albedo.png` / `s_shade.npy` through the C# `FactorExportWriter` with the real client BLP textures, then fine-tune again from `stage2-development-v1/best.pt`. Alternatively accept `0.6284` mean / `0.7259` median as the practical ceiling and use the predicted shade as a soft guide rather than a hard 0.7 gate.

## Operator correction (2026-12-27) — RETRACTED BLP factor-export path

The previously recorded `export-factors --client-root <3.3.5> --map development` probe and commands are **VOID and retracted**. 3.3.5 does not contain a real `development` map; `ViewerClientSession` resolved the **6,065 loose files** under `<client>\World\Maps\development` (a derived overlay, not the authentic corpus), so the 2-tile probe and the MAE numbers derived from it were computed on the wrong tree. The probe output `wow-viewer/output/tmp/v325-factor-probe` was deleted.

Binding rule (root `AGENTS.md` §5): the authentic development corpus is **`wow-viewer/test_data/original_development/World/Maps/development`** (466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`) with minimaps at `.../World/Textures/Minimap`. Any future factor export MUST read those loose ADTs and resolve BLP textures from client MPQs via `MpqArchiveCatalog` — never loose `development` files inside a client root. No corrected command is issued until that path is implemented and verified against `original_development`.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| Target-domain training improves held-out shade correlation | 0.4804 → 0.6284 (+0.148) on identical 218 held-out tiles | PASS |
| Gate r ≥ 0.7 (mean) | 0.6284 < 0.7 | FAIL (mean); median 0.7259 PASS |
| Controls | shuffled −0.0044, wrong-tile +0.0101 | PASS |
