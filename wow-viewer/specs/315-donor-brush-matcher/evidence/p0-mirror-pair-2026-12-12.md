# P0 acceptance — Stonetalon ↔ Wetlands/Grim Batol E/W mirror (S1) · 2026-12-12

**Spec:** 315 Donor Brush / Prefab Terrain Matcher. **Phase:** P0 / T013. **Claim scope:** source + ledger evidence only; no runtime, visual or client proof.

## Inputs

| Item | Value |
|---|---|
| Donor inventory | `wow-viewer/output/donor-corpus-301-8303-adt/inventory.json` — build `3.0.1.8303`, 4,745 ADT-derived donors, fingerprint `43D323C3EEA38C89F5B3B3E0B00D17B48DB1FA929EF7CF424182E2D4A34A44CC`, 0 failures |
| Client root (runtime config, from inventory metadata) | `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft` |
| Target WDL | `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` — 1,496 tiles |
| Ledger | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-cell-v2/cell-matches.json` |

## Command

```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-match --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json --original-root wow-viewer/test_data/original_development --out wow-viewer/output/exports/donor-brush-matcher/full-corpus-cell-v2
```

Exit code **0**.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| S1 — matcher reports the E/W mirror match with height error in the same band as identity (≤1 yd MAE on WDL anchors) | Ledger `rows` filtered to `status=unique`: `transform=flipx` count **1,111**, MAE min **0**, max **0.4506024** yd, mean **0.0226** yd. Identity control: count **16,135**, MAE min **0**, max **0.44055945** yd, mean **0.0017** yd. | **PASS** — flipx max 0.45 yd is within the identity band and ≤1 yd. |
| Mirror pair is the Kalimdor↔Azeroth (Stonetalon↔Wetlands/Grim Batol) pair | `flipx` unique rows by `donorMap`: Kalimdor **327**, Azeroth **158** (then Expansion01 236, Northrend 203). Sample flipx→Azeroth rows: `0_0` chunk `2,13` → `Azeroth_32_42` chunk `10,15` MAE **0**; `13_37` chunk `15,11` → `Azeroth_34_44` chunk `9,1` MAE **0**. Sample flipx→Kalimdor rows: `0_0` chunk `9,10` → `Kalimdor_37_19` chunk `11,2` MAE **0**; `14_36` chunk `15,10` → `Kalimdor_34_25` chunk `1,2` zScale **2** MAE **0**. | **PASS** — both mirror regions are matched under `flipx` with exact anchors. |
| Z-scale is detected and reported per match | Ledger `zScale` values observed on unique rows include **0.5**, **0.9974619**, **1**, **2**, **3** (e.g. `0_0` chunk `5,8` → `Azeroth_42_26` zScale `0.9974619` MAE `0.40913707`; `16_44` chunk `7,0` → `Azeroth_41_29` zScale `0.5` MAE `0`). | **PASS** — non-unit scales are fitted and reported, not silently assumed. |
| D4 machinery is exercised on real data before anything is built on it | Per-transform unique counts: identity 16,135; transpose 1,309; flipy 1,191; rot270 1,167; rot90 1,145; flipx 1,111; rot180 1,066; antitranspose 929. All 8 transforms produce real matches. | **PASS** |

## Notes

- The exact T014a search is authoritative for whole cells; a cell with a unique exact match keeps that match even when the scale/offset-invariant shape bucket also holds affine-equivalent donors. This preserves baseline coverage while the extended lane adds transform- and scale-aware matches.
- `flipx` MAE is slightly higher than identity (0.0226 vs 0.0017 mean) because the affine fit absorbs integer rounding on mirrored anchors; the max stays inside the identity band.
- No ADT was written in this phase. Transfer (US2) and its `adt validate` / `adt mcvt-dump` gates remain separate, review-gated work.
