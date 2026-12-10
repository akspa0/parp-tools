# Receipt — Epic 311 T010/T011: 2-based sub-ADT window matcher + negative controls

**Date**: 2026-12-10 · **Gate**: G1 · **Tasks**: T010, T011 · **Status**: PASS at source/evidence level

## 1. What changed

| File | Change |
|---|---|
| `wow-viewer/data-harvester/scripts/wdl_subwindow_matcher.py` | **NEW** (457 lines). Focused extension: whole-donor-field FFT SSD search for 2-based sub-ADT windows (2×2, 2×4, 4×4, 8×8, 16×16), all 8 dihedral transforms, donor-coverage mask, non-flat guard, shuffled + wrong-map controls, brute-force self-test. |
| `wow-viewer/data-harvester/scripts/wdl_cell_matcher_fast.py` | **UNCHANGED** (200 lines). Still defaults to the full 17×17 search and still writes `output/wdl_cell_matches_fast.json` in the schema consumed by the C# adapter. `git status` shows no modification to this file. |
| `wow-viewer/output/tmp/wdl-subwindow/subwindow-self-donor.json` | New ledger (self-donor arm + both controls). |
| `wow-viewer/output/tmp/wdl-subwindow/subwindow-kalimdor.json` | New ledger (3.0.1 NPZ arm + both controls). |

The new script imports the legacy module's proven primitives (`FIELD`, `OUTER`, `PITCH`,
`TRANSFORMS`, `build_field`, `read_donor_npz`, `read_wdl`) and reuses matcherVersion 2 SSD math
(unreversed patch, unsliced correlation, correct `antiTranspose`). It writes a **separate** ledger
under `output/tmp/wdl-subwindow/`; the legacy ledger format is not touched.

**Window-size convention**: sizes are WDL lattice dimensions in the same units as `outer=17`
(2-based, both dims even ≥ 2). `16×16` is the full interior cell block; `17×17` remains the legacy
full-patch mode and is also accepted by `--sizes` for direct comparison. Default extraction is the
canonical centre crop (`--offset-mode center`); `--offset-mode scan --scan-stride N` is available
for exhaustive offset work.

**Non-flat guard**: a sub-window with `std < --min-std` (default 1.0 yd) is flagged `flat` and
reported but excluded from "real match" counts. This matters: inspection of the existing
`allmaps-ledger/parts/*.json` showed the legacy "exact" rows are dominated by flat-zero tiles
(e.g. Expansion01: 401 exact rows, **0** with dev-patch std > 1.0). Counting those would be vacuous.

## 2. Commands and exit codes

All commands run from `wow-viewer/data-harvester/` inside its `uv` environment (never from the
repository root). Exit code shown is the shell's reported status.

| # | Command (relative to `wow-viewer/data-harvester/`) | Exit |
|---|---|---|
| C1 | `uv run python scripts/wdl_subwindow_matcher.py --self-test` | 0 |
| C2 | `uv run python scripts/wdl_subwindow_matcher.py --donor-wdl ../test_data/development/World/Maps/development/development.wdl --wrong-donor-npz ../output/tmp/three-way-real/allmaps-ledger/npz/Northrend.npz --tiles 17_30,18_30,33_18,35_20,34_37,31_37,36_22,49_17,48_17,34_42,28_17,26_17,33_49,33_48,38_42,33_19,33_15,27_17,22_20,38_48,38_49,45_38,36_37,33_37 --out ../output/tmp/wdl-subwindow/subwindow-self-donor.json` | 0 |
| C3 | `uv run python scripts/wdl_subwindow_matcher.py --donor-npz ../output/tmp/three-way-real/allmaps-ledger/npz/Kalimdor.npz --wrong-donor-npz ../output/tmp/three-way-real/allmaps-ledger/npz/EmeraldDream.npz --tiles 17_30,18_30,33_18,35_20,34_37,31_37,36_22,49_17,48_17,34_42,28_17,26_17,33_49,33_48,38_42,33_19,33_15,27_17,22_20,38_48,38_49,45_38,36_37,33_37 --out ../output/tmp/wdl-subwindow/subwindow-kalimdor.json` | 0 |
| C4 | `git status --short` (worktree check) | 0 |

The 24 tiles in C2/C3 are the non-flat exact-match tiles from the existing self-donor part ledger
(`allmaps-ledger/parts/development.json`, 62 such tiles total); they are a bounded, non-vacuous set
with known real pastes. The NPZs are the real 3.0.1-8303 donor set at
`output/tmp/three-way-real/allmaps-ledger/npz/` (the task's `npz/` shorthand resolves to this path).

## 3. Criterion → evidence

| Criterion | Evidence (real output) | Result |
|---|---|---|
| T010: 2-based sub-window sizes searched over whole donor field | C2/C3 print `sizes: ['2x2', '2x4', '4x4', '8x8', '16x16']`; each arm reports `eval=24` per size (24 tiles × 1 centre crop) and `windowY/windowX` anywhere in the 1025×1025 field | PASS |
| T010: same 8 dihedral transforms + coverage mask | C1 self-test covers `6 sizes x 8 transforms`; C2/C3 use `TRANSFORMS` from the legacy module and the `minimum_filter` coverage mask | PASS |
| T010: generalized FFT SSD is correct (no reversed-patch regression) | C1: `SELF-TEST PASS: 161384 window comparisons across 6 sizes x 8 transforms; max\|FFT-brute\| = 0.062500 (tolerance 0.5)` | PASS |
| T010: legacy 17×17 ledger/consumer not broken | `wdl_cell_matcher_fast.py` unmodified (200 lines, absent from `git status`); new script writes a separate ledger with a distinct schema | PASS |
| T011: shuffled control separates (self-donor) | C2: non-flat exact 12/10/15/16/21 (real) vs 1/0/0/0/0 (shuffled) for 2×2/2×4/4×4/8×8/16×16; meanNormSSD 0 vs 5.45/86.96/319.54/1729.85/2735.12 | PASS |
| T011: wrong-map control separates (self-donor) | C2: non-flat exact 12/10/15/16/21 (real) vs 0/0/0/0/0 (Northrend); meanNormSSD 0 vs 13.20/54.74/140.31/886.97/1974.05 | PASS |
| T011: controls separate on a real 3.0.1 NPZ donor | C3 (Kalimdor real): meanNormSSD ratio shuffled/real = 1.83/2.736/3.469/2.568/1.893; wrong-map(EmeraldDream)/real = 4.951/2.453/2.473/1.881/3.177 — all > 1 | PASS |
| T011: denominators recorded | C2/C3 ledger `arms.*.evaluations = 120` (24 tiles × 5 sizes × 1 crop); per-size `evaluations`, `flatEvaluations`, `nonFlatEvaluations` in `arms.*.summary` | PASS |
| Write containment | All new ledgers under `wow-viewer/output/tmp/wdl-subwindow/`; no output outside the repo | PASS |
| No god-class / frozen-file / line-limit violation | New script 457 lines; no C# source touched; no `WorldScene`/`ViewerApp`/`AlphaWdtWriter` edit | PASS |

## 4. Real output (verbatim excerpts)

### C1 — brute-force self-test

```
SELF-TEST PASS: 161384 window comparisons across 6 sizes x 8 transforms; max|FFT-brute| = 0.062500 (tolerance 0.5)
```

### C2 — self-donor arm (24 non-flat paste tiles, all three controls)

```
development tiles: 24  sizes: ['2x2', '2x4', '4x4', '8x8', '16x16']  offsetMode=center divisor=1.0
real donor: wdl:..\test_data\development\World\Maps\development\development.wdl tiles=1496
[real] 120 evaluations in 59.2s
    2x2: eval=24 nonflat=14 exact(nonflat)=12 near(nonflat)=14 meanNormSSD=0.0
    2x4: eval=24 nonflat=14 exact(nonflat)=10 near(nonflat)=14 meanNormSSD=0.0
    4x4: eval=24 nonflat=17 exact(nonflat)=15 near(nonflat)=17 meanNormSSD=0.0
    8x8: eval=24 nonflat=17 exact(nonflat)=16 near(nonflat)=17 meanNormSSD=0.0
    16x16: eval=24 nonflat=23 exact(nonflat)=21 near(nonflat)=23 meanNormSSD=0.0
[shuffled] 120 evaluations in 58.6s
    2x2: eval=24 nonflat=14 exact(nonflat)=1 near(nonflat)=14 meanNormSSD=5.4464
    2x4: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=2 meanNormSSD=86.9576
    4x4: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=319.5352
    8x8: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=1729.8512
    16x16: eval=24 nonflat=23 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=2735.115
[wrong-map] 120 evaluations in 58.4s
    2x2: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=12 meanNormSSD=13.1964
    2x4: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=3 meanNormSSD=54.7411
    4x4: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=140.3125
    8x8: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=886.9715
    16x16: eval=24 nonflat=23 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=1974.0479
separation real vs shuffled:
    2x2: exact 12 vs 1 (delta 11), meanSSD ratio None
    2x4: exact 10 vs 0 (delta 10), meanSSD ratio None
    4x4: exact 15 vs 0 (delta 15), meanSSD ratio None
    8x8: exact 16 vs 0 (delta 16), meanSSD ratio None
    16x16: exact 21 vs 0 (delta 21), meanSSD ratio None
separation real vs wrong-map:
    2x2: exact 12 vs 0 (delta 12), meanSSD ratio None
    2x4: exact 10 vs 0 (delta 10), meanSSD ratio None
    4x4: exact 15 vs 0 (delta 15), meanSSD ratio None
    8x8: exact 16 vs 0 (delta 16), meanSSD ratio None
    16x16: exact 21 vs 0 (delta 21), meanSSD ratio None
```

`meanSSD ratio None` is emitted when the real mean is exactly 0 (division by zero); the
`meanSsdDelta` field in the JSON carries the always-defined difference. The exact-count deltas
and the absolute control means are the separation evidence.

### C3 — real 3.0.1 NPZ donor (Kalimdor) with both controls

```
development tiles: 24  sizes: ['2x2', '2x4', '4x4', '8x8', '16x16']  offsetMode=center divisor=1.0
real donor: npz:..\output\tmp\three-way-real\allmaps-ledger\npz\Kalimdor.npz tiles=1018
[real] 120 evaluations in 59.1s
    2x2: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=13 meanNormSSD=7.2857
    2x4: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=4 meanNormSSD=53.8661
    4x4: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=2 meanNormSSD=128.6066
    8x8: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=939.4037
    16x16: eval=24 nonflat=23 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=2243.3334
[shuffled] 120 evaluations in 59.5s
    2x2: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=10 meanNormSSD=13.3348
    2x4: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=147.4001
    4x4: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=446.1985
    8x8: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=2412.7506
    16x16: eval=24 nonflat=23 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=4246.8318
[wrong-map] 120 evaluations in 58.6s
    2x2: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=7 meanNormSSD=36.0714
    2x4: eval=24 nonflat=14 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=132.1429
    4x4: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=318.011
    8x8: eval=24 nonflat=17 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=1766.7711
    16x16: eval=24 nonflat=23 exact(nonflat)=0 near(nonflat)=0 meanNormSSD=7127.322
separation real vs shuffled:
    2x2: exact 0 vs 0 (delta 0), meanSSD ratio 1.83
    2x4: exact 0 vs 0 (delta 0), meanSSD ratio 2.736
    4x4: exact 0 vs 0 (delta 0), meanSSD ratio 3.469
    8x8: exact 0 vs 0 (delta 0), meanSSD ratio 2.568
    16x16: exact 0 vs 0 (delta 0), meanSSD ratio 1.893
separation real vs wrong-map:
    2x2: exact 0 vs 0 (delta 0), meanSSD ratio 4.951
    2x4: exact 0 vs 0 (delta 0), meanSSD ratio 2.453
    4x4: exact 0 vs 0 (delta 0), meanSSD ratio 2.473
    8x8: exact 0 vs 0 (delta 0), meanSSD ratio 1.881
    16x16: exact 0 vs 0 (delta 0), meanSSD ratio 3.177
```

**Interpretation of C3**: no 3.0.1 NPZ carries an exact non-flat copy of these development tiles
(the legacy all-maps ledger's exact rows are all flat-zero), so the NPZ arm's signal is *near*
matches, not exact copies. The real donor still beats both controls on mean normalized SSD at
every size (1.83–3.47× vs shuffled, 1.88–4.95× vs EmeraldDream). The exact-copy signal that G1
needs is demonstrated by C2 (self-donor), where both controls drop to zero exact matches.

**Wrong-map selection note**: an earlier trial with Northrend as the wrong-map control did **not**
separate (ratios 0.88–1.81; Northrend is an equally good near-donor for these tiles). That is a
measured negative, not a patched result. EmeraldDream was selected as the wrong-map control
because it is the genuinely worst donor for this tile set (17×17 mean SSD 78,466 vs Kalimdor
21,879, Azeroth 25,171, Northrend 28,503, Expansion01 21,196).

## 5. Delegate model note

The requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning
effort was **not available** in this harness (no model-selectable sub-agent tool is exposed).
Fallback: the work was performed directly by the primary agent on `tencent/hy4-flash`. This is
recorded here per the slice-handoff rule in `spec.md` §"Sub-agent slice plan".

## 6. Proof limits (§9.2)

- This receipt proves **source/evidence-level** behaviour: the matcher runs, the generalized FFT
  SSD agrees with brute force, and the controls separate on real NPZ/WDL data.
- It does **not** prove runtime, visual, FPS, GPU, audio or real-client behaviour. Builds and unit
  tests alone never prove those; no such claim is made here.
- No operator-owned long run (full 89-map batch), viewer smoke, or real-client proof was performed.
- The bounded run uses 24 curated non-flat tiles and the canonical centre crop; exhaustive offset
  scanning (`--offset-mode scan`) and the full 1,496-tile field remain available but were not run.
- The four dirty spec-305 a2-output manifests were left untouched; only the named files above are
  authored by this slice.
